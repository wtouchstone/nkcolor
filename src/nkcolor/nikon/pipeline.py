"""Full Nikon negative reconstruction from an nkcolor capture folder."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
import struct
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import tifffile

from nkcolor.capture import CaptureBundle, to_nikon_exposures
from . import builder
from .assets import DEFAULT_ASSET_CACHE, gamma_lut
from .cml4 import NikonCML4
from .profiles import (
    ASSETS,
    CHANNELS,
    FS14,
    FS16,
    LS4000_MONOCHROME_PIPELINE,
    LS8000_MONOCHROME_PIPELINE,
    LS8000_PIPELINE,
    METER_METHOD_FILMS,
    MONOCHROME_NEGATIVE,
    NEGATIVE,
    SMALL_SCANNER_MONOCHROME_PIPELINE,
    SCANNER_PIPELINES,
    SMALL_SCANNER_PIPELINE,
    SUPPORTED_LS8000_SCANNERS,
    SUPPORTED_SMALL_FILM_SCANNERS,
    ScannerPipeline,
    capture_film,
    capture_pipeline,
    capture_validated,
    scanner_pipeline,
    supports_cms_model,
    supports_nikon_negative_meter,
    supports_scanner_model,
)


def has_complete_nikon_evidence(manifest: Dict[str, object]) -> bool:
    """Return whether a capture identifies a verified Nikon builder input."""
    scanner = manifest.get("scanner", {})
    model = scanner.get("model") if isinstance(scanner, dict) else None
    if not supports_scanner_model(model):
        return False
    if isinstance(manifest.get("nikon_builder"), dict):
        return True
    meter = manifest.get("meter", {})
    if not isinstance(meter, dict) or meter.get("method") not in METER_METHOD_FILMS:
        return False
    if not meter_passes_complete(manifest):
        return False
    # A black and white negative needs a scanner whose B&W path is ported
    return capture_pipeline(manifest) is not None


def meter_passes_complete(manifest: Dict[str, object]) -> bool:
    """Whether every meter pass of the capture arrived whole.

    A meter pass that ended early holds part of the frame. Nikon's frame
    setup cannot read it (user report, 2026-11-18: a second scanner session
    cut a pass to 140 of 558 lines, and the frame failed to open with "native
    meter percentiles failed with status 2").
    """
    meter = manifest.get("meter", {})
    passes = meter.get("passes", []) if isinstance(meter, dict) else []
    return all(
        not isinstance(item, dict) or item.get("complete", True) is not False
        for item in passes
    )


def _triple(values: Dict[str, int]) -> np.ndarray:
    return np.asarray([values[name] for name in CHANNELS], dtype=np.float64)


def _meter_orientation(image: np.ndarray, orientation: str) -> np.ndarray:
    if orientation == "nikon-builder-rows":
        return image
    if orientation == "nkscan-sensor-rows":
        return np.transpose(image[::-1, :, :3], (1, 0, 2))
    raise ValueError(f"unsupported meter orientation: {orientation}")


def _gamma_lut(gamma: float = 2.2) -> np.ndarray:
    return gamma_lut(gamma)


def _builder_capture_pixels(
    capture: builder.BuilderCapture,
    width: int,
    height: int,
) -> np.ndarray:
    rgb_bytes = width * height * 3 * 2
    rgba_bytes = width * height * 4 * 2
    if len(capture.pixels) == rgb_bytes:
        return np.frombuffer(capture.pixels, dtype="<u2").reshape(height, width, 3)
    if len(capture.pixels) in (rgba_bytes, rgba_bytes - 2):
        padding = b"\0\0" if len(capture.pixels) == rgba_bytes - 2 else b""
        return np.frombuffer(capture.pixels + padding, dtype="<u2").reshape(
            height, width, 4
        )[:, :, :3]
    raise ValueError("Nikon builder capture has an unexpected pixel size")


def _builder_capture_inputs(
    bundle: CaptureBundle,
    profile: ScannerPipeline,
    record: Dict[str, object],
) -> Tuple[
    builder.BuilderCapture,
    np.ndarray,
    Tuple[int, int, int, int],
    np.ndarray,
    np.ndarray,
]:
    relative = record.get("file")
    if not isinstance(relative, str):
        raise ValueError("Nikon builder capture has no file")
    capture = builder.BuilderCapture.from_bytes(bundle.read_bytes(relative))
    if capture.result != 0:
        raise ValueError(f"Nikon builder capture failed with result {capture.result}")
    if len(capture.descriptor_before) < 0x34 or len(capture.descriptor_after) < 0x40:
        raise ValueError("Nikon builder capture has a truncated descriptor")
    width, height = struct.unpack_from("<2I", capture.descriptor_before, 0)
    rect = struct.unpack_from("<4I", capture.descriptor_before, 8)
    startup = np.asarray(
        struct.unpack_from("<3I", capture.descriptor_before, 0x1C),
        dtype=np.float64,
    )
    meter_exposures = np.asarray(
        struct.unpack_from("<3I", capture.descriptor_before, 0x28),
        dtype=np.float64,
    )
    pixels = _builder_capture_pixels(capture, width, height)
    return capture, pixels, rect, startup, meter_exposures


def _tables_from_builder_capture(
    bundle: CaptureBundle,
    profile: ScannerPipeline,
    record: Dict[str, object],
    input_bits: int,
) -> Tuple[builder.BuilderParameters, np.ndarray]:
    recorded_bits = int(record.get("input_bits", input_bits))
    if recorded_bits != input_bits:
        raise ValueError(
            f"Nikon builder capture uses {recorded_bits}-bit tables, "
            f"but the scan uses {input_bits}-bit samples"
        )
    capture, pixels, rect, startup, meter_exposures = _builder_capture_inputs(
        bundle, profile, record
    )
    ranges = builder.analyze_prescan(
        pixels,
        exposure=profile.analyzer_exposure(startup, meter_exposures),
        densities=builder.DEFAULT_DENSITIES,
        rect=rect,
        variant=profile.variant,
    )

    assets = DEFAULT_ASSET_CACHE.get(profile)
    master, templates = assets.master, assets.templates
    captured_characteristic = np.frombuffer(capture.characteristic, dtype="<f8")
    expected_characteristic = np.concatenate((master, templates.reshape(-1)))
    if not np.array_equal(captured_characteristic, expected_characteristic):
        raise ValueError("Nikon builder capture uses a different characteristic table")
    parameters = builder.derive_builder_parameters(
        master,
        templates,
        builder.DEFAULT_DENSITIES,
        ranges,
        startup,
        meter_exposures,
        variant=profile.variant,
    )
    captured_final = struct.unpack_from("<3I", capture.descriptor_after, 0x34)
    if parameters.final_exposures != captured_final:
        raise ValueError("rebuilt Nikon scan exposures do not match the capture")
    tables = builder.build_builder_tables(
        parameters,
        assets.fixed,
        input_bits=input_bits,
        output_bits=input_bits,
    )
    captured_tables = np.frombuffer(capture.tables, dtype="<u2")
    if captured_tables.size != tables.size:
        raise ValueError("Nikon builder capture has an unexpected table size")
    if not np.array_equal(tables, captured_tables.reshape(tables.shape)):
        raise ValueError("rebuilt Nikon tables do not match the capture")
    return parameters, tables


def _tables(
    bundle: CaptureBundle,
    input_bits: int = 14,
) -> Tuple[builder.BuilderParameters, np.ndarray]:
    model = bundle.manifest["scanner"].get("model")
    profile = capture_pipeline(bundle.manifest)
    if profile is None:
        film = capture_film(bundle.manifest)
        raise ValueError(f"the current Nikon builder does not support {model} for film type {film}")
    captured_builder = bundle.manifest.get("nikon_builder")
    if isinstance(captured_builder, dict):
        return _tables_from_builder_capture(
            bundle,
            profile,
            captured_builder,
            input_bits,
        )
    meter = bundle.manifest["meter"]
    settled = meter["passes"][-1]
    pixels = tifffile.imread(BytesIO(bundle.read_bytes(settled["file"])))
    native_max = (1 << int(settled["native_bits"])) - 1
    pixels = np.rint(np.asarray(pixels, dtype=np.float64) * FS16 / native_max).astype(np.uint16)
    pixels = _meter_orientation(np.asarray(pixels, dtype=np.uint16), meter["orientation"])
    rect = tuple(int(value) for value in meter["nikon_analyzer_rect"])
    startup = _triple(meter["startup_exposures"])
    meter_exposures = _triple(settled["exposures"])
    ranges = builder.analyze_prescan(
        pixels,
        exposure=profile.analyzer_exposure(startup, meter_exposures),
        densities=builder.DEFAULT_DENSITIES,
        rect=rect,
        variant=profile.variant,
    )
    assets = DEFAULT_ASSET_CACHE.get(profile)
    master, templates = assets.master, assets.templates
    parameters = builder.derive_builder_parameters(
        master,
        templates,
        builder.DEFAULT_DENSITIES,
        ranges,
        startup,
        meter_exposures,
        variant=profile.variant,
    )
    return parameters, builder.build_builder_tables(
        parameters,
        assets.fixed,
        input_bits=input_bits,
        output_bits=input_bits,
    )


def render_capture(
    capture: Path,
    destination: Path,
    cms: str = "off",
) -> Dict[str, object]:
    """Render one packed TIFF through the reconstructed Nikon pipeline."""
    bundle = CaptureBundle.load(capture)
    model = bundle.manifest["scanner"].get("model")
    if not supports_scanner_model(model):
        raise ValueError(f"the current Nikon builder does not support {model}")
    scan = bundle.manifest["scan"]
    if scan["encoding"] != "full-range-u16":
        raise ValueError(f"unsupported scan encoding: {scan['encoding']}")
    native_bits = int(scan["native_bits"])
    if not 1 <= native_bits <= 16:
        raise ValueError(f"unsupported scanner sample depth: {native_bits}")
    native_max = (1 << native_bits) - 1
    pixels = np.asarray(tifffile.imread(bundle.path(scan["file"])))[:, :, :3]
    if pixels.dtype != np.uint16:
        raise TypeError("the full scan must be a 16-bit integer TIFF")
    # The scan as Nikon Scan's exposures (`scan.exposures`) would give it
    pixels = to_nikon_exposures(pixels, bundle.manifest)

    parameters, tables = _tables(bundle, native_bits)
    captured_exposures = _triple(scan["exposures"])
    selected_exposures = np.asarray(parameters.final_exposures, dtype=np.float64)
    native = np.rint(pixels.astype(np.float64) * native_max / FS16)
    native *= (selected_exposures / captured_exposures).reshape(1, 1, 3)
    codes = np.clip(np.floor(native), 0, native_max).astype(np.uint16)
    device = np.stack([tables[c, codes[..., c]] for c in range(3)], axis=-1)
    device16 = np.rint(device.astype(np.float64) * FS16 / native_max).astype(np.uint16)
    cms_off = _gamma_lut()[device16]

    profile = capture_pipeline(bundle.manifest)
    if cms == "off":
        output = cms_off
    elif cms == "nikon-srgb" and profile is not None and profile.cms_supported:
        output = NikonCML4(profile=profile.cml4_profile).apply(cms_off)
    elif cms == "nikon-srgb":
        raise ValueError(f"Nikon CMS is not verified for {model} ({capture_film(bundle.manifest)})")
    else:
        raise ValueError("cms must be 'off' or 'nikon-srgb'")

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(destination, output, photometric="rgb", metadata=None)
    receipt = {
        "format": "nkcolor-render-v1",
        "capture": str(Path(capture).resolve()),
        "output": str(destination.resolve()),
        "cms": cms,
        "captured_exposures": [int(value) for value in captured_exposures],
        "rebuilt_exposures": [int(value) for value in selected_exposures],
        "exposures_match": bool(np.array_equal(captured_exposures, selected_exposures)),
    }
    receipt_path = destination.with_suffix(destination.suffix + ".json")
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
