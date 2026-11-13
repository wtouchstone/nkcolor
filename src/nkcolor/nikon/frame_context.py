"""Small immutable Nikon data retained independently of image previews."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
import hashlib
import struct
import threading
from typing import Callable, Hashable, Optional, Tuple

import numpy as np
import tifffile

from nkcolor.capture import CaptureBundle
from . import builder
from .assets import DEFAULT_ASSET_CACHE, NikonAssetCache, NikonAssets
from .profiles import CHANNELS, FS16, ScannerPipeline, capture_film, capture_pipeline


def _readonly(value: np.ndarray, dtype=None) -> np.ndarray:
    output = np.array(value, dtype=dtype, copy=True, order="C")
    output.setflags(write=False)
    return output


def exposure_triple(values) -> np.ndarray:
    return np.asarray([values[name] for name in CHANNELS], dtype=np.float64)


def orient_meter(image: np.ndarray, orientation: str) -> np.ndarray:
    if orientation == "nikon-builder-rows":
        return image
    if orientation == "nkscan-sensor-rows":
        return np.transpose(image[::-1, :, :3], (1, 0, 2))
    raise ValueError(f"unsupported meter orientation: {orientation}")


def builder_capture_pixels(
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


def _native_percentiles(linear: np.ndarray, rect):
    """The Rust core's 0.1 and 99.9 percentiles (2026-11-03), or None."""
    from nkcolor.nikon.precalibration import native_precalibration

    native = native_precalibration("meter_percentiles")
    values = np.asarray(linear)
    if native is None or values.dtype != np.float32 or values.ndim != 3 or values.shape[2] != 3:
        return None
    return native.meter_percentiles(values, rect)


def density_reference(linear: np.ndarray, rect) -> np.ndarray:
    found = _native_percentiles(linear, rect)
    if found is not None:
        return found[0].astype(np.float32)
    row0, column0, row1, column1 = (int(value) for value in rect)
    selected = linear[row0 : row1 + 1, column0 : column1 + 1]
    density = -np.log10(np.clip(selected, 1.0 / FS16, 1.0))
    return np.percentile(density.reshape(-1, 3), 0.1, axis=0).astype(np.float32)


def density_span(linear: np.ndarray, rect, reference: np.ndarray) -> np.ndarray:
    found = _native_percentiles(linear, rect)
    if found is not None:
        dense = found[1]
        return np.maximum(dense - reference, 1e-6).astype(np.float32)
    row0, column0, row1, column1 = (int(value) for value in rect)
    selected = linear[row0 : row1 + 1, column0 : column1 + 1]
    density = -np.log10(np.clip(selected, 1.0 / FS16, 1.0))
    dense = np.percentile(density.reshape(-1, 3), 99.9, axis=0)
    return np.maximum(dense - reference, 1e-6).astype(np.float32)


def _capture_key(bundle: CaptureBundle) -> str:
    if bundle.packed_reader is not None:
        identity = bundle.packed_reader.identity
        return f"{identity.path}:{identity.descriptor_sha256}"
    return str(bundle.root.resolve())


@dataclass(frozen=True)
class NikonFrameContext:
    """Meter data and scanner values required to build one Nikon model."""

    key: Hashable
    profile: ScannerPipeline
    native_bits: int
    captured_exposures: np.ndarray
    meter_pixels: np.ndarray
    analysis_rect: Tuple[int, int, int, int]
    startup_exposures: np.ndarray
    meter_exposures: np.ndarray
    reference: np.ndarray
    span: np.ndarray
    captured_builder_digest: Optional[str]
    captured_characteristic: Optional[bytes] = None
    captured_tables: Optional[bytes] = None
    captured_final_exposures: Optional[Tuple[int, int, int]] = None
    # Pre-calibration feature (test chart correction), not Nikon's: one black
    # point per channel for every frame of the roll, in the builder's density
    # scale, and whether Nikon's per-frame colour balance runs.
    roll_black: Optional[Tuple[float, float, float]] = None
    frame_balance: bool = True

    def __post_init__(self) -> None:
        bits = int(self.native_bits)
        if not 1 <= bits <= 16:
            raise ValueError(f"unsupported scanner sample depth: {bits}")
        object.__setattr__(self, "native_bits", bits)
        object.__setattr__(self, "analysis_rect", tuple(int(value) for value in self.analysis_rect))
        for name in (
            "captured_exposures",
            "meter_pixels",
            "startup_exposures",
            "meter_exposures",
            "reference",
            "span",
        ):
            object.__setattr__(self, name, _readonly(getattr(self, name)))
        if self.captured_characteristic is not None:
            object.__setattr__(self, "captured_characteristic", bytes(self.captured_characteristic))
        if self.captured_tables is not None:
            object.__setattr__(self, "captured_tables", bytes(self.captured_tables))
        if self.captured_final_exposures is not None:
            object.__setattr__(
                self,
                "captured_final_exposures",
                tuple(int(value) for value in self.captured_final_exposures),
            )

    @classmethod
    def from_capture(
        cls,
        bundle: CaptureBundle,
        key: Optional[Hashable] = None,
    ) -> "NikonFrameContext":
        scan = bundle.manifest["scan"]
        native_bits = int(scan["native_bits"])
        profile = capture_pipeline(bundle.manifest)
        if profile is None:
            model = bundle.manifest["scanner"].get("model")
            film = capture_film(bundle.manifest)
            raise ValueError(f"the current Nikon builder does not support {model} for film type {film}")
        exposure_dtype = (
            np.float64 if profile.variant is builder.LS8000_BUILDER else np.float32
        )
        captured_exposures = exposure_triple(scan["exposures"]).astype(np.float32)
        captured_digest = None
        captured_characteristic = None
        captured_tables = None
        captured_final = None
        record = bundle.manifest.get("nikon_builder")
        if isinstance(record, dict):
            recorded_bits = int(record.get("input_bits", native_bits))
            if recorded_bits != native_bits:
                raise ValueError(
                    f"Nikon builder capture uses {recorded_bits}-bit tables, "
                    f"but the scan uses {native_bits}-bit samples"
                )
            relative = record.get("file")
            if not isinstance(relative, str):
                raise ValueError("Nikon builder capture has no file")
            encoded = bundle.read_bytes(relative)
            capture = builder.BuilderCapture.from_bytes(encoded)
            if capture.result != 0:
                raise ValueError(f"Nikon builder capture failed with result {capture.result}")
            if len(capture.descriptor_before) < 0x34 or len(capture.descriptor_after) < 0x40:
                raise ValueError("Nikon builder capture has a truncated descriptor")
            width, height = struct.unpack_from("<2I", capture.descriptor_before, 0)
            analysis_rect = struct.unpack_from("<4I", capture.descriptor_before, 8)
            startup = np.asarray(
                struct.unpack_from("<3I", capture.descriptor_before, 0x1C),
                dtype=exposure_dtype,
            )
            meter_exposures = np.asarray(
                struct.unpack_from("<3I", capture.descriptor_before, 0x28),
                dtype=exposure_dtype,
            )
            meter_pixels = builder_capture_pixels(capture, width, height)
            captured_digest = hashlib.sha256(encoded).hexdigest()
            captured_characteristic = capture.characteristic
            captured_tables = capture.tables
            captured_final = struct.unpack_from("<3I", capture.descriptor_after, 0x34)
        else:
            meter = bundle.manifest["meter"]
            settled = meter["passes"][-1]
            meter_pixels = tifffile.imread(BytesIO(bundle.read_bytes(settled["file"])))
            meter_native_max = (1 << int(settled["native_bits"])) - 1
            meter_pixels = np.rint(
                np.asarray(meter_pixels, dtype=np.float64) * FS16 / meter_native_max
            ).astype(np.uint16)
            meter_pixels = orient_meter(meter_pixels, meter["orientation"])
            analysis_rect = tuple(int(value) for value in meter["nikon_analyzer_rect"])
            startup = exposure_triple(meter["startup_exposures"]).astype(exposure_dtype)
            meter_exposures = exposure_triple(settled["exposures"]).astype(exposure_dtype)
        meter_pixels = np.asarray(meter_pixels, dtype=np.uint16)
        linear = meter_pixels.astype(np.float32) / FS16
        reference = density_reference(linear, analysis_rect)
        span = density_span(linear, analysis_rect, reference)
        return cls(
            key=_capture_key(bundle) if key is None else key,
            profile=profile,
            native_bits=native_bits,
            captured_exposures=captured_exposures,
            meter_pixels=meter_pixels,
            analysis_rect=analysis_rect,
            startup_exposures=startup,
            meter_exposures=meter_exposures,
            reference=reference,
            span=span,
            captured_builder_digest=captured_digest,
            captured_characteristic=captured_characteristic,
            captured_tables=captured_tables,
            captured_final_exposures=captured_final,
        )

    @property
    def native_max(self) -> int:
        return (1 << self.native_bits) - 1

    @property
    def cms_supported(self) -> bool:
        return self.profile.cms_supported

    @property
    def nbytes(self) -> int:
        arrays = sum(getattr(self, name).nbytes for name in (
            "captured_exposures",
            "meter_pixels",
            "startup_exposures",
            "meter_exposures",
            "reference",
            "span",
        ))
        evidence = sum(
            len(value)
            for value in (self.captured_characteristic, self.captured_tables)
            if value is not None
        )
        return int(arrays + evidence)

    def analysis_rectangle(self, normalized) -> Tuple[int, int, int, int]:
        if normalized is None:
            return self.analysis_rect
        height, width = self.meter_pixels.shape[:2]
        left, top, right, bottom = normalized
        column0 = min(width - 1, max(0, int(np.floor(left * width))))
        row0 = min(height - 1, max(0, int(np.floor(top * height))))
        column1 = min(width - 1, max(column0, int(np.ceil(right * width)) - 1))
        row1 = min(height - 1, max(row0, int(np.ceil(bottom * height)) - 1))
        return row0, column0, row1, column1

    def default_analysis_rectangle(self) -> Tuple[float, float, float, float]:
        height, width = self.meter_pixels.shape[:2]
        row0, column0, row1, column1 = self.analysis_rect
        return (
            column0 / width,
            row0 / height,
            (column1 + 1) / width,
            (row1 + 1) / height,
        )

    def scan_density_reference(self) -> np.ndarray:
        return self.reference - np.log10(
            np.maximum(self.captured_exposures, 1.0)
            / np.maximum(self.meter_exposures, 1.0)
        )


class NikonFrameContextCache:
    """Retain immutable frame contexts under one byte limit."""

    def __init__(self, max_bytes: int):
        if int(max_bytes) < 0:
            raise ValueError("the context cache byte limit must not be negative")
        self.max_bytes = int(max_bytes)
        self.total_bytes = 0
        self._values = OrderedDict()
        self._lock = threading.Lock()
        # One lock per key that is being built. The factory runs outside the
        # cache lock, so frames build in parallel (2026-11-12: six prepare
        # workers waited on each other's packed TIFF reads).
        self._building: dict = {}

    def __len__(self) -> int:
        with self._lock:
            return len(self._values)

    def get(self, key: Hashable) -> Optional[NikonFrameContext]:
        with self._lock:
            value = self._values.get(key)
            if value is not None:
                self._values.move_to_end(key)
            return value

    def get_or_create(
        self,
        key: Hashable,
        factory: Callable[[], NikonFrameContext],
    ) -> NikonFrameContext:
        with self._lock:
            value = self._values.get(key)
            if value is not None:
                self._values.move_to_end(key)
                return value
            building = self._building.setdefault(key, [threading.Lock(), 0])
            building[1] += 1
        try:
            with building[0]:
                with self._lock:
                    value = self._values.get(key)
                    if value is not None:
                        self._values.move_to_end(key)
                        return value
                value = factory()
                if value.key != key:
                    raise ValueError("the frame context key does not match the cache key")
                with self._lock:
                    self._values[key] = value
                    self.total_bytes += value.nbytes
                    while self.total_bytes > self.max_bytes and self._values:
                        _old_key, old = self._values.popitem(last=False)
                        self.total_bytes -= old.nbytes
                return value
        finally:
            with self._lock:
                building[1] -= 1
                if building[1] == 0 and self._building.get(key) is building:
                    del self._building[key]

    def remove(self, key: Hashable) -> None:
        with self._lock:
            value = self._values.pop(key, None)
            if value is not None:
                self.total_bytes -= value.nbytes

    def clear(self) -> None:
        with self._lock:
            self._values.clear()
            self.total_bytes = 0

    def set_max_bytes(self, max_bytes: int) -> None:
        if int(max_bytes) < 0:
            raise ValueError("the context cache byte limit must not be negative")
        with self._lock:
            self.max_bytes = int(max_bytes)
            while self.total_bytes > self.max_bytes and self._values:
                _old_key, old = self._values.popitem(last=False)
                self.total_bytes -= old.nbytes


__all__ = [
    "NikonAssetCache",
    "NikonAssets",
    "NikonFrameContext",
    "NikonFrameContextCache",
]
