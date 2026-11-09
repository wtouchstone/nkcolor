"""Black and white negatives through Nikon's film type B&W (0x21).

User request, 2026-11-09: "implement black and white". Nikon Scan's B&W
negative uses the curve set at ``LS5000.md3:0x100ce978`` in place of
``0x100ce578``; the analyzer, balance and tables are the same code
(``diagnostics/nikon-bw-film-type/FINDINGS.md`` in the workspace). nkscan
marks a capture metered that way ``method=nikon-monochrome-negative``.
"""

from pathlib import Path

import numpy as np
import pytest
import tifffile

from nkcolor.capture import CaptureBundle, package_nkscan_frame, parse_meter_record
from nkcolor.nikon import builder
from nkcolor.nikon import roll_negative as rn
from nkcolor.nikon.assets import DEFAULT_ASSET_CACHE
from nkcolor.nikon.edit import EditSettings, NikonEditSession
from nkcolor.nikon.frame_context import NikonFrameContext
from nkcolor.nikon.pipeline import _tables, has_complete_nikon_evidence, render_capture
from nkcolor.nikon.profiles import (
    MONOCHROME_NEGATIVE,
    NEGATIVE,
    SMALL_SCANNER_MONOCHROME_PIPELINE,
    SMALL_SCANNER_PIPELINE,
    capture_pipeline,
    scanner_pipeline,
    supports_nikon_negative_meter,
)


def _write_bw_frame(root: Path, method: str = "nikon-monochrome-negative") -> None:
    """A grey step negative: equal codes in all three channels."""
    steps = np.linspace(3000, 52000, 413, dtype=np.float64)
    meter = np.repeat(np.repeat(steps[None, :, None], 281, axis=0), 3, axis=2)
    meter = np.rint(meter * 16383 / 65535).astype(np.uint16)
    scan = np.repeat(np.repeat(np.linspace(3000, 52000, 40)[None, :, None], 24, axis=0), 3, axis=2)
    tifffile.imwrite(root / "scan_1.tiff", np.rint(scan).astype(np.uint16), photometric="rgb")
    tifffile.imwrite(root / "scan_1_meter_1.tiff", meter, photometric="rgb")
    (root / "scan_1_meter.txt").write_text(
        "format=nkscan-meter-v2\n"
        f"method={method}\n"
        "startup=red:50000,green:50000,blue:50000\n"
        "pass=1 dpi=285 rows=281 cols=413 bits=14 channels=[1, 2, 3] "
        "complete=true exposures=red:93104,green:104465,blue:104465\n"
        "selected=red:120000,green:130000,blue:130000\n"
    )
    (root / "scan_1_scan_windows.bin").write_bytes(b"window")


def _bw_capture(tmp_path: Path, model: str = "LS-50 ED") -> CaptureBundle:
    source = tmp_path / "source"
    source.mkdir(parents=True)
    _write_bw_frame(source)
    return package_nkscan_frame(source, tmp_path / "capture", nkscan_version="0.17.0", scanner_model=model)


def test_the_meter_record_names_a_black_and_white_negative(tmp_path):
    _write_bw_frame(tmp_path)
    assert parse_meter_record(tmp_path / "scan_1_meter.txt")["method"] == "nikon-monochrome-negative"


def test_black_and_white_evidence_needs_a_scanner_with_the_ported_path():
    manifest = {"scanner": {"model": "LS-50 ED"}, "meter": {"method": "nikon-monochrome-negative"}}
    assert has_complete_nikon_evidence(manifest)
    assert capture_pipeline(manifest) is SMALL_SCANNER_MONOCHROME_PIPELINE
    # The LS-8000 module has its own analyzer; its B&W path is not ported
    manifest["scanner"]["model"] = "LS-8000 ED"
    assert not has_complete_nikon_evidence(manifest)
    assert capture_pipeline(manifest) is None
    assert supports_nikon_negative_meter("LS-50 ED", MONOCHROME_NEGATIVE)
    assert not supports_nikon_negative_meter("LS-8000 ED", MONOCHROME_NEGATIVE)
    # Older captures are colour negatives
    assert capture_pipeline({"scanner": {"model": "LS-50 ED"}, "meter": {"method": "nikon-negative"}}) \
        is SMALL_SCANNER_PIPELINE
    with pytest.raises(ValueError):
        scanner_pipeline("LS-50 ED", "slide")


def test_the_black_and_white_curve_set_is_nikons_0x21_table():
    assets = DEFAULT_ASSET_CACHE.get(SMALL_SCANNER_MONOCHROME_PIPELINE)
    colour = DEFAULT_ASSET_CACHE.get(SMALL_SCANNER_PIPELINE)
    # LS5000.md3:0x100ce978: exposure -1.5 to 1.6 in steps of 0.1
    assert np.allclose(assets.master, np.round(np.arange(-1.5, 1.65, 0.1), 1))
    assert assets.templates[:, 0].tolist() == [0.295, 0.313, 0.247]
    assert assets.templates[:, -1].tolist() == [2.78, 2.798, 2.75]
    # Same fixed output table; Nikon CMS for B&W is not reconstructed
    assert np.array_equal(assets.fixed, colour.fixed)
    assert SMALL_SCANNER_MONOCHROME_PIPELINE.film == MONOCHROME_NEGATIVE
    assert SMALL_SCANNER_PIPELINE.film == NEGATIVE
    assert not SMALL_SCANNER_MONOCHROME_PIPELINE.cms_supported


def test_a_black_and_white_capture_builds_nikons_tables_from_the_bw_curve_set(tmp_path):
    bundle = _bw_capture(tmp_path)
    context = NikonFrameContext.from_capture(bundle)
    assert context.profile is SMALL_SCANNER_MONOCHROME_PIPELINE
    assert not context.cms_supported

    parameters, tables = _tables(bundle, 14)
    bw = DEFAULT_ASSET_CACHE.get(SMALL_SCANNER_MONOCHROME_PIPELINE)
    # Nikon's frame setup shifts each B&W channel curve to the frame densities
    assert np.array_equal(parameters.control_y[1], bw.master)
    shifted = bw.templates + (parameters.densities - bw.templates[:, 0])[:, None]
    assert np.allclose(parameters.control_x, shifted)
    assert tables.shape == (3, 16384)

    receipt = render_capture(bundle.root, tmp_path / "render.tiff", cms="off")
    assert (tmp_path / "render.tiff").is_file()
    assert receipt["cms"] == "off"
    with pytest.raises(ValueError, match="not verified"):
        render_capture(bundle.root, tmp_path / "render-cms.tiff", cms="nikon-srgb")


def test_a_black_and_white_negative_inverts_differently_from_colour(tmp_path):
    bw_bundle = _bw_capture(tmp_path / "bw")
    colour_root = tmp_path / "colour" / "source"
    colour_root.mkdir(parents=True)
    _write_bw_frame(colour_root, method="nikon-negative")
    colour_bundle = package_nkscan_frame(
        colour_root, tmp_path / "colour" / "capture", nkscan_version="0.17.0", scanner_model="LS-50 ED"
    )
    bw = _tables(bw_bundle, 14)[1]
    colour = _tables(colour_bundle, 14)[1]
    assert not np.array_equal(bw, colour)


def test_pre_calibration_does_not_convert_a_black_and_white_negative(tmp_path):
    bundle = _bw_capture(tmp_path)
    session = NikonEditSession(bundle.root, roll_conversion=rn.RollConversion(base=np.array([0.3, 0.3, 0.3])))
    assert session.light_variant() is None
    image, _ = session.render(EditSettings.from_mapping({"cms": False}), quality="display")
    assert image.ndim == 3 and image.shape[2] == 3
