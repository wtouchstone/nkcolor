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
    LS4000_MONOCHROME_PIPELINE,
    LS8000_MONOCHROME_PIPELINE,
    LS8000_PIPELINE,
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
    # LS8000.md3 and LS4000.md3 use their single colour curve set with B&W pass factors
    manifest["scanner"]["model"] = "LS-8000 ED"
    assert has_complete_nikon_evidence(manifest)
    assert capture_pipeline(manifest) is LS8000_MONOCHROME_PIPELINE
    assert supports_nikon_negative_meter("LS-50 ED", MONOCHROME_NEGATIVE)
    assert supports_nikon_negative_meter("LS-8000 ED", MONOCHROME_NEGATIVE)
    assert supports_nikon_negative_meter("LS-4000 ED", MONOCHROME_NEGATIVE)
    assert capture_pipeline({"scanner": {"model": "LS-4000 ED"}, "meter": {"method": "nikon-monochrome-negative"}}) \
        is LS4000_MONOCHROME_PIPELINE
    assert capture_pipeline({"scanner": {"model": "Epson V850"}, "meter": {"method": "nikon-monochrome-negative"}}) \
        is None
    assert not supports_nikon_negative_meter("Epson V850", MONOCHROME_NEGATIVE)
    # Older captures are colour negatives
    assert capture_pipeline({"scanner": {"model": "LS-50 ED"}, "meter": {"method": "nikon-negative"}}) \
        is SMALL_SCANNER_PIPELINE
    with pytest.raises(ValueError):
        scanner_pipeline("LS-50 ED", "slide")


def test_ls8000_black_and_white_uses_ls8000_curve_and_renders_monochrome(tmp_path):
    """LS8000.md3:0x1003b0ef loads the LS-8000 colour curve set unconditionally
    for B&W negative (0x21) and Nikon Scan converts the finished RGB to gray."""
    bundle = _bw_capture(tmp_path, model="LS-8000 ED")
    context = NikonFrameContext.from_capture(bundle)
    assert context.profile is LS8000_MONOCHROME_PIPELINE
    assert not context.cms_supported
    assert LS8000_MONOCHROME_PIPELINE.characteristic_sha256 == LS8000_PIPELINE.characteristic_sha256
    assert LS8000_MONOCHROME_PIPELINE.variant is builder.LS8000_BUILDER

    session = NikonEditSession(bundle.root)
    assert session.monochrome
    rendered, metadata = session.render(EditSettings.from_mapping({"cms": True}), quality="thumbnail")
    assert metadata["cms"] is False
    assert np.array_equal(rendered[..., 0], rendered[..., 1])
    assert np.array_equal(rendered[..., 1], rendered[..., 2])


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
    image, _ = session.render(EditSettings.from_mapping({"cms": False}), quality="thumbnail")
    assert image.ndim == 3 and image.shape[2] == 3


def _grey_step_settings(cms: bool) -> EditSettings:
    return EditSettings.from_mapping({"cms": cms})


def test_a_black_and_white_negative_renders_when_cms_is_asked_for(tmp_path):
    """User report, 2026-11-17: B&W scans on the LS-50 failed with "Nikon CMS
    is not available for this scanner". The pipeline has no CMS, so a request
    for CMS renders as CMS off, as a file without Nikon data does."""
    session = NikonEditSession(_bw_capture(tmp_path).root)
    assert not session.cms_supported
    on, on_metadata = session.render(_grey_step_settings(True), quality="thumbnail")
    off, off_metadata = session.render(_grey_step_settings(False), quality="thumbnail")
    assert np.array_equal(on, off)
    assert on_metadata["cms"] is False and off_metadata["cms"] is False
    full, full_metadata = session.render_full_base(_grey_step_settings(True))
    assert full_metadata["cms"] is False
    assert full.dtype == np.uint16


def test_a_black_and_white_negative_ends_in_nikon_scans_grayscale_mix(tmp_path):
    """User report, 2026-11-17: "these should be monochrome". The last Nikon
    stage of a B&W negative is Nikon Scan's Grayscale mix,
    ``(2 R + 5 G + B) >> 3`` (``StdFilters2.dll:0x1001ae91``), in all three
    channels, at preview and at full resolution."""
    session = NikonEditSession(_bw_capture(tmp_path).root)
    assert session.monochrome
    settings = _grey_step_settings(True)
    inverted, _ = session.render_preview_inversion(settings, quality="thumbnail")
    # Nikon's frame setup balances the three B&W channels apart from each other
    assert not np.array_equal(inverted[..., 0], inverted[..., 2])
    shown, _ = session.render_post_cms(settings, quality="thumbnail")
    wide = inverted.astype(np.uint32)
    expected = ((2 * wide[..., 0] + 5 * wide[..., 1] + wide[..., 2]) >> 3).astype(np.uint16)
    for channel in range(3):
        assert np.array_equal(shown[..., channel], expected)
    full, _ = session.render_full_base(settings)
    assert np.array_equal(full[..., 0], full[..., 1])
    assert np.array_equal(full[..., 1], full[..., 2])
    # The input of the stage is never changed
    copy = inverted.copy()
    session.apply_cms_stage(inverted, settings)
    assert np.array_equal(inverted, copy)


def test_a_colour_negative_does_not_get_the_grayscale_mix(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    _write_bw_frame(root, method="nikon-negative")
    bundle = package_nkscan_frame(root, tmp_path / "capture", nkscan_version="0.17.0", scanner_model="LS-50 ED")
    session = NikonEditSession(bundle.root)
    assert not session.monochrome
    settings = _grey_step_settings(False)
    inverted, _ = session.render_preview_inversion(settings, quality="thumbnail")
    assert np.array_equal(session.apply_cms_stage(inverted, settings), inverted)


def test_a_short_meter_pass_is_not_complete_nikon_evidence():
    """User report, 2026-11-18: a meter pass that ended early (140 of 558
    lines) made Nikon's frame setup fail. Such a capture has no exact path."""
    from nkcolor.nikon.pipeline import meter_passes_complete

    manifest = {"scanner": {"model": "LS-50 ED"}, "meter": {
        "method": "nikon-negative", "passes": [{"number": 1, "complete": True}],
    }}
    assert has_complete_nikon_evidence(manifest) and meter_passes_complete(manifest)
    manifest["meter"]["passes"].append({"number": 2, "complete": False})
    assert not meter_passes_complete(manifest)
    assert not has_complete_nikon_evidence(manifest)
