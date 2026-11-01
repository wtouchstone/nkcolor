import json

import numpy as np

from nkcolor.banding import calibrate_banding_pair
from nkcolor.banding_diagnostics import (
    MEDIUM_PERIOD,
    SHORT_PERIOD,
    analyze_banding_pair,
    summary_text,
)

from test_banding import _pair


def _with_feed_band(image, period, amplitude=0.01):
    columns = np.arange(image.shape[1], dtype=np.float64)[None, :, None]
    gain = np.exp(amplitude * np.sin(2.0 * np.pi * columns / period))
    return np.rint(np.clip(image * gain, 0, 65535)).astype(np.uint16)


def _columns(analysis, name, channel=1):
    """One value per feed line: the axis the CCD block repeats along."""
    return analysis["axes"][1]["comparisons"][name]["channels"][channel]


def test_a_long_band_that_the_model_misses_shows_in_the_long_band_residual():
    multi, single, _clean, geometry = _pair(height=600, width=1600)
    saved = calibrate_banding_pair(multi, single, geometry)
    assert 400 > MEDIUM_PERIOD
    banded = _with_feed_band(multi, 400)

    analysis, plots = analyze_banding_pair(banded, single, saved, geometry=geometry)

    assert analysis["comparisons"] == ["multi_line", "saved_corrected", "fresh_corrected"]
    before = _columns(analysis, "multi_line")
    after = _columns(analysis, "saved_corrected")
    fresh = _columns(analysis, "fresh_corrected")
    # The block repeat is gone after correction, the 400-line band stays.
    assert before["band_rms"]["short"] > 0.002
    assert after["band_rms"]["short"] < before["band_rms"]["short"] * 0.15
    for report in (before, after, fresh):
        assert abs(report["band_rms"]["long"] - 0.01 / np.sqrt(2.0)) < 0.001
        assert report["band_rms"]["medium"] < 0.0005
    assert abs(after["top_peaks"][0]["period"] - 400) < 1
    # The other axis has no band.
    rows = analysis["axes"][0]["comparisons"]["saved_corrected"]["channels"][1]
    assert rows["band_rms"]["long"] < 0.001
    assert analysis["registration"] == [2, -3]
    assert analysis["saved_calibration"]["period"] == 6
    assert analysis["fresh_calibration"]["ccd_rows"] == 3
    assert set(plots) == {
        "profile-rows", "profile-columns", "spectrum-rows", "spectrum-columns", "ratio-map",
    }
    for image in plots.values():
        assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3
    json.dumps(analysis, allow_nan=False)
    text = summary_text(analysis)
    assert "saved_corrected" in text and "Registration" in text
    assert "3 CCD rows of 2 lines" in text


def test_without_a_long_band_the_corrected_scan_keeps_almost_nothing():
    multi, single, _clean, geometry = _pair(height=500, width=1200)
    saved = calibrate_banding_pair(multi, single, geometry)

    analysis, _plots = analyze_banding_pair(multi, single, saved, geometry=geometry)

    before = _columns(analysis, "multi_line")["band_rms"]
    after = _columns(analysis, "saved_corrected")["band_rms"]
    assert after["short"] < before["short"] * 0.15
    check = analysis["pattern_checks"]["saved"]["channels"][1]["multi_line"]
    assert check["correlation_at_zero_shift"] > 0.95
    assert check["best_shift_lines"] == 0


def test_a_ccd_record_out_of_step_with_the_scan_shows_its_phase_shift():
    multi, single, _clean, geometry = _pair(height=500, width=1200)
    saved = calibrate_banding_pair(multi, single, geometry)
    # The scan starts two lines later in the block, but the record says it
    # starts at the first line.
    analysis, _plots = analyze_banding_pair(
        multi[:, 2:], single[:, 2:], saved, geometry=geometry
    )

    check = analysis["pattern_checks"]["saved"]["channels"][1]["multi_line"]
    assert abs(check["best_shift_lines"]) == 2
    assert check["correlation_at_best_shift"] > 0.95
    assert check["correlation_at_zero_shift"] < check["correlation_at_best_shift"] - 0.2


def test_gain_that_changes_along_the_ccd_shows_in_the_strips():
    multi, single, clean, _geometry = _pair(height=600, width=1200)
    # The pattern covers only the top half of the CCD.
    mixed = clean.copy()
    mixed[:300] = multi[:300]

    analysis, _plots = analyze_banding_pair(mixed, single)

    strips = _columns(analysis, "multi_line")["by_strip"]
    top = [strip["band_rms"]["short"] for strip in strips[:2]]
    bottom = [strip["band_rms"]["short"] for strip in strips[2:]]
    assert min(top) > 10 * max(bottom)
    # Strips count from the first multi-line row Super Fine also shows.
    assert strips[0]["across_first"] == 2


def test_a_pair_without_a_ccd_record_still_gives_an_analysis():
    multi, single, clean, _geometry = _pair(height=900, width=400)
    saved = calibrate_banding_pair(multi, single, _geometry)

    analysis, plots = analyze_banding_pair(clean, single, saved)

    assert analysis["comparisons"] == ["multi_line"]
    assert analysis["saved_calibration"] is None
    assert analysis["fresh_calibration"] is None
    assert analysis["fresh_calibration_error"] == "no CCD record"
    assert analysis["pattern_checks"] == {}
    assert plots["ratio-map"].shape[2] == 3
    report = _columns(analysis, "multi_line")
    assert len(report["profile"]["values"]) <= 4096
    assert report["by_signal"][0]["signal_low"] > 0
    json.dumps(analysis, allow_nan=False)


def test_band_limits_follow_the_calibration_model():
    assert SHORT_PERIOD == 64
    assert MEDIUM_PERIOD == 256
