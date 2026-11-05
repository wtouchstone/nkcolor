"""Tests for the roll film base and roll-measured slope match."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from nkcolor.nikon import light_conversion as lc
from nkcolor.nikon import roll_negative as rn
from nkcolor.nikon.edit import EditSettings, NikonEditSession

CAPTURE = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
REPO = Path(__file__).resolve().parents[2]
ROLL_500T = REPO / "images/nikon-capture/ls8000/500t canon beach ls800"
SLOPES = np.array([0.653, 0.63, 0.733])  # LS-8000 fixed-curve slopes


def _density(code):
    return -np.log10(np.maximum(np.asarray(code, dtype=np.float64), 1.0) / 65535.0)


def _reading(value, clipped=(0.0, 0.0, 0.0), structural=False):
    return rn.FilmBaseReading(
        np.asarray(value, dtype=np.float64), not structural, "test", structural,
        np.asarray(clipped, dtype=np.float64),
    )


def test_channel_counts_only_when_under_half_clipped():
    reading = _reading([0.5, 0.6, 0.4], clipped=(0.10, 0.49, 0.50))
    assert reading.counts().tolist() == [True, True, False]


def test_structural_failure_counts_nowhere():
    reading = _reading([0.5, 0.6, 0.4], structural=True)
    assert reading.counts().tolist() == [False, False, False]


def test_roll_base_is_the_median_of_counting_frames():
    exposures = np.array([1000.0, 2000.0, 4000.0])
    readings = [
        (_reading([0.50, 0.60, 0.40]), exposures),
        (_reading([0.40, 0.50, 0.30]), exposures),
        (_reading([0.10, 0.10, 0.10], structural=True), exposures),  # scene picked
    ]
    base, used = rn.roll_base(readings)
    expected = np.median(
        [rn.normalized_density(v, exposures) for v in ([0.50, 0.60, 0.40], [0.40, 0.50, 0.30])],
        axis=0,
    )
    assert used.tolist() == [2, 2, 2]
    assert np.allclose(base, expected)


def test_roll_base_is_missing_where_no_frame_counts():
    exposures = np.array([1000.0, 2000.0, 4000.0])
    base, used = rn.roll_base([(_reading([0.5, 0.6, 0.4], clipped=(0.0, 0.9, 0.0)), exposures)])
    assert used.tolist() == [1, 0, 1]
    assert np.isnan(base[1]) and np.isfinite(base[0]) and np.isfinite(base[2])


def test_normalized_density_lines_up_frames_at_different_exposures():
    # The same film base scanned at twice the exposure reads twice as bright.
    a = rn.normalized_density([0.30, 0.30, 0.30], [1000.0, 1000.0, 1000.0])
    b = rn.normalized_density([0.60, 0.60, 0.60], [2000.0, 2000.0, 2000.0])
    assert np.allclose(a, b)


def test_slope_factors_equalize_spans_with_green_fixed():
    base = np.array([6.0, 6.5, 6.9])
    ranges = np.array([1.0, 1.1, 0.95])
    factors, measured = rn.slope_factors(base + ranges, base, SLOPES)
    assert factors[1] == pytest.approx(1.0)
    assert np.allclose(measured, ranges)
    spans = factors * ranges / SLOPES
    assert np.allclose(spans, spans[1])


def test_slope_lut_identity_for_unit_factors():
    tables = rn.slope_lut([0.1, 0.4, 0.5], [1.0, 1.0, 1.0])
    expected = np.arange(65536, dtype=np.uint16)
    assert all(np.array_equal(tables[c], expected) for c in range(3))


def test_slope_lut_keeps_film_base_and_is_monotone():
    base = np.array([0.08, 0.40, 0.55])
    tables = rn.slope_lut(base, [1.12, 1.0, 1.31])
    for channel in range(3):
        code = int(round(65535 * 10 ** (-base[channel])))
        assert abs(int(tables[channel][code]) - code) <= 1
        assert np.all(np.diff(tables[channel].astype(np.int64)) >= 0)
    # Density above base is stretched by the factor.
    code = int(round(65535 * 10 ** (-(base[2] + 0.5))))
    assert _density(tables[2][code]) - base[2] == pytest.approx(0.5 * 1.31, abs=0.002)


def test_light_then_slope_order():
    base = np.array([0.08, 0.40, 0.55])
    light = lc.code_lut(base, lc.SUNLIGHT_SHIFT)
    slope = rn.slope_lut(base, [1.0, 1.0, 1.5])
    composed = rn.compose_tables(light, slope)
    codes = np.arange(1000, 60000, 997)
    for channel in range(3):
        assert np.array_equal(composed[channel][codes], slope[channel][light[channel][codes]])
    assert rn.compose_tables(None, slope) is slope
    assert rn.compose_tables(light, None) is light


def test_meter_and_full_scan_slope_paths_agree():
    norm_base = np.array([6.05, 6.51, 6.93])
    scan = np.array([637570.0, 2504657.0, 3196974.0])
    meter = np.array([300000.0, 1100000.0, 1500000.0])
    factors = [1.11, 1.0, 1.30]
    source_base = norm_base - np.log10(scan)
    meter_base = norm_base - np.log10(meter)
    source_tables = rn.slope_lut(source_base, factors)
    meter_tables = rn.slope_lut(meter_base, factors)
    above = np.linspace(0.05, 1.2, 30)
    for channel in range(3):
        source_codes = np.rint(65535 * 10 ** (-(source_base[channel] + above))).astype(int)
        meter_codes = np.rint(65535 * 10 ** (-(meter_base[channel] + above))).astype(int)
        moved_source = _density(source_tables[channel][source_codes]) - source_base[channel]
        moved_meter = _density(meter_tables[channel][meter_codes]) - meter_base[channel]
        assert np.allclose(moved_source, moved_meter, atol=0.004)


def test_calibration_round_trips_and_rejects_bad_factors():
    cal = rn.RollCalibration(
        base=(6.05, None, 6.93), base_frames=(2, 0, 2), frame_count=3,
        factors={"tungsten": (1.1, 1.0, 1.3), "sunlight": (1.0, 1.0, 1.5)},
        ranges={"tungsten": (1.0, 1.1, 0.95), "sunlight": (1.1, 1.1, 0.8)},
        nikon_slopes=tuple(SLOPES),
    )
    again = rn.RollCalibration.from_mapping(cal.to_mapping())
    assert again.base == cal.base and dict(again.factors) == dict(cal.factors)
    bad = cal.to_mapping()
    bad["factors"]["tungsten"] = [1.0, 0.0, 1.0]
    with pytest.raises(ValueError):
        rn.RollCalibration.from_mapping(bad)


def test_conversion_without_slope_mode_has_no_factors():
    conversion = rn.RollConversion(base=np.array([6.0, 6.5, 6.9]), factors=None)
    assert conversion.factors_for("tungsten") is None
    assert conversion.factors_for("sunlight") is None
    on = rn.RollConversion(base=np.array([6.0, 6.5, 6.9]), factors={"tungsten": (1.1, 1.0, 1.3)})
    assert np.allclose(on.factors_for("tungsten"), [1.1, 1.0, 1.3])
    assert on.fingerprint() != conversion.fingerprint()


@pytest.mark.skipif(not CAPTURE.exists(), reason="the 2026-09-02 capture is not present")
def test_session_with_roll_base_and_slope_off_is_byte_identical():
    plain_session = NikonEditSession(CAPTURE)
    roll_session = NikonEditSession(
        CAPTURE, roll_conversion=rn.RollConversion(base=np.array([5.3, 5.7, 5.6]), factors=None)
    )
    settings = EditSettings.from_mapping({"cms": False})
    first, _ = plain_session.render(settings, "display")
    second, _ = roll_session.render(settings, "display")
    assert hashlib.sha256(first.tobytes()).digest() == hashlib.sha256(second.tobytes()).digest()
    assert np.array_equal(
        plain_session.precalibration_model(settings).tables,
        roll_session.precalibration_model(settings).tables,
    )
    # The roll base only moves the density axis: no pixel changes
    variant = roll_session.light_variant("tungsten")
    assert variant.source_tables is None and variant.meter_tables is None
    assert np.array_equal(variant.context.meter_pixels, roll_session.frame_context.meter_pixels)


@pytest.mark.skipif(not CAPTURE.exists(), reason="the 2026-09-02 capture is not present")
def test_with_a_roll_base_the_density_axis_starts_at_the_film_base():
    # User report, 2026-10-30: the frame's thinnest pixel as the start of the
    # axis made a frame 1.87 EV over look like the 0 EV frame.
    base = np.array([5.3, 5.7, 5.6])
    session = NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(base=base, factors=None))
    context = session.frame_context
    meter = np.maximum(np.asarray(context.meter_exposures, dtype=np.float64), 1.0)
    variant = session.light_variant("tungsten")
    assert np.allclose(variant.context.reference, base - np.log10(meter), atol=1e-3)
    tables, reference = session.density_view("tungsten")
    captured = np.maximum(np.asarray(context.captured_exposures, dtype=np.float64), 1.0)
    assert tables is None
    assert np.allclose(reference, base - np.log10(captured), atol=1e-3)
    # A roll base 0.3 thinner puts the same frame 0.3 further up the axis
    thinner = NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(base=base - 0.3, factors=None))
    shift = thinner.absolute_density_bounds() - session.absolute_density_bounds()
    assert np.allclose(shift, 0.3, atol=0.01)


@pytest.mark.skipif(not CAPTURE.exists(), reason="the 2026-09-02 capture is not present")
def test_session_slope_mode_stretches_meter_and_source_from_the_roll_base():
    base = np.array([5.3, 5.7, 5.6])
    factors = {"tungsten": (1.0, 1.0, 1.2), "sunlight": (1.0, 1.0, 1.4)}
    session = NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(base=base, factors=factors))
    variant = session.light_variant("tungsten")
    assert variant is not None and variant.base_status == "roll"
    exposures = np.asarray(session.frame_context.captured_exposures, dtype=np.float64)
    assert np.allclose(variant.source_base, base - np.log10(exposures))
    expected = rn.slope_lut(variant.source_base, factors["tungsten"])
    assert np.array_equal(variant.source_tables, expected)
    meter_expected = lc.apply_lut(session.frame_context.meter_pixels, variant.meter_tables)
    assert np.array_equal(variant.context.meter_pixels, meter_expected)
    sunlight = session.light_variant("sunlight")
    light_tables = lc.code_lut(sunlight.source_base, lc.SUNLIGHT_SHIFT)
    slope_tables = rn.slope_lut(sunlight.source_base, factors["sunlight"])
    assert np.array_equal(sunlight.source_tables, rn.compose_tables(light_tables, slope_tables))


@pytest.mark.skipif(not CAPTURE.exists(), reason="the 2026-09-02 capture is not present")
def test_session_falls_back_to_frame_base_per_missing_channel():
    session = NikonEditSession(
        CAPTURE, roll_conversion=rn.RollConversion(base=np.array([5.3, np.nan, 5.6]), factors=None)
    )
    base, status = session._film_base_density()
    exposures = np.asarray(session.frame_context.captured_exposures, dtype=np.float64)
    assert status.startswith("roll with frame fallback")
    assert base[0] == pytest.approx(5.3 - np.log10(exposures[0]))
    assert base[2] == pytest.approx(5.6 - np.log10(exposures[2]))


@pytest.mark.skipif(not (ROLL_500T / "ETRSi Vision3 500T Cannon Beach(002).tiff").exists(),
                    reason="the 500T roll captures are not present")
def test_500t_frame_002_failed_finder_is_not_used():
    """Regression: on frame 002 the finder selects scene content.

    The sunlight conversion used that reading without a check. The roll base
    must come from frames 000 and 001 only, and the session must slide from it.
    """
    import tifffile
    from nkcolor.capture import CaptureBundle

    readings, exposures = [], []
    for name in ("000", "001", "002"):
        bundle = CaptureBundle.load(ROLL_500T / f"ETRSi Vision3 500T Cannon Beach({name}).tiff", verify=False)
        scan = bundle.manifest["scan"]
        pixels = np.asarray(tifffile.memmap(bundle.path(scan["file"]), mode="r"))[::2, ::2, :3]
        readings.append(rn.find_film_base(pixels.astype(np.float64) / 65535.0))
        exposures.append(np.asarray([float(scan["exposures"][c]) for c in ("red", "green", "blue")]))
    assert readings[2].structural_failure
    assert not readings[2].counts().any()
    base, used = rn.roll_base(zip(readings, exposures))
    assert used.tolist() == [2, 2, 2]
    frame_002 = rn.normalized_density(readings[2].value, exposures[2])
    assert np.all(np.abs(base - frame_002) > 0.05)
    session = NikonEditSession(
        ROLL_500T / "ETRSi Vision3 500T Cannon Beach(002).tiff", verify=False,
        roll_conversion=rn.RollConversion(base=base, factors=None),
    )
    variant = session.light_variant("sunlight")
    assert variant.base_status == "roll"
    assert np.allclose(variant.source_base, base - np.log10(exposures[2]))
