"""Tests for the roll film base."""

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


def test_compose_tables_applies_first_then_second():
    base = np.array([0.08, 0.40, 0.55])
    light = lc.code_lut(base, lc.SUNLIGHT_SHIFT)
    second = lc.code_lut(base, -lc.SUNLIGHT_SHIFT)
    composed = rn.compose_tables(light, second)
    codes = np.arange(1000, 60000, 997)
    for channel in range(3):
        assert np.array_equal(composed[channel][codes], second[channel][light[channel][codes]])
    assert rn.compose_tables(None, second) is second
    assert rn.compose_tables(light, None) is light


def test_calibration_round_trips_and_reads_a_saved_slope_match():
    cal = rn.RollCalibration(base=(6.05, None, 6.93), base_frames=(2, 0, 2), frame_count=3)
    again = rn.RollCalibration.from_mapping(cal.to_mapping())
    assert again == cal
    # A roll saved before 2026-11-04 also holds the removed slope factors
    old = {**cal.to_mapping(), "factors": {"tungsten": [1.1, 1.0, 1.3]}, "nikon_slopes": [0.6] * 3}
    assert rn.RollCalibration.from_mapping(old) == cal


def test_measure_roll_takes_the_base_from_each_frame_reading():
    exposures = [np.array([1000.0, 2000.0, 4000.0])] * 2
    readings = [_reading([0.50, 0.60, 0.40]), _reading([0.40, 0.50, 0.30], clipped=(0.0, 0.9, 0.0))]
    cal = rn.measure_roll(["a.tiff", "b.tiff"], readings, exposures)
    base, used = rn.roll_base(zip(readings, exposures))
    assert cal.frame_count == 2 and cal.base_frames == tuple(used.tolist())
    assert np.allclose(cal.base_array(), base)
    assert [frame["name"] for frame in cal.frames] == ["a.tiff", "b.tiff"]
    with pytest.raises(ValueError):
        rn.measure_roll([], [], [])


def test_conversion_fingerprint_follows_the_base():
    conversion = rn.RollConversion(base=np.array([6.0, 6.5, 6.9]))
    assert conversion.fingerprint() == rn.RollConversion(base=np.array([6.0, 6.5, 6.9])).fingerprint()
    assert conversion.fingerprint() != rn.RollConversion(base=np.array([6.0, 6.5, 7.0])).fingerprint()


@pytest.mark.skipif(not CAPTURE.exists(), reason="the 2026-09-02 capture is not present")
def test_session_with_roll_base_is_byte_identical():
    plain_session = NikonEditSession(CAPTURE)
    roll_session = NikonEditSession(
        CAPTURE, roll_conversion=rn.RollConversion(base=np.array([5.3, 5.7, 5.6]))
    )
    settings = EditSettings.from_mapping({"cms": False})
    first, _ = plain_session.render(settings, "thumbnail")
    second, _ = roll_session.render(settings, "thumbnail")
    assert hashlib.sha256(first.tobytes()).digest() == hashlib.sha256(second.tobytes()).digest()
    assert np.array_equal(
        plain_session.precalibration_model(settings).tables,
        roll_session.precalibration_model(settings).tables,
    )
    # The roll base only moves the density axis: no pixel changes
    variant = roll_session.light_variant()
    assert variant.source_tables is None and variant.meter_tables is None
    assert np.array_equal(variant.context.meter_pixels, roll_session.frame_context.meter_pixels)


@pytest.mark.skipif(not CAPTURE.exists(), reason="the 2026-09-02 capture is not present")
def test_with_a_roll_base_the_density_axis_starts_at_the_film_base():
    # User report, 2026-10-30: the frame's thinnest pixel as the start of the
    # axis made a frame 1.87 EV over look like the 0 EV frame.
    base = np.array([5.3, 5.7, 5.6])
    session = NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(base=base))
    context = session.frame_context
    meter = np.maximum(np.asarray(context.meter_exposures, dtype=np.float64), 1.0)
    variant = session.light_variant()
    assert np.allclose(variant.context.reference, base - np.log10(meter), atol=1e-3)
    tables, reference = session.density_view()
    captured = np.maximum(np.asarray(context.captured_exposures, dtype=np.float64), 1.0)
    assert tables is None
    assert np.allclose(reference, base - np.log10(captured), atol=1e-3)
    # A roll base 0.3 thinner puts the same frame 0.3 further up the axis
    thinner = NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(base=base - 0.3))
    shift = thinner.absolute_density_bounds() - session.absolute_density_bounds()
    assert np.allclose(shift, 0.3, atol=0.01)


@pytest.mark.skipif(not CAPTURE.exists(), reason="the 2026-09-02 capture is not present")
def test_session_falls_back_to_frame_base_per_missing_channel():
    session = NikonEditSession(
        CAPTURE, roll_conversion=rn.RollConversion(base=np.array([5.3, np.nan, 5.6]))
    )
    base, status = session._film_base_density()
    exposures = np.asarray(session.frame_context.captured_exposures, dtype=np.float64)
    assert status.startswith("roll with frame fallback")
    assert base[0] == pytest.approx(5.3 - np.log10(exposures[0]))
    assert base[2] == pytest.approx(5.6 - np.log10(exposures[2]))


@pytest.mark.skipif(not (ROLL_500T / "ETRSi Vision3 500T Cannon Beach(002).tiff").exists(),
                    reason="the 500T roll captures are not present")
def test_500t_frame_002_meter_pass_gives_consistent_roll_base():
    """On frame 002 (whose main scan was re-saved externally), meter pass 1
    still gives the exact roll film base matching frames 000 and 001."""
    from io import BytesIO
    import tifffile
    from nkcolor.capture import CaptureBundle

    readings, exposures = [], []
    for name in ("000", "001", "002"):
        bundle = CaptureBundle.load(ROLL_500T / f"ETRSi Vision3 500T Cannon Beach({name}).tiff", verify=False)
        ps = bundle.manifest["meter"]["passes"][0]
        mtr = np.asarray(tifffile.imread(BytesIO(bundle.read_bytes(ps["file"]))))[..., :3]
        m_max = float((1 << int(ps["native_bits"])) - 1)
        readings.append(rn.find_film_base(mtr.astype(np.float64) / m_max))
        exposures.append(np.asarray([float(ps["exposures"][c]) for c in ("red", "green", "blue")]))
    assert all(r.ok for r in readings)
    base, used = rn.roll_base(zip(readings, exposures))
    assert used.tolist() == [3, 3, 3]
    for r, exp in zip(readings, exposures):
        assert np.allclose(rn.normalized_density(r.value, exp), base, atol=0.06)


def test_find_film_base_flags_clipped_border_instead_of_measuring_scene():
    """Regression: when a high-exposure scan clips the entire unexposed film
    base border at full scale, `usable` drops those blocks. The finder must
    report those channels as clipped rather than returning scene pixels as a
    valid (`ok=True`) film base."""
    h, w = 200, 300
    codes = np.full((h, w, 3), 35000, dtype=np.uint16)  # uniform scene content
    # 5% unexposed film base strips on left and right, clipped at 65535
    codes[:, :8, :] = 65535
    codes[:, -8:, :] = 65535
    py_reading = rn.find_film_base(codes.astype(np.float64) / 65535.0)
    native_reading = rn.find_film_base_codes(codes)
    for reading in (py_reading, native_reading):
        assert not reading.ok
        assert "clipped" in reading.reason
        assert not reading.counts().any()
        assert np.all(reading.clipped >= 1.0)

