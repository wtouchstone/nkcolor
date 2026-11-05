"""Tests for the sunlight/tungsten light conversion before Nikon's builder."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from nkcolor.nikon import light_conversion as lc
from nkcolor.nikon.edit import EditSettings, NikonEditSession

CAPTURE = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
BASE = np.array([0.08, 0.40, 0.55])


def _density(code):
    return -np.log10(np.maximum(np.asarray(code, dtype=np.float64), 1.0) / 65535.0)


def test_tungsten_is_an_exact_identity():
    tables = lc.code_lut(BASE, lc.shift_for("tungsten"))
    expected = np.arange(65536, dtype=np.uint16)
    for channel in range(3):
        assert np.array_equal(tables[channel], expected)


def test_light_state_is_validated():
    assert lc.normalize_light(None) == "tungsten"
    assert lc.normalize_light(" Sunlight ") == "sunlight"
    with pytest.raises(ValueError):
        lc.normalize_light("overcast")
    with pytest.raises(ValueError):
        EditSettings.from_mapping({"light": "shade"})


def test_film_base_and_thinner_codes_stay_fixed():
    tables = lc.code_lut(BASE, lc.SUNLIGHT_SHIFT)
    for channel in range(3):
        base_code = int(round(65535 * 10 ** (-BASE[channel])))
        assert abs(int(tables[channel][base_code]) - base_code) <= 1
        thinner = np.arange(base_code + 1, 65536)
        assert np.array_equal(tables[channel][thinner], thinner.astype(np.uint16))


def test_tables_are_monotone():
    tables = lc.code_lut(BASE, lc.SUNLIGHT_SHIFT)
    for channel in range(3):
        assert np.all(np.diff(tables[channel].astype(np.int64)) >= 0)


def test_straight_section_moves_by_slope_times_shift():
    curves = lc.grey_curves()
    for channel, shift in ((0, 0.213), (2, -0.291)):
        curve = curves[channel]
        # Midway along the traced curve, well clear of toe and shoulder.
        L = np.linspace(-2.0, -1.2, 9)
        slope = np.polyfit(L, curve.forward(L), 1)[0]
        d = curve.forward(L)
        moved = curve.slide(d, shift)
        assert np.allclose(moved - d, slope * shift, atol=0.01)


def test_meter_and_full_scan_paths_agree():
    shift = lc.SUNLIGHT_SHIFT
    source_base = BASE
    exposure_ratio = np.log10(np.array([153490.0, 376495.0, 277953.0]) / np.array([101671.0, 337522.0, 174309.0]))
    meter_base = source_base + exposure_ratio
    source_tables = lc.code_lut(source_base, shift)
    meter_tables = lc.code_lut(meter_base, shift)
    above = np.linspace(0.05, 1.6, 40)
    for channel in range(3):
        source_codes = np.rint(65535 * 10 ** (-(source_base[channel] + above))).astype(int)
        meter_codes = np.rint(65535 * 10 ** (-(meter_base[channel] + above))).astype(int)
        moved_source = _density(source_tables[channel][source_codes]) - source_base[channel]
        moved_meter = _density(meter_tables[channel][meter_codes]) - meter_base[channel]
        assert np.allclose(moved_source, moved_meter, atol=0.004)


def test_film_base_finder_reads_the_unexposed_strip():
    rng = np.random.default_rng(3)
    image = np.full((400, 600, 3), 0.2) * rng.uniform(0.3, 1.0, (400, 600, 1))
    strip = np.array([0.81, 0.52, 0.37])
    image[:, :12] = strip * rng.normal(1.0, 0.01, (400, 12, 3))  # unexposed strip
    base = lc.find_film_base(image)
    assert np.allclose(base, strip, rtol=0.01)


@pytest.mark.skipif(not CAPTURE.exists(), reason="the 2026-09-02 capture is not present")
def test_session_tungsten_state_is_byte_identical():
    session = NikonEditSession(CAPTURE)
    plain = EditSettings.from_mapping({"cms": False})
    tungsten = EditSettings.from_mapping({"cms": False, "light": "tungsten"})
    first, _ = session.render(plain, "display")
    second, _ = session.render(tungsten, "display")
    assert hashlib.sha256(first.tobytes()).digest() == hashlib.sha256(second.tobytes()).digest()
    assert np.array_equal(
        session.precalibration_model(plain).tables,
        session.precalibration_model(tungsten).tables,
    )
    assert session.light_variant("tungsten") is None


@pytest.mark.skipif(not CAPTURE.exists(), reason="the 2026-09-02 capture is not present")
def test_session_sunlight_converts_the_meter_before_the_builder():
    session = NikonEditSession(CAPTURE)
    sunlight = EditSettings.from_mapping({"cms": False, "light": "sunlight"})
    variant = session.light_variant("sunlight")
    assert not np.array_equal(variant.context.meter_pixels, session.frame_context.meter_pixels)
    expected = lc.apply_lut(session.frame_context.meter_pixels, variant.meter_tables)
    assert np.array_equal(variant.context.meter_pixels, expected)
    model = session.precalibration_model(sunlight)
    plain = session.precalibration_model(EditSettings.from_mapping({"cms": False}))
    assert not np.array_equal(model.tables, plain.tables)
    image, _ = session.render(sunlight, "display")
    assert image.shape == session.render(EditSettings.from_mapping({"cms": False}), "display")[0].shape
