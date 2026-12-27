"""Film process correction: film base, slopes and light (user direction, 2026-11-05)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nkcolor.nikon import assets, builder, grey_line, process_correction as pc
from nkcolor.nikon import roll_negative as rn
from nkcolor.nikon.edit import EditSettings, NikonEditSession

CAPTURE = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
MASTER, TEMPLATES = builder.load_characteristic_resource(assets.ASSETS / "md3-resource-0x100CE578.bin")
CURVES = grey_line.NikonCurves(MASTER, TEMPLATES)
# An ECN-2 film base: denser than Nikon's assumed C-41 base, most in blue
ECN2_BASE = builder.DEFAULT_DENSITIES + np.array([0.25, 0.21, 0.55])


def _readings(correction, base, above):
    grid, moved, _lift = pc.moves(correction, MASTER, TEMPLATES, base)
    return np.stack([CURVES.exposure(c, np.interp(above, grid, moved[c]) + base[c]) for c in range(3)])


def test_film_settings_select_the_steps():
    plain = pc.for_frame("c41", False, "daylight", "daylight")
    assert not plain.active
    assert pc.for_frame("c41", False, "daylight", None) == plain
    developed = pc.for_frame("c41", True, "daylight", "daylight")
    assert developed.film_base and developed.factors == (1.0, 1.0, 1.0)
    ecn2 = pc.for_frame("ecn2", False, "tungsten", "tungsten")
    assert ecn2.film_base and ecn2.factors == pc.ECN2_SLOPE_FACTORS and ecn2.shift == (0.0, 0.0, 0.0)
    # Daylight on tungsten film: red up, blue down in Nikon's reading
    assert pc.for_frame("ecn2", False, "tungsten", "daylight").shift == pc.DAYLIGHT_ON_TUNGSTEN
    assert pc.for_frame("c41", False, "daylight", "tungsten").shift == pc.TUNGSTEN_ON_DAYLIGHT
    with pytest.raises(ValueError):
        pc.for_frame("e6", False, "daylight", None)
    with pytest.raises(ValueError):
        pc.for_frame("c41", False, "shade", None)


def test_the_film_base_lands_on_the_line_and_keeps_the_film_slopes():
    correction = pc.ProcessCorrection(film_base=True)
    readings = _readings(correction, ECN2_BASE, np.array([0.0]))
    # The film base reads one exposure in all three channels
    assert np.allclose(readings[:, 0], readings[1, 0], atol=1e-6)
    grid, moved, lift = pc.moves(correction, MASTER, TEMPLATES, ECN2_BASE)
    # Each channel keeps the film's density above its base: one offset per channel
    # Nikon's curves are stored in steps: within 1e-3 of straight
    assert np.allclose(moved - moved[:, :1], grid, atol=1e-3)
    assert lift > 0.0


def test_the_slope_factors_stretch_density_above_the_base():
    correction = pc.ProcessCorrection(film_base=True, factors=pc.ECN2_SLOPE_FACTORS)
    grid, moved, _lift = pc.moves(correction, MASTER, TEMPLATES, ECN2_BASE)
    for c in range(3):
        assert np.allclose(moved[c] - moved[c, 0], pc.ECN2_SLOPE_FACTORS[c] * grid, atol=1e-3)


def test_the_light_shift_is_a_gain_above_the_film_base():
    base_only = pc.ProcessCorrection(film_base=True, factors=pc.ECN2_SLOPE_FACTORS)
    shifted = pc.ProcessCorrection(film_base=True, factors=pc.ECN2_SLOPE_FACTORS, shift=pc.DAYLIGHT_ON_TUNGSTEN)
    above = np.array([0.0, 2.0])
    before = _readings(base_only, ECN2_BASE, above)
    after = _readings(shifted, ECN2_BASE, above)
    # Film base stays put relative to green; far above it the shift is constant
    assert np.allclose((after - after[1])[:, 0], (before - before[1])[:, 0], atol=1e-6)
    gap = (after - after[1])[:, 1] - (before - before[1])[:, 1]
    assert gap[0] == pytest.approx(pc.DAYLIGHT_ON_TUNGSTEN[0], abs=0.02)
    assert gap[2] == pytest.approx(pc.DAYLIGHT_ON_TUNGSTEN[2], abs=0.02)


def test_no_code_gets_thinner_so_none_clips():
    correction = pc.ProcessCorrection(film_base=True, factors=pc.ECN2_SLOPE_FACTORS, shift=pc.DAYLIGHT_ON_TUNGSTEN)
    tables = pc.tables(correction, MASTER, TEMPLATES, np.array([0.003, 0.05, 0.1]), ECN2_BASE)
    codes = np.arange(65536)
    assert np.all(tables <= codes)
    assert tables[:, 0].tolist() == [0, 0, 0]
    assert np.all(np.diff(tables.astype(np.int64), axis=1) >= 0)


def test_the_roll_conversion_fingerprint_follows_the_correction():
    base = np.array([5.3, 5.7, 5.6])
    plain = rn.RollConversion(base=base)
    # An inactive correction changes nothing, so saved caches keep their keys
    assert rn.RollConversion(base=base, process=pc.ProcessCorrection()).fingerprint() == plain.fingerprint()
    ecn2 = rn.RollConversion(base=base, process=pc.for_frame("ecn2", False, "tungsten", "tungsten"))
    daylight = rn.RollConversion(base=base, process=pc.for_frame("ecn2", False, "tungsten", "daylight"))
    assert len({plain.fingerprint(), ecn2.fingerprint(), daylight.fingerprint()}) == 3


@pytest.mark.skipif(not CAPTURE.exists(), reason="the complete capture is not present")
def test_an_edit_session_applies_the_correction_to_scan_and_meter():
    base = np.array([5.3, 5.7, 5.6])
    correction = pc.for_frame("ecn2", False, "tungsten", "daylight")
    session = NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(base=base, process=correction))
    variant = session.light_variant()
    assert variant.source_tables is not None and variant.meter_tables is not None
    assert variant.context.roll_black is not None
    plain = NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(base=base))
    settings = EditSettings.from_mapping({"cms": False})
    assert not np.array_equal(
        session.precalibration_model(settings).tables, plain.precalibration_model(settings).tables
    )


def test_a_film_base_past_the_largest_lift_warns_and_still_builds_tables():
    # User direction, 2026-11-07: frame (001) of a 500T roll stopped with
    # "the film base is too far from Nikon's grey line". The warning, and the
    # largest-step tables the correction would use.
    correction = pc.ProcessCorrection(film_base=True, factors=pc.ECN2_SLOPE_FACTORS)
    far = builder.DEFAULT_DENSITIES + np.array([0.0, 0.0, 1.5])
    assert pc.fit_warning(correction, MASTER, TEMPLATES, ECN2_BASE) is None
    assert pc.fit_warning(correction, MASTER, TEMPLATES, far) == pc.FAR_FROM_GREY_LINE

    _grid, _moved, lift = pc.moves(correction, MASTER, TEMPLATES, far)
    assert lift == grey_line.MAX_LIFT
    tables = pc.tables(correction, MASTER, TEMPLATES, np.array([0.003, 0.05, 0.1]), far)
    assert np.all(tables <= np.arange(65536))
    # Black never sits below the film base
    black = pc.black_point(correction, MASTER, TEMPLATES, far)
    assert np.all(np.asarray(black) >= far - 1e-12)


@pytest.mark.skipif(not CAPTURE.exists(), reason="the complete capture is not present")
def test_an_edit_session_falls_back_to_nikon_for_a_far_film_base():
    base = np.array([5.3, 5.7, 5.6])
    correction = pc.for_frame("ecn2", False, "tungsten", "tungsten")
    near = NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(base=base, process=correction))
    assert near.conversion_warning() is None
    far = NikonEditSession(
        CAPTURE,
        roll_conversion=rn.RollConversion(base=base + np.array([0.0, 0.0, 1.5]), process=correction),
    )
    assert far.conversion_warning() == pc.FAR_FROM_GREY_LINE
    # User direction, 2026-11-09: "could not calibrate frame, falling back to
    # Nikon inversion". No correction tables; Nikon's own state renders it.
    variant = far.light_variant()
    assert variant.source_tables is None and variant.meter_tables is None
    assert variant.context is far.frame_context
    assert far.renderer_for(EditSettings.from_mapping({"cms": False})) is far.nikon_renderer
    model = far.precalibration_model(EditSettings.from_mapping({"cms": False}))
    assert model.tables.shape[0] == 3


BERLIN_006 = (Path(__file__).resolve().parents[2]
              / "images/nikon-capture/ls50/vision3 500t xa berlin roll (low res)"
              / "Olympus XA Vision3 500T Berlin (006).tiff")


@pytest.mark.skipif(not BERLIN_006.exists(), reason="the Berlin 500T roll is not present")
def test_the_density_axis_starts_at_the_black_when_the_meter_clips_film_base():
    # User report, 2026-11-07: "shadows still blue purple". The meter clipped
    # blue film base at full scale, so blue's density axis started up to
    # 0.105 above its black point and blue never reached black.
    probe = NikonEditSession(BERLIN_006)
    context = probe.frame_context
    meter = np.log10(np.asarray(context.meter_exposures, dtype=np.float64))
    captured = np.log10(np.asarray(context.captured_exposures, dtype=np.float64))
    startup = np.log10(np.asarray(context.startup_exposures, dtype=np.float64))
    meter_base = np.array([0.3, 0.3, -0.1])
    roll_base = meter_base + meter
    assert np.all(roll_base - captured > 0.0), "the scan keeps this film base"
    correction = pc.for_frame("ecn2", False, "tungsten", "tungsten")
    session = NikonEditSession(BERLIN_006, roll_conversion=rn.RollConversion(base=roll_base, process=correction))
    variant = session.light_variant()
    black_in_meter = np.asarray(variant.context.roll_black) - meter + startup
    assert np.allclose(variant.context.reference, black_in_meter, atol=2e-3)


@pytest.mark.skipif(not BERLIN_006.exists(), reason="the Berlin 500T roll is not present")
def test_the_density_axis_starts_at_the_black_when_scan_and_meter_both_clip_film_base():
    # 2026-11-08, frame 039 of the Berlin 500T roll: green film base clipped
    # in the scan and the meter, so green's axis started 0.081 above black.
    probe = NikonEditSession(BERLIN_006)
    context = probe.frame_context
    meter = np.log10(np.asarray(context.meter_exposures, dtype=np.float64))
    captured = np.log10(np.asarray(context.captured_exposures, dtype=np.float64))
    startup = np.log10(np.asarray(context.startup_exposures, dtype=np.float64))
    scan_base = np.array([0.3, -0.1, 0.5])
    roll_base = scan_base + captured
    assert roll_base[1] - meter[1] < 0.0, "the meter clips green film base too"
    correction = pc.for_frame("ecn2", False, "tungsten", "tungsten")
    session = NikonEditSession(BERLIN_006, roll_conversion=rn.RollConversion(base=roll_base, process=correction))
    variant = session.light_variant()
    black_in_meter = np.asarray(variant.context.roll_black) - meter + startup
    assert np.allclose(variant.context.reference, black_in_meter, atol=2e-3)
    assert np.allclose(session.converted_builder_base(), variant.context.roll_black)


def test_the_chart_light_change_is_against_the_films_own_light():
    """User direction (2026-11-09): test charts shot in tungsten, sunlight,
    flash or overcast. Kodak's 500T layer sensitivities give the changes.
    Tungsten gives more red and less blue than the film's daylight."""
    assert pc.chart_light_change("tungsten", "daylight") == pc.DAYLIGHT_ON_TUNGSTEN
    assert pc.chart_light_change("tungsten", "daylight")[0] > 0.0 > pc.chart_light_change("tungsten", "daylight")[2]
    assert pc.chart_light_change("sunlight", "tungsten") == pc.TUNGSTEN_ON_DAYLIGHT
    # A frame light names the same change
    assert pc.chart_light_change("daylight", "tungsten") == pc.TUNGSTEN_ON_DAYLIGHT
    assert pc.chart_light_change("tungsten", "tungsten") == (0.0, 0.0, 0.0)
    assert pc.chart_light_change("sunlight", "daylight") == (0.0, 0.0, 0.0)
    flash = pc.chart_light_change("flash", "daylight")
    overcast = pc.chart_light_change("overcast", "daylight")
    # Bluer than sunlight, overcast more than flash
    assert flash[0] < 0.0 < flash[2]
    assert overcast[0] < flash[0] and overcast[2] > flash[2]
    with pytest.raises(ValueError):
        pc.chart_light_change("moonlight", "daylight")
    with pytest.raises(ValueError):
        pc.chart_light_change("flash", "fluorescent")


def test_measured_factors_undo_the_film_ratio():
    # User direction, 2026-11-12: measure the slopes, do not assume them
    nikon_red, nikon_blue = pc.nikon_slope_ratios(MASTER, TEMPLATES)
    green = np.linspace(0.02, 1.5, 31)
    red, blue = 1.05 * green, 0.9 * green
    share = np.full(31, 0.03)
    factors = pc.measured_factors_python(green, red, blue, share, MASTER, TEMPLATES)
    assert factors[1] == 1.0
    assert factors[0] == pytest.approx(nikon_red / 1.05, abs=1e-12)
    assert factors[2] == pytest.approx(nikon_blue / 0.9, abs=1e-12)
    assert pc.measured_factors(green, red, blue, share, MASTER, TEMPLATES) == pytest.approx(factors, abs=1e-15)


def test_measured_factors_refuse_too_few_points_or_wild_values():
    green = np.linspace(0.02, 1.5, 31)
    share = np.full(31, 0.03)
    assert pc.measured_factors_python(green[:4], green[:4], green[:4], share[:4], MASTER, TEMPLATES) is None
    # A blue that barely rises gives a factor far past the limit
    assert pc.measured_factors_python(green, green, 0.2 * green, share, MASTER, TEMPLATES) is None


def test_a_roll_measurement_replaces_the_constant_factors():
    measured = (0.986, 1.0, 1.218)
    assert pc.for_frame("ecn2", False, "daylight", None, measured).factors == measured
    assert pc.for_frame("ecn2", False, "daylight", None).factors == pc.ECN2_SLOPE_FACTORS
    # C-41 film developed in ECN-2 keeps the film base step only
    assert pc.for_frame("c41", True, "daylight", None, measured).factors == (1.0, 1.0, 1.0)


def test_every_frame_light_shift_undoes_its_change():
    """User direction (2026-11-18): daylight, tungsten, flash, overcast and
    exclude on each frame. The shift undoes the light's change against the
    film's own light; an excluded frame gets none."""
    for balance in pc.LIGHTS:
        for light in pc.FRAME_LIGHTS:
            change = pc.chart_light_change(light, balance)
            shift = pc.for_frame("c41", False, balance, light).shift
            assert shift == pytest.approx(tuple(-v for v in change))
        assert pc.for_frame("c41", False, balance, pc.EXCLUDE).shift == (0.0, 0.0, 0.0)
    # Flash on daylight film: a small move toward red, away from blue
    flash = pc.for_frame("c41", False, "daylight", "flash").shift
    assert flash[0] == pytest.approx(0.026) and flash[2] == pytest.approx(-0.045)
    with pytest.raises(ValueError):
        pc.for_frame("c41", False, "daylight", "moonlight")


NORTH_CASCADES_001 = (Path(__file__).resolve().parents[2]
                      / "diagnostics/north-cascades-roll/exp-roll/North Cascades (001).tiff")
#: The roll film base the app measured on the North Cascades Vision3 50D roll
#: (median of 15 frames); frame 001 reads 0.019 thinner in red
NORTH_CASCADES_BASE = np.array([5.713026194440729, 6.183233986970475, 6.344506563437932])


@pytest.mark.skipif(not NORTH_CASCADES_001.exists(), reason="the North Cascades roll is not present")
@pytest.mark.parametrize("balance", [
    {"nikon": True, "red": 0, "blue": 0},
    {"nikon": False, "red": 0, "blue": 0},
    {"nikon": False, "red": -0.3, "blue": 0},
    {"nikon": False, "red": 0.3, "blue": -0.3},
])
def test_a_roll_black_denser_than_the_frame_does_not_clip_its_shadows(balance):
    """User direction, 2026-11-23: "we should not be clipping the black
    point". Frame 001's red base is thinner than the roll's; its left trees
    clipped flat at the black (11.7 % in red at red 0). The ECN-2 roll black
    stays; no scan code in the picture goes past the top code, at any colour
    balance, with the LS-8000 black point off or on."""
    correction = pc.for_frame("ecn2", False, "daylight", "overcast")
    session = NikonEditSession(NORTH_CASCADES_001,
                               roll_conversion=rn.RollConversion(base=NORTH_CASCADES_BASE, process=correction))
    assert session.light_variant().context.roll_black is not None
    source = session.sources["thumbnail"]
    h, w = source.shape[:2]
    picture = np.ascontiguousarray(source[h // 10: h - h // 10, w // 10: w - w // 10])
    for ls in ({"enabled": False, "clip": False, "channel_mix": False},
               {"enabled": True, "clip": True, "channel_mix": True}):
        settings = EditSettings.from_mapping({"cms": False, "inversion_balance": balance, "ls5000_black": ls})
        model = session.precalibration_model(settings)
        ratio = np.asarray(model.selected_exposures / session.captured_exposures, dtype=np.float64)
        native = session.light_source(picture, settings).astype(np.float64) \
            * (session.native_max / 65535.0) * ratio
        clipped = (native >= session.native_max).reshape(-1, 3).mean(axis=0)
        assert np.all(clipped == 0.0), (balance, ls, clipped)
