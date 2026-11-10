"""Test chart greys and film base on Nikon's grey line (user direction, 2026-10-30)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nkcolor.nikon import assets, builder, grey_line
from nkcolor.nikon import roll_negative as rn
from nkcolor.nikon.edit import EditSettings, NikonEditSession

CAPTURE = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
MASTER, TEMPLATES = builder.load_characteristic_resource(assets.ASSETS / "md3-resource-0x100CE578.bin")
CURVES = grey_line.NikonCurves(MASTER, TEMPLATES)
# A film base 0.15 density above Nikon's start in every channel
BASE = builder.DEFAULT_DENSITIES + 0.15


def _on_the_line(base, greens):
    """Greys exactly on Nikon's grey line, as density above film base."""
    exposure = CURVES.exposure(1, np.asarray(greens) + base[1])
    return np.column_stack([CURVES.density(c, exposure) - base[c] for c in range(3)])


def _cross_processed():
    # Measured on the Vision3 250D chart roll: red 0.74 x green + 0.11,
    # blue 1.01 x green - 0.08, greens from 0.6 to 1.6 above film base
    green = np.linspace(0.6, 1.6, 6)
    return np.column_stack((0.737 * green + 0.108, green, 1.010 * green - 0.084))


def test_nikon_slopes_are_read_from_the_curves():
    assert np.allclose(CURVES.slopes, (0.495, 0.59, 0.65), atol=0.002)
    for c in range(3):
        y = np.linspace(-4.0, 5.0, 50)
        assert np.allclose(CURVES.exposure(c, CURVES.density(c, y)), y)


def test_greys_already_on_the_line_stay_where_they_are():
    base = _on_the_line(BASE, [0.0])[0] + BASE  # the base itself on the line
    greys = _on_the_line(base, np.linspace(0.6, 1.6, 6))
    path = grey_line.fit_path(greys)
    green, measured, moved, lift = grey_line.moves(path, MASTER, TEMPLATES, base)
    assert lift == pytest.approx(0.0, abs=1e-3)
    inside = (green >= path.black) & (green <= path.white)
    assert np.allclose(moved[:, inside], measured[:, inside], atol=0.02)


def test_the_greys_and_the_film_base_land_on_the_line():
    path = grey_line.fit_path(_cross_processed())
    green, measured, moved, lift = grey_line.moves(path, MASTER, TEMPLATES, BASE)
    exposures = np.stack([CURVES.exposure(c, moved[c] + BASE[c]) for c in range(3)])
    # One exposure in all three channels, from the film base up
    assert np.allclose(exposures, exposures[1], atol=1e-6)
    assert lift > 0.0


def test_no_channel_gets_thinner_so_no_code_clips():
    # User report (2026-10-30): the transform made red thinner near film base
    # and clipped 32 meter pixels on frame 021, so Nikon read red's black too dense.
    path = grey_line.fit_path(_cross_processed())
    base = np.array([0.003, 0.05, 0.1])  # a film base close to full scale
    tables = grey_line.tables(path, MASTER, TEMPLATES, base, BASE)
    codes = np.arange(65536)
    assert np.all(tables <= codes)
    assert tables[:, 0].tolist() == [0, 0, 0]
    assert np.all(np.diff(tables.astype(np.int64), axis=1) >= 0)


def test_the_grey_path_needs_usable_patches():
    with pytest.raises(ValueError, match="at least two"):
        grey_line.fit_path([[0.5, 0.6, 0.6]])
    with pytest.raises(ValueError, match="thinner than the film base"):
        grey_line.fit_path([[-0.1, -0.05, -0.1], [0.5, 0.6, 0.6]])
    with pytest.raises(ValueError, match="different densities"):
        grey_line.fit_path([[0.5, 0.6, 0.6], [0.5, 0.61, 0.6]])
    path = grey_line.fit_path(_cross_processed())
    assert grey_line.GreyPath.from_mapping(path.to_mapping()) == path


def test_the_roll_conversion_carries_the_grey_line():
    base = np.array([5.3, 5.7, 5.6])
    off = rn.RollConversion(base=base)
    path = grey_line.fit_path(_cross_processed())
    on = rn.RollConversion(base=base, grey_line=path)
    assert off.fingerprint() != on.fingerprint()
    # Without a grey line the fingerprint is unchanged from before it existed
    assert off.fingerprint() == rn.RollConversion(base=base).fingerprint()


@pytest.mark.skipif(not CAPTURE.exists(), reason="the complete capture is not present")
def test_an_edit_session_applies_the_grey_line_to_scan_and_meter():
    base = np.array([5.3, 5.7, 5.6])
    path = grey_line.fit_path(_cross_processed())
    session = NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(base=base, grey_line=path))
    settings = EditSettings.from_mapping({"cms": False, "light": "tungsten"})
    variant = session.light_variant()
    assert variant is not None and variant.source_tables is not None and variant.meter_tables is not None
    raw = session.frame_context.meter_pixels
    assert np.all(variant.context.meter_pixels <= raw)
    source = np.asarray(session.sources["display"])[..., :3]
    assert np.all(session.light_source(source, settings) <= source)
    # The light-only measurement leaves the grey line out


def _population():
    # The chart roll's population path: blue 0.08 denser than green in the deep shadows
    green = np.linspace(0.02, 1.0, 22)
    red = green + np.interp(green, [0.0, 0.6, 1.0], [-0.01, -0.055, -0.10])
    blue = green + np.interp(green, [0.0, 0.1, 0.25, 0.45, 0.6, 1.0], [0.06, 0.08, 0.06, -0.01, -0.05, -0.09])
    return green, red, blue


def test_below_the_black_patch_the_path_follows_the_roll_population():
    # User report (2026-10-30): deep shadows came out violet-blue because
    # the path ran straight from the black patch to film base.
    path = grey_line.fit_path(_cross_processed(), toe=_population())
    assert path.toe_green
    green, red, blue = _population()
    for g in (0.1, 0.2):
        # The population's blue excess is kept, apart from the small shift that meets the chart
        assert float(path.measured(2, g)) - g > 0.03
    plain = grey_line.fit_path(_cross_processed())
    # At the black patch and above, the chart decides
    for c in (0, 2):
        assert float(path.measured(c, path.black)) == pytest.approx(float(plain.measured(c, path.black)), abs=1e-9)
        assert float(path.measured(c, 1.2)) == pytest.approx(float(plain.measured(c, 1.2)))
        assert float(path.measured(c, 0.0)) == 0.0
    assert grey_line.GreyPath.from_mapping(path.to_mapping()) == path
    tables = grey_line.tables(path, MASTER, TEMPLATES, np.array([0.003, 0.05, 0.1]), BASE)
    assert np.all(tables <= np.arange(65536))


def test_a_toe_that_does_not_rise_is_left_out():
    green, red, blue = _population()
    blue = blue.copy(); blue[3:6] = blue[2] - 0.2
    path = grey_line.fit_path(_cross_processed(), toe=(green, red, blue))
    assert not path.toe_green


@pytest.mark.skipif(not CAPTURE.exists(), reason="the complete capture is not present")
def test_roll_balance_gives_every_channel_the_same_black_and_keeps_frame_balance():
    """User direction, 2026-11-02: the chart neutralizes a sunlit grey on the
    negative; Nikon's per-frame colour balance still runs after it."""
    base = np.array([5.3, 5.7, 5.6])
    path = grey_line.fit_path(_cross_processed(), toe=_population())
    session = NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(
        base=base, grey_line=path, roll_balance=True))
    settings = EditSettings.from_mapping({"cms": False, "light": "tungsten"})
    context = session.light_variant().context
    assert context.roll_black is not None and context.frame_balance is True
    parameters = session.precalibration_model(settings).parameters
    master = session.precalibration_builder.assets.master
    # Nikon's per-frame shift moves red and blue; green keeps Nikon's curve
    assert np.allclose(parameters.control_y[1], master)
    assert not np.allclose(parameters.control_y, np.vstack([master] * 3))
    # Each channel's black point is the roll's film base, not the frame's thinnest pixel
    from nkcolor.nikon.builder import interpolate_characteristic
    for c in range(3):
        black = max(context.roll_black[c], parameters.control_x[c, 0])
        assert parameters.channel_end[c] == pytest.approx(
            interpolate_characteristic(parameters.control_x[c], parameters.control_y[c], black))
    plain = rn.RollConversion(base=base, grey_line=path)
    assert plain.fingerprint() != rn.RollConversion(base=base, grey_line=path, roll_balance=True).fingerprint()


def test_with_roll_balance_the_density_axis_starts_at_the_moved_roll_film_base():
    # User report, 2026-10-30: a frame 1.87 EV over showed the same black
    # point as the 0 EV frame, and the histogram ignored the correction.
    base = np.array([5.3, 5.7, 5.6])
    path = grey_line.fit_path(_cross_processed(), toe=_population())
    session = NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(
        base=base, grey_line=path, roll_balance=True))
    settings = EditSettings.from_mapping({"cms": False, "light": "tungsten"})
    variant = session.light_variant()
    context = session.frame_context
    exposure = np.log10(np.maximum(context.captured_exposures, 1.0) / np.maximum(context.meter_exposures, 1.0))
    startup = np.log10(np.maximum(context.captured_exposures, 1.0) / np.maximum(context.startup_exposures, 1.0))
    moved = grey_line.moves(path, MASTER, TEMPLATES, variant.source_base + startup)[2][:, 0]
    tables, reference = session.density_view()
    # Zero on the axis is the roll's film base after the correction, in every frame
    assert np.allclose(reference, variant.source_base + moved, atol=1e-3)
    assert np.allclose(variant.context.reference - exposure, reference, atol=1e-5)
    # The histogram counts the corrected pixels on that axis
    bounds = np.array([[-0.2, 2.5]] * 3, dtype=np.float32)
    payload = session.histograms(bins=32, density_bounds=bounds)
    corrected = session.light_source(np.asarray(session.sources["display"]), settings)
    density = -np.log10(np.clip(corrected.astype(np.float32) / 65535, 1.0 / session.native_max, 1.0)) - reference
    counts, _ = np.histogram(density[..., 1], bins=32, range=(-0.2, 2.5))
    assert np.allclose(payload["green"], counts / counts.max())
    # A thinner roll film base puts the same frame further up the axis
    thinner = NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(
        base=base - 0.3, grey_line=path, roll_balance=True))
    assert thinner.absolute_density_bounds()[0, 0] > session.absolute_density_bounds()[0, 0] + 0.2


def test_without_the_grey_line_the_density_axis_is_unchanged():
    session = NikonEditSession(CAPTURE)
    tables, reference = session.density_view()
    context = session.frame_context
    exposure = np.log10(np.maximum(context.captured_exposures, 1.0) / np.maximum(context.meter_exposures, 1.0))
    assert tables is None
    assert np.allclose(reference, context.reference - exposure)


def test_a_new_roll_conversion_measures_the_highlight_white_point_again():
    # User report, 2026-10-30: highlight recovery looked wrong on chart corrected frames
    base = np.array([5.3, 5.7, 5.6])
    path = grey_line.fit_path(_cross_processed(), toe=_population())
    on = rn.RollConversion(base=base, grey_line=path, roll_balance=True)
    settings = EditSettings.from_mapping({"cms": False, "light": "tungsten", "highlight_recovery": True})
    bounds = (0.05, 0.05, 0.95, 0.95)
    session = NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(base=base))
    session.render_post_cms(settings, quality="display", recovery_bounds=bounds)
    session.set_roll_conversion(on)
    switched = np.asarray(session.render_post_cms(settings, quality="display", recovery_bounds=bounds)[0])
    fresh = NikonEditSession(CAPTURE, roll_conversion=on)
    expected = np.asarray(fresh.render_post_cms(settings, quality="display", recovery_bounds=bounds)[0])
    assert np.array_equal(switched, expected)


def test_a_grey_on_nikons_line_rises_at_each_curves_rate():
    """2026-11-07: Nikon's curves rise at red 0.495, green 0.59, blue 0.65 per
    exposure, so a grey's densities above base differ by channel."""
    from nkcolor.nikon import assets, builder, grey_line

    master, templates = builder.load_characteristic_resource(assets.ASSETS / "md3-resource-0x100CE578.bin")
    curves = grey_line.NikonCurves(master, templates)
    y0 = curves.master[curves.corners[1]] + 0.2
    base = np.array([curves.density(c, y0) for c in range(3)])
    green = np.linspace(0.0, 1.5, 7)
    line = grey_line.line_above_base(master, templates, base, green)
    assert np.array_equal(line[1], green)
    # One exposure in all three channels at every step
    readings = np.array([curves.exposure(c, base[c] + line[c]) for c in range(3)])
    assert np.allclose(readings, readings[1], atol=1e-9)
    assert line[0, -1] < green[-1] < line[2, -1]


def test_charts_shot_in_another_light_keep_that_lights_change():
    """User direction (2026-11-09): "test charts shot in" tungsten, sunlight,
    flash or overcast. A grey in the film's own light goes on the line; the
    chart's grey keeps its light's change, as a gain above film base."""
    from dataclasses import replace
    from nkcolor.nikon import process_correction as pc

    plain = grey_line.fit_path(_cross_processed())
    light = pc.chart_light_change("tungsten", "daylight")
    lit = replace(plain, light=light)
    green, _measured, moved, lift = grey_line.moves(lit, MASTER, TEMPLATES, BASE)
    exposures = np.stack([CURVES.exposure(c, moved[c] + BASE[c]) for c in range(3)])
    start = CURVES.exposure(1, BASE[1]) + lift
    # Film base stays on the line
    assert np.allclose(exposures[:, 0], exposures[1, 0], atol=1e-6)
    # Above it, each channel has the light's gain over green
    dense = exposures[:, green > 0.5] - start
    gain = np.log10(10.0 ** dense - 1.0) - np.log10(10.0 ** dense[1] - 1.0)
    for c in (0, 2):
        assert np.allclose(gain[c], light[c], atol=1e-6)
    # No channel gets thinner, so no code clips
    assert np.all(moved >= _measured - 1e-9)


def test_the_chart_light_is_saved_with_the_path_only_when_set():
    from dataclasses import replace

    plain = grey_line.fit_path(_cross_processed())
    assert "light" not in plain.to_mapping()
    lit = replace(plain, light=(0.213, 0.0, -0.291))
    assert grey_line.GreyPath.from_mapping(lit.to_mapping()) == lit
    base = np.array([1.0, 1.1, 1.2])
    first = rn.RollConversion(base=base, grey_line=plain).fingerprint()
    assert rn.RollConversion(base=base, grey_line=lit).fingerprint() != first
    with pytest.raises(ValueError):
        grey_line.GreyPath.from_mapping({**plain.to_mapping(), "light": [0.0, float("nan"), 0.0]})


def _bending():
    # Shaped like the Fuji 400 5 minute greys (2026-11-09): red's step over
    # green shrinks toward the dense end, blue's grows a little
    green = np.linspace(0.25, 1.35, 8)
    red = 0.10 + 1.05 * green - 0.30 * green ** 2
    blue = 0.12 + 0.85 * green + 0.10 * green ** 2
    return np.column_stack((red, green, blue))


def test_the_grey_path_bends_through_the_patches():
    """User direction (2026-11-09): "okay do the bendy line"."""
    greys = _bending()
    path = grey_line.fit_path(greys)
    assert len(path.red) == 4 and len(path.blue) == 4
    for c in (0, 2):
        assert np.allclose(path.measured(c, greys[:, 1]), greys[:, c], atol=1e-6)
    # A straight line misses these greys
    straight = np.polyval(np.polyfit(greys[:, 1], greys[:, 0], 1), greys[:, 1])
    assert np.max(np.abs(straight - greys[:, 0])) > 0.01
    # Past the densest patch it runs straight at the end slope
    end = np.polyval(np.polyder(path.red), path.white)
    beyond = path.measured(0, np.array([path.white + 0.5]))[0]
    assert beyond == pytest.approx(path.measured(0, np.array([path.white]))[0] + 0.5 * end)
    # Saved and loaded with its bend
    assert grey_line.GreyPath.from_mapping(path.to_mapping()) == path
    # The transform still puts the greys on Nikon's line
    green, _measured, moved, _lift = grey_line.moves(path, MASTER, TEMPLATES, BASE)
    exposures = np.stack([CURVES.exposure(c, moved[c] + BASE[c]) for c in range(3)])
    assert np.allclose(exposures, exposures[1], atol=1e-6)


def test_few_patches_bend_less_and_a_line_that_turns_back_drops_a_degree():
    greys = _bending()
    assert len(grey_line.fit_path(greys[[0, 3, 7]]).red) == 2
    assert len(grey_line.fit_path(greys[[0, 2, 5, 7]]).red) == 3
    # Red that flattens and falls at the dense end cannot bend there
    green = np.linspace(0.2, 1.4, 7)
    turning = np.column_stack((0.1 + 1.6 * green - 0.62 * green ** 2, green, 0.9 * green + 0.1))
    path = grey_line.fit_path(turning)
    patches = np.linspace(path.black, path.white, 50)
    assert np.all(np.diff(path.measured(0, patches)) > 0.0)
    assert len(path.red) < 4


def test_a_straight_grey_path_saved_before_the_bend_still_loads():
    saved = {"red": [0.737, 0.108], "blue": [1.01, -0.084], "black": 0.6, "white": 1.6, "patches": 6}
    path = grey_line.GreyPath.from_mapping(saved)
    green = np.linspace(0.6, 2.5, 20)
    assert np.allclose(path.measured(0, green), 0.737 * green + 0.108)
    summary = grey_line.summary(path, MASTER, TEMPLATES, BASE)
    assert np.allclose(summary["lines"]["red"], [0.737, 0.108, 0.0])
