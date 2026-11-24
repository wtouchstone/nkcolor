"""Nikon's grey line and the one neutralizing curve (user directions, 2026-10-30 and 2026-11-18)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nkcolor.nikon import assets, builder, grey_line
from nkcolor import roll_grey
from nkcolor.nikon import process_correction as pc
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


def test_the_grey_path_needs_usable_patches():
    with pytest.raises(ValueError, match="at least two"):
        grey_line.fit_path([[0.5, 0.6, 0.6]])
    with pytest.raises(ValueError, match="thinner than the film base"):
        grey_line.fit_path([[-0.1, -0.05, -0.1], [0.5, 0.6, 0.6]])
    with pytest.raises(ValueError, match="different densities"):
        grey_line.fit_path([[0.5, 0.6, 0.6], [0.5, 0.61, 0.6]])
    path = grey_line.fit_path(_cross_processed())
    assert grey_line.GreyPath.from_mapping(path.to_mapping()) == path


def test_without_a_conversion_the_density_axis_is_unchanged():
    session = NikonEditSession(CAPTURE)
    tables, reference = session.density_view()
    context = session.frame_context
    exposure = np.log10(np.maximum(context.captured_exposures, 1.0) / np.maximum(context.meter_exposures, 1.0))
    assert tables is None
    assert np.allclose(reference, context.reference - exposure)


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



def test_a_grey_in_another_light_keeps_that_lights_gain_above_film_base():
    """User direction (2026-11-09): "test charts shot in". A chart grey keeps
    its light's change, as a gain above film base; film base stays put."""
    light = pc.chart_light_change("tungsten", "daylight")
    green = np.linspace(0.0, 1.5, 16)
    lit = grey_line.line_above_base(MASTER, TEMPLATES, BASE, green, light)
    assert np.array_equal(lit[1], green)
    assert np.allclose(lit[:, 0], 0.0)
    start = np.array([CURVES.exposure(c, BASE[c]) for c in range(3)])
    above = np.stack([CURVES.exposure(c, BASE[c] + lit[c]) - start[c] for c in range(3)])
    gain = np.log10(10.0 ** above[:, 1:] - 1.0) - np.log10(10.0 ** above[1, 1:] - 1.0)
    for c in (0, 2):
        assert np.allclose(gain[c], light[c], atol=1e-6)
    assert np.allclose(grey_line.line_above_base(MASTER, TEMPLATES, BASE, green, (0, 0, 0)),
                       grey_line.line_above_base(MASTER, TEMPLATES, BASE, green))


class _Scale:
    """A roll grey scale shaped like a cross-processed roll, past both chart ends."""

    def __init__(self, low=0.05, high=2.2):
        self.green = tuple(np.linspace(low, high, 40))
        g = np.asarray(self.green)
        self.red = tuple(0.74 * g + 0.10 + 0.02 * np.sin(3 * g))
        self.blue = tuple(1.01 * g - 0.06)


def _curve(points, channel):
    """The neutralizing curve as input density -> output density, sampled."""
    x = np.maximum.accumulate(np.asarray(points["red" if channel == 0 else "blue"]))
    return x, points["goal"][channel]


def test_chart_greys_alone_decide_their_range_and_aim_at_the_line_in_their_light():
    path = grey_line.fit_path(_cross_processed())
    light = pc.chart_light_change("flash", "daylight")
    points = grey_line.neutral_points(MASTER, TEMPLATES, BASE, chart=path, light=light)
    assert points["ranges"] == [{"source": "charts", "green": [path.black, path.white]}]
    green = points["green"]
    assert green[0] == pytest.approx(path.black) and green[-1] == pytest.approx(path.white)
    assert np.allclose(points["goal"], grey_line.line_above_base(MASTER, TEMPLATES, BASE, green, light))
    assert np.allclose(points["red"], path.measured(0, green))


def test_the_roll_alone_gives_the_whole_range_on_the_line_in_the_films_light():
    scale = _Scale()
    points = grey_line.neutral_points(MASTER, TEMPLATES, BASE, population=scale)
    assert points["ranges"] == [{"source": "roll", "green": [scale.green[0], scale.green[-1]]}]
    assert np.allclose(points["goal"], grey_line.line_above_base(MASTER, TEMPLATES, BASE, scale.green))


def test_charts_decide_inside_and_the_roll_outside_with_no_step_where_they_meet():
    """User direction (2026-11-18): one curve from every checked input."""
    path = grey_line.fit_path(_cross_processed())
    light = pc.chart_light_change("flash", "daylight")
    scale = _Scale()
    points = grey_line.neutral_points(MASTER, TEMPLATES, BASE, population=scale, chart=path, light=light)
    assert [r["source"] for r in points["ranges"]] == ["roll", "charts", "roll"]
    assert points["ranges"][0]["green"] == [pytest.approx(scale.green[0]), pytest.approx(path.black)]
    assert points["ranges"][2]["green"] == [pytest.approx(path.white), pytest.approx(scale.green[-1])]
    green = points["green"]
    assert np.all(np.diff(green) >= 0.0)
    inside = (green >= path.black) & (green <= path.white)
    assert np.allclose(points["red"][inside], path.measured(0, green[inside]))
    for channel in (0, 2):
        x, y = _curve(points, channel)
        # Where the roll joins the chart, its point lies on the chart's own curve
        chart_x = path.measured(channel, green[inside])
        chart_y = grey_line.line_above_base(MASTER, TEMPLATES, BASE, green[inside], light)[channel]
        for side in (green < path.black, green > path.white):
            index = np.nonzero(side)[0]
            nearest = index[-1] if side[0] else index[0]
            slope = np.diff(chart_y[[0, 1]] if side[0] else chart_y[[-2, -1]]) / np.diff(
                chart_x[[0, 1]] if side[0] else chart_x[[-2, -1]])
            edge_x, edge_y = (chart_x[0], chart_y[0]) if side[0] else (chart_x[-1], chart_y[-1])
            gap = abs(green[nearest] - (path.black if side[0] else path.white))
            # The roll's nearest point sits on the chart curve's continuation, within its own spacing
            assert abs((y[nearest] - edge_y) - slope[0] * (x[nearest] - edge_x)) < 0.02 + gap * 0.05
    # The roll's stretch below the chart still rises from film base
    below = green < path.black
    assert points["red"][below][0] > 0.0 and np.all(np.diff(points["red"][below]) > 0.0)


def test_the_one_curve_puts_every_grey_on_the_line_in_the_density_curves():
    path = grey_line.fit_path(_cross_processed())
    points = grey_line.neutral_points(MASTER, TEMPLATES, BASE, population=_Scale(), chart=path)
    low, high = np.zeros(3), np.full(3, 2.5)
    curves = roll_grey.neutralizing_curves(points, low, high, goal=points["goal"])
    assert curves["green"] == [[0.0, 0.0], [1.0, 1.0]]
    for channel, name in ((0, "red"), (2, "blue")):
        knots = np.asarray(curves[name])
        assert knots[0].tolist() == [0.0, 0.0]
        assert np.all(np.diff(knots[:, 0]) > 0.0) and np.all(np.diff(knots[:, 1]) >= 0.0)
        # Each chart grey leaves at Nikon's line, read through the curve
        g = np.linspace(path.black, path.white, 5)
        out = np.interp(path.measured(channel, g) / 2.5, knots[:, 0], knots[:, 1]) * 2.5
        goal = grey_line.line_above_base(MASTER, TEMPLATES, BASE, g)[channel]
        assert np.allclose(out, goal, atol=0.03)


def test_neutral_points_need_an_input():
    with pytest.raises(ValueError, match="select what to neutralize from"):
        grey_line.neutral_points(MASTER, TEMPLATES, BASE)


def test_the_roll_conversion_no_longer_carries_a_grey_line():
    base = np.array([1.0, 1.1, 1.2])
    conversion = rn.RollConversion(base=base)
    assert not hasattr(conversion, "grey_line") and not hasattr(conversion, "roll_balance")
    # A base-only conversion keeps its fingerprint, so saved renders keep their keys
    import hashlib, json
    packed = json.dumps({"base": [1.0, 1.1, 1.2], "factors": None}, sort_keys=True).encode()
    assert conversion.fingerprint() == hashlib.sha256(packed).hexdigest()[:16]


# Picked greys (user direction, 2026-11-23: "treat grey points as an input to
# neutralization ... in the case of multiple greys nearby, we take an average")

def test_nearby_picks_are_one_grey_their_mean():
    picks = [[0.9, 1.00, 1.05], [0.92, 1.03, 1.07], [0.5, 0.6, 0.62], [0.1, -0.01, 0.0]]
    greys = grey_line.average_picks(picks)
    assert np.allclose(greys, [[0.5, 0.6, 0.62], [0.91, 1.015, 1.06]])


def test_a_picked_grey_moves_the_roll_path_through_it():
    scale = _Scale()
    green = np.asarray(scale.green)
    g = float(green[len(green) * 2 // 3])
    pick = [float(np.interp(g, green, scale.red)) + 0.05, g, float(np.interp(g, green, scale.blue)) - 0.04]
    points = grey_line.neutral_points(MASTER, TEMPLATES, BASE, population=scale, picks=[pick])
    assert np.interp(g, points["green"], points["red"]) == pytest.approx(pick[0], abs=1e-9)
    assert np.interp(g, points["green"], points["blue"]) == pytest.approx(pick[2], abs=1e-9)
    # Below the grey the move falls to 0 at film base; above it, it stays
    low = float(green[1])
    assert np.interp(low, points["green"], points["red"]) == pytest.approx(
        float(np.interp(low, green, scale.red)) + 0.05 * low / g, abs=1e-9)
    assert np.interp(green[-1], points["green"], points["red"]) == pytest.approx(scale.red[-1] + 0.05, abs=1e-9)
    assert [r["source"] for r in points["ranges"]] == ["roll", "greys", "roll"]
    assert points["ranges"][1]["green"] == [pytest.approx(g - grey_line.PICK_HALF_RANGE),
                                            pytest.approx(g + grey_line.PICK_HALF_RANGE)]


def test_a_grey_inside_the_chart_does_not_count_and_one_past_it_does():
    path = grey_line.fit_path(_cross_processed())
    scale = _Scale()
    plain = grey_line.neutral_points(MASTER, TEMPLATES, BASE, population=scale, chart=path)
    inside = grey_line.neutral_points(MASTER, TEMPLATES, BASE, population=scale, chart=path,
                                      picks=[[1.0, 1.1, 1.2]])
    assert np.allclose(plain["red"], inside["red"]) and plain["ranges"] == inside["ranges"]
    top = float(scale.green[-1])
    if top > path.white + 0.1:
        g = (path.white + top) / 2
        pick = [float(np.interp(g, plain["green"], plain["red"])) + 0.03, g,
                float(np.interp(g, plain["green"], plain["blue"]))]
        past = grey_line.neutral_points(MASTER, TEMPLATES, BASE, population=scale, chart=path, picks=[pick])
        assert np.interp(g, past["green"], past["red"]) == pytest.approx(pick[0], abs=1e-9)
        assert "greys" in [r["source"] for r in past["ranges"]]


def test_greys_alone_run_straight_from_film_base_through_each_grey():
    picks = [[0.35, 0.4, 0.45], [0.9, 1.0, 1.1]]
    points = grey_line.neutral_points(MASTER, TEMPLATES, BASE, picks=picks)
    for pick in picks:
        assert np.interp(pick[1], points["green"], points["red"]) == pytest.approx(pick[0], abs=1e-9)
        assert np.interp(pick[1], points["green"], points["blue"]) == pytest.approx(pick[2], abs=1e-9)
    assert np.interp(0.2, points["green"], points["red"]) == pytest.approx(0.35 * 0.2 / 0.4, abs=1e-9)
    assert [r["source"] for r in points["ranges"]] == ["greys", "greys"]


def test_a_grey_past_the_roll_paths_end_extends_the_path_to_it():
    scale = _Scale(high=1.0)
    pick = [0.95, 1.2, 1.15]
    points = grey_line.neutral_points(MASTER, TEMPLATES, BASE, population=scale, picks=[pick])
    assert points["green"][-1] == pytest.approx(1.2)
    assert points["red"][-1] == pytest.approx(0.95) and points["blue"][-1] == pytest.approx(1.15)
    assert points["ranges"][-1]["source"] == "greys"
