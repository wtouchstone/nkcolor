"""Pre-calibration curves stored in density above film base (user direction,
2026-11-18: "i uncrop an image and the holder is included and all of a
sudden the color changes" ... "yes let's do density above base for curve
storage")."""

import numpy as np
import pytest

from nkcolor.density_curves import density_curves, to_density, to_unit, unit_curves
from nkcolor.image.curves import evaluate_curve_python
from nkcolor.nikon.edit import EditSettings

CURVE = [[0.0, 0.0], [0.3, 0.22], [0.6, 0.58], [1.0, 1.0]]


def test_the_same_bounds_give_back_the_same_curve():
    density = to_density(CURVE, -0.04, 2.2)
    assert np.allclose(to_unit(density, -0.04, 2.2), CURVE, atol=1e-9)


def test_wider_bounds_keep_every_density_where_it_was():
    """The holder widens the bounds: each density still maps to the same output density."""
    narrow, wide = (-0.04, 2.2), (-0.10, 3.4)
    density = to_density(CURVE, *narrow)
    unit = to_unit(density, *wide)
    span_n, span_w = narrow[1] - narrow[0], wide[1] - wide[0]
    d = np.linspace(narrow[0], narrow[1], 401)
    before = narrow[0] + span_n * evaluate_curve_python(((d - narrow[0]) / span_n).astype(np.float32), CURVE)
    after = wide[0] + span_w * evaluate_curve_python(((d - wide[0]) / span_w).astype(np.float32), unit)
    # The old end points become inner points, so the two end pieces of the
    # cubic change a little; the pieces between inner points do not
    assert np.abs(after - before).max() < 0.01
    inner = (d >= narrow[0] + 0.3 * span_n) & (d <= narrow[0] + 0.6 * span_n)
    assert np.abs(after - before)[inner].max() < 1e-5


def test_past_its_ends_the_curve_runs_straight_and_stays_inside_the_render_range():
    unit = to_unit([[0.5, 0.4], [1.5, 1.6]], 0.0, 2.0)
    assert unit[0][0] == 0.0 and unit[-1][0] == 1.0
    assert all(0.0 <= y <= 1.0 for _x, y in unit)
    assert [y for _x, y in unit] == sorted(y for _x, y in unit)


def test_edit_settings_take_density_curves_over_the_renders_bounds():
    bounds = [[-0.04, 2.2]] * 3
    saved = density_curves({"red": CURVE, "green": CURVE, "blue": CURVE}, bounds)
    wide = [[-0.10, 3.4]] * 3
    settings = EditSettings.from_mapping({"curves": {}, "density_curves": saved, "density_bounds": wide})
    assert np.allclose(settings.curves[0], unit_curves(saved, wide)["red"], atol=1e-6)
    # Older readers still get "curves" when there are no bounds
    plain = EditSettings.from_mapping({"curves": {"red": CURVE}, "density_curves": saved})
    assert [list(p) for p in plain.curves[0]] == CURVE


def test_a_point_on_a_bound_gives_no_second_end_point():
    """float32 bounds put a saved end point a hair inside the range."""
    density = to_density(CURVE, -0.0383309275, 2.2362771034)
    unit = to_unit(density, np.float32(-0.0383309275), np.float32(2.2362771034))
    xs = [x for x, _y in unit]
    assert xs[0] == 0.0 and xs[-1] == 1.0 and all(b > a for a, b in zip(xs, xs[1:]))
