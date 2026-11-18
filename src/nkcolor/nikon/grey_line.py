"""Nikon's grey line, the test chart grey path, and the one neutralizing curve.

User direction (2026-10-30): find how Nikon's fixed curves expect density,
and move the negative so that the roll's greys meet that expectation.

Nikon's expectation. The characteristic resource (``builder``) maps each
channel's density to one shared exposure axis. Above a corner each curve is
straight: per step of log exposure, density rises 0.495 red, 0.59 green,
0.65 blue on the LS-50/5000. So a grey leaves neutral when it sits on
Nikon's grey line: one exposure step above film base in all three channels
(``line_above_base``).

One curve (user direction, 2026-11-18: "i see no reason both these things
should exist separately"; hand edits change the computed curve, and a new
Neutralize replaces them). Neutralize builds one grey path for the roll from
every input the user checks, and the pre-calibration density curves move it
onto Nikon's grey line (``roll_grey.neutralizing_curves``). Until then the
test chart greys moved the raw negative in a step of their own, and the
roll's frames wrote the density curves.

- Test chart greys decide between their thinnest and densest patch. Red and
  blue follow a bending line against green across the patches (user
  direction, 2026-11-09: "okay do the bendy line"): a cubic when the chart
  has at least 6 greys, a quadratic from 4, a straight line below that, and
  one degree less whenever the line would turn back between the patches.
  When the charts were shot in another light than the film is balanced for
  (2026-11-09: "test charts shot in"), a chart grey keeps its light's
  exposure change, as a gain above film base (``light``).
- The roll's own near-neutral pixels (``roll_grey.grey_scale``, from the
  checked frames) decide outside the chart's range. They are shifted to meet
  the chart path at its ends: below the thinnest patch the shift falls to 0
  at film base; past the densest patch it stays.
- Elsewhere the curve is extended: from film base straight to the first
  measured point, and past the last one at the slope of its top part.

``neutral_points`` reports which green range each input decides, so the
curve display can show it (user direction, 2026-11-18).

Inputs are pixels and the user's chart marks; the curves are Nikon's
constants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np


FS16 = 65535
#: Green densities above film base, from 0 to ``SPAN``, that tables sample.
SPAN = 4.0
POINTS = 401
#: The largest shared exposure step a correction may add.
MAX_LIFT = 2.0
#: Grey patches must span at least this much green density.
MIN_GREEN_RANGE = 0.05
#: The most bends: a cubic. Each degree needs 2 more patches than the last.
MAX_DEGREE = 3
#: Chart path samples between its thinnest and densest patch.
CHART_SAMPLES = 24
CHANNELS = ("red", "green", "blue")
#: The inputs a stretch of the curve can come from.
SOURCES = ("charts", "roll")


@dataclass(frozen=True)
class GreyPath:
    """The test chart greys' path, as density above film base.

    ``red`` and ``blue`` are polynomial coefficients against green across
    the grey patches, highest power first: (slope, offset) is a straight
    line, and a cubic has 4. ``black`` and ``white`` are the green of the
    thinnest and the densest patch.
    """

    red: Tuple[float, ...]
    blue: Tuple[float, ...]
    black: float
    white: float
    patches: int

    def line(self, channel: int) -> Tuple[float, ...]:
        if channel == 1:
            return 1.0, 0.0
        return self.red if channel == 0 else self.blue

    def chart(self, channel: int, green) -> np.ndarray:
        """The patches' line: bending between the patches, straight at its
        end slope past the densest one."""
        coefficients = np.asarray(self.line(channel), dtype=np.float64)
        green = np.asarray(green, dtype=np.float64)
        inside = np.polyval(coefficients, np.clip(green, self.black, self.white))
        slope = np.polyval(np.polyder(coefficients), self.white)
        above = np.polyval(coefficients, self.white) + slope * (green - self.white)
        return np.where(green > self.white, above, inside)

    def measured(self, channel: int, green) -> np.ndarray:
        """Channel density above film base of the chart grey with this green;
        straight to film base below the thinnest patch."""
        green = np.asarray(green, dtype=np.float64)
        at_black = float(np.polyval(self.line(channel), self.black))
        return np.where(green >= self.black, self.chart(channel, green), green * at_black / self.black)

    def to_mapping(self) -> dict:
        return {
            "red": [float(v) for v in self.red],
            "blue": [float(v) for v in self.blue],
            "black": float(self.black),
            "white": float(self.white),
            "patches": int(self.patches),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "GreyPath":
        path = cls(
            red=tuple(float(v) for v in value["red"]),
            blue=tuple(float(v) for v in value["blue"]),
            black=float(value["black"]),
            white=float(value["white"]),
            patches=int(value["patches"]),
        )
        _check(path)
        return path


def _check(path: GreyPath) -> None:
    values = (*path.red, *path.blue, path.black, path.white)
    if not all(np.isfinite(values)):
        raise ValueError("the grey path must be finite")
    if path.black <= 0.0:
        raise ValueError("a grey patch is thinner than the film base")
    if path.white - path.black < MIN_GREEN_RANGE:
        raise ValueError("the grey patches need different densities")
    patches = np.linspace(path.black, path.white, 64)
    for coefficients in (path.red, path.blue):
        if not 2 <= len(coefficients) <= MAX_DEGREE + 1:
            raise ValueError("the grey path needs a straight, quadratic or cubic line")
        rising = np.polyval(np.polyder(np.asarray(coefficients, dtype=np.float64)), patches) > 0.0
        if not rising.all() or np.polyval(coefficients, path.black) <= 0.0:
            raise ValueError("the grey patches do not rise together in every channel")


def fit_path(greys: Sequence[Sequence[float]]) -> GreyPath:
    """Fit the grey path to grey patches: density above film base, (R, G, B) each."""
    points = np.asarray(greys, dtype=np.float64).reshape(-1, 3)
    if len(points) < 2:
        raise ValueError("mark at least two grey patches")
    green = points[:, 1]
    distinct = len(np.unique(np.round(green, 4)))
    # A degree needs 2 more patches than the one below it, and distinct greens
    top = max(1, min(MAX_DEGREE, (len(points) - 2) // 2 + 1 if len(points) >= 4 else 1, distinct - 1))
    for degree in range(top, 0, -1):
        lines = {c: tuple(float(v) for v in np.polyfit(green, points[:, c], degree)) for c in (0, 2)}
        candidate = GreyPath(
            red=lines[0], blue=lines[2],
            black=float(green.min()), white=float(green.max()), patches=len(points),
        )
        try:
            _check(candidate)
        except ValueError:
            # A line that turns back drops a degree; the straight line reports its own fault
            if degree == 1:
                raise
            continue
        return candidate
    raise ValueError("the grey patches do not rise together in every channel")


class NikonCurves:
    """Nikon's fixed curves: density from exposure and back, per channel.

    Below each curve's corner the flat run is replaced by the straight slope,
    so every channel keeps rising and the maps stay one to one.
    """

    def __init__(self, master: np.ndarray, templates: np.ndarray):
        self.master = np.asarray(master, dtype=np.float64).reshape(-1)
        self.templates = np.asarray(templates, dtype=np.float64).reshape(3, -1)
        steps = np.diff(self.templates, axis=1) / np.diff(self.master)
        self.slopes = np.median(steps[:, -16:], axis=1)
        if np.any(self.slopes <= 0.0):
            raise ValueError("Nikon's curves must rise")
        # Index of the last flat point before each curve starts to rise
        self.corners = np.array([int(np.argmax(self.templates[c] > self.templates[c, 0])) - 1 for c in range(3)])

    def density(self, channel: int, exposure) -> np.ndarray:
        y = np.asarray(exposure, dtype=np.float64)
        k = self.corners[channel]
        x, m = self.templates[channel, k:], self.master[k:]
        below = x[0] + self.slopes[channel] * (y - m[0])
        above = x[-1] + self.slopes[channel] * (y - m[-1])
        return np.where(y < m[0], below, np.where(y > m[-1], above, np.interp(y, m, x)))

    def exposure(self, channel: int, density) -> np.ndarray:
        d = np.asarray(density, dtype=np.float64)
        k = self.corners[channel]
        x, m = self.templates[channel, k:], self.master[k:]
        below = m[0] + (d - x[0]) / self.slopes[channel]
        above = m[-1] + (d - x[-1]) / self.slopes[channel]
        return np.where(d < x[0], below, np.where(d > x[-1], above, np.interp(d, x, m)))


def line_above_base(master, templates, builder_base, green_above, light=None) -> np.ndarray:
    """Each channel's density above its film base for a grey on Nikon's line.

    ``green_above`` is green's density above its base. A grey gives every
    channel the same exposure step above that channel's base on Nikon's
    fixed curves (one exposure in all three channels when the base is on the
    line). Nikon's curves rise at different rates (red 0.495, green 0.59,
    blue 0.65 per exposure), so the three densities above base differ.
    ``builder_base`` is the film base in the builder's density scale.
    ``light``, when given, is the exposure change of the light a grey was
    shot in against the film's own light, per channel in log exposure: it
    acts as a gain above film base, so film base stays put. Green's change
    is 0 for every light (``process_correction.LIGHT_CHANGE``).
    Returns a (3, n) array; row 1 is ``green_above``.
    """
    curves = NikonCurves(master, templates)
    base = np.asarray(builder_base, dtype=np.float64).reshape(3)
    green = np.asarray(green_above, dtype=np.float64).reshape(-1)
    gains = np.zeros(3) if light is None else np.asarray(light, dtype=np.float64).reshape(3)
    step = curves.exposure(1, base[1] + green) - curves.exposure(1, base[1])
    rows = []
    for c in range(3):
        start = curves.exposure(c, base[c])
        exposure = start + step
        if gains[c]:
            exposure = start + np.log10(1.0 + (10.0 ** step - 1.0) * 10.0 ** gains[c])
        rows.append(curves.density(c, exposure) - base[c])
    result = np.stack(rows)
    result[1] = green
    return result


def _meeting_input(path: GreyPath, channel: int, goal: float, light_goal) -> float:
    """The chart path's input density where its goal equals ``goal``.

    ``light_goal(green)`` is the chart's goal for this channel. The roll's
    pixels aim at Nikon's line in the film's own light and the chart greys
    at the line in their light, so the roll's stretch joins the chart's
    where the two goals agree. That keeps the curve continuous.
    """
    green = np.linspace(0.0, path.white + SPAN, 4 * POINTS)
    goals = light_goal(green)
    order = np.maximum.accumulate(goals)
    keep = np.r_[True, np.diff(order) > 1e-12]
    meet = float(np.interp(goal, order[keep], green[keep]))
    return float(path.measured(channel, meet))


def neutral_points(master, templates, line_base, *, population=None, chart: Optional[GreyPath] = None,
                   light=None) -> dict:
    """The roll's one grey path and where each grey must leave.

    ``population`` is the roll's near-neutral grey scale from the checked
    frames (``roll_grey.GreyScale``), or None. ``chart`` is the test chart
    grey path, or None. ``light`` is the charts' light change against the
    film's own light (``process_correction.chart_light_change``). All
    densities are above film base, in the pre-calibration density domain.

    Returns ``green``, ``red``, ``blue``: the measured path, rising in green;
    ``goal``: each channel's density on Nikon's grey line, (3, n); and
    ``ranges``: the green range each input decides, as {"source", "green":
    [low, high]}. Outside the ranges the curve is extended.
    """
    if population is None and chart is None:
        raise ValueError("select what to neutralize from")
    gains = np.zeros(3) if light is None else np.asarray(light, dtype=np.float64).reshape(3)

    def own(green):
        return line_above_base(master, templates, line_base, green)

    def lit(green):
        return line_above_base(master, templates, line_base, green, gains)

    parts, ranges = [], []
    if chart is not None:
        green = np.linspace(chart.black, chart.white, CHART_SAMPLES)
        measured = np.stack([chart.measured(c, green) for c in range(3)])
        parts.append((green, measured, lit(green)))
        ranges.append({"source": "charts", "green": [float(chart.black), float(chart.white)]})
    if population is not None:
        pg = np.asarray(population.green, dtype=np.float64)
        pm = np.stack([np.asarray(getattr(population, name), dtype=np.float64) for name in CHANNELS])
        if chart is None:
            parts.append((pg, pm, own(pg)))
            ranges.append({"source": "roll", "green": [float(pg.min()), float(pg.max())]})
        else:
            for side, keep in (("below", pg < chart.black), ("above", pg > chart.white)):
                if not keep.any():
                    continue
                edge = chart.black if side == "below" else chart.white
                if side == "below" and not (pg <= edge).any():
                    continue
                if side == "above" and not (pg >= edge).any():
                    continue
                g = pg[keep]
                goal = own(g)
                moved = np.empty((3, g.size))
                edge_goal = own(np.array([edge]))
                for c in range(3):
                    target = _meeting_input(chart, c, float(edge_goal[c, 0]),
                                            lambda green, c=c: lit(green)[c])
                    shift = target - float(np.interp(edge, pg, pm[c]))
                    # Below the chart the shift falls to 0 at film base, so film base stays put
                    moved[c] = pm[c][keep] + (shift * g / edge if side == "below" else shift)
                parts.append((g, moved, goal))
                low, high = (float(g.min()), float(edge)) if side == "below" else (float(edge), float(g.max()))
                ranges.append({"source": "roll", "green": [low, high]})
    green = np.concatenate([p[0] for p in parts])
    order = np.argsort(green, kind="stable")
    measured = np.concatenate([p[1] for p in parts], axis=1)[:, order]
    goal = np.concatenate([p[2] for p in parts], axis=1)[:, order]
    green = green[order]
    ranges.sort(key=lambda item: item["green"][0])
    return {
        "green": green,
        "red": measured[0],
        "blue": measured[2],
        "goal": goal,
        "ranges": ranges,
    }


__all__ = [
    "CHANNELS", "GreyPath", "NikonCurves", "SOURCES", "fit_path", "line_above_base", "neutral_points",
]
