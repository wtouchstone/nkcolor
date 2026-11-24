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

- Picked greys (user direction, 2026-11-23: "treat grey points as an input
  to neutralization ... in the case of multiple greys nearby, we take an
  average"): spots the user marks as grey on the roll's frames, read in
  their frame's light. Picks closer than ``PICK_MERGE`` in green are one
  grey, their mean (``average_picks``). Each grey moves the roll's path to
  pass through it; between greys (and the chart's ends) the move changes in
  a straight line, below the lowest it falls to 0 at film base, above the
  highest it stays. A grey inside the chart's range does not count: the
  chart decides there. A grey past the roll path's ends extends the path
  to it. Without roll frames the path runs straight from film base through
  the greys.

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
SOURCES = ("charts", "greys", "roll")
#: Picked greys closer than this in green are one grey (their mean).
PICK_MERGE = 0.05
#: The green range a picked grey decides, on each side of it.
PICK_HALF_RANGE = 0.03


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


def average_picks(picks, merge: float = PICK_MERGE) -> np.ndarray:
    """Picked greys (density above film base, (R, G, B) each), with picks
    closer than ``merge`` in green to the first of their group replaced by
    their mean, rising in green. Picks at or below film base in green are
    dropped."""
    points = np.asarray(picks, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1) & (points[:, 1] > 0.0)]
    if not len(points):
        return points
    points = points[np.argsort(points[:, 1], kind="stable")]
    groups, current = [], [points[0]]
    for point in points[1:]:
        if point[1] - current[0][1] < merge:
            current.append(point)
        else:
            groups.append(current)
            current = [point]
    groups.append(current)
    return np.array([np.mean(group, axis=0) for group in groups])


def _without(ranges, cuts):
    """The green ranges with the ``cuts`` ranges taken out."""
    result = []
    for low, high in ranges:
        parts = [(low, high)]
        for cut_low, cut_high in cuts:
            next_parts = []
            for a, b in parts:
                if cut_high <= a or cut_low >= b:
                    next_parts.append((a, b))
                    continue
                if cut_low > a:
                    next_parts.append((a, cut_low))
                if cut_high < b:
                    next_parts.append((cut_high, b))
            parts = next_parts
        result.extend((a, b) for a, b in parts if b > a)
    return result


def neutral_points(master, templates, line_base, *, population=None, chart: Optional[GreyPath] = None,
                   light=None, picks=None) -> dict:
    """The roll's one grey path and where each grey must leave.

    ``population`` is the roll's near-neutral grey scale from the checked
    frames (``roll_grey.GreyScale``), or None. ``chart`` is the test chart
    grey path, or None. ``picks`` are the user's picked greys, (R, G, B)
    density above film base each, read in their frame's light, or None. ``light`` is the charts' light change against the
    film's own light (``process_correction.chart_light_change``). All
    densities are above film base, in the pre-calibration density domain.

    Returns ``green``, ``red``, ``blue``: the measured path, rising in green;
    ``goal``: each channel's density on Nikon's grey line, (3, n); and
    ``ranges``: the green range each input decides, as {"source", "green":
    [low, high]}; ``greys``: the picked greys that count, (3, k). Outside
    the ranges the curve is extended.
    """
    greys = average_picks(picks) if picks is not None else np.zeros((0, 3))
    if chart is not None and len(greys):
        # The chart decides inside its range
        greys = greys[(greys[:, 1] < chart.black) | (greys[:, 1] > chart.white)]
    if population is None and chart is None and not len(greys):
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
    pseudo = population is None
    if pseudo and len(greys):
        # No roll frames: straight from film base through the greys (and the
        # chart's ends), so each grey is met exactly
        knots = [(0.0, np.zeros(3))] + [(float(g[1]), g) for g in greys]
        if chart is not None:
            knots += [(float(e), np.array([chart.measured(c, e) for c in range(3)]))
                      for e in (chart.black, chart.white)]
        knots.sort(key=lambda item: item[0])
        kg = np.array([k[0] for k in knots])
        km = np.stack([k[1] for k in knots], axis=1)
        pg = np.union1d(np.linspace(0.0, float(kg.max()), CHART_SAMPLES * 2), kg)
        pm = np.stack([np.interp(pg, kg, km[c]) for c in range(3)])
    elif population is not None:
        pg = np.asarray(population.green, dtype=np.float64)
        pm = np.stack([np.asarray(getattr(population, name), dtype=np.float64) for name in CHANNELS])
    if population is not None or len(greys):
        # Anchors: green and each channel's move of the roll path there
        anchors = [(0.0, np.zeros(3))]
        for grey in greys:
            g = float(grey[1])
            if not pseudo and not (pg.min() <= g <= pg.max()):
                # Past the path's ends the path runs straight to the grey (below)
                continue
            anchors.append((g, np.array([grey[c] - float(np.interp(g, pg, pm[c])) for c in range(3)])))
        if chart is not None:
            for edge, outside in ((chart.black, pg < chart.black), (chart.white, pg > chart.white)):
                # The roll path meets the chart at each end it reaches past
                if not outside.any() and not pseudo:
                    continue
                edge_goal = own(np.array([edge]))
                shift = np.zeros(3)
                for c in range(3):
                    target = _meeting_input(chart, c, float(edge_goal[c, 0]),
                                            lambda green, c=c: lit(green)[c])
                    shift[c] = target - float(np.interp(edge, pg, pm[c]))
                anchors.append((float(edge), shift))
        anchors.sort(key=lambda item: item[0])
        ag = np.array([a[0] for a in anchors])
        am = np.stack([a[1] for a in anchors], axis=1)
        # Each grey is a sample of the path, so the path passes through it
        inner = greys[(greys[:, 1] > pg.min()) & (greys[:, 1] < pg.max()), 1] if len(greys) else np.zeros(0)
        if inner.size:
            grid = np.union1d(pg, inner)
            pm = np.stack([np.interp(grid, pg, pm[c]) for c in range(3)])
            pg = grid
        keep = np.ones(pg.size, dtype=bool) if chart is None else (pg < chart.black) | (pg > chart.white)
        if keep.any():
            g = pg[keep]
            # Straight between anchors, held past the last one; the first anchor is film base
            moved = np.stack([pm[c][keep] + np.interp(g, ag, am[c]) for c in range(3)])
            parts.append((g, moved, own(g)))
        # A grey past the roll path's ends extends the path to it: the line
        # covers the densest greys and is not extended by a guess there
        # (user direction, 2026-11-21)
        if len(greys) and not pseudo:
            beyond = greys[(greys[:, 1] > pg.max()) | (greys[:, 1] < pg.min())]
            if len(beyond):
                parts.append((beyond[:, 1], beyond.T.copy(), own(beyond[:, 1])))
        grey_ranges = [(max(0.0, float(g[1]) - PICK_HALF_RANGE), float(g[1]) + PICK_HALF_RANGE) for g in greys]
        if chart is not None:
            grey_ranges = _without(grey_ranges, [(float(chart.black), float(chart.white))])
        if not pseudo:
            roll_ranges = []
            if chart is None:
                roll_ranges.append((float(pg.min()), float(pg.max())))
            else:
                if (pg < chart.black).any() and (pg <= chart.black).any():
                    roll_ranges.append((float(pg[pg < chart.black].min()), float(chart.black)))
                if (pg > chart.white).any() and (pg >= chart.white).any():
                    roll_ranges.append((float(chart.white), float(pg[pg > chart.white].max())))
            for low, high in _without(roll_ranges, grey_ranges):
                ranges.append({"source": "roll", "green": [low, high]})
        for low, high in grey_ranges:
            ranges.append({"source": "greys", "green": [low, high]})
    green = np.concatenate([p[0] for p in parts])
    measured = np.concatenate([p[1] for p in parts], axis=1)
    goal = np.concatenate([p[2] for p in parts], axis=1)
    if len(greys):
        # A picked grey overrides the roll's path: a roll sample that would
        # make a channel fall through a grey (denser in red or blue below it,
        # thinner above it) goes, so each channel's curve can pass the grey
        # (the curves rise in each channel)
        is_grey = np.zeros(green.size, dtype=bool)
        for grey in greys:
            is_grey |= np.all(np.isclose(np.vstack([green, measured[0], measured[2]]).T,
                                         [grey[1], grey[0], grey[2]], atol=1e-12), axis=1)
        is_chart = np.zeros(green.size, dtype=bool)
        if chart is not None:
            is_chart = (green >= chart.black) & (green <= chart.white)
        drop = np.zeros(green.size, dtype=bool)
        for grey in greys:
            below = green < grey[1]
            above = green > grey[1]
            for c in (0, 2):
                drop |= below & (measured[c] > grey[c]) | above & (measured[c] < grey[c])
        keep = ~drop | is_grey | is_chart
        green, measured, goal = green[keep], measured[:, keep], goal[:, keep]
    order = np.argsort(green, kind="stable")
    measured = measured[:, order]
    goal = goal[:, order]
    green = green[order]
    ranges.sort(key=lambda item: item["green"][0])
    return {
        "green": green,
        "red": measured[0],
        "blue": measured[2],
        "goal": goal,
        "ranges": ranges,
        # The averaged picked greys that count, (3, k): curve points go there
        "greys": greys.T.copy(),
    }


__all__ = [
    "CHANNELS", "GreyPath", "NikonCurves", "PICK_HALF_RANGE", "PICK_MERGE", "SOURCES", "average_picks",
    "fit_path", "line_above_base", "neutral_points",
]
