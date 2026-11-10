"""Put a roll's test chart greys and its film base on Nikon's grey line.

User direction (2026-10-30): find how Nikon's fixed curves expect density,
and transform the negative so that the test chart greys meet that
expectation. The transform runs on the raw negative with the light
conversion, before Nikon's meter analysis and table builder.

Nikon's expectation. The characteristic resource (``builder``) maps each
channel's density to one shared exposure axis. Above a corner each curve is
straight: per step of log exposure, density rises 0.495 red, 0.59 green,
0.65 blue on the LS-50/5000. The builder stretches each channel from a shared
top to that channel's own thinnest meter density, the film base on most
frames. So a grey leaves neutral only when the film base and the grey sit on
Nikon's grey line at one exposure in all three channels: in the builder's
density scale, channel ``c`` has density ``x_c(y)`` for one ``y``.

The measured grey path. Chart grey patches are read as density above the
roll's film base, scanner exposure adjusted (``roll_negative``). Red and
blue follow a bending line against green across the patches (user
direction, 2026-11-09: "okay do the bendy line"): a cubic when the chart
has at least 6 greys, a quadratic from 4, a straight line below that, and
one degree less whenever the line would turn back between the patches.
Held out one frame at a time, the cubic missed the greys by 0.010-0.029
density on 5 chart rolls and the Fuji 400 marks, against 0.011-0.042 for a
straight line (``diagnostics/grey-path-bend`` in the workspace). Past the
densest patch the line runs straight at its end slope. Film base, the
black point, is 0 in every channel.

The toe. The chart's darkest patch sits 0.6 green density above film base;
the deep shadows sit at 0.1-0.4, where no patch is. A straight run from the
black patch to film base left those shadows violet-blue (user report,
2026-10-30): on the chart roll the roll's near-neutral population there has
0.06-0.08 more blue density than green, against -0.01 to -0.03 on the
straight run, while red agrees within 0.01. So below the black patch the path
follows the roll's own population path (``roll_grey.grey_scale`` on the roll
analysis samples), shifted to meet the chart path at the black patch, and
runs straight to film base over the last ``TOE_RAMP`` of green. Without a
population the path runs straight from the black patch to film base.

The transform. A measured density above film base is read as the green of
the grey that has it, and moves to that grey's density on Nikon's grey line.
Green keeps its exposure. When the charts were shot in another light than
the film is balanced for (user direction, 2026-11-09: "test charts shot
in"), a grey in the film's own light goes on the line, and the chart's grey
keeps its light's exposure change (``light``), as a gain above film base,
the same way ``process_correction`` applies a frame's light. Then all three channels move by one shared step of
exposure (``lift``): the smallest step that makes no channel thinner
anywhere. A thinner density raises codes past full scale and clips, and
Nikon then reads a clipped black point (frame 021, 2026-10-30). One shared
step keeps every grey on the line.

Inputs are pixels and the user's chart marks; the curves are Nikon's
constants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple

import numpy as np


FS16 = 65535
#: Green densities above film base, from 0 to ``SPAN``, that the tables sample.
#: Past ``SPAN`` both the path and Nikon's line continue straight.
SPAN = 4.0
POINTS = 401
#: The largest shared exposure step the transform may add.
MAX_LIFT = 2.0
#: Grey patches must span at least this much green density.
MIN_GREEN_RANGE = 0.05
#: Below this green density above film base the toe runs straight to film base.
TOE_RAMP = 0.04
#: The most bends: a cubic. Each degree needs 2 more patches than the last.
MAX_DEGREE = 3
CHANNELS = ("red", "green", "blue")


@dataclass(frozen=True)
class GreyPath:
    """A roll's measured grey path, as density above its film base.

    ``red`` and ``blue`` are polynomial coefficients against green across
    the grey patches, highest power first: (slope, offset) is a straight
    line, and a cubic has 4. ``black`` and ``white`` are the green of the thinnest and the
    densest patch. ``toe_green``, ``toe_red``, ``toe_blue``: the roll's
    population path below the black patch, as red and blue minus green at
    each green; empty when there is none. ``light``: the exposure change the
    charts' light gave each channel against the film's own light, in log
    exposure (``process_correction.chart_light_change``); zero when the
    charts were shot in the film's own light.
    """

    red: Tuple[float, float]
    blue: Tuple[float, float]
    black: float
    white: float
    patches: int
    toe_green: Tuple[float, ...] = ()
    toe_red: Tuple[float, ...] = ()
    toe_blue: Tuple[float, ...] = ()
    light: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def line(self, channel: int) -> Tuple[float, float]:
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
        """Channel density above film base of the grey with this green."""
        green = np.asarray(green, dtype=np.float64)
        at_black = float(np.polyval(self.line(channel), self.black))
        chart = np.where(green >= self.black, self.chart(channel, green), green * at_black / self.black)
        if channel == 1 or not self.toe_green:
            return chart
        toe = np.asarray(self.toe_red if channel == 0 else self.toe_blue, dtype=np.float64)
        knots = np.asarray(self.toe_green, dtype=np.float64)
        # The population path, shifted linearly so it meets the chart path at the black patch
        meet = (at_black - self.black) - float(np.interp(self.black, knots, toe))

        def population(g):
            return g + np.interp(g, knots, toe) + meet * g / self.black

        ramp = population(TOE_RAMP) * np.clip(green, 0.0, None) / TOE_RAMP
        below = np.where(green < TOE_RAMP, ramp, population(green))
        return np.where(green >= self.black, chart, below)

    def to_mapping(self) -> dict:
        value = {
            "red": [float(v) for v in self.red],
            "blue": [float(v) for v in self.blue],
            "black": float(self.black),
            "white": float(self.white),
            "patches": int(self.patches),
        }
        if self.toe_green:
            value["toe"] = {
                "green": [float(v) for v in self.toe_green],
                "red": [float(v) for v in self.toe_red],
                "blue": [float(v) for v in self.toe_blue],
            }
        # Only when set, so saved paths and render caches keep their keys
        if any(self.light):
            value["light"] = [float(v) for v in self.light]
        return value

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "GreyPath":
        toe = value.get("toe") or {}
        path = cls(
            red=tuple(float(v) for v in value["red"]),
            blue=tuple(float(v) for v in value["blue"]),
            black=float(value["black"]),
            white=float(value["white"]),
            patches=int(value["patches"]),
            toe_green=tuple(float(v) for v in toe.get("green", ())),
            toe_red=tuple(float(v) for v in toe.get("red", ())),
            toe_blue=tuple(float(v) for v in toe.get("blue", ())),
            light=tuple(float(v) for v in value.get("light", (0.0, 0.0, 0.0))),
        )
        _check(path)
        return path


def _check(path: GreyPath) -> None:
    values = (*path.red, *path.blue, path.black, path.white)
    if not all(np.isfinite(values)):
        raise ValueError("the grey path must be finite")
    if len(path.light) != 3 or not all(np.isfinite(path.light)):
        raise ValueError("the chart light needs three finite values")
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
    if path.toe_green:
        sizes = {len(path.toe_green), len(path.toe_red), len(path.toe_blue)}
        if len(sizes) != 1 or len(path.toe_green) < 2:
            raise ValueError("the toe needs matching green, red, and blue values")
        if not np.all(np.isfinite((*path.toe_green, *path.toe_red, *path.toe_blue))):
            raise ValueError("the toe must be finite")
        if np.any(np.diff(path.toe_green) <= 0.0):
            raise ValueError("the toe greens must rise")
        green = np.linspace(0.0, path.black, 200)
        for channel in (0, 2):
            if np.any(np.diff(path.measured(channel, green)) <= 0.0):
                raise ValueError("the toe must rise in every channel")


def fit_path(greys: Sequence[Sequence[float]], toe=None) -> GreyPath:
    """Fit the grey path to grey patches: density above film base, (R, G, B) each.

    ``toe`` is the roll's population path as (green, red, blue) densities
    above film base (``roll_grey.GreyScale``), or None. Only its part below
    the black patch is used. A toe that does not rise in every channel is
    left out.
    """
    points = np.asarray(greys, dtype=np.float64).reshape(-1, 3)
    if len(points) < 2:
        raise ValueError("mark at least two grey patches")
    green = points[:, 1]
    distinct = len(np.unique(np.round(green, 4)))
    # A degree needs 2 more patches than the one below it, and distinct greens
    top = max(1, min(MAX_DEGREE, (len(points) - 2) // 2 + 1 if len(points) >= 4 else 1, distinct - 1))
    path = None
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
        path = candidate
        break
    if toe is not None:
        tg, tr, tb = (np.asarray(v, dtype=np.float64).reshape(-1) for v in toe)
        keep = tg <= path.black + 0.1
        if keep.sum() >= 2 and tg[keep].min() < path.black:
            candidate = GreyPath(
                red=path.red, blue=path.blue, black=path.black, white=path.white,
                patches=path.patches,
                toe_green=tuple(float(v) for v in tg[keep]),
                toe_red=tuple(float(v) for v in (tr - tg)[keep]),
                toe_blue=tuple(float(v) for v in (tb - tg)[keep]),
            )
            try:
                _check(candidate)
                path = candidate
            except ValueError:
                pass
    return path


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


def line_above_base(master, templates, builder_base, green_above) -> np.ndarray:
    """Each channel's density above its film base for a grey on Nikon's line.

    ``green_above`` is green's density above its base. A grey gives every
    channel the same exposure step above that channel's base on Nikon's
    fixed curves (one exposure in all three channels when the base is on the
    line). Nikon's curves rise at different rates (red 0.495, green 0.59,
    blue 0.65 per exposure), so the three densities above base differ.
    ``builder_base`` is the film base in the builder's density scale.
    Returns a (3, n) array; row 1 is ``green_above``.
    """
    curves = NikonCurves(master, templates)
    base = np.asarray(builder_base, dtype=np.float64).reshape(3)
    green = np.asarray(green_above, dtype=np.float64).reshape(-1)
    step = curves.exposure(1, base[1] + green) - curves.exposure(1, base[1])
    result = np.stack([
        curves.density(c, curves.exposure(c, base[c]) + step) - base[c] for c in range(3)
    ])
    result[1] = green
    return result


def _grid() -> np.ndarray:
    return np.linspace(0.0, SPAN, POINTS)


def _moved(path: GreyPath, curves: NikonCurves, builder_base: np.ndarray, lift: float) -> np.ndarray:
    """Each channel's density above film base on Nikon's grey line, per green."""
    green = _grid()
    exposure = curves.exposure(1, green + builder_base[1]) + lift
    start = curves.exposure(1, builder_base[1]) + lift
    rows = []
    for c in range(3):
        y = exposure
        if path.light[c]:
            # The chart's grey keeps its light's change above film base; film base stays put
            y = start + np.log10(1.0 + (10.0 ** (exposure - start) - 1.0) * 10.0 ** path.light[c])
        rows.append(curves.density(c, y) - builder_base[c])
    return np.stack(rows)


def lift_for(path: GreyPath, curves: NikonCurves, builder_base) -> float:
    """The smallest shared exposure step that makes no channel thinner."""
    builder_base = np.asarray(builder_base, dtype=np.float64).reshape(3)
    green = _grid()
    measured = np.stack([path.measured(c, green) for c in range(3)])

    def margin(lift: float) -> float:
        return float(np.min(_moved(path, curves, builder_base, lift) - measured))

    if margin(0.0) >= 0.0:
        return 0.0
    if margin(MAX_LIFT) < 0.0:
        raise ValueError("the grey patches are too far from Nikon's grey line")
    low, high = 0.0, MAX_LIFT
    for _ in range(40):
        middle = 0.5 * (low + high)
        if margin(middle) >= 0.0:
            high = middle
        else:
            low = middle
    return high


def moves(path: GreyPath, master, templates, builder_base) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (green, measured, moved, lift) on the sampled green densities.

    ``builder_base`` is the roll's film base in the builder's density scale:
    its exposure-normalized density minus log10 of the start-up exposures.
    """
    curves = NikonCurves(master, templates)
    builder_base = np.asarray(builder_base, dtype=np.float64).reshape(3)
    lift = lift_for(path, curves, builder_base)
    green = _grid()
    measured = np.stack([path.measured(c, green) for c in range(3)])
    return green, measured, _moved(path, curves, builder_base, lift), lift


def tables(path: GreyPath, master, templates, base_density, builder_base) -> np.ndarray:
    """Tables that apply the transform to 16-bit codes.

    ``base_density`` is the film base as -log10(code / 65535) in the same
    coordinate as the codes. No code rises: no channel gets thinner. Code 0
    stays 0.
    """
    base = np.asarray(base_density, dtype=np.float64).reshape(3)
    _green, measured, moved, _lift = moves(path, master, templates, builder_base)
    codes = np.arange(FS16 + 1, dtype=np.float64)
    density = -np.log10(np.maximum(codes, 1.0) / FS16)
    result = np.empty((3, FS16 + 1), dtype=np.uint16)
    for channel in range(3):
        x, y = measured[channel], moved[channel]
        above = density - base[channel]
        end = (y[-1] - y[-2]) / (x[-1] - x[-2])
        new = np.where(
            above <= 0.0, above + y[0],
            np.where(above <= x[-1], np.interp(above, x, y), y[-1] + (above - x[-1]) * end),
        )
        # Never thinner than the scan, so never past full scale
        new = np.maximum(new, above)
        table = np.clip(np.rint(FS16 * 10.0 ** (-(base[channel] + new))), 0, FS16).astype(np.uint16)
        table = np.minimum(table, codes.astype(np.uint16))
        table[0] = 0
        result[channel] = table
    return result


def _chord(path: GreyPath, channel: int) -> list:
    """(slope, offset, 0) of the straight line from the thinnest to the densest patch."""
    low, high = (float(np.polyval(path.line(channel), g)) for g in (path.black, path.white))
    slope = (high - low) / (path.white - path.black)
    return [slope, low - slope * path.black, 0.0]


def summary(path: GreyPath, master, templates, builder_base, *, samples: int = 12) -> dict:
    """What the transform does across the grey patches, for the user.

    ``green``, ``red``, ``blue``: the measured grey path. ``adjustments``:
    the density each channel moves there. ``lines``: each measured channel
    against green as (slope, offset, 0), the straight line from the thinnest
    to the densest patch. ``nikon_lines``: Nikon's slope of
    each channel over green's. ``base_move``: the film base move per channel.
    """
    green, measured, moved, lift = moves(path, master, templates, builder_base)
    points = np.linspace(path.black, path.white, samples)
    values = {
        name: np.interp(points, green, measured[c]) for c, name in enumerate(CHANNELS)
    }
    adjustments = {
        name: np.interp(points, green, moved[c] - measured[c]) for c, name in enumerate(CHANNELS)
    }
    curves = NikonCurves(master, templates)
    return {
        "green": [float(v) for v in points],
        "red": [float(v) for v in values["red"]],
        "blue": [float(v) for v in values["blue"]],
        "share": [1.0 / samples] * samples,
        "adjustments": {name: [float(v) for v in adjustments[name]] for name in CHANNELS},
        "lines": {
            # The straight line from the thinnest to the densest patch
            "red": _chord(path, 0),
            "blue": _chord(path, 2),
        },
        "nikon_lines": {
            "red": float(curves.slopes[0] / curves.slopes[1]),
            "blue": float(curves.slopes[2] / curves.slopes[1]),
        },
        "base_move": [float(moved[c, 0]) for c in range(3)],
        "lift": float(lift),
        "patches": int(path.patches),
        "toe": bool(path.toe_green),
    }


__all__ = ["GreyPath", "NikonCurves", "fit_path", "lift_for", "line_above_base", "moves", "summary", "tables"]
