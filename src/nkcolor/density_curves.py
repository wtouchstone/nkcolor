"""Pre-calibration density curves stored in density above film base.

User direction (2026-11-18): "i uncrop an image and the holder is included
and all of a sudden the color changes" ... "yes let's do density above base
for curve storage". The render steps take a curve from 0 to 1 across the
render's density bounds (``EditSettings.density_bounds``). A curve saved in
that form moved to other densities whenever the bounds changed (a wider
crop took in the film holder). Now the curve is saved in density above the
density reference (the roll film base), as ``density_curves``, and changed
to the 0 to 1 form only for a render, with that render's bounds.

Both directions scale input and output by the same factor, so the curve's
shape (``nkcolor.image.curves``, a monotone cubic) is the same between its
points. Past its end points the curve continues in a straight line at its
end slope, up to the bounds. The browser has the same rule
(``static/density-curves.js`` in the web UI).
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence, Tuple

import numpy as np

CHANNELS = ("red", "green", "blue")
#: Inner points this close to 0 or 1 are dropped: the end point takes their place.
EDGE = 1e-7
Curve = Tuple[Tuple[float, float], ...]


def _slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The monotone cubic's slope at each point (``image.curves._slopes``,
    in float64)."""
    if len(x) == 2:
        slope = (y[1] - y[0]) / (x[1] - x[0])
        return np.array([slope, slope])
    h = np.diff(x)
    delta = np.diff(y) / h
    result = np.zeros_like(x)
    for index in range(1, len(x) - 1):
        if delta[index - 1] * delta[index] > 0.0:
            left = 2.0 * h[index] + h[index - 1]
            right = h[index] + 2.0 * h[index - 1]
            result[index] = (left + right) / (left / delta[index - 1] + right / delta[index])

    def endpoint(h0, h1, d0, d1):
        value = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(value) != np.sign(d0):
            return 0.0
        if np.sign(d0) != np.sign(d1) and abs(value) > abs(3.0 * d0):
            return 3.0 * d0
        return value

    result[0] = endpoint(h[0], h[1], delta[0], delta[1])
    result[-1] = endpoint(h[-1], h[-2], delta[-1], delta[-2])
    return result


def _value_at(x: np.ndarray, y: np.ndarray, slopes: np.ndarray, t: float) -> float:
    """The curve at ``t``: the cubic between points, a straight line past them."""
    if t <= x[0]:
        return float(y[0] + (t - x[0]) * slopes[0])
    if t >= x[-1]:
        return float(y[-1] + (t - x[-1]) * slopes[-1])
    segment = int(np.searchsorted(x, t, side="right") - 1)
    x0, width = x[segment], x[segment + 1] - x[segment]
    u = (t - x0) / width
    u2, u3 = u * u, u * u * u
    return float(
        (2.0 * u3 - 3.0 * u2 + 1.0) * y[segment]
        + (u3 - 2.0 * u2 + u) * width * slopes[segment]
        + (-2.0 * u3 + 3.0 * u2) * y[segment + 1]
        + (u3 - u2) * width * slopes[segment + 1]
    )


def to_unit(points: Iterable[Sequence[float]], low: float, high: float) -> Curve:
    """One curve in density above base, as the render's 0 to 1 curve over
    ``low`` to ``high``. Points outside the bounds are dropped; the curve's
    value at each bound becomes an end point, unless it only repeats the
    value of the point next to it. Outputs outside 0 to 1 are clipped, as
    the render clips them."""
    values = np.asarray([(float(p[0]), float(p[1])) for p in points], dtype=np.float64)
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("a density curve needs at least two points")
    span = max(float(high) - float(low), 1e-9)
    x = (values[:, 0] - float(low)) / span
    y = (values[:, 1] - float(low)) / span
    if np.any(np.diff(x) <= 0.0):
        raise ValueError("density curve input positions must increase")
    slopes = _slopes(x, y)
    result = [(0.0, _value_at(x, y, slopes, 0.0))]
    # A point on a bound (within rounding) is that end point already
    result += [(float(a), float(b)) for a, b in zip(x, y) if EDGE < a < 1.0 - EDGE]
    result.append((1.0, _value_at(x, y, slopes, 1.0)))
    out = np.clip(np.asarray([r[1] for r in result]), 0.0, 1.0)
    out = np.maximum.accumulate(out)
    curve = [(round(float(a), 9), round(float(b), 9)) for (a, _), b in zip(result, out)]
    # An added end point that repeats its neighbour's value changes nothing:
    # a 0 to 1 curve is flat past its first and last points. Left in, it
    # became a new point in the curve editor: a white point dragged left
    # along the top got a second white point at 1 after the release (user
    # report, 2026-11-25), and a black point dragged right along the bottom
    # a second black point at 0.
    if len(curve) > 2 and x[-1] < 1.0 - EDGE and abs(curve[-1][1] - curve[-2][1]) <= EDGE:
        curve.pop()
    if len(curve) > 2 and x[0] > EDGE and abs(curve[0][1] - curve[1][1]) <= EDGE:
        curve.pop(0)
    return tuple(curve)


def to_density(points: Iterable[Sequence[float]], low: float, high: float) -> Curve:
    """One 0 to 1 curve over ``low`` to ``high``, in density above base."""
    span = float(high) - float(low)
    return tuple(
        (round(float(low) + float(p[0]) * span, 9), round(float(low) + float(p[1]) * span, 9))
        for p in points
    )


def unit_curves(density_curves: Mapping[str, object], bounds) -> dict:
    """All three channels: ``density_curves`` (red, green, blue) as 0 to 1
    curves over each channel's bounds (3 by 2)."""
    bounds = np.asarray(bounds, dtype=np.float64).reshape(3, 2)
    return {
        name: [list(p) for p in to_unit(density_curves[name], bounds[c, 0], bounds[c, 1])]
        for c, name in enumerate(CHANNELS)
        if name in density_curves
    }


def density_curves(curves: Mapping[str, object], bounds) -> dict:
    """All three channels: 0 to 1 ``curves`` over ``bounds`` in density above base."""
    bounds = np.asarray(bounds, dtype=np.float64).reshape(3, 2)
    return {
        name: [list(p) for p in to_density(curves[name], bounds[c, 0], bounds[c, 1])]
        for c, name in enumerate(CHANNELS)
        if name in curves
    }


def value_at(points: Iterable[Sequence[float]], density: float) -> float:
    """One density curve's output at ``density`` (both in density above
    base): the monotone cubic between its points, a straight line at the
    end slope past them, with no clip."""
    values = np.asarray([(float(p[0]), float(p[1])) for p in points], dtype=np.float64)
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("a density curve needs at least two points")
    x, y = values[:, 0], values[:, 1]
    if np.any(np.diff(x) <= 0.0):
        raise ValueError("density curve input positions must increase")
    return _value_at(x, y, _slopes(x, y), float(density))


def room_for_curves(bounds, density_curves: Mapping[str, object]) -> np.ndarray:
    """The density bounds with their top raised to the curves' highest
    output at the top of the measured range (user direction, 2026-11-23:
    curves "maxing out the y axis before the x axis ends" clipped 014's
    clouds). ``bounds`` are the measured bounds (3 by 2, one range for all
    channels); every channel gets the same new top, so the bounds stay one
    shared range. A curve whose output passes the top would be clipped
    there by the render (``to_unit``)."""
    bounds = np.asarray(bounds, dtype=np.float64).reshape(3, 2).copy()
    top = float(np.max(bounds[:, 1]))
    for c, name in enumerate(CHANNELS):
        points = density_curves.get(name) if isinstance(density_curves, Mapping) else None
        if not points:
            continue
        try:
            output = value_at(points, float(bounds[c, 1]))
        except (TypeError, ValueError):
            continue
        if np.isfinite(output):
            top = max(top, output)
    bounds[:, 1] = np.maximum(bounds[:, 1], top)
    return bounds


__all__ = (
    "CHANNELS", "density_curves", "room_for_curves", "to_density", "to_unit", "unit_curves", "value_at",
)
