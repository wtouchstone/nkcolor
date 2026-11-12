"""Shared validation and evaluation for normal curves."""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np

from nkcolor.native_core import get_native_core


Curve = Tuple[Tuple[float, float], ...]


def identity_curve() -> Curve:
    """Return the normal curve that leaves every value unchanged."""
    return ((0.0, 0.0), (1.0, 1.0))


def is_identity_curve(points: Curve) -> bool:
    """Return true for any exact diagonal, including added straight points."""
    return (
        len(points) >= 2
        and points[0] == (0.0, 0.0)
        and points[-1] == (1.0, 1.0)
        and all(x == y for x, y in points)
    )


def normalize_curve(points: Iterable[Sequence[float]]) -> Curve:
    """Validate one arbitrary-length curve with nondecreasing output."""
    curve = tuple((float(point[0]), float(point[1])) for point in points)
    if len(curve) < 2:
        raise ValueError("a curve needs at least two points")
    values = np.asarray(curve, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("curve points must be finite")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("curve points must be between 0 and 1")
    if np.any(np.diff(values[:, 0]) <= 0.0):
        raise ValueError("curve input positions must increase")
    if np.any(np.diff(values[:, 1]) < 0.0):
        raise ValueError("curve output values must not decrease")
    return curve


def _slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if len(x) == 2:
        slope = (y[1] - y[0]) / (x[1] - x[0])
        return np.asarray((slope, slope), dtype=np.float32)
    # The float() casts keep the float64 arithmetic that NumPy 1.24 gave
    # these float32 scalars with Python float literals. NumPy 2 keeps such
    # operations in float32 (NEP 50), and the native kernel, which the
    # server runs, computes in float64 (2026-11-11).
    h = np.diff(x)
    delta = np.diff(y) / h
    result = np.zeros_like(x)
    for index in range(1, len(x) - 1):
        if delta[index - 1] * delta[index] > 0.0:
            left = 2.0 * float(h[index]) + float(h[index - 1])
            right = float(h[index]) + 2.0 * float(h[index - 1])
            result[index] = (left + right) / (
                left / float(delta[index - 1]) + right / float(delta[index])
            )

    def endpoint(h0, h1, d0, d1) -> float:
        value = ((2.0 * float(h0) + float(h1)) * float(d0) - float(h0 * d1)) / float(h0 + h1)
        if np.sign(value) != np.sign(d0):
            return 0.0
        if np.sign(d0) != np.sign(d1) and abs(value) > abs(3.0 * float(d0)):
            return 3.0 * float(d0)
        return value

    result[0] = endpoint(h[0], h[1], delta[0], delta[1])
    result[-1] = endpoint(h[-1], h[-2], delta[-1], delta[-2])
    return result


def _evaluate_curve_python(values: np.ndarray, points: Curve) -> np.ndarray:
    xy = np.asarray(points, dtype=np.float32)
    x, y = xy[:, 0], xy[:, 1]
    slopes = _slopes(x, y)
    segment = np.searchsorted(x, values, side="right") - 1
    segment = np.clip(segment, 0, len(x) - 2)
    x0 = x[segment]
    width = x[segment + 1] - x0
    t = (values - x0) / width
    t2 = t * t
    t3 = t2 * t
    result = (
        (2.0 * t3 - 3.0 * t2 + 1.0) * y[segment]
        + (t3 - 2.0 * t2 + t) * width * slopes[segment]
        + (-2.0 * t3 + 3.0 * t2) * y[segment + 1]
        + (t3 - t2) * width * slopes[segment + 1]
    )
    return np.where(values <= x[0], y[0], np.where(values >= x[-1], y[-1], result))


def evaluate_curve_python(
    values: np.ndarray, points: Iterable[Sequence[float]]
) -> np.ndarray:
    """Evaluate a normal curve with the saved Python reference path."""
    curve = normalize_curve(points)
    source = np.asarray(values)
    if is_identity_curve(curve):
        return source
    return _evaluate_curve_python(source, curve)


def evaluate_curve(
    values: np.ndarray, points: Iterable[Sequence[float]]
) -> np.ndarray:
    """Evaluate a normal curve with the selected exact backend."""
    curve = normalize_curve(points)
    source = np.asarray(values)
    if is_identity_curve(curve):
        return source
    return _evaluate_curve_exact(source, curve)


def _evaluate_curve_exact(values: np.ndarray, points: Curve) -> np.ndarray:
    native = get_native_core("curve")
    if native is not None:
        return native.curve_f32(values, points)
    return _evaluate_curve_python(values, points)


def evaluate_curve_exact(
    values: np.ndarray, points: Iterable[Sequence[float]]
) -> np.ndarray:
    """Always run the legacy curve calculation, including for identity curves."""
    curve = normalize_curve(points)
    return _evaluate_curve_exact(np.asarray(values), curve)
