"""Small thread-safe cache for Nikon builder results."""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Callable, Hashable, Optional, Tuple

import numpy as np


def _curve_key(points):
    """Give one key to every control-point form of the same straight line."""
    curve = tuple((float(point[0]), float(point[1])) for point in points)
    if len(curve) <= 2:
        return curve
    left, right = curve[0], curve[-1]
    straight = all(
        abs(
            (point[0] - left[0]) * (right[1] - left[1])
            - (point[1] - left[1]) * (right[0] - left[0])
        )
        <= 1e-12
        for point in curve[1:-1]
    )
    return (left, right) if straight else curve


def precalibration_key(
    curves,
    matrix: np.ndarray,
    density_bounds: Optional[np.ndarray],
    analysis_rect=None,
    inversion_balance=None,
    shadow_rolloff: bool = False,
) -> Tuple[Hashable, ...]:
    """Return the settings that can change Nikon's meter and builder stages."""
    return (
        tuple(_curve_key(curve) for curve in curves),
        np.asarray(matrix, dtype=np.float32).reshape(3, 3).tobytes(),
        None
        if density_bounds is None
        else np.asarray(density_bounds, dtype=np.float32).reshape(3, 2).tobytes(),
        None if analysis_rect is None else tuple(float(value) for value in analysis_rect),
        None if inversion_balance is None else tuple(float(value) for value in inversion_balance),
        bool(shadow_rolloff),
    )


class NikonBuildCache:
    """Keep a few exact table builds and share them between concurrent renders."""

    def __init__(self, capacity: int = 8):
        self.capacity = max(1, int(capacity))
        self.lock = threading.Lock()
        self.values = OrderedDict()

    def get_or_build(self, key: Hashable, build: Callable[[], object]):
        with self.lock:
            cached = self.values.get(key)
            if cached is not None:
                self.values.move_to_end(key)
                return cached, True
            value = build()
            self.values[key] = value
            while len(self.values) > self.capacity:
                self.values.popitem(last=False)
            return value, False
