"""Find which frames of a roll were shot in tungsten light.

User direction (2026-10-29): the roll analysis detects tungsten frames from
their channel balance, and the grey scale is found from the other frames. A
tungsten-lit grey has less blue and more red than a daylight-lit grey at the
same green density, so one roll curve cannot neutralize both.

Method. Each frame's picture pixels are read as density above its reference
density. At each green density, the frame's median red-minus-green and
blue-minus-green are compared with the median of all frames at that density.
The median over densities gives the frame's red shift and blue shift.
Warmth is the red shift minus the blue shift. The frames are split in two
groups along warmth with the least spread inside each group. The warm group
is tungsten only when the two group means are at least ``MIN_SPLIT`` apart;
otherwise the roll has one light and every frame is daylight.

Inputs are pixels only. The method has no film type, stock, or metadata.

The Rust core (``native/src/roll.rs``) runs the same steps when the native
library is present (2026-11-03); this module is the reference and the
fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from .native_core import get_native_core


GROUPS = 20
#: Green density range: from this low percentile to this high percentile.
GREEN_PERCENTILES = (2.0, 98.0)
#: A frame's group counts when it holds this share of the frame's pixels.
MIN_GROUP_SHARE = 0.001
#: The smallest warmth difference, in density, between the two group means
#: that counts as two lights. On the Amsterdam roll it is 0.26.
MIN_SPLIT = 0.15


@dataclass(frozen=True)
class RollLight:
    """Each frame's channel balance and whether it is tungsten-lit."""

    red_shift: Tuple[float, ...]
    blue_shift: Tuple[float, ...]
    warmth: Tuple[float, ...]
    tungsten: Tuple[bool, ...]
    cut: float


def channel_shifts(densities: Sequence[np.ndarray]) -> np.ndarray:
    """Each frame's red and blue shift from the roll, one row per frame."""
    frames = [np.asarray(d, dtype=np.float64).reshape(-1, 3) for d in densities]
    if not frames or any(not len(d) for d in frames):
        raise ValueError("every frame needs picture pixels")
    green = np.concatenate([d[:, 1] for d in frames])
    edges = np.linspace(*np.percentile(green, GREEN_PERCENTILES), GROUPS + 1)
    medians = np.full((len(frames), GROUPS, 2), np.nan)
    for index, d in enumerate(frames):
        group = np.searchsorted(edges, d[:, 1]) - 1
        least = max(1, int(MIN_GROUP_SHARE * len(d)))
        for g in range(GROUPS):
            take = group == g
            if take.sum() >= least:
                rows = d[take]
                medians[index, g] = (
                    np.median(rows[:, 0] - rows[:, 1]), np.median(rows[:, 2] - rows[:, 1])
                )
    roll = np.nanmedian(medians, axis=0)
    difference = medians - roll
    shifts = np.zeros((len(frames), 2))
    for index in range(len(frames)):
        rows = difference[index][~np.isnan(difference[index]).any(axis=1)]
        if len(rows):
            shifts[index] = np.median(rows, axis=0)
    return shifts


def _native():
    native = get_native_core("roll_light")
    return native if native is not None and native.analysis else None


def detect(densities: Sequence[np.ndarray]) -> RollLight:
    """Split the roll's frames into tungsten-lit and daylight-lit."""
    native = _native()
    if native is not None:
        frames = [np.asarray(d, dtype=np.float64).reshape(-1, 3) for d in densities]
        if not frames or any(not len(d) for d in frames):
            raise ValueError("every frame needs picture pixels")
        shifts, tungsten, cut = native.roll_light(frames)
        warmth = shifts[:, 0] - shifts[:, 1]
        return RollLight(
            red_shift=tuple(float(v) for v in shifts[:, 0]),
            blue_shift=tuple(float(v) for v in shifts[:, 1]),
            warmth=tuple(float(v) for v in warmth),
            tungsten=tuple(bool(v) for v in tungsten),
            cut=cut,
        )
    return _detect_python(densities)


def _detect_python(densities: Sequence[np.ndarray]) -> RollLight:
    shifts = channel_shifts(densities)
    warmth = shifts[:, 0] - shifts[:, 1]
    tungsten = np.zeros(len(warmth), dtype=bool)
    cut = float("inf")
    order = np.sort(warmth)
    best = None
    for k in range(1, len(order)):
        low, high = order[:k], order[k:]
        cost = low.var() * len(low) + high.var() * len(high)
        if best is None or cost < best[0]:
            best = (cost, k)
    if best is not None:
        low, high = order[:best[1]], order[best[1]:]
        if high.mean() - low.mean() >= MIN_SPLIT:
            cut = float((low[-1] + high[0]) / 2)
            tungsten = warmth > cut
    return RollLight(
        red_shift=tuple(float(v) for v in shifts[:, 0]),
        blue_shift=tuple(float(v) for v in shifts[:, 1]),
        warmth=tuple(float(v) for v in warmth),
        tungsten=tuple(bool(v) for v in tungsten),
        cut=cut,
    )


__all__ = ["GROUPS", "MIN_SPLIT", "RollLight", "channel_shifts", "detect"]
