"""The existing custom clipped-highlight recovery, kept separate from DEE.

This recovery is not Nikon Digital DEE. It keeps black fixed, rejects small
dust and thin scratches from the white point, and limits the automatic range
extension. The Web UI keeps its `Not exact` label. The functions moved here
unchanged from `nikon/edit.py`; their pixels are identical.
"""

from __future__ import annotations

import numpy as np

from .profiles import FS16

HIGHLIGHT_WHITE_PERCENTILE = 99.95
HIGHLIGHT_BLOCK_SIZE = 8
MAX_HIGHLIGHT_HEADROOM = 1.15


def stable_highlight_samples(values: np.ndarray) -> np.ndarray:
    """Keep bright image areas while rejecting small dust and thin scratches."""
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim == 2 and min(samples.shape) >= HIGHLIGHT_BLOCK_SIZE:
        height = samples.shape[0] // HIGHLIGHT_BLOCK_SIZE * HIGHLIGHT_BLOCK_SIZE
        width = samples.shape[1] // HIGHLIGHT_BLOCK_SIZE * HIGHLIGHT_BLOCK_SIZE
        samples = np.median(
            samples[:height, :width].reshape(
                height // HIGHLIGHT_BLOCK_SIZE,
                HIGHLIGHT_BLOCK_SIZE,
                width // HIGHLIGHT_BLOCK_SIZE,
                HIGHLIGHT_BLOCK_SIZE,
            ),
            axis=(1, 3),
        )
    return samples.reshape(-1)


def robust_highlight_headroom(values: np.ndarray) -> float:
    """Choose a stable white point without letting isolated dust set it."""
    white = float(np.percentile(stable_highlight_samples(values), HIGHLIGHT_WHITE_PERCENTILE))
    return min(MAX_HIGHLIGHT_HEADROOM, max(1.0, white / FS16))


__all__ = [
    "HIGHLIGHT_BLOCK_SIZE",
    "HIGHLIGHT_WHITE_PERCENTILE",
    "MAX_HIGHLIGHT_HEADROOM",
    "robust_highlight_headroom",
    "stable_highlight_samples",
]
