"""The existing custom clipped-highlight recovery, kept separate from DEE.

This recovery is not Nikon Digital DEE. It keeps black fixed, rejects small
dust and thin scratches from the white point, and limits the automatic range
extension. The Web UI keeps its `Not exact` label. The functions moved here
unchanged from `nikon/edit.py`; their pixels are identical.

The server runs the Rust port (``nkcolor.native_pixels``, step
``highlight_recovery``, same bytes); this Python is the reference.
"""

from __future__ import annotations

import numpy as np

from nkcolor import native_pixels
from nkcolor.native_core import get_native_core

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
    return headroom_from_samples(stable_highlight_samples(values))


def headroom_from_samples(samples: np.ndarray) -> float:
    """The white point from stable samples: their 99.95th percentile, kept
    between 1 and ``MAX_HIGHLIGHT_HEADROOM`` of full scale."""
    native = get_native_core(native_pixels.HIGHLIGHT_RECOVERY)
    if native is not None:
        white = native_pixels.percentile(native, samples, HIGHLIGHT_WHITE_PERCENTILE)
    else:
        white = float(np.percentile(samples, HIGHLIGHT_WHITE_PERCENTILE))
    return min(MAX_HIGHLIGHT_HEADROOM, max(1.0, white / FS16))


def _extended_values(codes: np.ndarray, extended_tables: np.ndarray) -> np.ndarray:
    return np.stack(
        [extended_tables[channel, codes[..., channel]] for channel in range(3)],
        axis=-1,
    )


def code_samples(codes: np.ndarray, extended_tables: np.ndarray) -> np.ndarray:
    """``stable_highlight_samples`` of the brightest channel of corrected
    codes rendered through the extended tables."""
    native = get_native_core(native_pixels.HIGHLIGHT_RECOVERY)
    if native is not None:
        return native_pixels.highlight_samples(native, codes, extended_tables)
    return stable_highlight_samples(np.max(_extended_values(codes, extended_tables), axis=2))


def codes_headroom(codes: np.ndarray, extended_tables: np.ndarray) -> float:
    """``robust_highlight_headroom`` of corrected codes."""
    return headroom_from_samples(code_samples(codes, extended_tables))


def recover(codes: np.ndarray, extended_tables: np.ndarray, headroom: float) -> np.ndarray:
    """Render corrected codes through the extended tables, scaled by the
    white point: ``rint(clip(value / headroom, 0, 65535))``."""
    native = get_native_core(native_pixels.HIGHLIGHT_RECOVERY)
    if native is not None:
        return native_pixels.highlight_render(native, codes, extended_tables, headroom)
    values = _extended_values(codes, extended_tables)
    return np.rint(np.clip(values / float(headroom), 0.0, FS16)).astype(np.uint16)


__all__ = [
    "code_samples",
    "codes_headroom",
    "headroom_from_samples",
    "recover",
    "HIGHLIGHT_BLOCK_SIZE",
    "HIGHLIGHT_WHITE_PERCENTILE",
    "MAX_HIGHLIGHT_HEADROOM",
    "robust_highlight_headroom",
    "stable_highlight_samples",
]
