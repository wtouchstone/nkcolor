"""Plain three-channel table lookup for Nikon's rendered tables."""

from __future__ import annotations

import numpy as np


def apply_rgb_tables_python(image: np.ndarray, tables: np.ndarray) -> np.ndarray:
    """Look up each channel of ``image`` in its own row of ``tables``."""
    return np.stack(
        [tables[channel, image[..., channel]] for channel in range(3)], axis=-1
    )
