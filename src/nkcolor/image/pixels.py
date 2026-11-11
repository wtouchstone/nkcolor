"""Exact conversions at image-processing boundaries."""

from __future__ import annotations

import numpy as np

from nkcolor.native_core import get_native_core


_PYTHON_WORK_BYTES = 16 * 1024 * 1024


def rgb16_to_rgb8_python(image: np.ndarray) -> np.ndarray:
    """Convert RGB16 to RGB8 with the saved reference rounding rule."""
    source = np.asarray(image)
    if source.dtype != np.uint16 or source.ndim != 3 or source.shape[2] != 3:
        raise TypeError("source pixels must be an H by W by 3 uint16 image")
    output = np.empty(source.shape, dtype=np.uint8)
    row_bytes = max(1, source.shape[1] * source.shape[2] * np.dtype(np.uint32).itemsize)
    tile_rows = max(1, _PYTHON_WORK_BYTES // row_bytes)
    for row in range(0, source.shape[0], tile_rows):
        stop = min(source.shape[0], row + tile_rows)
        output[row:stop] = (
            (source[row:stop].astype(np.uint32) + 128) // 257
        ).astype(np.uint8)
    return output


def rgb16_to_rgb8(image: np.ndarray) -> np.ndarray:
    """Convert RGB16 to RGB8 with the selected exact backend."""
    source = np.asarray(image)
    if source.dtype != np.uint16 or source.ndim != 3 or source.shape[2] != 3:
        raise TypeError("source pixels must be an H by W by 3 uint16 image")
    native = get_native_core("rgb16_to_rgb8")
    if native is not None:
        return native.optimized_rgb16_to_rgb8(source)
    return rgb16_to_rgb8_python(source)
