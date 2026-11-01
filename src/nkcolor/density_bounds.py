"""Measured density limits for shared editing controls."""

from __future__ import annotations

from typing import Optional

import numpy as np


DENSITY_BOUNDS_METHOD = "base-relative-shared-density-percentiles-0.1-99.9-v3"
DENSITY_LOW_PERCENTILE = 0.1
DENSITY_HIGH_PERCENTILE = 99.9


def crop_normalized(source: np.ndarray, bounds) -> np.ndarray:
    """Crop an image with normalized left, top, right, and bottom bounds."""
    pixels = np.asarray(source)
    if pixels.ndim < 2:
        raise ValueError("the source must have height and width")
    left, top, right, bottom = (float(value) for value in bounds)
    height, width = pixels.shape[:2]
    x0 = max(0, min(width - 1, int(np.floor(left * width))))
    x1 = max(x0 + 1, min(width, int(np.ceil(right * width))))
    y0 = max(0, min(height - 1, int(np.floor(top * height))))
    y1 = max(y0 + 1, min(height, int(np.ceil(bottom * height))))
    return pixels[y0:y1, x0:x1]


def measured_density_bounds(
    source: np.ndarray,
    *,
    source_max: Optional[float] = None,
    exposures=None,
) -> np.ndarray:
    """Return per-channel density limits while rejecting sparse pixel defects."""
    pixels = np.asarray(source)[..., :3]
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("the source must be an H by W by 3 image")
    if not np.issubdtype(pixels.dtype, np.integer):
        raise TypeError("the source must contain integer pixels")
    if source_max is None:
        source_max = float(np.iinfo(pixels.dtype).max)
    if not np.isfinite(source_max) or source_max <= 0:
        raise ValueError("source_max must be positive and finite")

    low_code, high_code = np.percentile(
        pixels.reshape(-1, 3),
        (DENSITY_LOW_PERCENTILE, DENSITY_HIGH_PERCENTILE),
        axis=0,
    )
    low_code = np.maximum(low_code.astype(np.float64), 1.0)
    high_code = np.maximum(high_code.astype(np.float64), 1.0)
    exposure_density = np.zeros(3, dtype=np.float64)
    if exposures is not None:
        exposure_density = np.log10(
            np.maximum(np.asarray(exposures, dtype=np.float64).reshape(3), 1.0)
        )
    low = -np.log10(high_code / source_max) + exposure_density
    high = -np.log10(low_code / source_max) + exposure_density
    high = np.maximum(high, low + 1e-6)
    return np.column_stack((low, high)).astype(np.float32)


def shared_relative_density_bounds(
    source: np.ndarray,
    *,
    source_max: Optional[float] = None,
    reference=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return one base-relative density axis and its per-channel reference."""
    absolute = measured_density_bounds(source, source_max=source_max)
    if reference is None:
        reference_values = absolute[:, 0].astype(np.float64)
    else:
        reference_values = np.asarray(reference, dtype=np.float64).reshape(3)
        if not np.isfinite(reference_values).all():
            raise ValueError("the density reference must be finite")
    relative = absolute.astype(np.float64) - reference_values[:, None]
    low = float(np.min(relative[:, 0]))
    high = float(np.max(relative[:, 1]))
    high = max(high, low + 1e-6)
    bounds = np.tile(np.asarray((low, high), dtype=np.float32), (3, 1))
    return bounds, reference_values.astype(np.float32)
