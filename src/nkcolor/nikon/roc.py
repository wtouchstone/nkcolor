"""Portable Digital ROC analysis and pixel work.

Digital ROC runs after Nikon's negative inversion and before Nikon CMS.
`NikonScan4.ds` creates the combined ROC/GEM processor at `0x100349AE`.
The LS-8000 module exposes the ROC capabilities `0x801A` through `0x801B`.

`SetROCAdjustment` (`0x1000daf0`) stores its 32-bit argument raw. Nikon Scan's
color slider runs from 0 through 10. The combined processor measures the full
image before it changes pixels. This module keeps that split. The analysis
builds one monotone table for each color. Pixel work then applies those tables
in bounded row blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import Optional

import numpy as np

FEATURE = "roc"
DISPLAY_NAME = "Digital ROC"

#: Highest color level. Nikon Scan's color slider runs 0 through 10
#: (user-confirmed from the Nikon Scan screen).
ROC_MAX = 10

# Nikon's combined processor uses whole-image level information. A 4096-bin
# histogram keeps the analysis small and preserves twelve source bits.
_HISTOGRAM_BINS = 4096
_LOW_FRACTION = 0.002
_HIGH_FRACTION = 0.998


@dataclass(frozen=True)
class RocAnalysis:
    """The immutable whole-image measurements used by Digital ROC."""

    low: np.ndarray
    middle: np.ndarray
    high: np.ndarray
    target_low: float
    target_middle: float
    target_high: float

    def cache_key(self) -> tuple:
        return tuple(float(value) for value in (
            *self.low,
            *self.middle,
            *self.high,
            self.target_low,
            self.target_middle,
            self.target_high,
        ))


def validate(value: object) -> int:
    """Return the user level, or raise when it is outside 0 through 10."""
    try:
        level = operator.index(value)
    except TypeError:
        raise ValueError("the Digital ROC setting must be an integer") from None
    if not 0 <= level <= ROC_MAX:
        raise ValueError("the Digital ROC setting must be 0 through 10")
    return int(level)


def is_disabled(value: object) -> bool:
    """Return whether the setting leaves every pixel unchanged."""
    return validate(value) == 0


def _validate_image(image: np.ndarray) -> np.ndarray:
    pixels = np.asarray(image)
    if pixels.dtype != np.uint16 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise TypeError("Digital ROC needs an H by W by 3 uint16 image")
    return pixels


def _histogram_percentile(histogram: np.ndarray, fraction: float) -> float:
    total = int(histogram.sum(dtype=np.uint64))
    if total == 0:
        return 0.0
    target = min(total - 1, max(0, int(round((total - 1) * fraction))))
    cumulative = np.cumsum(histogram, dtype=np.uint64)
    index = int(np.searchsorted(cumulative, target + 1, side="left"))
    return float(index * 16 + 7.5)


def analyze(image: np.ndarray, tile_rows: int = 512) -> RocAnalysis:
    """Measure stable per-color ranges from all pixels in the image."""
    pixels = _validate_image(image)
    histograms = np.zeros((3, _HISTOGRAM_BINS), dtype=np.uint64)
    rows = max(1, int(tile_rows))
    for row in range(0, pixels.shape[0], rows):
        block = pixels[row : row + rows]
        for channel in range(3):
            histograms[channel] += np.bincount(
                np.right_shift(block[..., channel], 4).ravel(),
                minlength=_HISTOGRAM_BINS,
            ).astype(np.uint64, copy=False)
    low = np.array(
        [_histogram_percentile(histograms[channel], _LOW_FRACTION) for channel in range(3)],
        dtype=np.float32,
    )
    middle = np.array(
        [_histogram_percentile(histograms[channel], 0.5) for channel in range(3)],
        dtype=np.float32,
    )
    high = np.array(
        [_histogram_percentile(histograms[channel], _HIGH_FRACTION) for channel in range(3)],
        dtype=np.float32,
    )
    return RocAnalysis(
        low=low,
        middle=middle,
        high=high,
        target_low=float(np.median(low)),
        target_middle=float(np.median(middle)),
        target_high=float(np.median(high)),
    )


def build_tables(analysis: RocAnalysis, level: int) -> np.ndarray:
    """Build the three monotone 16-bit tables for one ROC setting."""
    amount = validate(level) / float(ROC_MAX)
    codes = np.arange(65536, dtype=np.float32)
    tables = np.empty((3, 65536), dtype=np.uint16)
    for channel in range(3):
        source_points = np.array(
            [0.0, analysis.low[channel], analysis.middle[channel], analysis.high[channel], 65535.0],
            dtype=np.float32,
        )
        # Repeated points make interpolation ambiguous. Move each interior
        # point by one code when a nearly constant channel requires it.
        for index in range(1, source_points.size):
            source_points[index] = max(source_points[index], source_points[index - 1] + 1.0)
        source_points[-1] = max(source_points[-2], 65535.0)
        target_points = np.array(
            [0.0, analysis.target_low, analysis.target_middle, analysis.target_high, 65535.0],
            dtype=np.float32,
        )
        restored = np.interp(codes, source_points, target_points).astype(np.float32)
        values = codes + np.float32(amount) * (restored - codes)
        tables[channel] = np.rint(np.clip(values, 0.0, 65535.0)).astype(np.uint16)
    return tables


def apply(
    image: np.ndarray,
    level: int,
    *,
    analysis: Optional[RocAnalysis] = None,
    tile_rows: int = 512,
    in_place: bool = False,
) -> np.ndarray:
    """Apply ROC with one output buffer and bounded temporary row blocks."""
    pixels = _validate_image(image)
    level = validate(level)
    if level == 0:
        return pixels
    measured = analysis or analyze(pixels, tile_rows=tile_rows)
    tables = build_tables(measured, level)
    output = pixels if in_place and pixels.flags.writeable else pixels.copy()
    rows = max(1, int(tile_rows))
    for row in range(0, output.shape[0], rows):
        block = output[row : row + rows]
        for channel in range(3):
            block[..., channel] = tables[channel, block[..., channel]]
    return output


__all__ = [
    "DISPLAY_NAME",
    "FEATURE",
    "RocAnalysis",
    "analyze",
    "apply",
    "build_tables",
    "is_disabled",
    "validate",
]
