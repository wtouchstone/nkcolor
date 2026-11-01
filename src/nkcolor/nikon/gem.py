"""Portable Digital GEM analysis and pixel work.

Digital GEM runs after Nikon's negative inversion and before Nikon CMS.
`NikonScan4.ds` creates the combined ROC/GEM processor at `0x100349AE`.
The LS-8000 module exposes the GEM capabilities `0x801C` through `0x801D`.

Grain strength travels through `SetGrainResidue` (`0x1000db00`). The measured
Nikon kernel reaches eight pixels in each direction. This implementation uses
the same 17-by-17 support. It measures fine detail once for the full image and
then processes bounded row blocks. The block path modifies its input buffer so
a maximum-size frame does not need another full-frame working copy.
"""

from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import Optional

import numpy as np

FEATURE = "gem"
DISPLAY_NAME = "Digital GEM"

#: Highest grain level. Nikon Scan's grain slider runs 0 through 4
#: (user-confirmed from the Nikon Scan screen).
GEM_MAX = 4
KERNEL_RADIUS = 8


@dataclass(frozen=True)
class GemAnalysis:
    """The immutable fine-detail scale used by Digital GEM."""

    noise: np.ndarray

    def cache_key(self) -> tuple:
        return tuple(float(value) for value in self.noise)


def validate(value: object) -> int:
    """Return the user level, or raise when it is outside 0 through 4."""
    try:
        level = operator.index(value)
    except TypeError:
        raise ValueError("the Digital GEM setting must be an integer") from None
    if not 0 <= level <= GEM_MAX:
        raise ValueError("the Digital GEM setting must be 0 through 4")
    return int(level)


def is_disabled(value: object) -> bool:
    """Return whether the setting leaves every pixel unchanged."""
    return validate(value) == 0


def _validate_image(image: np.ndarray) -> np.ndarray:
    pixels = np.asarray(image)
    if pixels.dtype != np.uint16 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise TypeError("Digital GEM needs an H by W by 3 uint16 image")
    return pixels


def _sample_blocks(image: np.ndarray, block: int = 192, count: int = 4) -> np.ndarray:
    """Copy a small, repeatable set of full-resolution areas for analysis."""
    height, width = image.shape[:2]
    rows = np.linspace(0, max(0, height - block), min(count, max(1, height // block)), dtype=int)
    columns = np.linspace(0, max(0, width - block), min(count, max(1, width // block)), dtype=int)
    samples = [image[row : min(height, row + block), column : min(width, column + block)]
               for row in rows for column in columns]
    return np.concatenate([sample.reshape(-1, 3) for sample in samples], axis=0)


def analyze(image: np.ndarray) -> GemAnalysis:
    """Measure the fine-pixel variation without copying the complete image."""
    pixels = _validate_image(image)
    height, width = pixels.shape[:2]
    block = min(192, height, width)
    rows = np.linspace(0, max(0, height - block), min(4, max(1, height // max(1, block))), dtype=int)
    columns = np.linspace(0, max(0, width - block), min(4, max(1, width // max(1, block))), dtype=int)
    residuals = []
    for row in rows:
        for column in columns:
            sample = pixels[row : row + block, column : column + block].astype(np.int32)
            if sample.shape[0] < 3 or sample.shape[1] < 3:
                continue
            center = sample[1:-1, 1:-1]
            cross = (
                sample[:-2, 1:-1]
                + sample[2:, 1:-1]
                + sample[1:-1, :-2]
                + sample[1:-1, 2:]
            ) // 4
            residuals.append(np.abs(center - cross).reshape(-1, 3))
    if not residuals:
        noise = np.ones(3, dtype=np.float32)
    else:
        values = np.concatenate(residuals, axis=0)
        noise = np.median(values, axis=0).astype(np.float32)
        noise = np.maximum(noise, np.float32(1.0))
    return GemAnalysis(noise=noise)


def _box_mean(block: np.ndarray, radius: int) -> np.ndarray:
    """Return a reflected square mean with float32 bounded temporaries."""
    if radius <= 0:
        return block.astype(np.float32, copy=True)
    width = radius * 2 + 1
    source = np.pad(block.astype(np.float32), ((0, 0), (radius, radius), (0, 0)), mode="reflect")
    horizontal = np.zeros(block.shape, dtype=np.float32)
    for offset in range(width):
        horizontal += source[:, offset : offset + block.shape[1]]
    horizontal /= np.float32(width)
    source = np.pad(horizontal, ((radius, radius), (0, 0), (0, 0)), mode="reflect")
    result = np.zeros(block.shape, dtype=np.float32)
    for offset in range(width):
        result += source[offset : offset + block.shape[0]]
    result /= np.float32(width)
    return result


def apply(
    image: np.ndarray,
    level: int,
    *,
    analysis: Optional[GemAnalysis] = None,
    tile_rows: int = 128,
    in_place: bool = False,
) -> np.ndarray:
    """Reduce grain with the measured 17-by-17 reach and bounded memory."""
    pixels = _validate_image(image)
    level = validate(level)
    if level == 0:
        return pixels
    measured = analysis or analyze(pixels)
    output = pixels if in_place and pixels.flags.writeable else pixels.copy()
    amount = np.float32(level / float(GEM_MAX))
    threshold = np.maximum(measured.noise * np.float32(4.0), np.float32(64.0)).reshape(1, 1, 3)
    height = output.shape[0]
    rows = max(1, int(tile_rows))
    carry = None
    for row0 in range(0, height, rows):
        row1 = min(height, row0 + rows)
        source0 = max(0, row0 - KERNEL_RADIUS)
        source1 = min(height, row1 + KERNEL_RADIUS)
        if row0 and carry is not None:
            tail = output[row0:source1].copy()
            source = np.concatenate((carry, tail), axis=0)
            source0 = row0 - carry.shape[0]
        else:
            source = output[source0:source1].copy()
        next_carry = output[max(row0, row1 - KERNEL_RADIUS) : row1].copy()
        smooth = _box_mean(source, KERNEL_RADIUS)
        local0 = row0 - source0
        local1 = local0 + (row1 - row0)
        original = source[local0:local1].astype(np.float32, copy=False)
        mean = smooth[local0:local1]
        residual = original - mean
        grain_weight = np.exp(-np.square(residual / threshold)).astype(np.float32)
        filtered = original - amount * grain_weight * residual
        output[row0:row1] = np.rint(np.clip(filtered, 0.0, 65535.0)).astype(np.uint16)
        carry = next_carry
    return output


__all__ = [
    "DISPLAY_NAME",
    "FEATURE",
    "GEM_MAX",
    "KERNEL_RADIUS",
    "GemAnalysis",
    "analyze",
    "apply",
    "is_disabled",
    "validate",
]
