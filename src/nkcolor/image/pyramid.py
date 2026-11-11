"""Exact block-average reductions for reusable image previews."""

from __future__ import annotations

from typing import Dict, Mapping

import numpy as np

from nkcolor.native_core import get_native_core


def _step_for_target(image: np.ndarray, target: int) -> int:
    height, width = image.shape[:2]
    return max(1, int(round(max(height, width) / float(target))))


def block_average_python(image: np.ndarray, target: int) -> np.ndarray:
    """Reduce an RGB image with the saved Python reference calculation."""
    height, width = image.shape[:2]
    step = _step_for_target(image, target)
    if step == 1:
        return image
    height = height // step * step
    width = width // step * step
    averaged = image[:height, :width].reshape(
        height // step, step, width // step, step, image.shape[2]
    ).mean((1, 3))
    return np.rint(averaged).astype(np.uint16)


def block_average(image: np.ndarray, target: int) -> np.ndarray:
    """Reduce an RGB image to approximately the requested longest side."""
    step = _step_for_target(image, target)
    if step == 1:
        return image
    native = get_native_core("preview_sizes")
    if native is not None:
        return native.block_average(image, step)
    return block_average_python(image, target)


def build_pyramid(
    image: np.ndarray, targets: Mapping[str, int]
) -> Dict[str, np.ndarray]:
    """Build named reductions directly from one source image."""
    return {name: block_average(image, target) for name, target in targets.items()}
