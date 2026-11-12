"""Settings and pixel work for Nikon's one Digital DEE processor.

The three user controls configure one processor. Nikon Scan converts them to
three DLL bytes (`dee_core.visible_to_bytes`): Shadows and Highlights become
`round(value * 2.55)` for SB and DH, and Threshold passes unchanged as GT.
`dee_core` holds the exact port of the DLL's processor. The server runs its
Rust port (``nkcolor.native_pixels``, step ``dee``), which gives the same
bytes; ``dee_core`` stays as the reference.

The stage receives the Nikon positive and returns the DLL's result before the
DLL's final complement. That keeps a neutral setting as the identity and lets
DEE lift dark areas of the positive, which is what its mask math does: it
divides each channel by a smoothed, compressed luminance.
"""

from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import Dict, Mapping, Optional

import numpy as np

from nkcolor import native_pixels
from nkcolor.native_core import get_native_core

from . import dee_core
from .dee_core import DeeStatistics as DeeAnalysis

SHADOW_MAX = 100
HIGHLIGHT_MAX = 100
THRESHOLD_MAX = 255


def _validate(value: object, maximum: int, name: str) -> int:
    try:
        level = operator.index(value)
    except TypeError:
        raise ValueError(f"the Digital DEE {name} setting must be an integer") from None
    if not 0 <= level <= maximum:
        raise ValueError(f"the Digital DEE {name} setting must be 0 through {maximum}")
    return int(level)


@dataclass(frozen=True)
class DeeSettings:
    enabled: bool = False
    shadow: int = 0
    highlight: int = 0
    threshold: int = 0

    @classmethod
    def from_mapping(cls, data: Optional[Mapping[str, object]]) -> "DeeSettings":
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ValueError("the Digital DEE settings must be an object")
        return cls(
            enabled=bool(data.get("enabled", False)),
            shadow=_validate(data.get("shadow", 0), SHADOW_MAX, "shadow"),
            highlight=_validate(data.get("highlight", 0), HIGHLIGHT_MAX, "highlight"),
            threshold=_validate(data.get("threshold", 0), THRESHOLD_MAX, "threshold"),
        )

    def to_mapping(self) -> Dict[str, object]:
        return {
            "enabled": bool(self.enabled),
            "shadow": int(self.shadow),
            "highlight": int(self.highlight),
            "threshold": int(self.threshold),
        }

    def cache_key(self) -> tuple:
        return (
            bool(self.enabled),
            int(self.shadow),
            int(self.highlight),
            int(self.threshold),
        )


def _validate_image(image: np.ndarray) -> np.ndarray:
    pixels = np.asarray(image)
    if pixels.dtype != np.uint16 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise TypeError("Digital DEE needs an H by W by 3 uint16 image")
    return pixels


def dll_bytes(settings: DeeSettings):
    """Return the (SB, GT, DH) bytes that Nikon Scan sends for these controls."""
    return dee_core.visible_to_bytes(settings.shadow, settings.highlight, settings.threshold)


def analyze(image: np.ndarray) -> DeeAnalysis:
    """Run DEE's settings-independent statistics pass over the full image."""
    pixels = _validate_image(image)
    native = get_native_core(native_pixels.DEE)
    if native is not None:
        return native_pixels.dee_analyze(native, pixels)
    return dee_core.analyze(pixels)


def apply(
    image: np.ndarray,
    settings: DeeSettings,
    *,
    analysis: Optional[DeeAnalysis] = None,
    tile_rows: int = 256,
    in_place: bool = False,
) -> np.ndarray:
    """Apply DEE exactly as `DRAGNKL1.dll` does, in positive sense."""
    pixels = _validate_image(image)
    if not settings.enabled:
        return pixels
    if analysis is not None and tuple(analysis.source_shape) != tuple(pixels.shape[:2]):
        raise ValueError("the Digital DEE analysis belongs to a different image shape")
    sb, gt, dh = dll_bytes(settings)
    native = get_native_core(native_pixels.DEE)
    if native is not None:
        stats = analysis if analysis is not None else native_pixels.dee_analyze(native, pixels)
        result = native_pixels.dee_apply(native, pixels, stats, dee_core._sb_stored(sb), gt, dh)
    else:
        result = dee_core.apply_positive(pixels, sb, gt, dh, stats=analysis, tile_rows=tile_rows)
    if in_place and pixels.flags.writeable:
        pixels[...] = result
        return pixels
    return result


__all__ = [
    "DeeAnalysis",
    "DeeSettings",
    "HIGHLIGHT_MAX",
    "dll_bytes",
    "SHADOW_MAX",
    "THRESHOLD_MAX",
    "analyze",
    "apply",
]
