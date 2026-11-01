"""Portable processing boundary for Nikon digital enhancement.

Nikon uses two processors here. The first processor contains GEM, ROC,
Local Color, and histogram leveling. The second processor performs DEE.
The DEE shadow, highlight, and threshold controls are three parameters of
that one processor.

Each processor has a separate whole-image analysis result. Pixel work uses
bounded row blocks and keeps 16-bit RGB between processors.

The stage applies a processor only when its output matches Nikon's original
`DRAGNKL1.dll`. `nkcolor/tools/enhancement_ab.py` measures the match and
`tests/test_enhancement_ab.py` pins it. A processor that has not passed stays
out of `VERIFIED_PROCESSORS`: its saved setting is kept, but the stage leaves
every pixel unchanged and the Web UI keeps its control unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from . import gem, roc
from . import dee as dee_processor
from .dee import DeeSettings

PROCESSOR_ORDER = ("roc_gem", "dee")

#: Controls whose pixels match DRAGNKL1.dll in the A/B test. Add a name only
#: when `tests/test_enhancement_ab.py` passes for it. DEE matches exactly
#: (76 of 76 cases, largest error 0; `diagnostics/enhancement-ab/`).
VERIFIED_PROCESSORS: frozenset = frozenset({"dee"})


class EnhancementNotImplemented(ValueError):
    """Compatibility error retained for saved clients from the blocked stage."""

    def __init__(self, names: Tuple[str, ...]):
        self.names = tuple(names)
        super().__init__(
            f"{', '.join(self.names)} cannot run yet: "
            "the Nikon pixel operation has not been measured and implemented"
        )


@dataclass(frozen=True)
class EnhancementSettings:
    """Controls for Nikon's combined ROC/GEM processor and DEE processor."""

    gem: int = 0
    roc: int = 0
    dee: DeeSettings = DeeSettings()

    @classmethod
    def from_mapping(cls, data: Optional[Mapping[str, object]]) -> "EnhancementSettings":
        """Read current settings and the discarded five-stage saved shape."""
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ValueError("the enhancement settings must be an object")

        raw_dee = data.get("dee")
        if raw_dee is None:
            shadow = data.get("dee_shadows", 0)
            highlight = data.get("dee_highlights", 0)
            threshold = data.get("dee_threshold", 0)
            raw_dee = {
                "enabled": any(int(value) != 0 for value in (shadow, highlight, threshold)),
                "shadow": shadow,
                "highlight": highlight,
                "threshold": threshold,
            }
        return cls(
            gem=gem.validate(data.get("gem", 0)),
            roc=roc.validate(data.get("roc", 0)),
            dee=DeeSettings.from_mapping(raw_dee),
        )

    def to_mapping(self) -> Dict[str, object]:
        return {
            "gem": int(self.gem),
            "roc": int(self.roc),
            "dee": self.dee.to_mapping(),
        }

    def applied(self) -> "EnhancementSettings":
        """Return the settings that the stage applies to pixels.

        A control outside `VERIFIED_PROCESSORS` does not match Nikon's DLL.
        Its saved value stays in this object, but it applies as off.
        """
        return EnhancementSettings(
            gem=self.gem if "gem" in VERIFIED_PROCESSORS else 0,
            roc=self.roc if "roc" in VERIFIED_PROCESSORS else 0,
            dee=self.dee if "dee" in VERIFIED_PROCESSORS else DeeSettings(),
        )

    def requested_names(self) -> Tuple[str, ...]:
        """Return the controls that the saved setting turns on."""
        names = []
        if self.gem:
            names.append("Digital GEM")
        if self.roc:
            names.append("Digital ROC")
        if self.dee.enabled:
            names.append("Digital DEE")
        return tuple(names)

    @property
    def is_identity(self) -> bool:
        applied = self.applied()
        return applied.gem == 0 and applied.roc == 0 and not applied.dee.enabled

    def active_names(self) -> Tuple[str, ...]:
        """Return the controls that change pixels in this render."""
        return self.applied().requested_names()

    def drag_names(self) -> Tuple[str, ...]:
        return tuple(name for name in self.active_names() if name != "Digital DEE")

    def cache_key(self) -> tuple:
        return int(self.gem), int(self.roc), self.dee.cache_key()

    def require_implemented(self) -> None:
        return None

    def require_drag_implemented(self) -> None:
        return None

    def require_dee_implemented(self) -> None:
        return None


@dataclass(frozen=True)
class DragAnalysis:
    """Whole-image results for the combined GEM and ROC processor."""

    gem: Optional[gem.GemAnalysis] = None
    roc: Optional[roc.RocAnalysis] = None


def analyze_drag(image: np.ndarray, settings: EnhancementSettings) -> DragAnalysis:
    """Measure all active work before a DRAG pixel pass starts."""
    settings = settings.applied()
    return DragAnalysis(
        gem=gem.analyze(image) if settings.gem else None,
        roc=roc.analyze(image) if settings.roc else None,
    )


def apply_drag(
    image: np.ndarray,
    settings: EnhancementSettings,
    *,
    analysis: Optional[DragAnalysis] = None,
    tile_rows: int = 128,
    in_place: bool = False,
) -> np.ndarray:
    """Apply GEM, then ROC, as one measured processor boundary."""
    settings = settings.applied()
    if not settings.gem and not settings.roc:
        return image
    measured = analysis or analyze_drag(image, settings)
    output = image if in_place and np.asarray(image).flags.writeable else np.asarray(image).copy()
    if settings.gem:
        output = gem.apply(
            output,
            settings.gem,
            analysis=measured.gem,
            tile_rows=tile_rows,
            in_place=True,
        )
    if settings.roc:
        output = roc.apply(
            output,
            settings.roc,
            analysis=measured.roc,
            tile_rows=tile_rows,
            in_place=True,
        )
    return output


def analyze_dee(image: np.ndarray, settings: EnhancementSettings) -> Optional[dee_processor.DeeAnalysis]:
    """Build DEE's full-image mask only when its processor is enabled."""
    settings = settings.applied()
    if not settings.dee.enabled:
        return None
    return dee_processor.analyze(image)


def apply_dee(
    image: np.ndarray,
    settings: EnhancementSettings,
    *,
    analysis: Optional[dee_processor.DeeAnalysis] = None,
    tile_rows: int = 256,
    in_place: bool = False,
) -> np.ndarray:
    """Apply the one DEE processor after DRAG."""
    settings = settings.applied()
    if not settings.dee.enabled:
        return image
    return dee_processor.apply(
        image,
        settings.dee,
        analysis=analysis,
        tile_rows=tile_rows,
        in_place=in_place,
    )


def apply_enhancement(
    image: np.ndarray,
    settings: EnhancementSettings,
    *,
    tile_rows: int = 128,
    in_place: bool = False,
) -> np.ndarray:
    """Apply the two processors in Nikon's measured order."""
    if settings.is_identity:
        return image
    pixels = np.asarray(image)
    output = pixels if in_place and pixels.flags.writeable else pixels.copy()
    output = apply_drag(
        output,
        settings,
        tile_rows=tile_rows,
        in_place=True,
    )
    return apply_dee(
        output,
        settings,
        tile_rows=tile_rows,
        in_place=True,
    )


__all__ = [
    "PROCESSOR_ORDER",
    "VERIFIED_PROCESSORS",
    "DragAnalysis",
    "EnhancementNotImplemented",
    "EnhancementSettings",
    "analyze_dee",
    "analyze_drag",
    "apply_dee",
    "apply_drag",
    "apply_enhancement",
]
