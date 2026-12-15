"""Not Nikon's: the LS-5000 black rules on an LS-8000 frame.

This is a feature, off by default. It changes Nikon's look, so it is phase-3
work (user request, 2026-11-10: "add that functionality for 8000 black").
Off, nothing in this module runs and the output is Nikon's exactly.

Nikon's LS-8000 module has no black clip on its fixed output table, so an
LS-8000 CMS-off render never goes below about 31/255. The LS-5000 module
clips the table (``toe_clip``). Two modes use the LS-5000 rules:

* ``CLIP``: the LS-5000 black clip on the LS-8000 fixed output table.
* ``CLIP_AND_MIX``: the clip, and the LS-5000 channel mix rule in Nikon's
  frame setup (``BuilderVariant.mix_uses_high_difference`` off). The LS-8000
  rule mixes 0.07 to 0.47 of each channel's high density into the range
  factor and lifts green and blue black. The mix rule is offered only with
  the clip: without the clip, black stays lifted.

The modes apply only to the LS-8000 profile. On every other profile they have
no effect. Evidence: ``diagnostics/ls8000-lifted-black/FINDINGS.md`` in the
workspace repository.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Mapping, Optional

import numpy as np

from . import builder
from .assets import DEFAULT_ASSET_CACHE, NikonAssetCache, NikonAssets
from .frame_context import NikonFrameContext
from .precalibration import PrecalibrationBuilder
from .profiles import LS8000_MONOCHROME_PIPELINE, LS8000_PIPELINE, ScannerPipeline

OFF = "off"
CLIP = "clip"
CLIP_AND_MIX = "clip-and-mix"
MODES = (OFF, CLIP, CLIP_AND_MIX)

#: The first table entry the clip keeps: 65535 * 10^-1.9 = 825 is black.
CLIP_FIRST_KEPT = 826
#: The first table entry after the rewritten range (0x1c81).
CLIP_END = 7297
#: The table value that the LS-8000 table holds at black (entry 825).
CLIP_BLACK_VALUE = 642.0
#: The slope constant at LS5000.md3:0x100bb8e0. The rounded 0.0992118683 is
#: off by one on some entries; keep the exact double.
CLIP_SLOPE = 0.09921186833565136


def toe_clip(fixed: np.ndarray) -> np.ndarray:
    """Return the LS-5000 module's black clip of a fixed output table.

    ``LS5000.md3:0x1001165e`` zeroes entries 0-825 (0x19d dwords) after
    Nikon's frame setup builds the table. The loop at
    ``0x10011669``-``0x100116b2`` then rewrites entries 826-7296
    (0x33a-0x1c80) as trunc((i - 825) * 0.09921186833565136 +
    (table[i] - 642)). The constants are at ``0x100bb8e0``, ``0x100bb8d8``
    and ``0x100bb8d0``. ``LS8000.md3`` has no such step: its frame setup goes
    from the table loop (``0x1001414f``) straight to the table lookups
    (``0x100141a2``). Applied to the LS-8000 table, this gives the LS-5000
    table word for word.
    """
    table = np.asarray(fixed)
    output = table.astype(np.float64)
    output[:CLIP_FIRST_KEPT] = 0.0
    index = np.arange(CLIP_FIRST_KEPT, CLIP_END, dtype=np.float64)
    output[CLIP_FIRST_KEPT:CLIP_END] = np.trunc(
        (index - (CLIP_FIRST_KEPT - 1)) * CLIP_SLOPE
        + (table[CLIP_FIRST_KEPT:CLIP_END].astype(np.float64) - CLIP_BLACK_VALUE)
    )
    return np.clip(output, 0, 65535).astype(np.uint16)


def applies(profile: Optional[ScannerPipeline]) -> bool:
    """Whether the modes change anything for this scanner profile."""
    return profile is not None and profile.name in (
        LS8000_PIPELINE.name,
        LS8000_MONOCHROME_PIPELINE.name,
    )


def mode_from_mapping(value: object) -> str:
    """Read ``{"clip": bool, "channel_mix": bool}`` as a mode.

    None or a missing clip is ``OFF``. The channel mix counts only with the
    clip. A mode name is accepted as well.
    """
    if value is None:
        return OFF
    if isinstance(value, str):
        if value not in MODES:
            raise ValueError(f"the LS-5000 black mode must be one of {', '.join(MODES)}")
        return value
    if not isinstance(value, Mapping):
        raise ValueError("the LS-5000 black setting must be an object")
    if value.get("clip") is not True:
        return OFF
    return CLIP_AND_MIX if value.get("channel_mix") is True else CLIP


def active_mode(profile: Optional[ScannerPipeline], mode: str) -> str:
    """The mode that runs for this profile: ``OFF`` where it does not apply."""
    if mode not in MODES:
        raise ValueError(f"unknown LS-5000 black mode: {mode}")
    return mode if applies(profile) else OFF


def _clipped_assets(profile: ScannerPipeline) -> NikonAssets:
    nikon = DEFAULT_ASSET_CACHE.get(profile)
    return NikonAssets(nikon.master, nikon.templates, toe_clip(nikon.fixed), nikon.gamma)


#: The LS-8000 assets with the clipped fixed output table, loaded once.
CLIPPED_ASSET_CACHE = NikonAssetCache(_clipped_assets)

#: Nikon's LS-8000 frame setup with the LS-5000 channel mix rule. Every other
#: flag, and the native analyzer, stay the LS-8000 ones.
LS5000_MIX_VARIANT = replace(
    builder.LS8000_BUILDER,
    name="LS-8000 with the LS-5000 channel mix rule",
    mix_uses_high_difference=builder.SMALL_SCANNER_BUILDER.mix_uses_high_difference,
)


@dataclass(frozen=True)
class _MixRulePipeline(ScannerPipeline):
    """A scanner profile whose frame setup uses the LS-5000 channel mix rule.

    ``ScannerPipeline.analyzer_exposure`` picks the LS-8000 meter exposure by
    the identity of its variant. This profile keeps Nikon's own profile's
    rule, so only the channel mix changes.
    """

    nikon: Optional[ScannerPipeline] = None

    def analyzer_exposure(self, startup, meter):
        return self.nikon.analyzer_exposure(startup, meter)


def _mix_rule_profile(profile: ScannerPipeline) -> ScannerPipeline:
    values = {field.name: getattr(profile, field.name) for field in fields(ScannerPipeline)}
    values["variant"] = LS5000_MIX_VARIANT
    return _MixRulePipeline(**values, nikon=profile)


def frame_context(context: NikonFrameContext, mode: str) -> NikonFrameContext:
    """``context`` for a builder that runs ``mode``.

    The captured Nikon tables and exposures are dropped: the tables of this
    mode differ from Nikon's by design, so the check against the capture does
    not apply.
    """
    if mode not in (CLIP, CLIP_AND_MIX):
        raise ValueError(f"no LS-5000 black context for mode {mode}")
    profile = context.profile if mode == CLIP else _mix_rule_profile(context.profile)
    return replace(
        context,
        key=(context.key, "ls5000-black", mode),
        profile=profile,
        captured_builder_digest=None,
        captured_tables=None,
        captured_final_exposures=None,
    )


def precalibration_builder(context: NikonFrameContext, mode: str) -> PrecalibrationBuilder:
    """A builder for ``context`` that runs ``mode`` (``CLIP`` or ``CLIP_AND_MIX``)."""
    return PrecalibrationBuilder(frame_context(context, mode), asset_cache=CLIPPED_ASSET_CACHE)


__all__ = [
    "CLIP",
    "CLIP_AND_MIX",
    "CLIPPED_ASSET_CACHE",
    "LS5000_MIX_VARIANT",
    "MODES",
    "OFF",
    "active_mode",
    "applies",
    "frame_context",
    "mode_from_mapping",
    "precalibration_builder",
    "toe_clip",
]
