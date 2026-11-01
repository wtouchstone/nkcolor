"""Measured setter data for Digital ROC, GEM, and DEE calibration.

The calibration tool (`nkcolor/tools/capture_digital_enhancement.py`) writes
measured Nikon input and output pairs here. Those pairs validate a future
independent implementation. The runtime does not use them as image data.

The setter transfer functions are already measured. They come from emulated
execution of `DRAGNKL1.dll` (`nikonscan4/re/drag_emu.py`, results in
`calib/drag-setter-curves.json`). The shipped copy is `setter-curves.json`
next to this file. See `docs/research/23-drag-roc-gem-dee-interface.md`.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "assets" / "nikon" / "enhancement"
SETTER_CURVES_PATH = REFERENCE_DIR / "setter-curves.json"

#: Highest level the masked setters accept. `SetGrainResidue` (`0x1000db00`),
#: `SetREV_SB_Adjustment` (`0x1000db90`), `SetREV_GT_Adjustment`
#: (`0x1000dbc0`), and `SetREV_DH_Adjustment` (`0x1000dbe0`) each keep only
#: the low byte of their argument. `SetROCAdjustment` (`0x1000daf0`) stores
#: its argument raw, so ROC carries no measured upper limit.
MASKED_SETTER_MAX = 255


@lru_cache(maxsize=1)
def setter_curves() -> dict:
    """Return the measured DRAG setter transfer tables."""
    with open(SETTER_CURVES_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def sb_curve() -> list:
    """Return the measured `SetREV_SB_Adjustment` output for levels 0-255."""
    return list(setter_curves()["sb_0_255"])


def gt_curve() -> list:
    """Return the measured `SetREV_GT_Adjustment` output for levels 0-255."""
    return list(setter_curves()["gt_0_255"])


def _masked(level: int) -> int:
    """Keep the low byte, as the masked setters do (`and eax, 0xff`)."""
    return int(level) & 0xFF


def roc_stored(level: int) -> int:
    """Return what `SetROCAdjustment` (`0x1000daf0`) stores: the raw level."""
    return int(level)


def gt_stored(level: int) -> float:
    """Return what `SetREV_GT_Adjustment` (`0x1000dbc0`) stores: level / 255."""
    return _masked(level) / 255.0


def sb_stored(level: int) -> float:
    """Return what `SetREV_SB_Adjustment` (`0x1000db90`) stores."""
    return float(sb_curve()[_masked(level)])


def dh_stored(level: int, mode: int) -> tuple:
    """Return the `(a, b)` pair `SetREV_DH_Adjustment` (`0x1000dbe0`) stores.

    `mode` is the core type word from `InitDRAGCore`. Record it during live
    capture. Do not guess it.
    """
    tables = setter_curves()["dh"]
    key = hex(int(mode))
    if key not in tables:
        raise ValueError(f"no measured DH table for core type {key}")
    entry = tables[key]
    index = _masked(level)
    return float(entry["a"][index]), float(entry["b"][index])


def grain_stored(level: int, mode: int) -> tuple:
    """Return the `(a, b)` pair `SetGrainResidue` (`0x1000db00`) stores.

    `mode` is the core type word from `InitDRAGCore`. Record it during live
    capture. Do not guess it.
    """
    tables = setter_curves()["grain"]
    key = hex(int(mode))
    if key not in tables:
        raise ValueError(f"no measured grain table for core type {key}")
    entry = tables[key]
    masked = _masked(level)
    if int(mode) == 0x12 and masked == 100:
        masked = 99
    return float(entry["a"][masked]), float(entry["b"][masked])


__all__ = [
    "MASKED_SETTER_MAX",
    "REFERENCE_DIR",
    "SETTER_CURVES_PATH",
    "dh_stored",
    "grain_stored",
    "gt_curve",
    "gt_stored",
    "roc_stored",
    "sb_curve",
    "sb_stored",
    "setter_curves",
]
