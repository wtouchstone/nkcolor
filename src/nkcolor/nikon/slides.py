"""Nikon's slide (positive and Kodachrome) tables, CMS off (2026-11-13).

User request, 2026-11-13: rebuild Nikon's slide processing. The scanner
module builds one 65,536-entry table per channel for each slide scan, and the
host applies it to the raw scan. ``docs/research/36-slide-processing.md`` has
the evidence; the addresses below are from it.

* Film mode ``0x10`` is Positive and ``0x80`` is Kodachrome: each module sets
  ``0x80`` when its capability ``0x800c``, named "Kodachrome", is on
  (``LS5000.md3:0x1005dba1``).
* LS-50 and LS-5000 (``LS5000.md3:0x10049320``) and LS-9000: a black level
  ``n`` is taken off red, and each channel gets a power.
* LS-8000 and LS-4000: no black. Positive keeps the scan; Kodachrome gets a
  power per channel.

``P(t, g) = floor((t / 65535) ** (1 / g) * 65535 + 0.5)``; the modules'
x87 code gives the same tables as this double-precision formula, entry for
entry. ``g`` is the double the module passes, kept here bit for bit.

This module is the Python reference. The server runs ``slide_tables`` in
Rust (``native/src/slides.rs``).
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Mapping, Optional, Tuple

import numpy as np

from nkcolor.native_core import get_native_core, register_step

POSITIVE = "positive"
KODACHROME = "kodachrome"
FILMS = (POSITIVE, KODACHROME)

SLIDE_TABLES = register_step("slide_tables", "Builds Nikon's slide tables.").name


def _double(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


@dataclass(frozen=True)
class SlideFamily:
    """One scanner module's slide tables."""

    name: str
    #: The family number that the Rust code takes
    native_id: int
    #: The doubles ``g`` per channel (red, green, blue); None leaves the
    #: channel as scanned
    positive: Tuple[Optional[float], Optional[float], Optional[float]]
    kodachrome: Tuple[Optional[float], Optional[float], Optional[float]]
    #: Whether the module takes a black level off red
    red_black: bool
    #: LS-5000 Kodachrome takes the black off after the power; every other
    #: mode takes it off before
    kodachrome_black_after_power: bool


ONE = _double(0x3FF0000000000000)

# LS5000.md3: Positive 0x100496d7, 0x100496fc; Kodachrome 0x1004956d,
# green and blue after it
SMALL_SCANNER_SLIDES = SlideFamily(
    name="LS-50/LS-5000",
    native_id=0,
    positive=(_double(0x3FF07EAE2E262E12), None, _double(0x3FEF5F5F5BB029FF)),
    kodachrome=(_double(0x3FF3831F36D1F932), _double(0x3FF0AAAAA8E0896D), None),
    red_black=True,
    kodachrome_black_after_power=True,
)
# LS9000.md3:0x1005009f-0x100500de, 0x1005022f-0x1005026e
LS9000_SLIDES = SlideFamily(
    name="LS-9000",
    native_id=1,
    positive=(_double(0x3FF0295FAD39B482), None, _double(0x3FEF1165E3B49AD2)),
    kodachrome=(_double(0x3FF1FA3F4666EC9E), _double(0x3FF0295FAD39B482), None),
    red_black=True,
    kodachrome_black_after_power=False,
)
# LS8000.md3:0x10045c16-0x10045c89, LS4000.md3:0x1003f913-0x1003f986
LS8000_SLIDES = SlideFamily(
    name="LS-4000/LS-8000",
    native_id=2,
    positive=(None, None, None),
    kodachrome=(
        _double(0x3FF30C30C2EB7788),
        _double(0x3FF07EAE30D55FEE),
        _double(0x3FEC924923099A5E),
    ),
    red_black=False,
    kodachrome_black_after_power=False,
)
SLIDE_FAMILIES = (SMALL_SCANNER_SLIDES, LS9000_SLIDES, LS8000_SLIDES)

_ALIASES = (
    (("LS50", "LS5000", "COOLSCANVED", "SUPERCOOLSCAN5000ED"), SMALL_SCANNER_SLIDES),
    (("LS9000", "SUPERCOOLSCAN9000ED"), LS9000_SLIDES),
    (("LS8000", "SUPERCOOLSCAN8000ED", "LS4000", "LS40", "COOLSCANIVED", "SUPERCOOLSCAN4000ED"), LS8000_SLIDES),
)


def slide_family(model: object) -> Optional[SlideFamily]:
    """The slide tables of a scanner model, or None for another scanner."""
    if model is None:
        return None
    compact = "".join(character for character in str(model).upper() if character.isalnum())
    # The longest alias wins, so "LS5000" is not read as "LS50"
    best = None
    for aliases, family in _ALIASES:
        for alias in aliases:
            if alias in compact and (best is None or len(alias) > best[0]):
                best = (len(alias), family)
    return None if best is None else best[1]


def _power_table(values: np.ndarray, g: Optional[float]) -> np.ndarray:
    if g is None:
        return values.astype(np.uint16)
    scaled = np.power(values.astype(np.float64) / 65535.0, 1.0 / g) * 65535.0 + 0.5
    return np.floor(scaled).astype(np.uint16)


def _slide_tables_python(family: SlideFamily, film: str, black: int) -> np.ndarray:
    gammas = family.positive if film == POSITIVE else family.kodachrome
    codes = np.arange(65536, dtype=np.int64)
    black = int(black) if family.red_black else 0
    tables = np.empty((3, 65536), dtype=np.uint16)
    for channel, g in enumerate(gammas):
        if channel == 0 and black:
            if film == KODACHROME and family.kodachrome_black_after_power:
                powered = _power_table(codes, g).astype(np.int64)
                tables[0] = np.maximum(powered - black, 0).astype(np.uint16)
            else:
                tables[0] = _power_table(np.maximum(codes - black, 0), g)
        else:
            tables[channel] = _power_table(codes, g)
    return tables


def slide_tables(family: SlideFamily, film: str, black: int = 0) -> np.ndarray:
    """Nikon's three slide tables (red, green, blue), 65,536 uint16 each.

    ``black`` is the red black level ``n``. The LS-8000 and LS-4000 take no
    black, so it has no effect there.
    """
    if film not in FILMS:
        raise ValueError(f"unsupported slide film: {film}")
    if not 0 <= int(black) <= 65535:
        raise ValueError("the slide black level must be from 0 through 65535")
    native = get_native_core(SLIDE_TABLES)
    if native is not None:
        return native.slide_tables(family.native_id, FILMS.index(film), int(black))
    return _slide_tables_python(family, film, int(black))


# The gamma 2.2 encode that ``LS5000.md3`` gives an 8-bit slide scan
# (``0x10049bce``, double ``0x400199999999999a``). Nikon's 16-bit slide file
# stays in linear light; the app shows and exports slides in this encode, as
# Nikon's own 8-bit slide file is (2026-11-13).
DISPLAY_GAMMA = _double(0x400199999999999A)


@dataclass(frozen=True)
class SlideCapture:
    """What one slide scan needs for Nikon's slide tables."""

    family: SlideFamily
    film: str
    #: The red black level ``n`` (LS-50, LS-5000 and LS-9000)
    black: int = 0

    def display_tables(self) -> np.ndarray:
        """Nikon's slide tables followed by the gamma 2.2 encode."""
        encode = _power_table(np.arange(65536, dtype=np.int64), DISPLAY_GAMMA)
        return encode[slide_tables(self.family, self.film, self.black)]


def command_film(command: object) -> Optional[str]:
    """The ``--film`` value of an nkscan command line, or None."""
    if not isinstance(command, (list, tuple)):
        return None
    for index, value in enumerate(command[:-1]):
        if value == "--film":
            return str(command[index + 1])
    return None


def capture_slide(manifest: Mapping[str, object], command: object = None) -> Optional[SlideCapture]:
    """The slide tables of one capture, or None when it is not a slide scan
    from a scanner with Nikon's slide tables.

    The film comes from ``scan.film`` in the manifest, or from the nkscan
    command line that the capture keeps (``evidence/command.json``).
    """
    scan = manifest.get("scan") if isinstance(manifest, Mapping) else None
    film = scan.get("film") if isinstance(scan, Mapping) else None
    if film is None:
        film = command_film(command)
    if film not in FILMS:
        return None
    scanner = manifest.get("scanner")
    family = slide_family(scanner.get("model") if isinstance(scanner, Mapping) else None)
    if family is None:
        return None
    return SlideCapture(family, str(film))


__all__ = (
    "DISPLAY_GAMMA",
    "FILMS",
    "KODACHROME",
    "LS8000_SLIDES",
    "LS9000_SLIDES",
    "POSITIVE",
    "SLIDE_FAMILIES",
    "SMALL_SCANNER_SLIDES",
    "SlideCapture",
    "SlideFamily",
    "capture_slide",
    "command_film",
    "slide_family",
    "slide_tables",
)
