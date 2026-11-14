"""Nikon's slide tables, CMS off (2026-11-13).

The expected digests are the tables that the scanner modules' own helpers
built under emulation (``diagnostics/slide-processing/
emulate_positive_luts.py``, ``docs/research/36-slide-processing.md``). The
Rust tables and the Python reference must both give them exactly.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from nkcolor.native_core import get_native_core
from nkcolor.nikon import slides

NIKON = {
    ("ls5000", "positive", 0): "d96a1a25968b383af72cb95356f91376f3d5edc0e5e0808abbd3d60bcc4bca84",
    ("ls5000", "kodachrome", 0): "c183ea24e7f0d07659364e1108e54dc6f254d825685546e7246098db487de29c",
    ("ls5000", "positive", 200): "f6021ac612b3dc77769ccc8d1abd0894a4298d9213ffd49ae7593dd18d984636",
    ("ls5000", "kodachrome", 200): "fd393ed24a73b9a76d2f66801f0241e04d6b09134ec02991161c6dfcbceb0269",
    ("ls5000", "positive", 1000): "41d4da6d916e9be11d1ef08d1eca46d7aa17825c6154bb9c775299f8b1bb0828",
    ("ls5000", "kodachrome", 1000): "950203bb604497e006a0ea067c1fed3fb8e329802bb279127aa36ced028aa9fd",
    ("ls9000", "positive", 0): "e91bf551326fd1f801080405d9962bfebdf30ff505c0211783bfd6148eb81ad7",
    ("ls9000", "kodachrome", 0): "5eba60f29297a5685583f5326d70acd01e4e7fce90761e6c117c0e0003c55008",
    ("ls9000", "positive", 200): "4d6dae793be646fe962f2d9f0ad33d1aada4e1defcbccff9a9de348e342f2c9c",
    ("ls9000", "kodachrome", 200): "9ad7242f740d11dacfa03a9f25e4ecae25f3dc2d9299266d3baae20abbeec1be",
    ("ls9000", "positive", 1000): "827f27100ac50786d3d8d98fa69bfb6f9d17f78b476140b31a7cd438b3a57e4d",
    ("ls9000", "kodachrome", 1000): "caaaad1191af1f460e2394056cd0e6f7dd7b95f88cbadaee018ba81d5a365ed1",
    ("ls8000", "kodachrome", 0): "856a42ee6161cd122c30a1d34d289c41bc14a3f3e4385066fede303db6a2f2b5",
}
FAMILIES = {
    "ls5000": slides.SMALL_SCANNER_SLIDES,
    "ls9000": slides.LS9000_SLIDES,
    "ls8000": slides.LS8000_SLIDES,
}


def _digest(tables):
    return hashlib.sha256(np.ascontiguousarray(tables, dtype="<u2").tobytes()).hexdigest()


@pytest.mark.parametrize("key", sorted(NIKON))
def test_the_python_reference_gives_nikons_tables(key):
    family, film, black = key
    assert _digest(slides._slide_tables_python(FAMILIES[family], film, black)) == NIKON[key]


@pytest.mark.skipif(get_native_core("slide_tables") is None, reason="the native library is not loaded")
@pytest.mark.parametrize("key", sorted(NIKON))
def test_the_rust_tables_are_nikons_tables(key):
    family, film, black = key
    assert _digest(slides.slide_tables(FAMILIES[family], film, black)) == NIKON[key]


def test_the_ls8000_and_ls4000_take_no_black_and_keep_a_positive():
    tables = slides.slide_tables(slides.LS8000_SLIDES, "positive", 700)
    assert np.array_equal(tables, np.tile(np.arange(65536, dtype=np.uint16), (3, 1)))


@pytest.mark.parametrize(
    "model, family",
    [
        ("LS-50 ED", slides.SMALL_SCANNER_SLIDES),
        ("Super Coolscan 5000 ED", slides.SMALL_SCANNER_SLIDES),
        ("LS-9000 ED", slides.LS9000_SLIDES),
        ("LS-8000 ED", slides.LS8000_SLIDES),
        ("LS-4000 ED", slides.LS8000_SLIDES),
        ("LS-40 ED", slides.LS8000_SLIDES),
        ("Epson V850", None),
    ],
)
def test_each_scanner_finds_its_module(model, family):
    assert slides.slide_family(model) is family


def test_a_capture_names_its_slide_film_in_the_manifest_or_the_command():
    model = {"scanner": {"model": "LS-50 ED"}}
    from_command = slides.capture_slide(model, ["nkscan", "scan", "--film", "kodachrome"])
    assert from_command == slides.SlideCapture(slides.SMALL_SCANNER_SLIDES, "kodachrome")
    from_manifest = slides.capture_slide({**model, "scan": {"film": "positive"}})
    assert from_manifest.film == "positive"
    assert slides.capture_slide(model, ["nkscan", "scan", "--film", "negative"]) is None
    assert slides.capture_slide({"scanner": {"model": "Epson V850"}, "scan": {"film": "positive"}}) is None


def test_the_display_tables_add_nikons_8bit_slide_encode():
    """LS5000.md3:0x10049bce gives an 8-bit slide P(t, 2.2); the app shows
    every slide in that encode."""
    capture = slides.SlideCapture(slides.SMALL_SCANNER_SLIDES, "positive")
    shown = capture.display_tables()
    tables = slides.slide_tables(slides.SMALL_SCANNER_SLIDES, "positive")
    codes = np.arange(65536, dtype=np.float64)
    encode = np.floor((codes / 65535.0) ** (1 / 2.2) * 65535.0 + 0.5).astype(np.uint16)
    assert np.array_equal(shown, encode[tables])
