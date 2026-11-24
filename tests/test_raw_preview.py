"""The stored scan at the editor size, kept by a full read (user report,
2026-11-23: the Raw negative took 40-48 s on the Windows server because it
read the whole scan file again)."""

from pathlib import Path

import numpy as np
import pytest
import tifffile

from nkcolor import native_codecs
from nkcolor.nikon.edit import NikonEditSession

CAPTURE = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"


@pytest.mark.skipif(not CAPTURE.exists(), reason="the complete capture is not present")
def test_a_full_read_with_a_raw_transform_keeps_the_stored_scan_at_the_editor_size():
    probe = NikonEditSession(CAPTURE)
    sources = {name: probe.sources[name] for name in ("draft", "display", "editor")}
    calls = []

    def transform(rgb):
        calls.append(rgb.shape)
        return np.ascontiguousarray(rgb) // 2

    session = NikonEditSession(CAPTURE, preview_sources=sources, raw_transform=transform)
    assert session.raw_preview() is None, "nothing read yet"
    session.full_source
    assert calls, "the full read ran the transform"
    kept = session.raw_preview()
    height, width = sources["editor"].shape[:2]
    assert kept is not None and kept.shape == (height, width, 3)
    stored = np.asarray(tifffile.imread(session._full_source_path))[..., :3]
    expected = native_codecs.resize_area(np.ascontiguousarray(stored), (width, height))
    # The stored values, before the transform halves them
    assert np.array_equal(kept, expected)


@pytest.mark.skipif(not CAPTURE.exists(), reason="the complete capture is not present")
def test_no_raw_transform_keeps_nothing():
    probe = NikonEditSession(CAPTURE)
    sources = {name: probe.sources[name] for name in ("draft", "display", "editor")}
    session = NikonEditSession(CAPTURE, preview_sources=sources)
    session.full_source
    assert session.raw_preview() is None
