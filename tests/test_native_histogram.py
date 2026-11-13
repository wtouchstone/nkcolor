"""The editor histogram counts scan codes in the native core (2026-11-12).

User: "fix all of them" (the Windows profile, `diagnostics/perf-profile`):
the NumPy histogram was the slowest part of a frame switch. The native core
counts each 16-bit code; NumPy bins the 65536 code densities with those
counts as weights. The result must equal the Python reference exactly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nkcolor.native_core import get_native_core
from nkcolor.nikon import edit as edit_module
from nkcolor.nikon import process_correction as pc
from nkcolor.nikon import roll_negative as rn
from nkcolor.nikon.edit import NikonEditSession

CAPTURE = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"


@pytest.fixture(scope="module")
def native():
    core = get_native_core("histogram")
    if core is None:
        pytest.skip("the native core is not loaded")
    return core


def test_code_counts_match_bincount_on_views(native):
    rng = np.random.default_rng(3)
    image = rng.integers(0, 65536, (37, 53, 4), dtype=np.uint16)
    image[0, 0, :3] = [0, 65535, 65535]
    for view in (image[..., :3], np.ascontiguousarray(image[..., :3]), image[5:30, 7:41, :3], image[::2, ::3, :3]):
        counts = native.code_counts(view)
        for channel in range(3):
            expected = np.bincount(view[..., channel].ravel(), minlength=65536)
            assert np.array_equal(counts[channel], expected)


def _sessions():
    yield "plain", NikonEditSession(CAPTURE)
    base = np.array([0.42, 0.95, 1.0])
    correction = pc.ProcessCorrection(film_base=True, factors=(1.0, 1.0, 1.2))
    yield "film correction", NikonEditSession(CAPTURE, roll_conversion=rn.RollConversion(base=base, process=correction))


@pytest.mark.skipif(not CAPTURE.exists(), reason="the verification capture is not present")
def test_native_histogram_equals_the_python_reference(native, monkeypatch):
    for label, session in _sessions():
        cases = [
            {},
            {"density_bounds": [[-0.05, 1.9], [0.0, 2.2], [0.02, 2.4]]},
            {"density_bounds": [[0.3, 0.31], [0.0, 3.5], [-1.0, 0.0]], "crop_bounds": (0.1, 0.2, 0.8, 0.9)},
            {"bins": 7, "crop_bounds": (0.0, 0.0, 0.5, 1.0)},
        ]
        found = [session.histograms(**case) for case in cases]
        with monkeypatch.context() as patch:
            patch.setattr(edit_module, "get_native_core",
                          lambda step=None, _real=edit_module.get_native_core: None if step == "histogram" else _real(step))
            expected = [session.histograms(**case) for case in cases]
        assert found == expected, label
