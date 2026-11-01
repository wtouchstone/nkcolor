from pathlib import Path

import numpy as np
import pytest

from nkcolor.nikon.cml4 import NikonCML4


LS8000_STAGE1_SOURCE = Path(__file__).with_name(
    "fixtures-cml4-ls8000-stage1-source-u16le.bin"
)
LS8000_STAGE1_EXPECTED = Path(__file__).with_name(
    "fixtures-cml4-ls8000-stage1-expected-u16le.bin"
)


def test_native_cml4_matches_python_reference_byte_for_byte():
    cms = NikonCML4()
    if cms.native is None:
        pytest.skip("the native CMS library is not built")
    random = np.random.default_rng(20260907)
    pixels = random.integers(0, 65536, size=(257, 263, 3), dtype=np.uint16)

    expected = cms._apply_python(pixels)
    actual = cms.apply(pixels, workers=1)

    assert np.array_equal(actual, expected)


def test_ls8000_stage1_matches_every_captured_validation_value():
    cms = NikonCML4(profile="ls8000")
    source = np.fromfile(LS8000_STAGE1_SOURCE, dtype="<u2").reshape(-1, 3)
    expected = np.fromfile(LS8000_STAGE1_EXPECTED, dtype="<u2").reshape(-1, 3)

    assert np.array_equal(cms.stage1(source), expected)


def test_native_ls8000_cml4_matches_python_reference_byte_for_byte():
    cms = NikonCML4(profile="ls8000")
    if cms.native is None:
        pytest.skip("the native CMS library is not built")
    random = np.random.default_rng(20260910)
    pixels = random.integers(0, 65536, size=(257, 263, 3), dtype=np.uint16)

    expected = cms._apply_python(pixels)
    actual = cms.apply(pixels, workers=1)

    assert np.array_equal(actual, expected)
