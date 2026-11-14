"""Nikon Scan's Grayscale output (2026-11-13).

User request, 2026-11-13: "build the output for grayscale. that is useful
for smaller tiffs for bw instead of 3 channel waste". Nikon Scan makes gray
on the host from its RGB picture with ``(2 R + 5 G + B) >> 3``
(``StdFilters2.dll:0x1001ae91``, ``docs/research/37-grayscale-output.md``).
These tests check the Rust conversion and the gray PNG, JPEG and TIFF
writers against the Python references, byte for byte.
"""

from __future__ import annotations

import numpy as np
import pytest

from nkcolor import codecs_reference as reference
from nkcolor import native_codecs
from nkcolor.native_core import get_native_core

pytestmark = pytest.mark.skipif(get_native_core("gray") is None, reason="the native library is not loaded")


def _rgb(depth, shape=(41, 67, 3), seed=3):
    top = 255 if depth is np.uint8 else 65535
    return np.random.default_rng(seed).integers(0, top + 1, size=shape, dtype=np.int64).astype(depth)


@pytest.mark.parametrize("depth", [np.uint8, np.uint16])
def test_gray_is_nikons_integer_mix(depth):
    image = _rgb(depth)
    gray = native_codecs.gray_from_rgb(image)
    assert gray.dtype == depth and gray.shape == image.shape[:2]
    assert np.array_equal(gray, reference.gray_from_rgb(image))
    wide = image.astype(np.int64)
    assert np.array_equal(gray, (2 * wide[..., 0] + 5 * wide[..., 1] + wide[..., 2]) // 8)


def test_white_stays_white_and_black_stays_black():
    image = np.array([[[255, 255, 255], [0, 0, 0], [8, 0, 0]]], dtype=np.uint8)
    assert native_codecs.gray_from_rgb(image).tolist() == [[255, 0, 2]]


@pytest.mark.parametrize("level", [None, 0, 6, 9])
@pytest.mark.parametrize("depth", [np.uint8, np.uint16])
def test_gray_png_matches_opencv(depth, level):
    pytest.importorskip("cv2")
    gray = native_codecs.gray_from_rgb(_rgb(depth))
    assert native_codecs.encode_png(gray, level) == reference.encode_png(gray, level)


@pytest.mark.parametrize("shape", [(41, 67), (8, 8), (1, 1), (17, 300)])
@pytest.mark.parametrize("quality", [50, 92, 100])
def test_gray_jpeg_matches_imagecodecs(quality, shape):
    pytest.importorskip("imagecodecs")
    gray = native_codecs.gray_from_rgb(_rgb(np.uint8, shape + (3,)))
    assert native_codecs.encode_jpeg_export(gray, quality, "420") == reference.encode_jpeg_export(
        gray, quality, "420"
    )


@pytest.mark.parametrize("compression", ["none", "deflate", "lzw", "zstd"])
@pytest.mark.parametrize("depth", [np.uint8, np.uint16])
@pytest.mark.parametrize("icc", [False, True])
def test_gray_tiff_matches_tifffile(tmp_path, compression, depth, icc):
    tifffile = pytest.importorskip("tifffile")
    if compression in ("lzw", "zstd"):
        pytest.importorskip("imagecodecs")
    profile = (
        (__import__("nkcolor.nikon.profiles", fromlist=["x"]).NIKON_SRGB_PROFILE).read_bytes()
        if icc else None
    )
    gray = native_codecs.gray_from_rgb(_rgb(depth, (300, 1000, 3)))
    native_path, reference_path = tmp_path / "native.tif", tmp_path / "reference.tif"
    native_codecs.write_tiff(native_path, gray, compression, profile)
    # ``codecs/tiff.rs`` follows tifffile 2026.8.23; the 2023 tifffile lays
    # out a gray file's tags differently
    if int(tifffile.__version__.split(".")[0]) >= 2026:
        reference.write_tiff(reference_path, gray, compression, profile)
        assert native_path.read_bytes() == reference_path.read_bytes()
    with tifffile.TiffFile(native_path) as tif:
        page = tif.pages[0]
        assert page.samplesperpixel == 1 and page.photometric == 1
        assert np.array_equal(page.asarray(), gray)
