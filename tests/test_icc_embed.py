"""Exported files carry a colour profile (2026-11-13).

User, 2026-11-13: "why the hell do exported files not have a color profile.
fix that". The native step adds Nikon's sRGB profile to the finished PNG,
JPEG and WebP file, and the TIFF writer adds it as tag 34675. These tests
check the native files against the Python reference, that the profile can
be read back whole, and that the pixels do not change.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np
import pytest

from nkcolor import codecs_reference as reference
from nkcolor import native_codecs
from nkcolor.native_core import get_native_core
from nkcolor.nikon.profiles import output_icc_profile

pytestmark = pytest.mark.skipif(get_native_core("png") is None, reason="the native library is not loaded")

ICC = output_icc_profile()


def _picture(depth=np.uint8, shape=(37, 53, 3)):
    rng = np.random.default_rng(7)
    top = 255 if depth is np.uint8 else 65535
    return rng.integers(0, top + 1, size=shape, dtype=np.int64).astype(depth)


def _png_chunks(data):
    at, chunks = 8, []
    while at < len(data):
        length = struct.unpack(">I", data[at : at + 4])[0]
        name = data[at + 4 : at + 8]
        body = data[at + 8 : at + 8 + length]
        crc = struct.unpack(">I", data[at + 8 + length : at + 12 + length])[0]
        assert crc == zlib.crc32(name + body)
        chunks.append((name, body))
        at += 12 + length
    return chunks


def test_the_profile_is_nikon_srgb():
    assert ICC[36:40] == b"acsp"
    assert ICC[12:16] == b"mntr" and ICC[16:20] == b"RGB "


@pytest.mark.parametrize("depth", [np.uint8, np.uint16])
def test_png_profile_follows_ihdr_and_reads_back(depth):
    image = _picture(depth)
    plain = native_codecs.encode_png(image, 6)
    tagged = native_codecs.embed_icc(plain, "png", ICC, image.shape[1], image.shape[0])
    assert tagged == reference.embed_icc(plain, "png", ICC, image.shape[1], image.shape[0])
    chunks = _png_chunks(tagged)
    assert [name for name, _ in chunks[:2]] == [b"IHDR", b"iCCP"]
    name, _, rest = chunks[1][1].partition(b"\0")
    assert name == b"ICC Profile" and rest[0] == 0
    assert zlib.decompress(rest[1:]) == ICC
    # The image chunks are the plain file's
    assert [c for c in chunks if c[0] != b"iCCP"] == _png_chunks(plain)


def test_jpeg_profile_is_an_app2_segment_after_jfif():
    import cv2

    image = _picture()
    plain = native_codecs.encode_jpeg_export(image, 92, "444")
    tagged = native_codecs.embed_icc(plain, "jpeg", ICC, image.shape[1], image.shape[0])
    assert tagged == reference.embed_icc(plain, "jpeg", ICC, image.shape[1], image.shape[0])
    at = 2
    if plain[2:4] == b"\xff\xe0":
        at += 2 + struct.unpack(">H", plain[4:6])[0]
    assert tagged[:at] == plain[:at]
    assert tagged[at : at + 2] == b"\xff\xe2"
    length = struct.unpack(">H", tagged[at + 2 : at + 4])[0]
    assert tagged[at + 4 : at + 16] == b"ICC_PROFILE\0"
    assert tagged[at + 16 : at + 18] == b"\x01\x01"
    assert tagged[at + 18 : at + 2 + length] == ICC
    decoded = cv2.imdecode(np.frombuffer(tagged, np.uint8), cv2.IMREAD_UNCHANGED)
    original = cv2.imdecode(np.frombuffer(plain, np.uint8), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(decoded, original)


@pytest.mark.parametrize("lossless", [False, True])
def test_webp_becomes_extended_with_the_profile(lossless):
    image = _picture()
    plain = native_codecs.encode_webp(image, 80, 4, lossless)
    tagged = native_codecs.embed_icc(plain, "webp", ICC, image.shape[1], image.shape[0])
    assert tagged == reference.embed_icc(plain, "webp", ICC, image.shape[1], image.shape[0])
    assert tagged[12:16] == b"VP8X" and tagged[20] & 0x20
    width = int.from_bytes(tagged[24:27], "little") + 1
    height = int.from_bytes(tagged[27:30], "little") + 1
    assert (width, height) == (image.shape[1], image.shape[0])
    assert tagged[30:34] == b"ICCP"
    size = struct.unpack("<I", tagged[34:38])[0]
    assert tagged[38 : 38 + size] == ICC
    assert struct.unpack("<I", tagged[4:8])[0] == len(tagged) - 8
    imagecodecs = pytest.importorskip("imagecodecs")
    assert np.array_equal(imagecodecs.webp_decode(tagged), imagecodecs.webp_decode(plain))


@pytest.mark.parametrize("compression", ["none", "deflate", "lzw", "zstd"])
@pytest.mark.parametrize("depth", [np.uint8, np.uint16])
def test_tiff_profile_is_tag_34675(tmp_path, compression, depth):
    tifffile = pytest.importorskip("tifffile")
    if compression in ("lzw", "zstd"):
        pytest.importorskip("imagecodecs")  # tifffile reads these through it
    image = _picture(depth)
    path = tmp_path / "export.tif"
    native_codecs.write_tiff(path, image, compression, ICC)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert bytes(page.tags[34675].value) == ICC
        assert np.array_equal(page.asarray(), image)
    expected = tmp_path / "reference.tif"
    reference.write_tiff(expected, image, compression, ICC)
    assert path.read_bytes() == expected.read_bytes()


def test_a_tiff_without_a_profile_is_unchanged(tmp_path):
    image = _picture()
    native_codecs.write_tiff(tmp_path / "a.tif", image, "deflate")
    reference.write_tiff(tmp_path / "b.tif", image, "deflate")
    assert (tmp_path / "a.tif").read_bytes() == (tmp_path / "b.tif").read_bytes()
