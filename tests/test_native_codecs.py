"""The native image codecs and reductions give the bytes of their Python
references (port step 4, 2026-11-11).

``nkcolor.native_codecs`` replaces OpenCV's area reduction, the JPEG, PNG,
TIFF and WebP writers of OpenCV, imagecodecs, tifffile and zlib, and
``cv2.imdecode``. Each test compares the native result with
``nkcolor.codecs_reference`` byte for byte: random pictures over many seeds,
odd and tiny sizes, every size ratio the server uses, and real LS-50 and
LS-8000 frames at every preview size the server makes.

OpenCV's area reduction gives other values on ARM than on x86-64: its ARM
build fuses a multiply and an add in scalar code. The native code does the
same on each architecture, so these tests pass on both.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from nkcolor import codecs_reference as reference
from nkcolor import native_codecs, native_core

cv2 = pytest.importorskip("cv2")

try:
    import imagecodecs
except ImportError:  # pragma: no cover - the workspace venv has no imagecodecs
    imagecodecs = None

needs_imagecodecs = pytest.mark.skipif(imagecodecs is None, reason="imagecodecs is not installed")

REPO = Path(__file__).resolve().parents[2]
LS50_FRAME = (REPO / "images/nikon-capture/ls50/vision3 500t xa berlin roll (low res)"
              / "Olympus XA Vision3 500T Berlin (006).tiff")
LS8000_FRAME = (REPO / "images/nikon-capture/ls8000/500t canon beach ls800"
                / "ETRSi Vision3 500T Cannon Beach(000).tiff")
FRAMES = [pytest.param(LS50_FRAME, id="ls50"), pytest.param(LS8000_FRAME, id="ls8000")]

#: The longest sides the server reduces to: the Edit preview setting (280 to
#: 2400), thumbnails (480), the pyramid sizes (280, 1000, 1800) and the crop
#: analysis picture (1800).
PREVIEW_SIDES = (280, 480, 640, 1000, 1200, 1500, 1800, 2000, 2400)


@pytest.fixture(scope="module")
def native():
    core = native_core.get_native_core(native_codecs.RESIZE)
    if core is None:
        pytest.skip("the test run selects the Python references")
    return core


def _picture(seed: int, shape, dtype, smooth: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    top = 255 if dtype == np.uint8 else 65535
    if not smooth:
        return rng.integers(0, top + 1, shape, dtype=dtype)
    height, width = shape[:2]
    coarse = rng.integers(0, top + 1, (height // 7 + 2, width // 7 + 2) + tuple(shape[2:]))
    grown = cv2.resize(coarse.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    grown = grown.reshape(shape)
    noise = rng.normal(0.0, top * 0.01, shape)
    return np.clip(grown + noise, 0, top).astype(dtype)


def _same(expected: np.ndarray, actual: np.ndarray) -> None:
    assert expected.shape == actual.shape
    assert expected.dtype == actual.dtype
    if not np.array_equal(expected, actual):
        difference = np.abs(expected.astype(np.int64) - actual.astype(np.int64))
        raise AssertionError(
            f"{int((difference > 0).sum())} samples differ, largest by {int(difference.max())}"
        )


# ---------------------------------------------------------------------------
# Area reduction


@pytest.mark.parametrize("seed", range(160))
def test_area_reduction_matches_opencv_on_random_pictures(native, seed):
    rng = np.random.default_rng(10_000 + seed)
    dtype = (np.uint8, np.uint16)[seed % 2]
    channels = int(rng.choice([1, 3, 3, 4]))
    height = int(rng.integers(2, 260))
    width = int(rng.integers(2, 260))
    shape = (height, width) if channels == 1 else (height, width, channels)
    image = _picture(seed, shape, dtype, smooth=seed % 3 != 0)
    mode = seed % 4
    if mode == 0:
        scale = float(rng.uniform(1.5 / min(height, width), 0.999))
        if round(width * scale) < 1 or round(height * scale) < 1:
            pytest.skip("the reduced picture would be empty")
        args = dict(fx=scale, fy=scale)
        expected = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    elif mode == 1:
        step = int(rng.integers(2, 9))
        scale = 1.0 / step
        if round(width * scale) < 1 or round(height * scale) < 1:
            pytest.skip("the reduced picture would be empty")
        args = dict(fx=scale, fy=scale)
        expected = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        size = (int(rng.integers(1, width + 1)), int(rng.integers(1, height + 1)))
        args = dict(size=size)
        expected = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    _same(expected, native_codecs.resize_area(image, **args))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (2, 2), (3, 5), (17, 4), (64, 63)])
def test_area_reduction_matches_opencv_on_tiny_and_odd_sizes(native, dtype, shape):
    image = _picture(sum(shape), shape + (3,), dtype, smooth=False)
    height, width = shape
    for size in {(1, 1), (max(1, width // 2), max(1, height // 2)), (width, height)}:
        expected = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        _same(expected, native_codecs.resize_area(image, size))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_area_reduction_matches_opencv_at_every_server_ratio(native, dtype):
    # Scan-sized pictures (LS-50 and LS-8000 proportions) reduced as the
    # server reduces them: by scale factor and by explicit size.
    for index, (height, width) in enumerate([(2592, 3888), (3946, 5782), (1795, 2700), (964, 1446)]):
        image = _picture(index, (height // 3, width // 3, 3), dtype, smooth=True)
        longest = max(image.shape[:2])
        for side in PREVIEW_SIDES + (256, 333, 1799):
            if side >= longest:
                continue
            scale = side / longest
            expected = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            _same(expected, native_codecs.resize_area(image, fx=scale, fy=scale))
            size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
            expected = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            _same(expected, native_codecs.resize_area(image, size))
    # The strip thumbnail: 16,384 pixels wide.
    strip = _picture(7, (40, 20_000, 3), np.uint8, smooth=True)
    size = (16384, max(1, round(strip.shape[0] * 16384.0 / strip.shape[1])))
    _same(cv2.resize(strip, size, interpolation=cv2.INTER_AREA), native_codecs.resize_area(strip, size))


def test_area_reduction_keeps_extreme_values(native):
    for dtype, top in ((np.uint8, 255), (np.uint16, 65535)):
        for value in (0, 1, top - 1, top):
            image = np.full((37, 53, 3), value, dtype=dtype)
            for fx in (0.5, 0.37, 1 / 3):
                expected = cv2.resize(image, None, fx=fx, fy=fx, interpolation=cv2.INTER_AREA)
                _same(expected, native_codecs.resize_area(image, fx=fx, fy=fx))


def test_area_reduction_python_reference_selects_opencv(native):
    image = _picture(3, (90, 70, 3), np.uint16, smooth=True)
    with native_core.python_reference_for_tests():
        assert native_core.step_implementation(native_codecs.RESIZE) == "python-test"
        reference_result = native_codecs.resize_area(image, fx=0.4, fy=0.4)
    _same(reference_result, native_codecs.resize_area(image, fx=0.4, fy=0.4))


def test_area_reduction_refuses_what_it_cannot_do(native):
    with pytest.raises(TypeError):
        native_codecs.resize_area(np.zeros((4, 4, 3), np.float32), fx=0.5, fy=0.5)
    with pytest.raises(ValueError):
        native_codecs.resize_area(np.zeros((4, 4, 3), np.uint8), (8, 8))
    with pytest.raises(ValueError):
        native_codecs.resize_area(np.zeros((4, 4, 5), np.uint8), fx=0.5, fy=0.5)


@pytest.mark.parametrize("seed", range(24))
def test_block_average_matches_numpy(native, seed):
    rng = np.random.default_rng(seed)
    height = int(rng.integers(1, 300))
    width = int(rng.integers(1, 300))
    channels = int(rng.choice([1, 3, 4]))
    shape = (height, width) if channels == 1 else (height, width, channels)
    image = rng.integers(0, 65536, shape, dtype=np.uint16)
    for step in range(1, min(height, width, 12) + 1):
        _same(reference.block_average(image, step), native_codecs.block_average(image, step))


# ---------------------------------------------------------------------------
# JPEG


@pytest.mark.parametrize("seed", range(60))
def test_preview_jpeg_matches_opencv(native, seed):
    rng = np.random.default_rng(seed)
    image = _picture(seed, (int(rng.integers(1, 120)), int(rng.integers(1, 120)), 3), np.uint8,
                     smooth=seed % 3 != 0)
    for quality in (86, 92, int(rng.integers(0, 101))):
        assert native_codecs.encode_jpeg(image, quality) == reference.encode_jpeg(image, quality)


@needs_imagecodecs
def test_preview_jpeg_matches_the_large_picture_path(native):
    # Pictures of 128 MB and more went through imagecodecs; the bytes are
    # the same as OpenCV's.
    image = _picture(5, (61, 77, 3), np.uint8, smooth=True)
    for quality in (1, 50, 86, 92, 100):
        large = bytes(imagecodecs.jpeg8_encode(image, level=quality, colorspace="RGB",
                                               outcolorspace="YCbCr"))
        assert native_codecs.encode_jpeg(image, quality) == large


@needs_imagecodecs
@pytest.mark.parametrize("chroma", ["444", "422"])
@pytest.mark.parametrize("seed", range(20))
def test_preview_jpeg_with_more_colour_detail_matches_imagecodecs(native, seed, chroma):
    # Full detail previews: 4:4:4 with the standard tables (2026-11-11)
    rng = np.random.default_rng(200 + seed)
    image = _picture(seed, (int(rng.integers(1, 150)), int(rng.integers(1, 150)), 3), np.uint8,
                     smooth=seed % 4 != 0)
    for quality in (1, 95, int(rng.integers(1, 101)), 100):
        assert native_codecs.encode_jpeg(image, quality, chroma) == \
            reference.encode_jpeg(image, quality, chroma)


@needs_imagecodecs
@pytest.mark.parametrize("chroma", ["444", "422", "420"])
@pytest.mark.parametrize("seed", range(20))
def test_export_jpeg_matches_imagecodecs(native, seed, chroma):
    rng = np.random.default_rng(100 + seed)
    image = _picture(seed, (int(rng.integers(1, 150)), int(rng.integers(1, 150)), 3), np.uint8,
                     smooth=seed % 4 != 0)
    for quality in (1, 92, int(rng.integers(1, 101)), 100):
        assert native_codecs.encode_jpeg_export(image, quality, chroma) == \
            reference.encode_jpeg_export(image, quality, chroma)


@pytest.mark.parametrize("seed", range(40))
def test_jpeg_decoder_matches_opencv(native, seed):
    rng = np.random.default_rng(200 + seed)
    image = _picture(seed, (int(rng.integers(1, 100)), int(rng.integers(1, 100)), 3), np.uint8,
                     smooth=seed % 2 == 0)
    files = [reference.encode_jpeg(image, int(rng.integers(1, 101)))]
    if imagecodecs is not None:
        files += [reference.encode_jpeg_export(image, 90, chroma) for chroma in ("444", "422")]
    for data in files:
        _same(reference.decode_jpeg(data), native_codecs.decode_jpeg(data))


def test_jpeg_decoder_refuses_other_files(native):
    with pytest.raises(ValueError):
        native_codecs.decode_jpeg(b"not a jpeg")
    progressive = cv2.imencode(".jpg", np.zeros((16, 16, 3), np.uint8),
                               [cv2.IMWRITE_JPEG_PROGRESSIVE, 1])[1].tobytes()
    with pytest.raises(ValueError):
        native_codecs.decode_jpeg(progressive)


# ---------------------------------------------------------------------------
# PNG, TIFF and WebP


@pytest.mark.parametrize("seed", range(40))
def test_png_matches_opencv(native, seed):
    rng = np.random.default_rng(300 + seed)
    dtype = (np.uint8, np.uint16)[seed % 2]
    image = _picture(seed, (int(rng.integers(1, 130)), int(rng.integers(1, 130)), 3), dtype,
                     smooth=seed % 3 != 0)
    for level in range(10):
        assert native_codecs.encode_png(image, level) == reference.encode_png(image, level)
    assert native_codecs.encode_png(image) == reference.encode_png(image)


@pytest.mark.parametrize("seed", range(30))
def test_render_png_matches_zlib(native, seed):
    rng = np.random.default_rng(400 + seed)
    image = _picture(seed, (int(rng.integers(1, 130)), int(rng.integers(1, 130)), 3), np.uint8,
                     smooth=seed % 3 != 0)
    for level in (1, 3, 4, 6, 9):
        assert native_codecs.encode_png_simple(image, level) == reference.encode_png_simple(image, level)


@pytest.mark.parametrize("compression", ["none", "deflate", "lzw", "zstd"])
@pytest.mark.parametrize("seed", range(16))
def test_tiff_export_matches_tifffile(native, tmp_path, seed, compression):
    if compression in ("deflate", "lzw", "zstd") and imagecodecs is None:
        pytest.skip("tifffile needs imagecodecs for this compression")
    rng = np.random.default_rng(500 + seed)
    dtype = (np.uint8, np.uint16)[seed % 2]
    height, width = int(rng.integers(1, 200)), int(rng.integers(1, 300))
    if seed % 8 == 0:
        height, width = int(rng.integers(1, 5)), int(rng.integers(12_000, 30_000))
    image = _picture(seed, (height, width, 3), dtype, smooth=seed % 3 != 0)
    native_path = tmp_path / "native é.tiff"
    reference_path = tmp_path / "reference.tiff"
    native_codecs.write_tiff(native_path, image, compression)
    reference.write_tiff(reference_path, image, compression)
    assert native_path.read_bytes() == reference_path.read_bytes()


@needs_imagecodecs
@pytest.mark.parametrize("seed", range(16))
def test_webp_matches_imagecodecs(native, seed):
    rng = np.random.default_rng(600 + seed)
    image = _picture(seed, (int(rng.integers(1, 120)), int(rng.integers(1, 120)), 3), np.uint8,
                     smooth=seed % 3 != 0)
    for lossless in (False, True):
        for method in (0, int(rng.integers(0, 7)), 6):
            quality = int(rng.integers(1, 101))
            assert native_codecs.encode_webp(image, quality, method, lossless) == \
                reference.encode_webp(image, quality, method, lossless)


# ---------------------------------------------------------------------------
# Real frames


@pytest.fixture(scope="module", params=FRAMES)
def session(request):
    frame = request.param
    if not frame.is_file():
        pytest.skip(f"{frame} is not in this checkout")
    from nkcolor.nikon.edit import NikonEditSession

    return NikonEditSession(frame, verify=False)


def test_real_frames_at_every_preview_size(native, session):
    from nkcolor.image import rgb16_to_rgb8

    for quality in ("draft", "display", "editor"):
        source = np.asarray(session.sources[quality])[..., :3]
        longest = max(source.shape[:2])
        shown = rgb16_to_rgb8(source)
        for side in PREVIEW_SIDES:
            if side >= longest:
                continue
            scale = side / longest
            _same(cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                  native_codecs.resize_area(source, fx=scale, fy=scale))
            reduced = cv2.resize(shown, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            _same(reduced, native_codecs.resize_area(shown, fx=scale, fy=scale))
            data = reference.encode_jpeg(reduced, 86)
            assert native_codecs.encode_jpeg(reduced, 86) == data
            _same(reference.decode_jpeg(data), native_codecs.decode_jpeg(data))
        assert native_codecs.encode_jpeg(shown, 92) == reference.encode_jpeg(shown, 92)
        assert native_codecs.encode_png_simple(shown, 4) == reference.encode_png_simple(shown, 4)


def test_real_frames_full_size_reductions(native, session):
    # The crop analysis picture (1,800 pixels on the long side) and the
    # editor source from the full scan.
    pixels = np.ascontiguousarray(np.asarray(session._read_full_pixels())[..., :3])
    height, width = pixels.shape[:2]
    scale = min(1.0, 1800 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    _same(cv2.resize(pixels, size, interpolation=cv2.INTER_AREA), native_codecs.resize_area(pixels, size))
    editor = session.sources["editor"]
    size = (editor.shape[1], editor.shape[0])
    _same(cv2.resize(pixels, size, interpolation=cv2.INTER_AREA), native_codecs.resize_area(pixels, size))


def test_real_frame_export_formats(native, session, tmp_path):
    from nkcolor.image import rgb16_to_rgb8

    source = np.ascontiguousarray(np.asarray(session.sources["display"])[..., :3])
    shown = rgb16_to_rgb8(source)
    for level in (0, 3, 9):
        assert native_codecs.encode_png(source, level) == reference.encode_png(source, level)
        assert native_codecs.encode_png(shown, level) == reference.encode_png(shown, level)
    compressions = ["none"] + (["deflate", "lzw", "zstd"] if imagecodecs is not None else [])
    for compression in compressions:
        for image in (source, shown):
            native_codecs.write_tiff(tmp_path / "n.tiff", image, compression)
            reference.write_tiff(tmp_path / "r.tiff", image, compression)
            assert (tmp_path / "n.tiff").read_bytes() == (tmp_path / "r.tiff").read_bytes()
    if imagecodecs is not None:
        for chroma in ("444", "422", "420"):
            assert native_codecs.encode_jpeg_export(shown, 92, chroma) == \
                reference.encode_jpeg_export(shown, 92, chroma)
        for lossless in (False, True):
            assert native_codecs.encode_webp(shown, 90, 4, lossless) == \
                reference.encode_webp(shown, 90, 4, lossless)


def test_infrared_preview_sizes_match_the_numpy_reference(native):
    from nkcolor.nikon.edit import _infrared_pyramid

    plane = np.random.default_rng(9).integers(0, 65536, (1013, 1517), dtype=np.uint16)
    targets = {"draft": 280, "display": 1000, "editor": 1800}
    native_result = _infrared_pyramid(plane, targets)
    with native_core.python_reference_for_tests():
        reference_result = _infrared_pyramid(plane, targets)
    for name in targets:
        _same(reference_result[name], native_result[name])


def test_codec_steps_are_registered_as_exact():
    steps = native_core.native_steps()
    for name in (native_codecs.RESIZE, native_codecs.JPEG, native_codecs.PNG,
                 native_codecs.TIFF, native_codecs.WEBP):
        assert steps[name].exact
