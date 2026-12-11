"""Native image codecs and reductions (port step 4, 2026-11-11).

The server encodes, decodes and reduces its pictures in the native library
(``nkcolor/native/src/codecs``). Each Rust function gives the same bytes as
its Python reference in ``nkcolor.codecs_reference``, so each step is
registered as exact:

- ``resize_area``: OpenCV's area reduction (``cv2.resize`` with
  ``INTER_AREA``) for previews, thumbnails and the crop analysis picture,
  and the block averages of the infrared preview sizes;
- ``jpeg``: the JPEG files of libjpeg-turbo (previews, thumbnails, export)
  and the JPEG reader of ``cv2.imdecode``;
- ``png``: the PNG export and diagnostics plots of OpenCV with libpng, and
  the server's own ``encode_png``;
- ``tiff_export``: the export TIFF of tifffile (none, Deflate, LZW,
  Zstandard);
- ``webp``: the WebP export of imagecodecs;
- the colour profile of an exported PNG, JPEG, WebP or TIFF file
  (``embed_icc`` and ``write_tiff(..., icc=)``, 2026-11-13).

The functions ask ``get_native_core(step)`` first and run the reference
only when that returns None (a test selects it).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys
from typing import Optional, Sequence, Tuple

import numpy as np

from . import codecs_reference as reference
from .native_core import NativeCore, get_native_core, register_step

RESIZE = register_step(
    "resize_area", "Reduces previews and thumbnails by area averages."
).name
JPEG = register_step("jpeg", "Writes and reads JPEG files.").name
PNG = register_step("png", "Writes PNG files.").name
TIFF = register_step("tiff_export", "Writes the exported TIFF files.").name
WEBP = register_step("webp", "Writes the exported WebP files.").name
GRAY = register_step("gray", "Makes Nikon Scan's Grayscale picture from RGB.").name

#: Codec functions version that this bridge needs.
CODECS_VERSION = 1

#: The library functions these steps need. ``NativeCore`` refuses a library
#: that lacks one.
FUNCTIONS = (
    "nkcolor_codecs_version",
    "nkcolor_codec_free",
    "nkcolor_resize_area",
    "nkcolor_block_average_u16",
    "nkcolor_block_average_pyramid_u16",
    "nkcolor_jpeg_encode",
    "nkcolor_jpeg_decode",
    "nkcolor_png_encode",
    "nkcolor_png_encode_simple",
    "nkcolor_tiff_encode",
    "nkcolor_tiff_encode_icc",
    "nkcolor_webp_encode",
    "nkcolor_icc_embed",
    "nkcolor_gray_from_rgb",
    "nkcolor_jpeg_encode_gray",
    "nkcolor_png_encode_gray",
    "nkcolor_tiff_encode_gray",
)


class _Buffer(ctypes.Structure):
    _fields_ = (
        ("data", ctypes.c_void_p),
        ("length", ctypes.c_size_t),
        ("capacity", ctypes.c_size_t),
    )


_size = ctypes.c_size_t
_BUFFER = ctypes.POINTER(_Buffer)
_U16 = ctypes.POINTER(ctypes.c_uint16)

_SIGNATURES = {
    "nkcolor_resize_area": (
        ctypes.c_void_p, ctypes.c_uint32, _size, _size, _size, _size,
        ctypes.c_void_p, _size, _size, ctypes.c_double, ctypes.c_double,
    ),
    "nkcolor_block_average_u16": (_U16, _size, _size, _size, _size, _size, _U16),
    "nkcolor_block_average_pyramid_u16": (
        _U16, _size, _size, _size, _size, _size, _size,
        ctypes.POINTER(_size), ctypes.POINTER(_U16),
    ),
    "nkcolor_jpeg_encode": (
        ctypes.c_void_p, _size, _size, _size, ctypes.c_int32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, _BUFFER,
    ),
    "nkcolor_jpeg_decode": (
        ctypes.c_char_p, _size, _BUFFER, ctypes.POINTER(_size), ctypes.POINTER(_size),
    ),
    "nkcolor_png_encode": (
        ctypes.c_void_p, ctypes.c_uint32, _size, _size, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint32, _BUFFER,
    ),
    "nkcolor_png_encode_simple": (ctypes.c_void_p, _size, _size, ctypes.c_int32, _BUFFER),
    "nkcolor_tiff_encode": (
        ctypes.c_void_p, ctypes.c_uint32, _size, _size, ctypes.c_uint32, ctypes.c_char_p,
        _size, _BUFFER,
    ),
    "nkcolor_tiff_encode_icc": (
        ctypes.c_void_p, ctypes.c_uint32, _size, _size, ctypes.c_uint32, ctypes.c_char_p,
        _size, ctypes.c_char_p, _size, _BUFFER,
    ),
    "nkcolor_webp_encode": (
        ctypes.c_void_p, _size, _size, _size, ctypes.c_float, ctypes.c_int32,
        ctypes.c_uint32, _BUFFER,
    ),
    "nkcolor_icc_embed": (
        ctypes.c_uint32, ctypes.c_char_p, _size, ctypes.c_char_p, _size, _size, _size, _BUFFER,
    ),
    "nkcolor_gray_from_rgb": (ctypes.c_void_p, ctypes.c_uint32, _size, _size, _BUFFER),
    "nkcolor_jpeg_encode_gray": (
        ctypes.c_void_p, _size, _size, _size, ctypes.c_int32, ctypes.c_uint32, _BUFFER,
    ),
    "nkcolor_png_encode_gray": (
        ctypes.c_void_p, ctypes.c_uint32, _size, _size, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint32, _BUFFER,
    ),
    "nkcolor_tiff_encode_gray": (
        ctypes.c_void_p, ctypes.c_uint32, _size, _size, ctypes.c_uint32, ctypes.c_char_p,
        _size, ctypes.c_char_p, _size, _BUFFER,
    ),
}


def bind(library) -> None:
    """Set the argument types of the codec functions (``NativeCore``)."""
    library.nkcolor_codecs_version.restype = ctypes.c_uint32
    version = int(library.nkcolor_codecs_version())
    if version != CODECS_VERSION:
        raise ValueError(
            f"The library has codec version {version}, and this server needs "
            f"version {CODECS_VERSION}."
        )
    library.nkcolor_codec_free.argtypes = (_Buffer,)
    library.nkcolor_codec_free.restype = None
    for name, argtypes in _SIGNATURES.items():
        function = getattr(library, name)
        function.argtypes = argtypes
        function.restype = ctypes.c_int


def _call(core: NativeCore, name: str, *arguments) -> bytes:
    """Call an encoder that answers in a buffer; raise its error text."""
    answer = _Buffer()
    status = getattr(core.library, name)(*arguments, ctypes.byref(answer))
    try:
        data = ctypes.string_at(answer.data, answer.length) if answer.data else b""
    finally:
        core.library.nkcolor_codec_free(answer)
    if status:
        message = data.decode("utf-8", "replace") or f"{name} failed with status {status}."
        raise RuntimeError(message)
    return data


def _rgb(image: np.ndarray, dtypes=(np.uint8,)) -> np.ndarray:
    pixels = np.ascontiguousarray(image)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype not in dtypes:
        names = " or ".join(np.dtype(item).name for item in dtypes)
        raise TypeError(f"the picture must be an H by W by 3 {names} image")
    if pixels.shape[0] == 0 or pixels.shape[1] == 0:
        raise ValueError("the picture is empty")
    return pixels


def _gray(image: np.ndarray, dtypes=(np.uint8,)) -> np.ndarray:
    pixels = np.ascontiguousarray(image)
    if pixels.ndim != 2 or pixels.dtype not in dtypes:
        names = " or ".join(np.dtype(item).name for item in dtypes)
        raise TypeError(f"the gray picture must be an H by W {names} image")
    if pixels.shape[0] == 0 or pixels.shape[1] == 0:
        raise ValueError("the picture is empty")
    return pixels


def gray_from_rgb(image: np.ndarray) -> np.ndarray:
    """Nikon Scan's Grayscale picture, ``(2 R + 5 G + B) >> 3`` per pixel
    (``codecs/gray.rs``), at the depth of ``image``."""
    core = get_native_core(GRAY)
    if core is None:
        return reference.gray_from_rgb(image)
    pixels = _rgb(image, (np.uint8, np.uint16))
    height, width = pixels.shape[:2]
    data = _call(core, "nkcolor_gray_from_rgb", pixels.ctypes.data, 8 * pixels.itemsize, width, height)
    return np.frombuffer(data, dtype=pixels.dtype).reshape(height, width).copy()


# ---------------------------------------------------------------------------
# Reductions


def _round_half_even(value: float) -> int:
    # Python's round() of a float rounds half to even, as cvRound does.
    return int(round(value))


def resize_area(
    image: np.ndarray,
    size: Optional[Tuple[int, int]] = None,
    fx: Optional[float] = None,
    fy: Optional[float] = None,
) -> np.ndarray:
    """``cv2.resize(image, size, fx=fx, fy=fy, interpolation=cv2.INTER_AREA)``
    for a reduction of a uint8 or uint16 picture with one to four channels.

    ``size`` is (width, height), as OpenCV takes it. Without ``size``,
    ``fx`` and ``fy`` scale the picture and OpenCV's rounding picks the size.
    """
    core = get_native_core(RESIZE)
    if core is None:
        return reference.resize_area(image, size, fx, fy)
    source = np.ascontiguousarray(image)
    if source.dtype not in (np.uint8, np.uint16) or source.ndim not in (2, 3):
        raise TypeError("the area reduction needs a uint8 or uint16 picture")
    height, width = source.shape[:2]
    channels = 1 if source.ndim == 2 else source.shape[2]
    if not 1 <= channels <= 4 or height == 0 or width == 0:
        raise ValueError("the area reduction needs a non-empty picture with one to four channels")
    if size is None:
        if fx is None or fy is None or fx <= 0 or fy <= 0:
            raise ValueError("the area reduction needs a size or two positive scale factors")
        inverse_x, inverse_y = float(fx), float(fy)
        target_width = _round_half_even(width * inverse_x)
        target_height = _round_half_even(height * inverse_y)
    else:
        target_width, target_height = int(size[0]), int(size[1])
        inverse_x = target_width / width
        inverse_y = target_height / height
    if target_width <= 0 or target_height <= 0:
        raise ValueError("the reduced picture would be empty")
    if target_width > width or target_height > height:
        raise ValueError("the area reduction cannot enlarge a picture")
    shape = (target_height, target_width) + ((channels,) if source.ndim == 3 else ())
    output = np.empty(shape, dtype=source.dtype)
    status = core.library.nkcolor_resize_area(
        source.ctypes.data, 8 * source.itemsize, width, height, channels, width * channels,
        output.ctypes.data, target_width, target_height, inverse_x, inverse_y,
    )
    if status:
        raise RuntimeError(f"native area reduction failed with status {status}")
    return output


def block_average(plane: np.ndarray, step: int) -> np.ndarray:
    """The rounded mean of each ``step`` by ``step`` block of a uint16 picture
    (``ndarray.mean`` and ``np.rint``). Partial blocks are dropped."""
    step = int(step)
    core = get_native_core(RESIZE)
    if core is None:
        return reference.block_average(plane, step)
    source = np.ascontiguousarray(plane)
    if source.dtype != np.uint16 or source.ndim not in (2, 3):
        raise TypeError("the block average needs a uint16 picture")
    height, width = source.shape[:2]
    channels = 1 if source.ndim == 2 else source.shape[2]
    if step < 1 or step > height or step > width:
        raise ValueError("the block size does not fit the picture")
    shape = (height // step, width // step) + ((channels,) if source.ndim == 3 else ())
    output = np.empty(shape, dtype=np.uint16)
    status = core.library.nkcolor_block_average_u16(
        source.ctypes.data_as(_U16), width, height, channels, width * channels, step,
        output.ctypes.data_as(_U16),
    )
    if status:
        raise RuntimeError(f"native block average failed with status {status}")
    return output


def block_average_pyramid(image: np.ndarray, steps: Sequence[int]) -> list[np.ndarray]:
    """Build multiple block-averaged levels in one sequential pass over ``image``.

    Reads strided views (including RGBI memmaps and strided infrared slices)
    directly in file order without copying the full scan into memory.
    """
    step_list = [int(step) for step in steps]
    source = np.asarray(image)
    if source.dtype != np.uint16 or source.ndim not in (2, 3):
        raise TypeError("the block average needs a uint16 picture")
    if not step_list:
        return []
    height, width = source.shape[:2]
    channels = 1 if source.ndim == 2 else source.shape[2]
    core = get_native_core(RESIZE)
    if core is None or not hasattr(core.library, "nkcolor_block_average_pyramid_u16"):
        return [
            source if step == 1 else block_average(source, step)
            for step in step_list
        ]
    # Native expects native-endian uint16 with positive strides and contiguous
    # channels inside each pixel (e.g. RGB, RGBI[..., :3], or 2D IR slice).
    itemsize = source.itemsize
    strides_ok = (
        source.dtype.byteorder in ("=", "|", "<" if sys.byteorder == "little" else ">")
        and source.strides[0] >= 0
        and source.strides[1] >= 0
        and source.strides[0] % itemsize == 0
        and source.strides[1] % itemsize == 0
        and (source.ndim == 2 or source.strides[2] == itemsize)
    )
    if not strides_ok:
        source = np.ascontiguousarray(source, dtype=np.uint16)
    row_stride = source.strides[0] // itemsize
    pixel_stride = source.strides[1] // itemsize
    if pixel_stride < channels:
        source = np.ascontiguousarray(source, dtype=np.uint16)
        row_stride = source.strides[0] // itemsize
        pixel_stride = source.strides[1] // itemsize

    results: list[Optional[np.ndarray]] = [None] * len(step_list)
    active_indices: list[int] = []
    active_steps: list[int] = []
    active_outputs: list[np.ndarray] = []
    for index, step in enumerate(step_list):
        if step < 1 or step > height or step > width:
            raise ValueError("the block size does not fit the picture")
        if step == 1:
            results[index] = source
            continue
        shape = (height // step, width // step) + ((channels,) if source.ndim == 3 else ())
        out = np.empty(shape, dtype=np.uint16)
        results[index] = out
        active_indices.append(index)
        active_steps.append(step)
        active_outputs.append(out)
    if active_steps:
        n = len(active_steps)
        c_steps = (_size * n)(*active_steps)
        c_outputs = (_U16 * n)(*(out.ctypes.data_as(_U16) for out in active_outputs))
        status = core.library.nkcolor_block_average_pyramid_u16(
            source.ctypes.data_as(_U16),
            width,
            height,
            channels,
            row_stride,
            pixel_stride,
            n,
            c_steps,
            c_outputs,
        )
        if status:
            raise RuntimeError(f"native block average pyramid failed with status {status}")
    return [item for item in results if item is not None]


# ---------------------------------------------------------------------------
# JPEG

_CHROMA = {"444": (1, 1), "422": (2, 1), "420": (2, 2)}


def encode_jpeg(rgb8: np.ndarray, quality: int = 92, chroma: str = "420") -> bytes:
    """A preview or thumbnail JPEG: standard Huffman tables, as OpenCV and
    imagecodecs wrote it with libjpeg-turbo. 4:2:0 unless ``chroma`` asks
    for more colour detail ("444" or "422")."""
    if str(chroma) not in _CHROMA:
        raise ValueError("JPEG colour detail must be 444, 422 or 420")
    core = get_native_core(JPEG)
    if core is None:
        return reference.encode_jpeg(rgb8, quality, chroma)
    # The reference casts any input to uint8 first; so does this.
    pixels = _rgb(np.ascontiguousarray(rgb8, dtype=np.uint8))
    height, width = pixels.shape[:2]
    luma_h, luma_v = _CHROMA[str(chroma)]
    return _call(
        core, "nkcolor_jpeg_encode", pixels.ctypes.data, width, height, width * 3,
        int(quality), luma_h, luma_v, 0,
    )


def encode_jpeg_export(rgb8: np.ndarray, quality: int, chroma: str) -> bytes:
    """The JPEG export: optimized Huffman tables and the chosen chroma
    sampling ("444", "422" or "420")."""
    core = get_native_core(JPEG)
    if core is None:
        return reference.encode_jpeg_export(rgb8, quality, chroma)
    if str(chroma) not in _CHROMA:
        raise ValueError("JPEG colour detail must be 444, 422 or 420")
    if np.ndim(rgb8) == 2:
        # Grayscale: one component, so the chroma setting has no effect
        gray = _gray(rgb8)
        height, width = gray.shape
        return _call(
            core, "nkcolor_jpeg_encode_gray", gray.ctypes.data, width, height, width,
            int(quality), 1,
        )
    pixels = _rgb(rgb8)
    height, width = pixels.shape[:2]
    luma_h, luma_v = _CHROMA[str(chroma)]
    return _call(
        core, "nkcolor_jpeg_encode", pixels.ctypes.data, width, height, width * 3,
        int(quality), luma_h, luma_v, 1,
    )


def decode_jpeg(data: bytes) -> np.ndarray:
    """Decode a baseline JPEG file to an RGB uint8 picture, as
    ``cv2.imdecode`` does with libjpeg-turbo's defaults."""
    core = get_native_core(JPEG)
    if core is None:
        return reference.decode_jpeg(data)
    raw = bytes(data)
    width = ctypes.c_size_t()
    height = ctypes.c_size_t()
    answer = _Buffer()
    status = core.library.nkcolor_jpeg_decode(
        raw, len(raw), ctypes.byref(answer), ctypes.byref(width), ctypes.byref(height)
    )
    try:
        pixels = ctypes.string_at(answer.data, answer.length) if answer.data else b""
    finally:
        core.library.nkcolor_codec_free(answer)
    if status:
        raise ValueError(pixels.decode("utf-8", "replace"))
    return np.frombuffer(pixels, dtype=np.uint8).reshape(height.value, width.value, 3).copy()


# ---------------------------------------------------------------------------
# PNG

#: OpenCV's PNG defaults without parameters: zlib level 1, the RLE
#: strategy, the Sub filter.
_OPENCV_DEFAULT = (1, 3, 0x10)


def encode_png(image: np.ndarray, level: Optional[int] = None) -> bytes:
    """An RGB or gray uint8 or uint16 PNG as OpenCV writes it: with the
    export's compression level, or with OpenCV's defaults when ``level`` is
    None. A two-dimensional picture is gray."""
    core = get_native_core(PNG)
    if core is None:
        return reference.encode_png(image, level)
    gray = np.ndim(image) == 2
    pixels = _gray(image, (np.uint8, np.uint16)) if gray else _rgb(image, (np.uint8, np.uint16))
    height, width = pixels.shape[:2]
    if level is None:
        zlib_level, strategy, filters = _OPENCV_DEFAULT
    else:
        zlib_level, strategy, filters = min(max(int(level), 0), 9), 0, 0
    return _call(
        core, "nkcolor_png_encode_gray" if gray else "nkcolor_png_encode",
        pixels.ctypes.data, 8 * pixels.itemsize, width, height, zlib_level, strategy, filters,
    )


def encode_png_simple(rgb8: np.ndarray, compression: int = 3) -> bytes:
    """The PNG that ``POST /api/render`` returns (``app.encode_png``)."""
    core = get_native_core(PNG)
    if core is None:
        return reference.encode_png_simple(rgb8, compression)
    pixels = _rgb(np.ascontiguousarray(rgb8, dtype=np.uint8))
    height, width = pixels.shape[:2]
    return _call(
        core, "nkcolor_png_encode_simple", pixels.ctypes.data, width, height, int(compression),
    )


# ---------------------------------------------------------------------------
# TIFF and WebP

_TIFF_COMPRESSION = {"none": 0, "deflate": 1, "lzw": 2, "zstd": 3}


def write_tiff(path: Path, image: np.ndarray, compression: str, icc: Optional[bytes] = None) -> None:
    """Write the export TIFF (uint8 or uint16, RGB or gray) to ``path``, with
    the ICC colour profile ``icc`` as tag 34675 when it is given. A
    two-dimensional picture is gray."""
    core = get_native_core(TIFF)
    if core is None:
        reference.write_tiff(path, image, compression, icc)
        return
    if compression not in _TIFF_COMPRESSION:
        raise ValueError("TIFF compression must be deflate, lzw, zstd or none")
    target = os.fsdecode(os.fspath(path)).encode("utf-8", "surrogatepass")
    if np.ndim(image) == 2:
        gray = _gray(image, (np.uint8, np.uint16))
        height, width = gray.shape
        profile = b"" if icc is None else bytes(icc)
        _call(
            core, "nkcolor_tiff_encode_gray", gray.ctypes.data, 8 * gray.itemsize, width, height,
            _TIFF_COMPRESSION[compression], target, len(target), profile or None, len(profile),
        )
        return
    pixels = _rgb(image, (np.uint8, np.uint16))
    height, width = pixels.shape[:2]
    if icc is None:
        _call(
            core, "nkcolor_tiff_encode", pixels.ctypes.data, 8 * pixels.itemsize, width, height,
            _TIFF_COMPRESSION[compression], target, len(target),
        )
        return
    icc = bytes(icc)
    _call(
        core, "nkcolor_tiff_encode_icc", pixels.ctypes.data, 8 * pixels.itemsize, width, height,
        _TIFF_COMPRESSION[compression], target, len(target), icc, len(icc),
    )


_ICC_KINDS = {"png": 0, "jpeg": 1, "webp": 2}


def embed_icc(data: bytes, kind: str, icc: bytes, width: int, height: int) -> bytes:
    """Put the ICC colour profile ``icc`` into an encoded PNG, JPEG or WebP
    file. The pixel data does not change."""
    if kind not in _ICC_KINDS:
        raise ValueError("a colour profile goes into a PNG, JPEG or WebP file")
    core = get_native_core(PNG)
    if core is None:
        return reference.embed_icc(data, kind, icc, width, height)
    data, icc = bytes(data), bytes(icc)
    return _call(
        core, "nkcolor_icc_embed", _ICC_KINDS[kind], data, len(data), icc, len(icc),
        int(width), int(height),
    )


def encode_webp(rgb8: np.ndarray, quality: int, method: int, lossless: bool) -> bytes:
    """The WebP export (imagecodecs settings with libwebp 1.6.0)."""
    core = get_native_core(WEBP)
    if core is None:
        return reference.encode_webp(rgb8, quality, method, lossless)
    pixels = _rgb(rgb8)
    height, width = pixels.shape[:2]
    return _call(
        core, "nkcolor_webp_encode", pixels.ctypes.data, width, height, width * 3,
        float(100 if lossless else quality), int(method), int(bool(lossless)),
    )


__all__ = (
    "JPEG",
    "PNG",
    "RESIZE",
    "TIFF",
    "WEBP",
    "block_average",
    "decode_jpeg",
    "encode_jpeg",
    "encode_jpeg_export",
    "encode_png",
    "encode_png_simple",
    "embed_icc",
    "encode_webp",
    "resize_area",
    "write_tiff",
)
