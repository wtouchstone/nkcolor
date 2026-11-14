"""Python references of the image codecs and reductions (port step 4).

The server encoded, decoded and reduced its pictures with these calls until
2026-11-11. The Rust code in ``nkcolor/native/src/codecs`` replaces them
(``nkcolor.native_codecs``). This module keeps the calls as the reference
that the tests compare the Rust code with, and that a test can select with
``native_core.python_reference_for_tests()``. The server does not import it
for normal work.
"""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Optional, Tuple
import zlib

import numpy as np

try:  # pragma: no cover - present in every build that ships
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:  # pragma: no cover - present in every build that ships
    import imagecodecs
except ImportError:  # pragma: no cover
    imagecodecs = None


def resize_area(
    image: np.ndarray,
    size: Optional[Tuple[int, int]] = None,
    fx: Optional[float] = None,
    fy: Optional[float] = None,
) -> np.ndarray:
    """``cv2.resize(image, size, fx=fx, fy=fy, interpolation=cv2.INTER_AREA)``."""
    return cv2.resize(image, size, fx=fx or 0.0, fy=fy or 0.0, interpolation=cv2.INTER_AREA)


def block_average(plane: np.ndarray, step: int) -> np.ndarray:
    """The NumPy block mean of ``nikon.edit._infrared_pyramid`` for one step."""
    height, width = plane.shape[:2]
    height = height // step * step
    width = width // step * step
    shape = (height // step, step, width // step, step) + plane.shape[2:]
    averaged = plane[:height, :width].reshape(shape).mean((1, 3))
    return np.rint(averaged).astype(np.uint16)


def encode_jpeg(rgb8: np.ndarray, quality: int = 92, chroma: str = "420") -> bytes:
    """``image_primitives.encode_jpeg``: OpenCV below 128 MB, imagecodecs
    above (both give 4:2:0 with the standard Huffman tables). More colour
    detail ("444", "422") is imagecodecs with the standard tables."""
    pixels = np.ascontiguousarray(rgb8, dtype=np.uint8)
    if str(chroma) != "420":
        return bytes(
            imagecodecs.jpeg8_encode(
                pixels, level=int(quality), colorspace="RGB", outcolorspace="YCbCr",
                subsampling=str(chroma), optimize=False,
            )
        )
    if imagecodecs is not None and pixels.nbytes >= 128 * 1024 * 1024:
        return bytes(
            imagecodecs.jpeg8_encode(pixels, level=quality, colorspace="RGB", outcolorspace="YCbCr")
        )
    success, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not success:
        raise RuntimeError("could not encode the crop preview")
    return encoded.tobytes()


def encode_jpeg_export(rgb8: np.ndarray, quality: int, chroma: str) -> bytes:
    """The JPEG export: ``imagecodecs.jpeg8_encode`` with optimized tables."""
    if np.ndim(rgb8) == 2:
        # Grayscale (2026-11-13): one component, no chroma sampling
        return bytes(
            imagecodecs.jpeg8_encode(
                np.ascontiguousarray(rgb8, dtype=np.uint8), level=int(quality), optimize=True
            )
        )
    return bytes(
        imagecodecs.jpeg8_encode(
            np.ascontiguousarray(rgb8, dtype=np.uint8),
            level=int(quality),
            subsampling=str(chroma),
            optimize=True,
        )
    )


def decode_jpeg(data: bytes) -> np.ndarray:
    """``cv2.imdecode(..., cv2.IMREAD_COLOR)`` as RGB."""
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("the JPEG data cannot be decoded")
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def encode_png_simple(rgb8: np.ndarray, compression: int = 3) -> bytes:
    """The server's ``app.encode_png``."""
    image = np.ascontiguousarray(rgb8, dtype=np.uint8)
    height, width, _ = image.shape
    rows = np.empty((height, width * 3 + 1), dtype=np.uint8)
    rows[:, 0] = 0
    rows[:, 1:] = image.reshape(height, width * 3)

    def chunk(name: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + name
            + data
            + struct.pack(">I", zlib.crc32(name + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows.tobytes(), compression))
        + chunk(b"IEND", b"")
    )


def encode_png(image: np.ndarray, level: Optional[int] = None) -> bytes:
    """``cv2.imencode(".png", ...)`` of an RGB picture, with the PNG
    compression level when ``level`` is given (the export) and OpenCV's
    defaults when it is not (the banding diagnostics plots)."""
    params = [] if level is None else [cv2.IMWRITE_PNG_COMPRESSION, int(level)]
    # A two-dimensional picture is gray (2026-11-13)
    picture = image if np.ndim(image) == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".png", picture, params)
    if not success:
        raise RuntimeError("could not encode the PNG export")
    return encoded.tobytes()


def write_tiff(path: Path, image: np.ndarray, compression: str, icc: Optional[bytes] = None) -> None:
    """The TIFF export of ``export_service``, with the colour profile as
    tag 34675 when ``icc`` is given."""
    import tifffile

    tifffile.imwrite(
        path,
        image,
        # A two-dimensional picture is gray (2026-11-13)
        photometric="minisblack" if np.ndim(image) == 2 else "rgb",
        compression=None if compression == "none" else compression,
        predictor=compression != "none",
        metadata=None,
        # ``extratags`` works in every tifffile version; ``iccprofile=`` is
        # newer than the 2023 one in the test environment
        extratags=[] if icc is None else [(34675, 7, len(icc), bytes(icc), True)],
    )


def gray_from_rgb(image: np.ndarray) -> np.ndarray:
    """The reference of ``native_codecs.gray_from_rgb``: Nikon Scan's
    ``(2 R + 5 G + B) >> 3`` (``StdFilters2.dll:0x1001ae91``)."""
    pixels = np.asarray(image)
    wide = pixels.astype(np.uint32)
    gray = (2 * wide[..., 0] + 5 * wide[..., 1] + wide[..., 2]) >> 3
    return gray.astype(pixels.dtype)


def embed_icc(data: bytes, kind: str, icc: bytes, width: int, height: int) -> bytes:
    """The reference of ``native_codecs.embed_icc`` (``codecs/icc.rs``)."""
    data, icc = bytes(data), bytes(icc)
    if len(icc) < 128 or icc[36:40] != b"acsp":
        raise RuntimeError("The colour profile is not an ICC profile.")
    if kind == "png":
        body = b"ICC Profile\0\0" + zlib.compress(icc, 9)
        chunk = struct.pack(">I", len(body)) + b"iCCP" + body
        chunk += struct.pack(">I", zlib.crc32(b"iCCP" + body))
        return data[:33] + chunk + data[33:]
    if kind == "jpeg":
        at = 2
        if data[2:4] == b"\xff\xe0":
            at += 2 + struct.unpack(">H", data[4:6])[0]
        size = 65535 - 16
        parts = [icc[i : i + size] for i in range(0, len(icc), size)]
        segments = b"".join(
            b"\xff\xe2" + struct.pack(">H", 16 + len(part)) + b"ICC_PROFILE\0"
            + bytes([index + 1, len(parts)]) + part
            for index, part in enumerate(parts)
        )
        return data[:at] + segments + data[at:]
    if kind == "webp":
        def riff_chunk(name, payload):
            return name + struct.pack("<I", len(payload)) + payload + (b"\0" if len(payload) % 2 else b"")

        vp8x = bytes([0x20, 0, 0, 0]) + struct.pack("<I", width - 1)[:3] + struct.pack("<I", height - 1)[:3]
        body = b"WEBP" + riff_chunk(b"VP8X", vp8x) + riff_chunk(b"ICCP", icc) + data[12:]
        return b"RIFF" + struct.pack("<I", len(body)) + body
    raise ValueError("a colour profile goes into a PNG, JPEG or WebP file")


def encode_webp(rgb8: np.ndarray, quality: int, method: int, lossless: bool) -> bytes:
    """The WebP export: ``imagecodecs.webp_encode``."""
    return bytes(
        imagecodecs.webp_encode(
            np.ascontiguousarray(rgb8, dtype=np.uint8),
            level=100 if lossless else int(quality),
            lossless=bool(lossless),
            method=int(method),
        )
    )


__all__ = (
    "block_average",
    "decode_jpeg",
    "encode_jpeg",
    "encode_jpeg_export",
    "encode_png",
    "encode_png_simple",
    "encode_webp",
    "resize_area",
    "write_tiff",
    "embed_icc",
)
