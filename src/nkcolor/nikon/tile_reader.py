"""Fast rectangular sub-region reader for packed TIFF scans.

Reads only the bytes covering ``[y0:y1, x0:x1]`` without loading the full
image into memory. For uncompressed single-strip TIFFs (Nikon Scan and
nkcolor packed TIFFs), slices directly via ``numpy.memmap`` (~15 ms for a
1000x1000 tile from a 480 MB medium-format scan).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import tifffile


def tiff_dimensions(path: Path | str) -> Tuple[int, int]:
    """Return ``(height, width)`` of page 0 without decoding pixel data."""
    with tifffile.TiffFile(str(path)) as tif:
        page = tif.pages[0]
        return int(page.shape[0]), int(page.shape[1])


class TiffTileReader:
    """Reusable rectangular sub-region reader keeping one TIFF handle open."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._tif = tifffile.TiffFile(str(self.path))
        self._page = self._tif.pages[0]
        self._shape = self._page.shape
        self.full_h = int(self._shape[0])
        self.full_w = int(self._shape[1])
        self._uncompressed = self._page.compression == tifffile.COMPRESSION.NONE
        self._channels = int(self._shape[2]) if len(self._shape) >= 3 else 1
        self._dtype = np.dtype(self._page.dtype).newbyteorder(self._tif.byteorder)
        self._memmap = None
        if (
            self._uncompressed
            and not self._page.is_tiled
            and len(self._page.dataoffsets) == 1
            and self._page.planarconfig == tifffile.PLANARCONFIG.CONTIG
        ):
            self._memmap = np.memmap(
                str(self.path),
                dtype=self._dtype,
                mode="r",
                offset=int(self._page.dataoffsets[0]),
                shape=self._shape,
            )

    def __enter__(self) -> "TiffTileReader":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        self._memmap = None
        self._tif.close()

    def read(self, y0: int, y1: int, x0: int, x1: int) -> Tuple[np.ndarray, int, int]:
        cy0 = max(0, min(self.full_h, int(y0)))
        cy1 = max(cy0, min(self.full_h, int(y1)))
        cx0 = max(0, min(self.full_w, int(x0)))
        cx1 = max(cx0, min(self.full_w, int(x1)))
        if cy1 == cy0 or cx1 == cx0:
            return np.zeros((0, 0, 3), dtype=np.uint16), self.full_h, self.full_w

        if self._memmap is not None:
            sub = self._memmap[cy0:cy1, cx0:cx1]
            if sub.ndim == 2:
                rgb = np.repeat(sub[:, :, None], 3, axis=2)
            elif self._channels >= 3:
                rgb = sub[:, :, :3]
            else:
                rgb = np.repeat(sub[:, :, :1], 3, axis=2)
            return np.ascontiguousarray(rgb, dtype=np.uint16), self.full_h, self.full_w

        if (
            self._uncompressed
            and not self._page.is_tiled
            and self._page.planarconfig == tifffile.PLANARCONFIG.CONTIG
            and self._page.rowsperstrip
        ):
            rps = int(self._page.rowsperstrip)
            first_strip = cy0 // rps
            last_strip = (cy1 - 1) // rps
            out = np.empty((cy1 - cy0, cx1 - cx0, 3), dtype=np.uint16)
            fh = self._tif.filehandle
            for strip_idx in range(first_strip, last_strip + 1):
                strip_y0 = strip_idx * rps
                strip_rows = min(rps, self.full_h - strip_y0)
                fh.seek(int(self._page.dataoffsets[strip_idx]))
                raw = fh.read(int(self._page.databytecounts[strip_idx]))
                strip_arr = np.frombuffer(raw, dtype=self._dtype).reshape(
                    (strip_rows, self.full_w, self._channels)
                    if self._channels > 1
                    else (strip_rows, self.full_w)
                )
                row_start = max(cy0, strip_y0)
                row_end = min(cy1, strip_y0 + strip_rows)
                local_slice = strip_arr[row_start - strip_y0 : row_end - strip_y0, cx0:cx1]
                if local_slice.ndim == 2:
                    out[row_start - cy0 : row_end - cy0] = local_slice[:, :, None]
                elif self._channels >= 3:
                    out[row_start - cy0 : row_end - cy0] = local_slice[:, :, :3]
                else:
                    out[row_start - cy0 : row_end - cy0] = local_slice[:, :, :1]
            return out, self.full_h, self.full_w

        full = self._page.asarray()
        sub = full[cy0:cy1, cx0:cx1]
        if sub.ndim == 2:
            rgb = np.repeat(sub[:, :, None], 3, axis=2)
        elif sub.shape[2] >= 3:
            rgb = sub[:, :, :3]
        else:
            rgb = np.repeat(sub[:, :, :1], 3, axis=2)
        return np.ascontiguousarray(rgb, dtype=np.uint16), self.full_h, self.full_w


def read_tiff_tile(
    path: Path | str,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> Tuple[np.ndarray, int, int]:
    """Read raw RGB ``uint16`` tile ``[y0:y1, x0:x1]`` plus ``(full_h, full_w)``.

    Coordinates are clamped to ``[0, full_h]`` and ``[0, full_w]``. Returns a
    contiguous ``(h, w, 3)`` ``uint16`` array (native endianness).
    """
    with TiffTileReader(path) as reader:
        return reader.read(y0, y1, x0, x1)


def read_tiff_thumbnail_source(
    path: Path | str,
    max_dim: int = 480,
) -> np.ndarray:
    """Read an area-downsampled RGB thumbnail array in one sequential Rust pass.

    Uses ``native_core.stream_read_tiff`` (bounded ~8 MB sequential read,
    100% HDD-safe, zero Python ``tifffile`` parsing, zero 360 MB RAM spike),
    falling back to Python ``tifffile`` only if the native library is absent or
    the TIFF uses an uncommon layout.
    """
    from nkcolor import native_core

    streamed = native_core.stream_read_tiff(
        path,
        display_long_edge=max(1, int(max_dim)),
        editor_long_edge=0,
        compute_sha256=False,
    )
    if streamed is not None and streamed.get("display") is not None:
        return streamed["display"]

    path = Path(path)
    with tifffile.TiffFile(str(path)) as tif:
        page = tif.pages[0]
        shape = page.shape
        full_h, full_w = int(shape[0]), int(shape[1])
        step = max(1, int(max(full_h, full_w) // max(1, int(max_dim))))
        sub = np.asarray(page.asarray())[::step, ::step]
    if sub.ndim == 2:
        sub = np.repeat(sub[..., None], 3, axis=2)
    native_dtype = np.uint16 if sub.dtype.itemsize == 2 else np.uint8
    return np.ascontiguousarray(sub[..., :3], dtype=native_dtype)
