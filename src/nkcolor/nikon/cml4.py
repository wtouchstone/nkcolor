"""Exact portable replay of Nikon's captured CML4 color path.

The input is Nikon's positive scanner RGB as unsigned 16-bit values. The output
is Nikon sRGB as unsigned 16-bit values. The implementation follows the integer
operations in CML4.dll and uses only captured tables stored in ``calib/``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import os
from pathlib import Path
import sys
from typing import Optional

import numpy as np


DEFAULT_ASSETS = Path(__file__).resolve().parents[1] / "assets" / "nikon" / "cml4"
NATIVE_ROOT = Path(__file__).resolve().parents[1] / "_native"

ASSET_SHA256 = {
    "lch-atan-u16le.bin": "56b8ac82456941a0a8aad6d7de2c79b21785529037b504582731ce6abcd143b1",
    "lch-sincos-i16le.bin": "dc8e71681bc46e60e33448171865fc96770dc17d3cfd0db835f6173e6fed7a35",
    "lch-reciprocal-u16le.bin": "6959ef7deeb57dc96eb4653fe13b4d37fcb4250c28be15654b8e8dd236849042",
    "cml4-stage1-input-lut0.bin": "1a487c024ceaf83018c8ab0e405e9c12b25a0500a2ae6e3465e20b29638729d7",
    "cml4-stage1-clut0.bin": "a2abbc1e76dc037e6b364a58b483ddf01b9dde7c0e072f85885cb1f8c9dcbf1c",
    "cml4-stage1-output-lut0.bin": "fe87ce159ec126597f9fb605b57cebec9b0264da1ca16d1725efe34db2e4fd2b",
    "cml4-stage2-input-lut0.bin": "60fa510492f2adad2be9b00107b3d7ed7188a798f29748c3401560b70be3a248",
    "cml4-stage2-clut0.bin": "89777ab653d97c4047002b9e748eb4ace30881d3f076017cc62933727ab2eff8",
    "cml4-stage2-output-lut0.bin": "c07830f4327f952f4cf592f18029cd13f5386059b9a4a0680863a9d145215b1b",
    "cml4-ls8000-stage1-input-lut0.bin": "b692203d250b0aee33e42bb5672aa1580a6941241df6dd4f8c1b5b0c4a1e7fe8",
    "cml4-ls8000-stage1-clut0.bin": "03dad50ddcd9f802e15099b00e7d25638b9bd076dae604228fe5f9db18449895",
    "cml4-ls8000-stage1-output-lut0.bin": "fe87ce159ec126597f9fb605b57cebec9b0264da1ca16d1725efe34db2e4fd2b",
}

CML4_STAGE1_FILES = {
    "ls5000": (
        "cml4-stage1-input-lut0.bin",
        "cml4-stage1-clut0.bin",
        "cml4-stage1-output-lut0.bin",
        0,
    ),
    "ls8000": (
        "cml4-ls8000-stage1-input-lut0.bin",
        "cml4-ls8000-stage1-clut0.bin",
        "cml4-ls8000-stage1-output-lut0.bin",
        1,
    ),
}


def _native_library_path() -> Optional[Path]:
    if os.environ.get("NKCOLOR_DISABLE_NATIVE_CMS"):
        return None
    names = {
        "darwin": ("libnkcolor_native.dylib",),
        "win32": ("nkcolor_native.dll",),
    }.get(sys.platform, ("libnkcolor_native.so",))
    return next((NATIVE_ROOT / name for name in names if (NATIVE_ROOT / name).is_file()), None)


def _load_native():
    path = _native_library_path()
    if path is None:
        return None
    library = ctypes.CDLL(str(path))
    library.nkcolor_cml4_apply.argtypes = (
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
    )
    library.nkcolor_cml4_apply.restype = ctypes.c_int
    library.nkcolor_cml4_apply_variant.argtypes = (
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
        ctypes.c_uint8,
    )
    library.nkcolor_cml4_apply_variant.restype = ctypes.c_int
    if library.nkcolor_cml4_version() != 1:
        raise ValueError(f"unsupported nkcolor native CMS library: {path}")
    return library


def _load(path: Path, dtype: str, shape=None) -> np.ndarray:
    data = path.read_bytes()
    expected = ASSET_SHA256[path.name]
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"invalid Nikon CML4 asset {path.name}: {actual}")
    result = np.frombuffer(data, dtype=dtype).copy()
    return result.reshape(shape) if shape is not None else result


def _lookup(lut: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    return np.column_stack([lut[c, pixels[:, c]] for c in range(3)]).astype(np.uint16)


def _trilinear(clut: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    source = np.asarray(pixels, dtype=np.uint16).reshape(-1, 3)
    packed = source.astype(np.uint64) * np.uint64(0x1F001F) + np.uint64(0x10000)
    index = (packed >> np.uint64(32)).astype(np.int64)
    fraction = ((packed & np.uint64(0xFFFFFFFF)) >> np.uint64(17)).astype(np.int32)
    ix, iy, iz = index.T
    fx, fy, fz = fraction.T

    def node(dx: int, dy: int, dz: int) -> np.ndarray:
        return (
            clut[
                np.minimum(ix + dx, 31),
                np.minimum(iy + dy, 31),
                np.minimum(iz + dz, 31),
            ].astype(np.int32)
            >> 1
        )

    def lerp(a: np.ndarray, b: np.ndarray, q15: np.ndarray) -> np.ndarray:
        return a + (((b - a) * q15[:, None]) >> 15)

    z0 = lerp(
        lerp(node(0, 0, 0), node(1, 0, 0), fx),
        lerp(node(0, 1, 0), node(1, 1, 0), fx),
        fy,
    )
    z1 = lerp(
        lerp(node(0, 0, 1), node(1, 0, 1), fx),
        lerp(node(0, 1, 1), node(1, 1, 1), fx),
        fy,
    )
    return ((lerp(z0, z1, fz) << 1) & 0xFFFF)[:, :3].astype(np.uint16)


def _trunc_q15(product: np.ndarray) -> np.ndarray:
    return np.where(product < 0, -((-product) >> 15), product >> 15)


def _lch_to_lab(pixels: np.ndarray, sincos: np.ndarray, reciprocal: np.ndarray) -> np.ndarray:
    source = np.asarray(pixels, dtype=np.uint16).reshape(-1, 3)
    chroma = source[:, 1].astype(np.int64)
    hue = source[:, 2].astype(np.int64)
    used = np.minimum(chroma, reciprocal[hue].astype(np.int64))
    a = _trunc_q15(sincos[hue, 1].astype(np.int64) * used)
    b = _trunc_q15(sincos[hue, 0].astype(np.int64) * used)
    return np.column_stack([
        source[:, 0],
        (32768 + a).astype(np.uint16),
        (32768 + b).astype(np.uint16),
    ])


def _hue(a: np.ndarray, b: np.ndarray, atan: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    aa, bb = np.abs(a), np.abs(b)
    high, low = np.maximum(aa, bb), np.minimum(aa, bb)
    ratio = np.zeros_like(high)
    nonzero = high != 0
    ratio[nonzero] = (low[nonzero] << 13) // high[nonzero]
    angle = atan[ratio].astype(np.int64)
    hue = np.zeros_like(a)
    a_major = aa >= bb
    q1 = (a > 0) & (b > 0)
    q2 = (a < 0) & (b > 0)
    q3 = (a < 0) & (b < 0)
    q4 = (a > 0) & (b < 0)
    hue[q1] = np.where(a_major[q1], angle[q1], 16384 - angle[q1])
    hue[q2] = np.where(a_major[q2], 32768 - angle[q2], 16384 + angle[q2])
    hue[q3] = np.where(a_major[q3], 32768 + angle[q3], 49152 - angle[q3])
    hue[q4] = np.where(a_major[q4], 65536 - angle[q4], 49152 + angle[q4])
    hue[(a == 0) & (b > 0)] = 16384
    hue[(a < 0) & (b == 0)] = 32768
    hue[(a == 0) & (b < 0)] = 49152
    return (hue & 0xFFFF).astype(np.uint16)


def _rounded_hypot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    squared = a.astype(np.int64) ** 2 + b.astype(np.int64) ** 2
    floor_root = np.sqrt(squared.astype(np.float64)).astype(np.int64)
    floor_root = np.where(floor_root * floor_root > squared, floor_root - 1, floor_root)
    floor_root = np.where(
        (floor_root + 1) * (floor_root + 1) <= squared,
        floor_root + 1,
        floor_root,
    )
    return floor_root + ((squared - floor_root * floor_root) > floor_root)


def _lab_to_lch(pixels: np.ndarray, atan: np.ndarray) -> np.ndarray:
    source = np.asarray(pixels, dtype=np.uint16).reshape(-1, 3)

    def rescale(code: np.ndarray) -> np.ndarray:
        value = (code.astype(np.uint64) - np.uint64(8192)) * np.uint64(65535)
        product = value * np.uint64(87384)
        return (
            (product >> np.uint64(32))
            + ((product & np.uint64(0xFFFFFFFF)) >> np.uint64(31))
        ).astype(np.int64)

    a = rescale(source[:, 1]) - 32768
    b = rescale(source[:, 2]) - 32768
    return np.column_stack([
        source[:, 0],
        _rounded_hypot(a, b),
        _hue(a, b, atan),
    ]).astype(np.uint16)


class NikonCML4:
    """A captured Nikon scanner-negative to Nikon sRGB transform."""

    def __init__(self, assets: Optional[Path] = None, profile: str = "ls5000"):
        root = Path(assets or DEFAULT_ASSETS)
        try:
            s1_input, s1_clut, s1_output, self.native_variant = CML4_STAGE1_FILES[profile]
        except KeyError as error:
            raise ValueError(f"unsupported Nikon CML4 profile: {profile}") from error
        self.profile = profile
        self.atan = _load(root / "lch-atan-u16le.bin", "<u2")
        self.sincos = _load(root / "lch-sincos-i16le.bin", "<i2", (65537, 2))
        self.reciprocal = _load(root / "lch-reciprocal-u16le.bin", "<u2")
        self.s1_input = _load(root / s1_input, "<u2", (3, 65536))
        self.s1_clut = _load(root / s1_clut, "<u2", (32, 32, 32, 4))
        self.s1_output = _load(root / s1_output, "<u2", (3, 65536))
        self.s2_input = _load(root / "cml4-stage2-input-lut0.bin", "<u2", (3, 65536))
        self.s2_clut = _load(root / "cml4-stage2-clut0.bin", "<u2", (32, 32, 32, 4))
        self.s2_output = _load(root / "cml4-stage2-output-lut0.bin", "<u2", (3, 65536))
        self.native = _load_native()

    def stage1(self, source: np.ndarray) -> np.ndarray:
        working = _lookup(self.s1_input, source)
        working = _trilinear(self.s1_clut, working)
        working = _lab_to_lch(working, self.atan)
        return _lookup(self.s1_output, working)

    def stage2(self, source: np.ndarray) -> np.ndarray:
        working = np.asarray(source, dtype=np.uint16).reshape(-1, 3).copy()
        working[:, 0] = self.s2_input[0, working[:, 0]]
        working[:, 1] = self.s2_input[1, working[:, 1]]
        working = _lch_to_lab(working, self.sincos, self.reciprocal)
        working = _trilinear(self.s2_clut, working)
        return _lookup(self.s2_output, working)

    def _apply_python(self, source: np.ndarray, chunk: int = 200_000) -> np.ndarray:
        image = np.asarray(source, dtype=np.uint16)
        if image.ndim < 2 or image.shape[-1] != 3:
            raise ValueError("CML4 input must end in three color channels")
        flat = image.reshape(-1, 3)
        output = np.empty_like(flat)
        for start in range(0, len(flat), chunk):
            stop = min(start + chunk, len(flat))
            output[start:stop] = self.stage2(self.stage1(flat[start:stop]))
        return output.reshape(image.shape)

    def _apply_native(self, source: np.ndarray) -> np.ndarray:
        flat = np.ascontiguousarray(source, dtype=np.uint16).reshape(-1, 3)
        output = np.empty_like(flat)
        status = self.native.nkcolor_cml4_apply_variant(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            len(flat),
            self.native_variant,
        )
        if status:
            raise RuntimeError("the native Nikon CMS rejected its input")
        return output.reshape(np.asarray(source).shape)

    def apply(
        self,
        source: np.ndarray,
        chunk: int = 200_000,
        workers: Optional[int] = None,
    ) -> np.ndarray:
        image = np.asarray(source, dtype=np.uint16)
        if image.ndim < 2 or image.shape[-1] != 3:
            raise ValueError("CML4 input must end in three color channels")
        if self.native is None:
            return self._apply_python(image, chunk=chunk)
        flat = np.ascontiguousarray(image).reshape(-1, 3)
        if workers is None:
            default_workers = 2 if os.name == "nt" else 4
            workers = int(os.environ.get("NKCOLOR_CMS_WORKERS", default_workers))
        workers = min(max(1, workers), max(1, os.cpu_count() or 1), max(1, len(flat)))
        if workers == 1 or len(flat) < 250_000:
            return self._apply_native(flat).reshape(image.shape)
        output = np.empty_like(flat)
        stride = (len(flat) + workers - 1) // workers

        def run(start: int) -> None:
            stop = min(start + stride, len(flat))
            output[start:stop] = self._apply_native(flat[start:stop])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run, range(0, len(flat), stride)))
        return output.reshape(image.shape)
