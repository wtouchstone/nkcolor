"""Small ctypes bridge for exact Rust image operations.

The Python implementations remain the reference and fallback. The native
library is optional so source installs continue to work before a Rust build.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import sys
import threading
from typing import Optional

import numpy as np


NATIVE_ROOT = Path(__file__).resolve().parent / "_native"
_U8_POINTER = ctypes.POINTER(ctypes.c_uint8)
_U16_POINTER = ctypes.POINTER(ctypes.c_uint16)
_I32_POINTER = ctypes.POINTER(ctypes.c_int32)
_USIZE_POINTER = ctypes.POINTER(ctypes.c_size_t)
_F64_POINTER = ctypes.POINTER(ctypes.c_double)
_F32_POINTER = ctypes.POINTER(ctypes.c_float)


def _library_path() -> Optional[Path]:
    if os.environ.get("NKCOLOR_DISABLE_NATIVE_CORE"):
        return None
    names = {
        "darwin": ("libnkcolor_native.dylib",),
        "win32": ("nkcolor_native.dll",),
    }.get(sys.platform, ("libnkcolor_native.so",))
    return next((NATIVE_ROOT / name for name in names if (NATIVE_ROOT / name).is_file()), None)


class NativeCore:
    """Checked NumPy wrappers around the Rust core functions."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.library = ctypes.CDLL(str(self.path))
        if self.library.nkcolor_core_version() != 1:
            raise ValueError(f"unsupported nkcolor native core library: {self.path}")
        self.library.nkcolor_cpu_threads.restype = ctypes.c_uint32
        self.cpu_threads = int(self.library.nkcolor_cpu_threads())
        self.acceleration = None
        self.acceleration_lock = threading.Lock()
        self.library.nkcolor_block_average_rgb16.argtypes = (
            _U16_POINTER,
            _U16_POINTER,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
        )
        self.library.nkcolor_block_average_rgb16.restype = ctypes.c_int
        self.library.nkcolor_rgb16_lut.argtypes = (
            _U16_POINTER,
            _U16_POINTER,
            ctypes.c_size_t,
            _U16_POINTER,
            ctypes.c_size_t,
        )
        self.library.nkcolor_rgb16_lut.restype = ctypes.c_int
        self.library.nkcolor_output_edit_rgb16.argtypes = (
            _U16_POINTER,
            _U16_POINTER,
            ctypes.c_size_t,
            _U16_POINTER,
            _I32_POINTER,
        )
        self.library.nkcolor_output_edit_rgb16.restype = ctypes.c_int
        self.library.nkcolor_rgb16_to_rgb8.argtypes = (
            _U16_POINTER,
            _U8_POINTER,
            ctypes.c_size_t,
        )
        self.library.nkcolor_rgb16_to_rgb8.restype = ctypes.c_int
        self.library.nkcolor_scale_scan_codes.argtypes = (
            _U16_POINTER,
            _U16_POINTER,
            ctypes.c_size_t,
            ctypes.c_float,
            _F32_POINTER,
            ctypes.c_uint16,
        )
        self.library.nkcolor_scale_scan_codes.restype = ctypes.c_int
        self.library.nkcolor_curve_f32.argtypes = (
            _F32_POINTER,
            _F32_POINTER,
            ctypes.c_size_t,
            _F32_POINTER,
            ctypes.c_size_t,
        )
        self.library.nkcolor_curve_f32.restype = ctypes.c_int
        self.library.nkcolor_finish_builder_tables.argtypes = (
            _U16_POINTER,
            _U16_POINTER,
            _U16_POINTER,
            ctypes.c_uint8,
            ctypes.c_uint8,
        )
        self.library.nkcolor_finish_builder_tables.restype = ctypes.c_int
        self.library.nkcolor_analyze_prescan_rgb16.argtypes = (
            _U16_POINTER,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _USIZE_POINTER,
            _F64_POINTER,
            _F64_POINTER,
            _F64_POINTER,
        )
        self.library.nkcolor_analyze_prescan_rgb16.restype = ctypes.c_int
        self._variant_analyzer = getattr(
            self.library, "nkcolor_analyze_prescan_variant_rgb16", None
        )
        if self._variant_analyzer is not None:
            self._variant_analyzer.argtypes = (
                _U16_POINTER,
                ctypes.c_size_t,
                ctypes.c_size_t,
                _USIZE_POINTER,
                _F64_POINTER,
                _F64_POINTER,
                ctypes.c_uint8,
                _F64_POINTER,
            )
            self._variant_analyzer.restype = ctypes.c_int
        self.library.nkcolor_build_preoutput_tables.argtypes = (
            _F64_POINTER,
            _F64_POINTER,
            _F64_POINTER,
            _U16_POINTER,
        )
        self.library.nkcolor_build_preoutput_tables.restype = ctypes.c_int
        self.library.nkcolor_emulation_curve_rgb16.argtypes = (
            _F64_POINTER,
            _U16_POINTER,
            ctypes.c_size_t,
            _F64_POINTER,
            _F64_POINTER,
            _F64_POINTER,
            _F64_POINTER,
            ctypes.c_size_t,
        )
        self.library.nkcolor_emulation_curve_rgb16.restype = ctypes.c_int
        self.library.nkcolor_emulation_default_rgb16.argtypes = (
            _U16_POINTER,
            _U16_POINTER,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _F32_POINTER,
            _F64_POINTER,
            _F64_POINTER,
            ctypes.c_size_t,
            _USIZE_POINTER,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        )
        self.library.nkcolor_emulation_default_rgb16.restype = ctypes.c_int
        self.library.nkcolor_gpu_available.restype = ctypes.c_int
        self.library.nkcolor_gpu_name.argtypes = (_U8_POINTER, ctypes.c_size_t)
        self.library.nkcolor_gpu_name.restype = ctypes.c_size_t
        self.library.nkcolor_gpu_rgb16_lut.argtypes = (
            _U16_POINTER,
            _U16_POINTER,
            ctypes.c_size_t,
            _U16_POINTER,
            ctypes.c_size_t,
        )
        self.library.nkcolor_gpu_rgb16_lut.restype = ctypes.c_int
        self.library.nkcolor_gpu_rgb16_to_rgb8.argtypes = (
            _U16_POINTER,
            _U8_POINTER,
            ctypes.c_size_t,
        )
        self.library.nkcolor_gpu_rgb16_to_rgb8.restype = ctypes.c_int

    @staticmethod
    def _u16_pointer(value: np.ndarray):
        return value.ctypes.data_as(_U16_POINTER)

    def block_average(self, image: np.ndarray, step: int) -> np.ndarray:
        source = np.ascontiguousarray(image, dtype=np.uint16)
        height, width = source.shape[:2]
        output = np.empty((height // step, width // step, 3), dtype=np.uint16)
        status = self.library.nkcolor_block_average_rgb16(
            self._u16_pointer(source),
            self._u16_pointer(output),
            width,
            height,
            step,
        )
        if status:
            raise RuntimeError(f"native block average failed with status {status}")
        return output

    def rgb16_lut(self, image: np.ndarray, tables: np.ndarray) -> np.ndarray:
        source = np.ascontiguousarray(image, dtype=np.uint16)
        lookup = np.ascontiguousarray(tables, dtype=np.uint16)
        if lookup.ndim != 2 or lookup.shape[0] != 3:
            raise ValueError("RGB lookup tables must have shape 3 by N")
        output = np.empty_like(source)
        status = self.library.nkcolor_rgb16_lut(
            self._u16_pointer(source),
            self._u16_pointer(output),
            source.size // 3,
            self._u16_pointer(lookup),
            lookup.shape[1],
        )
        if status:
            raise RuntimeError(f"native RGB lookup failed with status {status}")
        return output

    def gpu_available(self) -> bool:
        return bool(self.library.nkcolor_gpu_available())

    def gpu_name(self) -> str:
        length = int(self.library.nkcolor_gpu_name(_U8_POINTER(), 0))
        if not length:
            return ""
        buffer = (ctypes.c_uint8 * (length + 1))()
        self.library.nkcolor_gpu_name(buffer, len(buffer))
        return bytes(buffer[:length]).decode("utf-8", errors="replace")

    def gpu_rgb16_lut(self, image: np.ndarray, tables: np.ndarray) -> np.ndarray:
        source = np.ascontiguousarray(image, dtype=np.uint16)
        lookup = np.ascontiguousarray(tables, dtype=np.uint16)
        if lookup.ndim != 2 or lookup.shape[0] != 3:
            raise ValueError("RGB lookup tables must have shape 3 by N")
        output = np.empty_like(source)
        status = self.library.nkcolor_gpu_rgb16_lut(
            self._u16_pointer(source),
            self._u16_pointer(output),
            source.size // 3,
            self._u16_pointer(lookup),
            lookup.shape[1],
        )
        if status:
            raise RuntimeError(f"GPU RGB lookup failed with status {status}")
        return output

    def gpu_rgb16_to_rgb8(self, image: np.ndarray) -> np.ndarray:
        source = np.ascontiguousarray(image, dtype=np.uint16)
        output = np.empty(source.shape, dtype=np.uint8)
        status = self.library.nkcolor_gpu_rgb16_to_rgb8(
            self._u16_pointer(source),
            output.ctypes.data_as(_U8_POINTER),
            source.size,
        )
        if status:
            raise RuntimeError(f"GPU RGB conversion failed with status {status}")
        return output

    def configure_acceleration(self, cache_path: Optional[Path] = None, force: bool = False):
        from nkcolor.acceleration import analyze_acceleration

        with self.acceleration_lock:
            if self.acceleration is None or force:
                self.acceleration = analyze_acceleration(
                    self, cache_path=cache_path, force=force
                )
            return self.acceleration

    def _gpu_selected(self, operation: str, pixels: int) -> bool:
        if self.acceleration is None:
            return False
        choice = self.acceleration.get("operations", {}).get(operation, {})
        minimum = choice.get("minimum_pixels")
        return choice.get("backend") == "gpu" and minimum is not None and pixels >= minimum

    def optimized_rgb16_lut(self, image: np.ndarray, tables: np.ndarray) -> np.ndarray:
        pixels = np.asarray(image).size // 3
        if self._gpu_selected("rgb16_lut", pixels):
            try:
                return self.gpu_rgb16_lut(image, tables)
            except RuntimeError:
                pass
        return self.rgb16_lut(image, tables)

    def optimized_rgb16_to_rgb8(self, image: np.ndarray) -> np.ndarray:
        pixels = np.asarray(image).size // 3
        if self._gpu_selected("rgb16_to_rgb8", pixels):
            try:
                return self.gpu_rgb16_to_rgb8(image)
            except RuntimeError:
                pass
        return self.rgb16_to_rgb8(image)

    def output_edit(
        self,
        image: np.ndarray,
        tables: np.ndarray,
        grade_offsets: Optional[np.ndarray],
    ) -> np.ndarray:
        source = np.ascontiguousarray(image, dtype=np.uint16)
        lookup = np.ascontiguousarray(tables, dtype=np.uint16).reshape(3, 65_536)
        grades = None
        grade_pointer = _I32_POINTER()
        if grade_offsets is not None:
            grades = np.ascontiguousarray(grade_offsets, dtype=np.int32).reshape(65_536, 3)
            grade_pointer = grades.ctypes.data_as(_I32_POINTER)
        output = np.empty_like(source)
        status = self.library.nkcolor_output_edit_rgb16(
            self._u16_pointer(source),
            self._u16_pointer(output),
            source.size // 3,
            self._u16_pointer(lookup),
            grade_pointer,
        )
        if status:
            raise RuntimeError(f"native output edit failed with status {status}")
        return output

    def rgb16_to_rgb8(self, image: np.ndarray) -> np.ndarray:
        source = np.ascontiguousarray(image, dtype=np.uint16)
        output = np.empty(source.shape, dtype=np.uint8)
        status = self.library.nkcolor_rgb16_to_rgb8(
            self._u16_pointer(source),
            output.ctypes.data_as(_U8_POINTER),
            source.size,
        )
        if status:
            raise RuntimeError(f"native RGB conversion failed with status {status}")
        return output

    def scale_scan_codes(
        self,
        image: np.ndarray,
        source_scale: float,
        ratios: np.ndarray,
        native_max: int,
    ) -> np.ndarray:
        source = np.ascontiguousarray(image, dtype=np.uint16)
        ratios = np.ascontiguousarray(ratios, dtype=np.float32).reshape(3)
        output = np.empty_like(source)
        status = self.library.nkcolor_scale_scan_codes(
            self._u16_pointer(source),
            self._u16_pointer(output),
            source.size // 3,
            source_scale,
            ratios.ctypes.data_as(_F32_POINTER),
            native_max,
        )
        if status:
            raise RuntimeError(f"native scan scaling failed with status {status}")
        return output

    def curve_f32(self, values: np.ndarray, points) -> np.ndarray:
        source = np.ascontiguousarray(values, dtype=np.float32)
        control = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 2)
        output = np.empty_like(source)
        status = self.library.nkcolor_curve_f32(
            source.ctypes.data_as(_F32_POINTER),
            output.ctypes.data_as(_F32_POINTER),
            source.size,
            control.ctypes.data_as(_F32_POINTER),
            len(control),
        )
        if status:
            raise RuntimeError(f"native curve evaluation failed with status {status}")
        return output

    def finish_builder_tables(
        self,
        preoutput_tables: np.ndarray,
        fixed_output_table: np.ndarray,
        input_bits: int,
        output_bits: int,
    ) -> np.ndarray:
        preoutput = np.ascontiguousarray(preoutput_tables, dtype=np.uint16).reshape(3, 65_536)
        fixed = np.ascontiguousarray(fixed_output_table, dtype=np.uint16).reshape(65_536)
        output = np.empty((3, 1 << input_bits), dtype=np.uint16)
        status = self.library.nkcolor_finish_builder_tables(
            self._u16_pointer(preoutput),
            self._u16_pointer(fixed),
            self._u16_pointer(output),
            input_bits,
            output_bits,
        )
        if status:
            raise RuntimeError(f"native builder finish failed with status {status}")
        return output

    def analyze_prescan(
        self,
        image: np.ndarray,
        rect,
        exposure: np.ndarray,
        densities: np.ndarray,
        variant_id: int = 0,
    ) -> np.ndarray:
        source = np.ascontiguousarray(image, dtype=np.uint16)
        height, width = source.shape[:2]
        rectangle = np.ascontiguousarray(rect, dtype=np.uintp).reshape(4)
        exposure = np.ascontiguousarray(exposure, dtype=np.float64).reshape(3)
        densities = np.ascontiguousarray(densities, dtype=np.float64).reshape(3)
        output = np.empty(12, dtype=np.float64)
        if variant_id and self._variant_analyzer is None:
            raise RuntimeError("the native core lacks scanner-family meter analysis")
        if self._variant_analyzer is None:
            status = self.library.nkcolor_analyze_prescan_rgb16(
                self._u16_pointer(source),
                width,
                height,
                rectangle.ctypes.data_as(_USIZE_POINTER),
                exposure.ctypes.data_as(_F64_POINTER),
                densities.ctypes.data_as(_F64_POINTER),
                output.ctypes.data_as(_F64_POINTER),
            )
        else:
            status = self._variant_analyzer(
                self._u16_pointer(source),
                width,
                height,
                rectangle.ctypes.data_as(_USIZE_POINTER),
                exposure.ctypes.data_as(_F64_POINTER),
                densities.ctypes.data_as(_F64_POINTER),
                variant_id,
                output.ctypes.data_as(_F64_POINTER),
            )
        if status:
            raise RuntimeError(f"native prescan analysis failed with status {status}")
        return output

    def build_preoutput_tables(
        self,
        scalars: np.ndarray,
        control_x: np.ndarray,
        control_y: np.ndarray,
    ) -> np.ndarray:
        scalars = np.ascontiguousarray(scalars, dtype=np.float64).reshape(3, 7)
        control_x = np.ascontiguousarray(control_x, dtype=np.float64).reshape(3, 32)
        control_y = np.ascontiguousarray(control_y, dtype=np.float64).reshape(3, 32)
        output = np.empty((3, 65_536), dtype=np.uint16)
        status = self.library.nkcolor_build_preoutput_tables(
            scalars.ctypes.data_as(_F64_POINTER),
            control_x.ctypes.data_as(_F64_POINTER),
            control_y.ctypes.data_as(_F64_POINTER),
            self._u16_pointer(output),
        )
        if status:
            raise RuntimeError(f"native preoutput build failed with status {status}")
        return output

    def emulation_curve(
        self,
        density: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        curve_x: np.ndarray,
        curve_y: np.ndarray,
    ) -> np.ndarray:
        values = np.ascontiguousarray(density, dtype=np.float64)
        low = np.ascontiguousarray(low, dtype=np.float64).reshape(3)
        high = np.ascontiguousarray(high, dtype=np.float64).reshape(3)
        curve_x = np.ascontiguousarray(curve_x, dtype=np.float64)
        curve_y = np.ascontiguousarray(curve_y, dtype=np.float64)
        if curve_x.shape != curve_y.shape or curve_x.ndim != 2 or curve_x.shape[0] != 3:
            raise ValueError("emulation curves must have matching 3 by N shapes")
        output = np.empty(values.shape, dtype=np.uint16)
        status = self.library.nkcolor_emulation_curve_rgb16(
            values.ctypes.data_as(_F64_POINTER),
            self._u16_pointer(output),
            values.size // 3,
            low.ctypes.data_as(_F64_POINTER),
            high.ctypes.data_as(_F64_POINTER),
            curve_x.ctypes.data_as(_F64_POINTER),
            curve_y.ctypes.data_as(_F64_POINTER),
            curve_x.shape[1],
        )
        if status:
            raise RuntimeError(f"native emulation curve failed with status {status}")
        return output

    def emulation_default(
        self,
        source: np.ndarray,
        density_lut: np.ndarray,
        curve_x: np.ndarray,
        curve_y: np.ndarray,
        analysis_rect,
        reference_percentile: float,
        low_percentile: float,
        high_percentile: float,
        low_blend: float,
        low_base: float,
    ) -> np.ndarray:
        source = np.ascontiguousarray(source, dtype=np.uint16)
        height, width = source.shape[:2]
        density_lut = np.ascontiguousarray(density_lut, dtype=np.float32).reshape(65_536)
        curve_x = np.ascontiguousarray(curve_x, dtype=np.float64)
        curve_y = np.ascontiguousarray(curve_y, dtype=np.float64)
        rectangle = np.ascontiguousarray(analysis_rect, dtype=np.uintp).reshape(4)
        output = np.empty_like(source)
        status = self.library.nkcolor_emulation_default_rgb16(
            self._u16_pointer(source),
            self._u16_pointer(output),
            width,
            height,
            density_lut.ctypes.data_as(_F32_POINTER),
            curve_x.ctypes.data_as(_F64_POINTER),
            curve_y.ctypes.data_as(_F64_POINTER),
            curve_x.shape[1],
            rectangle.ctypes.data_as(_USIZE_POINTER),
            reference_percentile,
            low_percentile,
            high_percentile,
            low_blend,
            low_base,
        )
        if status:
            raise RuntimeError(f"native emulation pipeline failed with status {status}")
        return output


@lru_cache(maxsize=1)
def get_native_core() -> Optional[NativeCore]:
    path = _library_path()
    if path is None:
        return None
    try:
        return NativeCore(path)
    except (AttributeError, OSError, ValueError):
        return None
