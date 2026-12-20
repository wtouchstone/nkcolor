"""Small ctypes bridge for exact Rust image operations.

The shipped server runs its image work in this native library (user
direction, 2026-11-11: "we ship rust"). The Python implementations stay in
the repository as references for the tests. They run in only two cases:

- A test turns them on: the environment variable
  ``NKCOLOR_TEST_PYTHON_REFERENCE`` lets a test run continue without the
  library, and ``python_reference_for_tests()`` selects the Python path while
  the library is loaded. The server launcher ignores the environment
  variable, and no server code calls ``python_reference_for_tests()``.
- A setting selects the Python reference for a step whose Rust code does not
  match the reference bit for bit. Such a step is registered with
  ``exact=False``. ``set_python_reference_selector`` connects the setting.

In every other case, a step that needs the library raises
``NativeCoreUnavailable`` with the reason that the library did not load.
``native_status()`` reports the library and the implementation of each step.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import mmap
import os
from pathlib import Path
import sys
import threading
from typing import Callable, Dict, Iterable, Iterator, Optional

import numpy as np


#: Core functions version that this bridge needs.
CORE_VERSION = 2
#: Nikon CMS functions version that this bridge needs.
CMS_VERSION = 1
#: Set to a non-empty value in a test run to use the Python references when
#: the native library is missing. The server launcher ignores it.
TEST_REFERENCE_ENV = "NKCOLOR_TEST_PYTHON_REFERENCE"
#: Set to a non-empty value to treat the native library as missing.
DISABLE_ENV = "NKCOLOR_DISABLE_NATIVE_CORE"

_ANALYSIS_FUNCTIONS = (
    "nkcolor_banding_measure",
    "nkcolor_banding_apply",
    "nkcolor_roll_light",
    "nkcolor_roll_grey_scale",
    "nkcolor_roll_slope_factors",
    "nkcolor_code_counts_rgb16",
)
_PRECALIBRATION_FUNCTIONS = (
    "nkcolor_scale_exposures_rgb16",
    "nkcolor_correct_linear_f32",
    "nkcolor_corrected_codes_rgb16",
    "nkcolor_meter_percentiles_f32",
)
_CMS_FUNCTIONS = ("nkcolor_cml4_apply", "nkcolor_cml4_apply_variant")
#: Packed TIFF file formats (2026-11-11), called through ``native_formats``.
_FORMATS_FUNCTIONS = ("nkcolor_formats_call", "nkcolor_formats_free", "nkcolor_formats_version")
#: File-format interface version that this bridge needs.
FORMATS_VERSION = 1


class _FormatsBuffer(ctypes.Structure):
    _fields_ = (
        ("data", ctypes.c_void_p),
        ("length", ctypes.c_size_t),
        ("capacity", ctypes.c_size_t),
    )


class NativeCoreUnavailable(RuntimeError):
    """A step needs the native library, and the library did not load."""


@dataclass(frozen=True)
class NativeStep:
    """One step of the work that runs in the native library.

    ``exact`` is True when the Rust code gives the same bytes as the Python
    reference. Only a step with ``exact=False`` can be set to run its Python
    reference (user direction, 2026-11-11).
    """

    name: str
    description: str
    exact: bool = True


_STEPS: Dict[str, NativeStep] = {}


def register_step(name: str, description: str, *, exact: bool = True) -> NativeStep:
    """Add a native-backed step. A later step registers here before it calls
    ``get_native_core(name)``."""
    step = NativeStep(str(name), str(description), bool(exact))
    current = _STEPS.get(step.name)
    if current is not None and current != step:
        raise ValueError(f"the native step {step.name} is already registered differently")
    _STEPS[step.name] = step
    return step


def native_steps() -> Dict[str, NativeStep]:
    """All registered native-backed steps, by name."""
    return dict(_STEPS)


for _name, _description in (
    ("preview_sizes", "Reduces a scan to its preview sizes by block averages."),
    ("curve", "Evaluates a monotone curve on floating-point values."),
    ("rgb16_to_rgb8", "Converts 16-bit display pixels to 8-bit pixels."),
    ("nikon_tables", "Applies Nikon's rendered tables to the scan codes."),
    ("light_conversion", "Applies the light, film-process and grey-line conversion tables."),
    ("scan_codes", "Scales scan pixels to Nikon's exposure codes."),
    ("precalibration", "Applies the pre-calibration curves and matrix."),
    ("meter_percentiles", "Finds the density percentiles of the meter scan."),
    ("exposure_scale", "Puts a scan at Nikon Scan's exposures."),
    ("frame_setup", "Runs the pixel steps of Nikon's frame setup."),
    ("emulation_curve", "Applies the pixels-only Nikon curve."),
    ("emulation_default", "Renders a file without Nikon data with the default curve."),
    ("output_edit", "Applies the output edit tables and colour grading."),
    ("banding", "Measures and corrects the banding of one scan."),
    ("roll_light", "Finds the tungsten-lit frames of a roll."),
    ("roll_grey", "Finds the grey scale of a roll."),
    ("roll_slopes", "Measures a roll's ECN-2 slope factors from its grey scale."),
    ("histogram", "Counts the scan codes of the editor's density histogram."),
    ("cms", "Runs Nikon's colour management."),
):
    register_step(_name, _description)
del _name, _description


NATIVE_ROOT = Path(__file__).resolve().parent / "_native"
_U8_POINTER = ctypes.POINTER(ctypes.c_uint8)
_U16_POINTER = ctypes.POINTER(ctypes.c_uint16)
_U64_POINTER = ctypes.POINTER(ctypes.c_uint64)
_I32_POINTER = ctypes.POINTER(ctypes.c_int32)
_USIZE_POINTER = ctypes.POINTER(ctypes.c_size_t)
_F64_POINTER = ctypes.POINTER(ctypes.c_double)
_F32_POINTER = ctypes.POINTER(ctypes.c_float)


def file_backed(value: object) -> bool:
    """True when ``value`` is, or is a view of, a file mapped into memory."""
    while value is not None:
        if isinstance(value, (np.memmap, mmap.mmap)):
            return True
        value = getattr(value, "base", None)
    return False


def _in_memory(image: np.ndarray) -> np.ndarray:
    """``image`` as a C-contiguous uint16 array in memory.

    The native steps split their rows over worker threads. On a scan file
    mapped into memory those threads read the disk at far-apart places at
    once: on a Windows hard disk each 375 MB scan took about 40 s, and every
    other native step waited behind it (performance trace, 2026-11-05). So a
    mapped image is first copied here, on one thread, in file order.
    """
    value = np.asarray(image)
    if file_backed(value):
        return np.array(value, dtype=np.uint16, order="C", copy=True)
    return np.ascontiguousarray(value, dtype=np.uint16)


def _library_names() -> tuple:
    return {
        "darwin": ("libnkcolor_native.dylib",),
        "win32": ("nkcolor_native.dll",),
    }.get(sys.platform, ("libnkcolor_native.so",))


def _library_path() -> Optional[Path]:
    if os.environ.get(DISABLE_ENV):
        return None
    names = _library_names()
    return next((NATIVE_ROOT / name for name in names if (NATIVE_ROOT / name).is_file()), None)


class NativeCore:
    """Checked NumPy wrappers around the Rust core functions."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.library = ctypes.CDLL(str(self.path))
        self.library.nkcolor_core_version.restype = ctypes.c_uint32
        self.version = int(self.library.nkcolor_core_version())
        if self.version != CORE_VERSION:
            raise ValueError(
                f"The library has core version {self.version}, and this server needs "
                f"version {CORE_VERSION}."
            )
        self.library.nkcolor_cml4_version.restype = ctypes.c_uint32
        self.cms_version = int(self.library.nkcolor_cml4_version())
        if self.cms_version != CMS_VERSION:
            raise ValueError(
                f"The library has Nikon CMS version {self.cms_version}, and this server "
                f"needs version {CMS_VERSION}."
            )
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
        # Nikon's slide tables (2026-11-13, ``nkcolor.nikon.slides``)
        self.library.nkcolor_slide_tables.argtypes = (
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            _U16_POINTER,
        )
        self.library.nkcolor_slide_tables.restype = ctypes.c_int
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
        self._require(("nkcolor_analyze_prescan_variant_rgb16",))
        self._variant_analyzer = self.library.nkcolor_analyze_prescan_variant_rgb16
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
        # Roll analysis and per-frame banding (2026-11-03). The server has no
        # Python fallback (2026-11-11), so a library without them does not load.
        self._require(_ANALYSIS_FUNCTIONS)
        self.analysis = True
        self._bind_analysis()
        # Exposure scale and pre-calibration pixel steps (2026-11-03).
        self._require(_PRECALIBRATION_FUNCTIONS)
        self.precalibration = True
        self._bind_precalibration()
        self._require(_CMS_FUNCTIONS)
        self._bind_cms()
        # Colour fringe correction (2026-11-11).
        self.fringe = getattr(self.library, "nkcolor_fringe_measure", None) is not None
        if self.fringe:
            self._bind_fringe()
        # Optical dust/heal fill (2026-12-16). Vendored PatchMatch.
        self.heal = getattr(self.library, "nkcolor_heal_patchmatch", None) is not None
        if self.heal:
            self._bind_heal()
        # Packed TIFF reader and writer, member cache and verification
        # receipts (2026-11-11). The server has no Python path for them.
        self._require(_FORMATS_FUNCTIONS)
        self._bind_formats()
        # Full-size pixel steps: rotation, highlight recovery, LCH and HSL,
        # Digital DEE (2026-11-11). The server has no Python path for them.
        from . import native_pixels

        self._require(native_pixels.FUNCTIONS)
        native_pixels.bind(self.library)
        # Image codecs and reductions (2026-11-11). Their Python references
        # are in ``codecs_reference``, for the tests.
        from . import native_codecs

        self._require(native_codecs.FUNCTIONS)
        native_codecs.bind(self.library)
        # Capture preparation and roll analysis steps (2026-11-13). Their
        # Python references stay next to their callers, for the tests.
        from . import native_prepare

        self._require(native_prepare.FUNCTIONS)
        native_prepare.bind(self.library)

    def lch(self, image: np.ndarray, **settings) -> np.ndarray:
        """The LCH and HSL output edits (``native_pixels.lch``). The output
        edit package reaches the library only through this module."""
        from . import native_pixels

        return native_pixels.lch(self, image, **settings)

    def _bind_fringe(self) -> None:
        size, i64 = ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64)
        signatures = {
            "nkcolor_fringe_measure": (
                _U16_POINTER, size, size, size, size, ctypes.c_double, size, size,
                _F64_POINTER, _F64_POINTER, _F64_POINTER, i64, _F64_POINTER),
            "nkcolor_fringe_apply": (
                _U16_POINTER, size, size, size, size, _U16_POINTER, size, size,
                ctypes.c_double, size, size, _F64_POINTER, _F64_POINTER, _F64_POINTER, i64,
                _F64_POINTER),
        }
        for name, argtypes in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = argtypes
            function.restype = ctypes.c_int

    def _bind_heal(self) -> None:
        size = ctypes.c_size_t
        self.library.nkcolor_heal_patchmatch.argtypes = (
            _F32_POINTER, _U8_POINTER, size, size, size, size)
        self.library.nkcolor_heal_patchmatch.restype = ctypes.c_int
        self.refine_dust = getattr(self.library, "nkcolor_refine_dust_mask", None) is not None
        if self.refine_dust:
            self.library.nkcolor_refine_dust_mask.argtypes = (
                _U16_POINTER, _U8_POINTER, _U8_POINTER,
                size, size, size,
                ctypes.c_float, ctypes.c_float, ctypes.c_float,
            )
            self.library.nkcolor_refine_dust_mask.restype = ctypes.c_int
        self.refine_dust_with_stride = (
            getattr(self.library, "nkcolor_refine_dust_mask_with_stride", None) is not None
        )
        if self.refine_dust_with_stride:
            self.library.nkcolor_refine_dust_mask_with_stride.argtypes = (
                _U16_POINTER, _U8_POINTER, _U8_POINTER,
                size, size, size,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, size,
            )
            self.library.nkcolor_refine_dust_mask_with_stride.restype = ctypes.c_int
        self.detect_optical = getattr(self.library, "nkcolor_detect_optical_dust", None) is not None
        if self.detect_optical:
            self.library.nkcolor_detect_optical_dust.argtypes = (
                _U16_POINTER, size, size, size, _U8_POINTER,
            )
            self.library.nkcolor_detect_optical_dust.restype = ctypes.c_int
        self.detect_optical_with_dmax = (
            getattr(self.library, "nkcolor_detect_optical_dust_with_dmax", None) is not None
        )
        if self.detect_optical_with_dmax:
            self.library.nkcolor_detect_optical_dust_with_dmax.argtypes = (
                _U16_POINTER, size, size, size, ctypes.c_float, _U8_POINTER,
            )
            self.library.nkcolor_detect_optical_dust_with_dmax.restype = ctypes.c_int
        self.detect_optical_ml = (
            getattr(self.library, "nkcolor_detect_optical_dust_ml", None) is not None
        )
        if self.detect_optical_ml:
            self.library.nkcolor_detect_optical_dust_ml.argtypes = (
                _U16_POINTER, size, size, size, _U8_POINTER,
            )
            self.library.nkcolor_detect_optical_dust_ml.restype = ctypes.c_int
        self.detect_optical_ml_with_dmax = (
            getattr(self.library, "nkcolor_detect_optical_dust_ml_with_dmax", None) is not None
        )
        if self.detect_optical_ml_with_dmax:
            self.library.nkcolor_detect_optical_dust_ml_with_dmax.argtypes = (
                _U16_POINTER, size, size, size, ctypes.c_float, _U8_POINTER,
            )
            self.library.nkcolor_detect_optical_dust_ml_with_dmax.restype = ctypes.c_int
        self.nearest_shift = getattr(self.library, "nkcolor_nearest_clean_shift", None) is not None
        if self.nearest_shift:
            self.library.nkcolor_nearest_clean_shift.argtypes = (
                _U8_POINTER, _U8_POINTER, size, size, size,
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            )
            self.library.nkcolor_nearest_clean_shift.restype = ctypes.c_int
        self.heal_optical_fn = getattr(self.library, "nkcolor_heal_optical", None) is not None
        if self.heal_optical_fn:
            self.library.nkcolor_heal_optical.argtypes = (
                _U16_POINTER, _U8_POINTER, size, size, size,
            )
            self.library.nkcolor_heal_optical.restype = ctypes.c_int
        self.dilate_mask_cross_fn = (
            getattr(self.library, "nkcolor_dilate_mask_cross", None) is not None
        )
        if self.dilate_mask_cross_fn:
            self.library.nkcolor_dilate_mask_cross.argtypes = (
                _U8_POINTER, _U8_POINTER, size, size, size,
            )
            self.library.nkcolor_dilate_mask_cross.restype = ctypes.c_int
        self.apply_healed_roi_fn = (
            getattr(self.library, "nkcolor_apply_healed_roi_to_preview", None) is not None
        )
        if self.apply_healed_roi_fn:
            self.library.nkcolor_apply_healed_roi_to_preview.argtypes = (
                _U16_POINTER, _U16_POINTER,
                size, size, size, size, size,
                size, size,
                _U16_POINTER, size, size, size,
            )
            self.library.nkcolor_apply_healed_roi_to_preview.restype = ctypes.c_int

    def detect_optical_dust(
        self, rgb: np.ndarray, *, dmax_ceiling: Optional[float] = None
    ) -> np.ndarray:
        """Detect optical dust and hairs across the full frame in Rust."""
        if not getattr(self, "detect_optical", False):
            raise RuntimeError("native detect_optical_dust is not available")
        source = np.ascontiguousarray(rgb, dtype=np.uint16)
        if source.ndim != 3 or source.shape[2] < 3:
            raise ValueError("the dust source must be a uint16 RGB image")
        out = np.zeros(source.shape[:2], dtype=np.uint8)
        dmax = float(dmax_ceiling) if dmax_ceiling is not None else 0.0
        if dmax > 0.0 and getattr(self, "detect_optical_with_dmax", False):
            status = self.library.nkcolor_detect_optical_dust_with_dmax(
                source.ctypes.data_as(_U16_POINTER),
                source.shape[0],
                source.shape[1],
                source.shape[2],
                ctypes.c_float(dmax),
                out.ctypes.data_as(_U8_POINTER),
            )
        else:
            status = self.library.nkcolor_detect_optical_dust(
                source.ctypes.data_as(_U16_POINTER),
                source.shape[0],
                source.shape[1],
                source.shape[2],
                out.ctypes.data_as(_U8_POINTER),
            )
        if status != 0:
            raise RuntimeError(f"native detect_optical_dust failed with status {status}")
        return out.astype(bool)

    def detect_optical_dust_ml(
        self, rgb: np.ndarray, *, dmax_ceiling: Optional[float] = None
    ) -> np.ndarray:
        """Detect optical dust and hairs across the full frame using the v5 Tier-2 Cascade (`NKDTRE05` + `NKDCNN05`) in Rust."""
        if not getattr(self, "detect_optical_ml", False):
            raise RuntimeError("native detect_optical_dust_ml is not available")
        source = np.ascontiguousarray(rgb, dtype=np.uint16)
        if source.ndim != 3 or source.shape[2] < 3:
            raise ValueError("the dust source must be a uint16 RGB image")
        out = np.zeros(source.shape[:2], dtype=np.uint8)
        dmax = float(dmax_ceiling) if dmax_ceiling is not None else 0.0
        if dmax > 0.0 and getattr(self, "detect_optical_ml_with_dmax", False):
            status = self.library.nkcolor_detect_optical_dust_ml_with_dmax(
                source.ctypes.data_as(_U16_POINTER),
                source.shape[0],
                source.shape[1],
                source.shape[2],
                ctypes.c_float(dmax),
                out.ctypes.data_as(_U8_POINTER),
            )
        else:
            status = self.library.nkcolor_detect_optical_dust_ml(
                source.ctypes.data_as(_U16_POINTER),
                source.shape[0],
                source.shape[1],
                source.shape[2],
                out.ctypes.data_as(_U8_POINTER),
            )
        if status != 0:
            raise RuntimeError(f"native detect_optical_dust_ml failed with status {status}")
        return out.astype(bool)

    def refine_dust_mask(
        self,
        rgb: np.ndarray,
        painted: np.ndarray,
        sign: float = 1.0,
        seed_bar: float = 2.6,
        grow_floor: float = 1.55,
        full_long_edge: int = 0,
    ) -> np.ndarray:
        """Snap user-painted dust hint pixels to dust/hair edges in Rust."""
        if not getattr(self, "refine_dust", False):
            raise RuntimeError("native refine_dust_mask is not available")
        source = np.ascontiguousarray(rgb, dtype=np.uint16)
        if source.ndim != 3 or source.shape[2] < 3:
            raise ValueError("the dust source must be a uint16 RGB image")
        mask = np.ascontiguousarray(painted, dtype=np.uint8)
        if mask.shape != source.shape[:2]:
            raise ValueError("the painted mask must match the image height and width")
        out = np.zeros(mask.shape, dtype=np.uint8)
        if not mask.any():
            return out.astype(bool)
        edge = int(full_long_edge or 0)
        if edge > 0 and getattr(self, "refine_dust_with_stride", False):
            status = self.library.nkcolor_refine_dust_mask_with_stride(
                source.ctypes.data_as(_U16_POINTER),
                mask.ctypes.data_as(_U8_POINTER),
                out.ctypes.data_as(_U8_POINTER),
                source.shape[0],
                source.shape[1],
                source.shape[2],
                float(sign),
                float(seed_bar),
                float(grow_floor),
                edge,
            )
        else:
            status = self.library.nkcolor_refine_dust_mask(
                source.ctypes.data_as(_U16_POINTER),
                mask.ctypes.data_as(_U8_POINTER),
                out.ctypes.data_as(_U8_POINTER),
                source.shape[0],
                source.shape[1],
                source.shape[2],
                float(sign),
                float(seed_bar),
                float(grow_floor),
            )
        if status:
            raise RuntimeError(f"native dust mask refinement failed with status {status}")
        return out.astype(bool)

    def nearest_clean_shift(
        self, clean: np.ndarray, hole: np.ndarray, limit: int = 60
    ) -> Optional[Tuple[int, int]]:
        """Find the nearest (dy, dx) offset in Rust that covers ``hole`` with ``clean``."""
        if not getattr(self, "nearest_shift", False):
            return None
        clean_u8 = np.ascontiguousarray(clean, dtype=np.uint8)
        hole_u8 = np.ascontiguousarray(hole, dtype=np.uint8)
        if clean_u8.shape != hole_u8.shape or clean_u8.ndim != 2:
            raise ValueError("clean and hole must share a 2D shape")
        dy = ctypes.c_int32()
        dx = ctypes.c_int32()
        status = self.library.nkcolor_nearest_clean_shift(
            clean_u8.ctypes.data_as(_U8_POINTER),
            hole_u8.ctypes.data_as(_U8_POINTER),
            clean_u8.shape[0],
            clean_u8.shape[1],
            int(limit),
            ctypes.byref(dy),
            ctypes.byref(dx),
        )
        if status == 0:
            return int(dy.value), int(dx.value)
        return None

    def heal_optical(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Run full optical dust heal (dilation, PatchMatch, grain) in Rust."""
        if not getattr(self, "heal_optical_fn", False):
            raise RuntimeError("native nkcolor_heal_optical is not available")
        out = np.ascontiguousarray(rgb, dtype=np.uint16).copy()
        if out.ndim != 3 or out.shape[2] < 3:
            raise ValueError("the heal image must be a uint16 RGB image")
        mask_u8 = np.ascontiguousarray(mask, dtype=np.uint8)
        if mask_u8.shape != out.shape[:2]:
            raise ValueError("the heal mask must match the image height and width")
        if not mask_u8.any():
            return out
        status = self.library.nkcolor_heal_optical(
            out.ctypes.data_as(_U16_POINTER),
            mask_u8.ctypes.data_as(_U8_POINTER),
            out.shape[0],
            out.shape[1],
            out.shape[2],
        )
        if status:
            raise RuntimeError(f"native heal_optical failed with status {status}")
        return out

    def dilate_mask_cross(self, mask: np.ndarray, iterations: int = 2) -> np.ndarray:
        """Apply 3x3 cross dilation to a 2D bool/uint8 mask in Rust."""
        if not getattr(self, "dilate_mask_cross_fn", False):
            raise RuntimeError("native nkcolor_dilate_mask_cross is not available")
        mask_u8 = np.ascontiguousarray(mask, dtype=np.uint8)
        if mask_u8.ndim != 2:
            raise ValueError("the dilation mask must be 2D")
        out = np.zeros_like(mask_u8)
        if not mask_u8.any():
            return out.astype(bool)
        status = self.library.nkcolor_dilate_mask_cross(
            mask_u8.ctypes.data_as(_U8_POINTER),
            out.ctypes.data_as(_U8_POINTER),
            mask_u8.shape[0],
            mask_u8.shape[1],
            int(iterations),
        )
        if status:
            raise RuntimeError(f"native dilate_mask_cross failed with status {status}")
        return out.astype(bool)

    def apply_healed_roi_to_preview(
        self,
        orig_roi: np.ndarray,
        healed_roi: np.ndarray,
        roi_y0: int,
        roi_x0: int,
        full_shape: Tuple[int, int],
        preview: np.ndarray,
    ) -> np.ndarray:
        """Project a full-res healed ROI delta into ``preview`` in place in Rust."""
        if not getattr(self, "apply_healed_roi_fn", False):
            raise RuntimeError("native nkcolor_apply_healed_roi_to_preview is not available")
        orig = np.ascontiguousarray(orig_roi, dtype=np.uint16)
        healed = np.ascontiguousarray(healed_roi, dtype=np.uint16)
        prev = np.ascontiguousarray(preview, dtype=np.uint16)
        if orig.shape != healed.shape or orig.ndim != 3 or orig.shape[2] < 3:
            raise ValueError("orig_roi and healed_roi must be matching uint16 RGB images")
        if prev.ndim != 3 or prev.shape[2] < 3:
            raise ValueError("preview must be a uint16 RGB image")
        status = self.library.nkcolor_apply_healed_roi_to_preview(
            orig.ctypes.data_as(_U16_POINTER),
            healed.ctypes.data_as(_U16_POINTER),
            int(roi_y0),
            int(roi_x0),
            orig.shape[0],
            orig.shape[1],
            orig.shape[2],
            int(full_shape[0]),
            int(full_shape[1]),
            prev.ctypes.data_as(_U16_POINTER),
            prev.shape[0],
            prev.shape[1],
            prev.shape[2],
        )
        if status:
            raise RuntimeError(f"native apply_healed_roi_to_preview failed with status {status}")
        return prev

    def heal_patchmatch(self, image: np.ndarray, hole: np.ndarray) -> np.ndarray:
        """Fill the hole pixels of float32 RGB ``image`` with PatchMatch.

        ``hole`` is a uint8 mask of the same height and width, nonzero to
        rebuild. Returns a new array; ``image`` is unchanged."""
        source = np.ascontiguousarray(image, dtype=np.float32)
        if source.ndim != 3 or source.shape[2] < 3:
            raise ValueError("the heal source must be a float32 RGB image")
        mask = np.ascontiguousarray(hole, dtype=np.uint8)
        if mask.shape != source.shape[:2]:
            raise ValueError("the heal mask must match the image height and width")
        if not mask.any():
            return source.copy()
        out = source.copy()
        status = self.library.nkcolor_heal_patchmatch(
            out.ctypes.data_as(_F32_POINTER), mask.ctypes.data_as(_U8_POINTER),
            out.shape[0], out.shape[1],
            out.strides[0] // 4, out.strides[1] // 4,
        )
        if status:
            raise RuntimeError(f"native heal fill failed with status {status}")
        return out

    def _bind_formats(self) -> None:
        self.library.nkcolor_formats_version.restype = ctypes.c_uint32
        version = int(self.library.nkcolor_formats_version())
        if version != FORMATS_VERSION:
            raise ValueError(
                f"The library has file-format version {version}, and this server needs "
                f"version {FORMATS_VERSION}."
            )
        self.library.nkcolor_formats_call.argtypes = (
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_FormatsBuffer),
        )
        self.library.nkcolor_formats_call.restype = ctypes.c_int32
        self.library.nkcolor_formats_free.argtypes = (_FormatsBuffer,)
        self.library.nkcolor_formats_free.restype = None

    def formats_call(self, op: str, request: bytes, progress=None):
        """Run one file-format operation (``native_formats``). Returns the
        status and the framed answer."""
        answer = _FormatsBuffer()
        name = op.encode("ascii")
        callback = None if progress is None else ctypes.cast(progress, ctypes.c_void_p)
        status = self.library.nkcolor_formats_call(
            name, len(name), request, len(request), callback, None, ctypes.byref(answer)
        )
        try:
            data = ctypes.string_at(answer.data, answer.length) if answer.data else b""
        finally:
            self.library.nkcolor_formats_free(answer)
        return int(status), data

    def _require(self, names: Iterable[str]) -> None:
        """Refuse a library that lacks one of ``names``."""
        missing = [name for name in names if getattr(self.library, name, None) is None]
        if missing:
            raise ValueError(f"The library lacks the functions {', '.join(missing)}.")

    def _bind_cms(self) -> None:
        u16 = _U16_POINTER
        self.library.nkcolor_cml4_apply.argtypes = (u16, u16, ctypes.c_size_t)
        self.library.nkcolor_cml4_apply.restype = ctypes.c_int
        self.library.nkcolor_cml4_apply_variant.argtypes = (
            u16, u16, ctypes.c_size_t, ctypes.c_uint8,
        )
        self.library.nkcolor_cml4_apply_variant.restype = ctypes.c_int

    def _bind_precalibration(self) -> None:
        size = ctypes.c_size_t
        correction = (ctypes.c_uint32, _F32_POINTER, _F32_POINTER, _F32_POINTER, _F32_POINTER,
                      _F32_POINTER, _USIZE_POINTER, _F64_POINTER, size)
        signatures = {
            "nkcolor_scale_exposures_rgb16": (
                _U16_POINTER, size, size, size, size, _F64_POINTER, _U16_POINTER),
            "nkcolor_correct_linear_f32": (_F32_POINTER, _F32_POINTER, size) + correction,
            "nkcolor_corrected_codes_rgb16": (
                _U16_POINTER, _U16_POINTER, size, ctypes.c_float, _F32_POINTER,
                ctypes.c_uint32) + correction,
            "nkcolor_meter_percentiles_f32": (
                _F32_POINTER, size, size, _USIZE_POINTER, ctypes.c_uint8, _F64_POINTER,
                _F64_POINTER),
        }
        for name, argtypes in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = argtypes
            function.restype = ctypes.c_int

    def _bind_analysis(self) -> None:
        size, u8 = ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint8)
        i64 = ctypes.POINTER(ctypes.c_int64)
        signatures = {
            "nkcolor_banding_measure": (
                _U16_POINTER, size, size, size, size, size, size, _F64_POINTER, i64),
            "nkcolor_banding_apply": (
                _U16_POINTER, size, size, size, size, _U16_POINTER, size, size, size, size,
                _F64_POINTER),
            "nkcolor_roll_light": (
                _F64_POINTER, _USIZE_POINTER, size, _F64_POINTER, u8, _F64_POINTER),
            "nkcolor_roll_grey_scale": (
                _F64_POINTER, _F64_POINTER, _USIZE_POINTER, size, _F64_POINTER,
                _USIZE_POINTER, _USIZE_POINTER),
            "nkcolor_roll_slope_factors": (
                _F64_POINTER, size, _F64_POINTER, _F64_POINTER, size, _F64_POINTER),
            "nkcolor_code_counts_rgb16": (_U16_POINTER, size, size, size, size, _U64_POINTER),
        }
        for name, argtypes in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = argtypes
            function.restype = ctypes.c_int

        # Single-pass sequential streaming TIFF reader (stream_scan.rs).
        if hasattr(self.library, "nkcolor_stream_read_tiff"):
            self.library.nkcolor_stream_read_tiff.argtypes = (
                ctypes.c_char_p, size, size, size, ctypes.c_uint8,
            )
            self.library.nkcolor_stream_read_tiff.restype = ctypes.c_void_p
            self.library.nkcolor_stream_read_tiff_meta.argtypes = (
                ctypes.c_void_p, _USIZE_POINTER, _F64_POINTER, ctypes.c_char_p,
            )
            self.library.nkcolor_stream_read_tiff_meta.restype = ctypes.c_int
            self.library.nkcolor_stream_read_tiff_copy.argtypes = (
                ctypes.c_void_p, _U16_POINTER, size, _U16_POINTER, size,
            )
            self.library.nkcolor_stream_read_tiff_copy.restype = ctypes.c_int
            self.library.nkcolor_stream_read_tiff_free.argtypes = (ctypes.c_void_p,)
            self.library.nkcolor_stream_read_tiff_free.restype = None

    @staticmethod
    def _u16_pointer(value: np.ndarray):
        return value.ctypes.data_as(_U16_POINTER)

    def block_average(self, image: np.ndarray, step: int) -> np.ndarray:
        source = _in_memory(image)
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
        source = _in_memory(image)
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

    @staticmethod
    def _scan_view(image: np.ndarray, *, in_memory: bool = True):
        """A uint16 H by W by C (C >= 3) array whose samples the library can
        step through, and its row and pixel strides in samples.

        A mapped scan file is copied into memory in file order first
        (``_in_memory``), unless the step reads it in file order itself.
        """
        view = np.asarray(image)
        if view.dtype != np.uint16 or view.ndim != 3 or view.shape[2] < 3:
            raise TypeError("the scan must be an H by W by 3 or 4 uint16 image")
        if in_memory and file_backed(view):
            view = np.array(view, order="C", copy=True)
        strides = view.strides
        if strides[2] != 2 or strides[0] <= 0 or strides[1] <= 0 or strides[0] % 2 or strides[1] % 2:
            view = np.ascontiguousarray(view)
            strides = view.strides
        return view, strides[0] // 2, strides[1] // 2

    @staticmethod
    def _rows(frames, width: int):
        """Frames of rows as one contiguous float64 buffer and the row counts."""
        arrays = [np.asarray(frame, dtype=np.float64).reshape(-1, width) for frame in frames]
        counts = np.array([len(array) for array in arrays], dtype=np.uintp)
        values = np.ascontiguousarray(np.concatenate(arrays) if arrays else np.zeros((0, width)))
        return values, counts

    def banding_measure(self, image: np.ndarray, bands: int, segments: int, levels: int, period: int):
        view, row_stride, pixel_stride = self._scan_view(image)
        table = np.zeros((3, bands, segments, period, levels), dtype=np.float64)
        counts = np.zeros((3, bands, segments, levels), dtype=np.int64)
        status = self.library.nkcolor_banding_measure(
            self._u16_pointer(view), view.shape[0], view.shape[1], row_stride, pixel_stride,
            bands, segments, table.ctypes.data_as(_F64_POINTER),
            counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        if status:
            raise RuntimeError(f"native banding measurement failed with status {status}")
        return table, counts

    def banding_apply(self, image: np.ndarray, table: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Correct the first three channels of ``image`` into ``out``, which
        must already hold any other channels."""
        view, row_stride, pixel_stride = self._scan_view(image)
        target = np.asarray(out)
        if (
            target.dtype != np.uint16 or target.shape[:2] != view.shape[:2] or target.shape[2] < 3
            or not target.flags.writeable or target.strides[2] != 2
            or target.strides[0] <= 0 or target.strides[1] <= 0
        ):
            raise TypeError("the output must be a writable uint16 image of the same size")
        lookup = np.ascontiguousarray(table, dtype=np.float64)
        status = self.library.nkcolor_banding_apply(
            self._u16_pointer(view), view.shape[0], view.shape[1], row_stride, pixel_stride,
            self._u16_pointer(target), target.strides[0] // 2, target.strides[1] // 2,
            lookup.shape[1], lookup.shape[2], lookup.ctypes.data_as(_F64_POINTER),
        )
        if status:
            raise RuntimeError(f"native banding correction failed with status {status}")
        return out

    def fringe_measure(self, image: np.ndarray, px: float, rows: int, columns: int):
        """The colour fringe of a rendered picture: scale, loss, blur, counts, grey."""
        view, row_stride, pixel_stride = self._scan_view(image)
        scale, blur, grey = (np.zeros(2, dtype=np.float64) for _ in range(3))
        loss = np.zeros((2, rows, columns), dtype=np.float64)
        counts = np.zeros((rows, columns), dtype=np.int64)
        status = self.library.nkcolor_fringe_measure(
            self._u16_pointer(view), view.shape[0], view.shape[1], row_stride, pixel_stride,
            float(px), rows, columns, scale.ctypes.data_as(_F64_POINTER),
            loss.ctypes.data_as(_F64_POINTER), blur.ctypes.data_as(_F64_POINTER),
            counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), grey.ctypes.data_as(_F64_POINTER),
        )
        if status:
            raise RuntimeError(f"native colour fringe measurement failed with status {status}")
        return scale, loss, blur, counts, grey

    def fringe_apply(self, image: np.ndarray, px: float, scale, loss, blur, counts, grey,
                     out: np.ndarray) -> np.ndarray:
        """Correct the first three channels of ``image`` into ``out``, which
        must be a separate array that already holds any other channels."""
        view, row_stride, pixel_stride = self._scan_view(image)
        target = np.asarray(out)
        if (
            target.dtype != np.uint16 or target.shape[:2] != view.shape[:2] or target.shape[2] < 3
            or not target.flags.writeable or target.strides[2] != 2
            or target.strides[0] <= 0 or target.strides[1] <= 0 or np.shares_memory(target, view)
        ):
            raise TypeError("the output must be a separate writable uint16 image of the same size")
        loss = np.ascontiguousarray(loss, dtype=np.float64)
        counts = np.ascontiguousarray(counts, dtype=np.int64)
        if loss.ndim != 3 or loss.shape[0] != 2 or counts.shape != loss.shape[1:]:
            raise ValueError("the colour fringe measurement has the wrong shape")
        values = [np.ascontiguousarray(v, dtype=np.float64).reshape(2) for v in (scale, blur, grey)]
        status = self.library.nkcolor_fringe_apply(
            self._u16_pointer(view), view.shape[0], view.shape[1], row_stride, pixel_stride,
            self._u16_pointer(target), target.strides[0] // 2, target.strides[1] // 2,
            float(px), loss.shape[1], loss.shape[2], values[0].ctypes.data_as(_F64_POINTER),
            loss.ctypes.data_as(_F64_POINTER), values[1].ctypes.data_as(_F64_POINTER),
            counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), values[2].ctypes.data_as(_F64_POINTER),
        )
        if status:
            raise RuntimeError(f"native colour fringe correction failed with status {status}")
        return out

    def roll_light(self, densities):
        values, counts = self._rows(densities, 3)
        frames = len(counts)
        shifts = np.zeros((frames, 2), dtype=np.float64)
        tungsten = np.zeros(frames, dtype=np.uint8)
        cut = ctypes.c_double(0.0)
        status = self.library.nkcolor_roll_light(
            values.ctypes.data_as(_F64_POINTER), counts.ctypes.data_as(_USIZE_POINTER), frames,
            shifts.ctypes.data_as(_F64_POINTER), tungsten.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(cut),
        )
        if status:
            raise ValueError("every frame needs picture pixels")
        return shifts, tungsten.astype(bool), float(cut.value)

    _GREY_ERRORS = {
        3: "the roll has no picture pixels to analyze",
        4: "the roll has no usable density range",
        5: "the roll has too few pixels to find a grey scale",
    }

    def roll_grey_scale(self, densities, weights):
        values, counts = self._rows(densities, 3)
        weight_values, weight_counts = self._rows(weights, 1)
        if not np.array_equal(counts, weight_counts):
            raise ValueError("each frame needs one weight per pixel")
        points = np.zeros((4, 32), dtype=np.float64)
        found, used = ctypes.c_size_t(0), ctypes.c_size_t(0)
        status = self.library.nkcolor_roll_grey_scale(
            values.ctypes.data_as(_F64_POINTER), weight_values.ctypes.data_as(_F64_POINTER),
            counts.ctypes.data_as(_USIZE_POINTER), len(counts),
            points.ctypes.data_as(_F64_POINTER), ctypes.byref(found), ctypes.byref(used),
        )
        if status in self._GREY_ERRORS:
            raise ValueError(self._GREY_ERRORS[status])
        if status:
            raise RuntimeError(f"native grey scale failed with status {status}")
        return points[:, : found.value], int(used.value)

    def roll_slope_factors(self, green, red, blue, share, master, templates):
        """``process_correction.measured_factors`` in the library: the
        factors, or None."""
        points = np.ascontiguousarray(np.stack([
            np.asarray(green, dtype=np.float64), np.asarray(red, dtype=np.float64),
            np.asarray(blue, dtype=np.float64), np.asarray(share, dtype=np.float64),
        ]))
        curve = np.ascontiguousarray(master, dtype=np.float64).reshape(-1)
        rows = np.ascontiguousarray(templates, dtype=np.float64).reshape(3, curve.size)
        factors = np.zeros(3, dtype=np.float64)
        status = self.library.nkcolor_roll_slope_factors(
            points.ctypes.data_as(_F64_POINTER), points.shape[1], curve.ctypes.data_as(_F64_POINTER),
            rows.ctypes.data_as(_F64_POINTER), curve.size, factors.ctypes.data_as(_F64_POINTER),
        )
        if status == 6:
            return None
        if status:
            raise RuntimeError(f"native slope factors failed with status {status}")
        return tuple(float(v) for v in factors)

    def code_counts(self, image: np.ndarray) -> np.ndarray:
        """How many pixels hold each 16-bit code: a 3 by 65536 uint64 array,
        one row per channel."""
        view, row_stride, pixel_stride = self._scan_view(image)
        counts = np.zeros((3, 65536), dtype=np.uint64)
        status = self.library.nkcolor_code_counts_rgb16(
            self._u16_pointer(view), view.shape[0], view.shape[1], row_stride, pixel_stride,
            counts.ctypes.data_as(_U64_POINTER),
        )
        if status:
            raise RuntimeError(f"native code counts failed with status {status}")
        return counts

    def scale_exposures(self, rgb: np.ndarray, factors) -> np.ndarray:
        """``capture.to_nikon_exposures`` for an H by W by 3 (or a 3-channel
        view of 4) uint16 scan."""
        # The library reads the scan in file order itself (2026-11-05)
        view, row_stride, pixel_stride = self._scan_view(rgb, in_memory=False)
        scale = np.ascontiguousarray(factors, dtype=np.float64).reshape(3)
        output = np.empty(view.shape[:2] + (3,), dtype=np.uint16)
        status = self.library.nkcolor_scale_exposures_rgb16(
            self._u16_pointer(view), view.shape[0], view.shape[1], row_stride, pixel_stride,
            scale.ctypes.data_as(_F64_POINTER), self._u16_pointer(output),
        )
        if status:
            raise RuntimeError(f"native exposure scale failed with status {status}")
        return output

    @staticmethod
    def correction_arguments(settings, reference, span, bits: int, rolloff=None):
        """The C arguments of the pre-calibration controls, or None when an
        input is not in the float32 the Python reference computes in.
        ``rolloff`` is a ``precalibration.ShadowRolloff`` or None."""
        from nkcolor.image import is_identity_curve, normalize_curve

        arrays = [np.asarray(reference), np.asarray(span), np.asarray(settings.matrix)]
        if settings.density_bounds is not None:
            arrays.append(np.asarray(settings.density_bounds))
        if any(array.dtype != np.float32 for array in arrays):
            return None
        points, counts = [], []
        for curve in settings.curves:
            if is_identity_curve(curve):
                counts.append(0)
                continue
            normalized = normalize_curve(curve)
            points.extend(normalized)
            counts.append(len(normalized))
        keep = [
            np.ascontiguousarray(np.asarray(reference).reshape(3)),
            np.ascontiguousarray(np.asarray(span).reshape(3)),
            None if settings.density_bounds is None
            else np.ascontiguousarray(np.asarray(settings.density_bounds).reshape(6)),
            np.ascontiguousarray(np.asarray(settings.matrix).reshape(9)),
            np.ascontiguousarray(np.asarray(points, dtype=np.float32).reshape(-1)),
            np.asarray(counts, dtype=np.uintp),
            None if rolloff is None else NativeCore.packed_rolloff(rolloff),
        ]
        pointer = lambda array: None if array is None else array.ctypes.data_as(_F32_POINTER)
        arguments = (
            ctypes.c_uint32(int(bits)), pointer(keep[0]), pointer(keep[1]), pointer(keep[2]),
            pointer(keep[3]), pointer(keep[4]), keep[5].ctypes.data_as(_USIZE_POINTER),
            None if keep[6] is None else keep[6].ctypes.data_as(_F64_POINTER),
            0 if keep[6] is None else keep[6].size,
        )
        return arguments, keep

    @staticmethod
    def packed_rolloff(rolloff) -> np.ndarray:
        """The shadow colour roll-off as the native core reads it: the three
        knot counts, slopes and bases, then each channel's (density,
        exposure) knots."""
        return np.ascontiguousarray(np.concatenate(
            [[float(len(k)) for k in rolloff.knots], rolloff.slopes, rolloff.base]
            + [np.asarray(k, dtype=np.float64).reshape(-1) for k in rolloff.knots]
        ), dtype=np.float64)

    def correct_linear(self, linear: np.ndarray, correction) -> np.ndarray:
        arguments, _keep = correction
        values = np.ascontiguousarray(linear, dtype=np.float32)
        output = np.empty_like(values)
        status = self.library.nkcolor_correct_linear_f32(
            values.ctypes.data_as(_F32_POINTER), output.ctypes.data_as(_F32_POINTER),
            values.size // 3, *arguments,
        )
        if status:
            raise RuntimeError(f"native pre-calibration failed with status {status}")
        return output

    # NumPy 2 keeps a float32 percentile in float32; NumPy 1 returned float64.
    _PERCENTILE_DTYPE = np.percentile(np.zeros(2, dtype=np.float32), 50).dtype

    def meter_percentiles(self, linear: np.ndarray, rect):
        """The 0.1 and 99.9 density percentiles per channel inside ``rect``,
        as ``np.percentile`` returns them in this NumPy."""
        values = np.ascontiguousarray(linear, dtype=np.float32)
        bounds = np.array([int(value) for value in rect], dtype=np.uintp)
        low, high = np.zeros(3), np.zeros(3)
        status = self.library.nkcolor_meter_percentiles_f32(
            values.ctypes.data_as(_F32_POINTER), values.shape[0], values.shape[1],
            bounds.ctypes.data_as(_USIZE_POINTER), int(self._PERCENTILE_DTYPE == np.float64),
            low.ctypes.data_as(_F64_POINTER), high.ctypes.data_as(_F64_POINTER),
        )
        if status:
            raise RuntimeError(f"native meter percentiles failed with status {status}")
        return low.astype(self._PERCENTILE_DTYPE), high.astype(self._PERCENTILE_DTYPE)

    def corrected_codes(self, source: np.ndarray, correction, source_scale, exposure_ratio,
                        native_max: int) -> np.ndarray:
        arguments, _keep = correction
        codes = _in_memory(source)
        ratio = np.ascontiguousarray(exposure_ratio, dtype=np.float32).reshape(3)
        output = np.empty_like(codes)
        status = self.library.nkcolor_corrected_codes_rgb16(
            self._u16_pointer(codes), self._u16_pointer(output), codes.size // 3,
            ctypes.c_float(float(source_scale)), ratio.ctypes.data_as(_F32_POINTER),
            ctypes.c_uint32(int(native_max)), *arguments,
        )
        if status:
            raise RuntimeError(f"native corrected codes failed with status {status}")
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
        source = _in_memory(image)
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
        source = _in_memory(image)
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
        source = _in_memory(image)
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

    def output_edit_hdr_samples(
        self,
        image: np.ndarray,
        scale: Optional[np.ndarray],
        tables: Optional[np.ndarray],
        top_slopes: Optional[np.ndarray],
        grade_offsets: Optional[np.ndarray],
    ) -> np.ndarray:
        from . import native_pixels

        return native_pixels.output_edit_hdr_samples(
            self, image, scale, tables, top_slopes, grade_offsets
        )

    def output_edit_hdr_rgb16(
        self,
        image: np.ndarray,
        scale: Optional[np.ndarray],
        tables: Optional[np.ndarray],
        top_slopes: Optional[np.ndarray],
        grade_offsets: Optional[np.ndarray],
        peak: float,
        knee: float = 0.90,
    ) -> np.ndarray:
        from . import native_pixels

        return native_pixels.output_edit_hdr_rgb16(
            self, image, scale, tables, top_slopes, grade_offsets, peak, knee
        )

    def percentile(self, values: np.ndarray, q: float) -> float:
        from . import native_pixels

        return native_pixels.percentile(self, values, q)

    def rgb16_to_rgb8(self, image: np.ndarray) -> np.ndarray:
        source = _in_memory(image)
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
        source = _in_memory(image)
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

    def slide_tables(self, family: int, film: int, black: int) -> np.ndarray:
        """Nikon's three slide tables (``native/src/slides.rs``)."""
        output = np.empty((3, 65_536), dtype=np.uint16)
        status = self.library.nkcolor_slide_tables(int(family), int(film), int(black), self._u16_pointer(output))
        if status:
            raise RuntimeError(f"native slide tables failed with status {status}")
        return output

    def analyze_prescan(
        self,
        image: np.ndarray,
        rect,
        exposure: np.ndarray,
        densities: np.ndarray,
        variant_id: int = 0,
    ) -> np.ndarray:
        source = _in_memory(image)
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


@dataclass(frozen=True)
class NativeLoad:
    """The result of one attempt to load the native library."""

    core: Optional[NativeCore]
    path: Optional[Path]
    error: Optional[str]
    sha256: Optional[str]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def native_load() -> NativeLoad:
    """Load the native library once and keep the reason when it fails."""
    if os.environ.get(DISABLE_ENV):
        return NativeLoad(
            None, None,
            f"The environment variable {DISABLE_ENV} turns off the native library.", None,
        )
    path = _library_path()
    if path is None:
        names = " or ".join(_library_names())
        return NativeLoad(None, None, f"The file {names} is not in {NATIVE_ROOT}.", None)
    try:
        sha256 = file_sha256(path)
    except OSError as error:
        return NativeLoad(None, path, f"The file {path} cannot be read: {error}", None)
    try:
        return NativeLoad(NativeCore(path), path, None, sha256)
    except (AttributeError, OSError, ValueError) as error:
        detail = str(error).strip() or type(error).__name__
        if not detail.endswith("."):
            detail += "."
        return NativeLoad(None, path, f"The file {path} did not load. {detail}", sha256)


_lock = threading.Lock()
_test_reference_env_allowed = True
_forced_reference = 0
_reference_selector: Optional[Callable[[], Iterable[str]]] = None


def unavailable_message(load: Optional[NativeLoad] = None) -> str:
    """The error text for a step that cannot run without the library."""
    load = native_load() if load is None else load
    return (
        f"The native processing library did not load. {load.error} "
        "The server needs this library to process images. Reinstall nkcolor to restore it."
    )


def disallow_test_reference() -> bool:
    """Make the server ignore ``NKCOLOR_TEST_PYTHON_REFERENCE``.

    The server launcher calls this. It returns True when the variable was set,
    so that the launcher can log that it ignores it.
    """
    global _test_reference_env_allowed
    with _lock:
        _test_reference_env_allowed = False
    return bool(os.environ.get(TEST_REFERENCE_ENV))


def _test_reference_allowed() -> bool:
    return _test_reference_env_allowed and bool(os.environ.get(TEST_REFERENCE_ENV))


@contextmanager
def python_reference_for_tests() -> Iterator[None]:
    """Run every step on its Python reference inside this block. For tests only.

    It applies to all threads, so a test can compare a whole call path, with
    its worker threads, against the native path.
    """
    global _forced_reference
    with _lock:
        _forced_reference += 1
    try:
        yield
    finally:
        with _lock:
            _forced_reference -= 1


def set_python_reference_selector(selector: Optional[Callable[[], Iterable[str]]]) -> None:
    """Connect the setting that selects the Python reference for some steps.

    ``selector`` returns the names of the selected steps. Only steps
    registered with ``exact=False`` can use it; other names are ignored.
    """
    global _reference_selector
    with _lock:
        _reference_selector = selector


def selectable_steps() -> Dict[str, NativeStep]:
    """The steps that a setting can switch to their Python reference."""
    return {name: step for name, step in _STEPS.items() if not step.exact}


def selected_python_reference() -> tuple:
    """The sorted names of the steps that the setting switches to Python."""
    selector = _reference_selector
    if selector is None:
        return ()
    selectable = selectable_steps()
    if not selectable:
        return ()
    return tuple(sorted({str(name) for name in selector() or ()} & selectable.keys()))


def _require_step(step: Optional[str]) -> None:
    if step is not None and step not in _STEPS:
        raise ValueError(f"the native step {step} is not registered")


def step_implementation(step: str) -> str:
    """Which implementation ``step`` runs now.

    "native": the Rust code. "python-setting": the Python reference that a
    setting selects. "python-test": the Python reference that a test selects.
    "unavailable": the library did not load, so the step stops with an error.
    """
    _require_step(step)
    if _forced_reference:
        return "python-test"
    if not _STEPS[step].exact and step in selected_python_reference():
        return "python-setting"
    if native_load().core is not None:
        return "native"
    if _test_reference_allowed():
        return "python-test"
    return "unavailable"


def get_native_core(step: Optional[str] = None) -> Optional[NativeCore]:
    """The native core for ``step``, or None when ``step`` runs its Python reference.

    None comes back only when a test selects the Python reference, or when a
    setting selects it for a step that is not exact. When the library did not
    load, this raises ``NativeCoreUnavailable``: the server never changes to
    Python without a word.
    """
    _require_step(step)
    if _forced_reference:
        return None
    if step is not None and not _STEPS[step].exact and step in selected_python_reference():
        return None
    load = native_load()
    if load.core is not None:
        return load.core
    if _test_reference_allowed():
        return None
    raise NativeCoreUnavailable(unavailable_message(load))


def reset_for_tests() -> None:
    """Load the library again on the next call. For tests only."""
    native_load.cache_clear()


def stream_read_tiff(
    path: Path | str,
    *,
    display_long_edge: int = 600,
    editor_long_edge: int = 2000,
    compute_sha256: bool = False,
) -> Optional[Dict[str, object]]:
    """Read a TIFF in ONE sequential Rust pass (~8 MB RAM, HDD-safe).

    Returns ``None`` if the native library is unavailable or the TIFF layout is
    unsupported (for example planar TIFFs), allowing callers to fall back.
    """
    core = native_load().core
    if core is None or not hasattr(core.library, "nkcolor_stream_read_tiff"):
        return None
    path_bytes = str(Path(path)).encode("utf-8")
    handle = core.library.nkcolor_stream_read_tiff(
        path_bytes,
        len(path_bytes),
        int(max(0, display_long_edge)),
        int(max(0, editor_long_edge)),
        1 if compute_sha256 else 0,
    )
    if not handle:
        return None
    try:
        dims = np.zeros(7, dtype=np.uintp)
        base = np.zeros(4, dtype=np.float64)
        sha_buf = ctypes.create_string_buffer(65)
        status = core.library.nkcolor_stream_read_tiff_meta(
            handle,
            dims.ctypes.data_as(_USIZE_POINTER),
            base.ctypes.data_as(_F64_POINTER),
            sha_buf,
        )
        if status != 0:
            return None
        width, height, channels, disp_w, disp_h, ed_w, ed_h = (int(v) for v in dims)
        display_rgb = (
            np.empty((disp_h, disp_w, 3), dtype=np.uint16)
            if disp_w > 0 and disp_h > 0
            else None
        )
        editor_rgb = (
            np.empty((ed_h, ed_w, 3), dtype=np.uint16)
            if ed_w > 0 and ed_h > 0
            else None
        )
        disp_ptr = display_rgb.ctypes.data_as(_U16_POINTER) if display_rgb is not None else ctypes.cast(0, _U16_POINTER)
        ed_ptr = editor_rgb.ctypes.data_as(_U16_POINTER) if editor_rgb is not None else ctypes.cast(0, _U16_POINTER)
        status = core.library.nkcolor_stream_read_tiff_copy(
            handle,
            disp_ptr,
            0 if display_rgb is None else display_rgb.size,
            ed_ptr,
            0 if editor_rgb is None else editor_rgb.size,
        )
        if status != 0:
            return None
        return {
            "width": width,
            "height": height,
            "channels": channels,
            "display": display_rgb,
            "editor": editor_rgb,
            "film_base": [float(base[0]), float(base[1]), float(base[2])],
            "film_base_clipped": bool(base[3] != 0.0),
            "pixel_sha256": sha_buf.value.decode("ascii", errors="ignore"),
        }
    finally:
        core.library.nkcolor_stream_read_tiff_free(handle)


def native_status() -> Dict[str, object]:
    """The native library state and each step's implementation, for
    ``/api/status`` and the startup log."""
    load = native_load()
    core = load.core
    return {
        "loaded": core is not None,
        "path": None if load.path is None else str(load.path),
        "sha256": load.sha256,
        "core_version": None if core is None else core.version,
        "cms_version": None if core is None else core.cms_version,
        "required_core_version": CORE_VERSION,
        "error": load.error,
        "cpu_threads": None if core is None else core.cpu_threads,
        "test_reference": bool(_forced_reference) or (core is None and _test_reference_allowed()),
        "python_reference_selected": list(selected_python_reference()),
        "steps": {
            name: {
                "description": step.description,
                "exact": step.exact,
                "implementation": step_implementation(name),
            }
            for name, step in sorted(_STEPS.items())
        },
    }


# The pixel steps register their names here, so that every step is known
# before the library loads (port step 3, 2026-11-11).
from . import native_pixels as _native_pixels  # noqa: E402,F401
from . import native_codecs as _native_codecs  # noqa: E402,F401
from . import native_prepare as _native_prepare  # noqa: E402,F401
