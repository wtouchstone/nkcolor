"""Native full-size pixel steps (port step 3, 2026-11-11).

The fine rotation, highlight recovery, the LCH and HSL output edits and
Digital DEE run in the native library. Each Rust function gives the same
bytes as its Python reference, so each step is registered as exact:

- ``rotation``: ``nkcolor_webui.app._rotate_bilinear_python``;
- ``highlight_recovery``: ``nkcolor.nikon.custom_recovery`` and
  ``NikonRenderer.extended_tables``;
- ``lch``: ``nkcolor_webui.output_edit.lch.apply_lch_edits``;
- ``dee``: ``nkcolor.nikon.dee_core``.

The callers ask ``get_native_core(step)`` first and run the reference only
when that returns None (a test selects it).
"""

from __future__ import annotations

import ctypes
from typing import Optional, Sequence

import numpy as np

from .native_core import NativeCore, get_native_core, register_step

ROTATION = register_step("rotation", "Turns the picture by the fine rotation angle.").name
HIGHLIGHT_RECOVERY = register_step(
    "highlight_recovery", "Renders clipped highlights through the extended tables."
).name
LCH = register_step("lch", "Applies the LCH and HSL output edits.").name
DEE = register_step("dee", "Runs Nikon's Digital DEE.").name

#: The library functions these steps need. ``NativeCore`` refuses a library
#: that lacks one.
FUNCTIONS = (
    "nkcolor_rotate_bilinear",
    "nkcolor_highlight_unclipped_rgb16",
    "nkcolor_highlight_render_rgb16",
    "nkcolor_highlight_samples_rgb16",
    "nkcolor_highlight_extend_tables",
    "nkcolor_output_edit_hdr_samples_f32",
    "nkcolor_output_edit_hdr_rgb16",
    "nkcolor_percentile_f64",
    "nkcolor_lch_rgb16",
    "nkcolor_numpy_sincos_f32",
    "nkcolor_dee_analyze_rgb16",
    "nkcolor_dee_apply_rgb16",
    "nkcolor_dee_cubic_weights",
)

_size = ctypes.c_size_t
_ssize = ctypes.c_ssize_t
_f64 = ctypes.c_double
_U8 = ctypes.POINTER(ctypes.c_uint8)
_U16 = ctypes.POINTER(ctypes.c_uint16)
_I32 = ctypes.POINTER(ctypes.c_int32)
_F32 = ctypes.POINTER(ctypes.c_float)
_F64 = ctypes.POINTER(ctypes.c_double)
_SIZE = ctypes.POINTER(ctypes.c_size_t)

_SIGNATURES = {
    "nkcolor_rotate_bilinear": (
        ctypes.c_void_p, _size, _size, _size, _size, _ssize, _ssize, _ssize,
        ctypes.c_void_p, _size, _size, _f64, _f64,
    ),
    "nkcolor_highlight_unclipped_rgb16": (_U16, _U16, _F32, _size, _F64, _U16, _size, _U16),
    "nkcolor_highlight_render_rgb16": (_U16, _U16, _size, _F64, _U16, _size, _f64, _U16),
    "nkcolor_highlight_samples_rgb16": (_U16, _size, _size, _F64, _size, _F64, _SIZE),
    "nkcolor_highlight_extend_tables": (_F64, _U16, _size, _f64, _f64, _F64),
    "nkcolor_output_edit_hdr_samples_f32": (_U16, _F32, _size, _size, _F32, _F32, _I32, _F64, _SIZE),
    "nkcolor_output_edit_hdr_rgb16": (_U16, _F32, _U16, _size, _F32, _F32, _I32, _f64, _f64),
    "nkcolor_percentile_f64": (_F64, _size, _f64, _F64),
    "nkcolor_lch_rgb16": (
        _U16, _U16, _size, _F64, _F64, _F64, _F64, _F32, _size, _F32, _size, _U16,
    ),
    "nkcolor_numpy_sincos_f32": (_F32, _F32, _size, ctypes.c_uint8),
    "nkcolor_dee_analyze_rgb16": (_U16, _size, _size, _F32, ctypes.POINTER(ctypes.c_float)),
    "nkcolor_dee_apply_rgb16": (
        _U16, _U16, _size, _size, _F32, _size, _size, ctypes.c_float,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_float,
    ),
    "nkcolor_dee_cubic_weights": (_F32,),
}


def bind(library) -> None:
    """Set the argument types of the pixel-step functions (``NativeCore``)."""
    for name, argtypes in _SIGNATURES.items():
        function = getattr(library, name)
        function.argtypes = argtypes
        function.restype = ctypes.c_int


def _check(status: int, what: str) -> None:
    if status == 3:
        raise ValueError(f"native {what}: a code is outside the table")
    if status:
        raise RuntimeError(f"native {what} failed with status {status}")


def _ptr(array: np.ndarray, kind):
    return array.ctypes.data_as(kind)


# ---------------------------------------------------------------------------
# Rotation


def rotate_bilinear(
    core: NativeCore,
    image: np.ndarray,
    cosine: float,
    sine: float,
    output_height: int,
    output_width: int,
) -> np.ndarray:
    """The fine rotation of ``app.apply_geometry``. ``image`` may be any
    uint8 or uint16 H by W by C view (``rot90`` and flips included)."""
    view = np.asarray(image)
    if view.dtype not in (np.uint8, np.uint16) or view.ndim != 3:
        raise TypeError("the rotation needs an H by W by C uint8 or uint16 image")
    item = view.dtype.itemsize
    if any(stride % item for stride in view.strides):
        view = np.ascontiguousarray(view)
    output = np.empty((int(output_height), int(output_width), view.shape[2]), dtype=view.dtype)
    if output.size == 0:
        return output
    strides = [stride // item for stride in view.strides]
    status = core.library.nkcolor_rotate_bilinear(
        view.ctypes.data, item, view.shape[0], view.shape[1], view.shape[2],
        strides[0], strides[1], strides[2],
        output.ctypes.data, output.shape[0], output.shape[1], float(cosine), float(sine),
    )
    _check(status, "rotation")
    return output


# ---------------------------------------------------------------------------
# Highlight recovery


def _codes(codes: np.ndarray) -> np.ndarray:
    value = np.ascontiguousarray(codes)
    if value.dtype != np.uint16 or value.ndim != 3 or value.shape[2] != 3:
        raise TypeError("the codes must be an H by W by 3 uint16 image")
    return value


def _tables(tables: np.ndarray) -> np.ndarray:
    value = np.ascontiguousarray(tables, dtype=np.float64)
    if value.ndim != 2 or value.shape[0] != 3 or value.shape[1] == 0:
        raise ValueError("the extended tables must have shape 3 by N")
    return value


def highlight_unclipped(
    core: NativeCore,
    codes: np.ndarray,
    tables: np.ndarray,
    rendered: np.ndarray,
    output_lut: np.ndarray,
):
    source, lookup = _codes(codes), _tables(tables)
    rendered_u16 = np.ascontiguousarray(rendered, dtype=np.uint16)
    if rendered_u16.shape != lookup.shape:
        raise ValueError("the rendered tables must match the extended tables shape")
    lut_u16 = np.ascontiguousarray(output_lut, dtype=np.uint16).reshape(-1)
    if lut_u16.size != 65536:
        raise ValueError("the recovery output LUT must have 65536 entries")
    output = np.empty_like(source)
    scale = np.empty(source.shape[:2], dtype=np.float32)
    status = core.library.nkcolor_highlight_unclipped_rgb16(
        _ptr(source, _U16), _ptr(output, _U16), _ptr(scale, _F32),
        source.size // 3, _ptr(lookup, _F64), _ptr(rendered_u16, _U16),
        lookup.shape[1], _ptr(lut_u16, _U16),
    )
    _check(status, "highlight unclipped render")
    return output, scale


def highlight_render(
    core: NativeCore,
    codes: np.ndarray,
    tables: np.ndarray,
    headroom: float,
    rendered: np.ndarray,
    output_lut: np.ndarray,
):
    source, lookup = _codes(codes), _tables(tables)
    rendered_u16 = np.ascontiguousarray(rendered, dtype=np.uint16)
    if rendered_u16.shape != lookup.shape:
        raise ValueError("the rendered tables must match the extended tables shape")
    lut_u16 = np.ascontiguousarray(output_lut, dtype=np.uint16).reshape(-1)
    if lut_u16.size != 65536:
        raise ValueError("the recovery output LUT must have 65536 entries")
    output = np.empty_like(source)
    status = core.library.nkcolor_highlight_render_rgb16(
        _ptr(source, _U16), _ptr(output, _U16), source.size // 3,
        _ptr(lookup, _F64), _ptr(rendered_u16, _U16), lookup.shape[1],
        float(headroom), _ptr(lut_u16, _U16),
    )
    _check(status, "highlight recovery")
    return output


def output_edit_hdr_samples(
    core: NativeCore,
    source: np.ndarray,
    scale: np.ndarray | None,
    tables: np.ndarray | None,
    top_slopes: np.ndarray | None,
    grade_offsets: np.ndarray | None,
) -> np.ndarray:
    src = _codes(source)
    height, width = src.shape[:2]
    scale_arr = None if scale is None else np.ascontiguousarray(scale, dtype=np.float32)
    if scale_arr is not None and scale_arr.shape != (height, width):
        raise ValueError("highlight scale shape must match the image height and width")
    tables_arr = None if tables is None else np.ascontiguousarray(tables, dtype=np.float32)
    slopes_arr = None if top_slopes is None else np.ascontiguousarray(top_slopes, dtype=np.float32)
    grades_arr = None if grade_offsets is None else np.ascontiguousarray(grade_offsets, dtype=np.int32)
    output = np.empty(height * width, dtype=np.float64)
    count = ctypes.c_size_t(0)
    status = core.library.nkcolor_output_edit_hdr_samples_f32(
        _ptr(src, _U16),
        _ptr(scale_arr, _F32) if scale_arr is not None else ctypes.cast(0, _F32),
        height,
        width,
        _ptr(tables_arr, _F32) if tables_arr is not None else ctypes.cast(0, _F32),
        _ptr(slopes_arr, _F32) if slopes_arr is not None else ctypes.cast(0, _F32),
        _ptr(grades_arr, _I32) if grades_arr is not None else ctypes.cast(0, _I32),
        _ptr(output, _F64),
        ctypes.byref(count),
    )
    _check(status, "output edit HDR samples")
    return output[: count.value].copy()


def output_edit_hdr_rgb16(
    core: NativeCore,
    source: np.ndarray,
    scale: np.ndarray | None,
    tables: np.ndarray | None,
    top_slopes: np.ndarray | None,
    grade_offsets: np.ndarray | None,
    peak: float,
    knee: float = 0.90,
) -> np.ndarray:
    src = _codes(source)
    height, width = src.shape[:2]
    scale_arr = None if scale is None else np.ascontiguousarray(scale, dtype=np.float32)
    if scale_arr is not None and scale_arr.shape != (height, width):
        raise ValueError("highlight scale shape must match the image height and width")
    tables_arr = None if tables is None else np.ascontiguousarray(tables, dtype=np.float32)
    slopes_arr = None if top_slopes is None else np.ascontiguousarray(top_slopes, dtype=np.float32)
    grades_arr = None if grade_offsets is None else np.ascontiguousarray(grade_offsets, dtype=np.int32)
    output = np.empty_like(src)
    status = core.library.nkcolor_output_edit_hdr_rgb16(
        _ptr(src, _U16),
        _ptr(scale_arr, _F32) if scale_arr is not None else ctypes.cast(0, _F32),
        _ptr(output, _U16),
        height * width,
        _ptr(tables_arr, _F32) if tables_arr is not None else ctypes.cast(0, _F32),
        _ptr(slopes_arr, _F32) if slopes_arr is not None else ctypes.cast(0, _F32),
        _ptr(grades_arr, _I32) if grades_arr is not None else ctypes.cast(0, _I32),
        float(peak),
        float(knee),
    )
    _check(status, "output edit HDR")
    return output


def highlight_samples(core: NativeCore, codes: np.ndarray, tables: np.ndarray) -> np.ndarray:
    source, lookup = _codes(codes), _tables(tables)
    height, width = source.shape[:2]
    output = np.empty(height * width, dtype=np.float64)
    count = ctypes.c_size_t(0)
    status = core.library.nkcolor_highlight_samples_rgb16(
        _ptr(source, _U16), height, width, _ptr(lookup, _F64), lookup.shape[1],
        _ptr(output, _F64), ctypes.byref(count),
    )
    _check(status, "highlight samples")
    return output[: count.value].copy()


def percentile(core: NativeCore, values: np.ndarray, q: float) -> float:
    work = np.array(values, dtype=np.float64, copy=True).reshape(-1)
    result = ctypes.c_double(0.0)
    status = core.library.nkcolor_percentile_f64(
        _ptr(work, _F64), work.size, float(q), ctypes.byref(result)
    )
    _check(status, "percentile")
    return float(result.value)


def extend_tables(
    core: NativeCore, unclipped: np.ndarray, rendered: np.ndarray, fixed_top: float, top_slope: float
) -> np.ndarray:
    over = np.ascontiguousarray(unclipped, dtype=np.float64)
    tables = np.ascontiguousarray(rendered, dtype=np.uint16)
    if over.shape != tables.shape or over.ndim != 2 or over.shape[0] != 3:
        raise ValueError("the tables must have the same 3 by N shape")
    output = np.empty(over.shape, dtype=np.float64)
    status = core.library.nkcolor_highlight_extend_tables(
        _ptr(over, _F64), _ptr(tables, _U16), over.shape[1], float(fixed_top), float(top_slope),
        _ptr(output, _F64),
    )
    _check(status, "table extension")
    return output


# ---------------------------------------------------------------------------
# LCH and HSL


def lch(
    core: NativeCore,
    image: np.ndarray,
    *,
    luminance: float,
    saturation: float,
    vibrance: float,
    hue: float,
    hsl: Optional[np.ndarray],
    centers: np.ndarray,
    gaps: np.ndarray,
    lightness_curve: Sequence[Sequence[float]],
    chroma_curve: Sequence[Sequence[float]],
    hue_table: Optional[np.ndarray],
) -> np.ndarray:
    """``apply_lch_edits`` for an H by W by 3 uint16 image. ``hsl`` and
    ``hue_table`` are None when those edits are off."""
    source = _codes(image)
    output = np.empty_like(source)
    settings = np.array([luminance, saturation, vibrance, hue], dtype=np.float64)
    keep = [settings]
    hsl_pointer = centers_pointer = gaps_pointer = None
    if hsl is not None:
        values = np.ascontiguousarray(np.asarray(hsl, dtype=np.float64).reshape(8, 3))
        centre_values = np.ascontiguousarray(centers, dtype=np.float64).reshape(8)
        gap_values = np.ascontiguousarray(gaps, dtype=np.float64).reshape(8)
        keep += [values, centre_values, gap_values]
        hsl_pointer = _ptr(values, _F64)
        centers_pointer = _ptr(centre_values, _F64)
        gaps_pointer = _ptr(gap_values, _F64)
    lightness = np.ascontiguousarray(lightness_curve, dtype=np.float32).reshape(-1, 2)
    chroma = np.ascontiguousarray(chroma_curve, dtype=np.float32).reshape(-1, 2)
    table_pointer = None
    if hue_table is not None:
        table = np.ascontiguousarray(hue_table, dtype=np.uint16).reshape(65536)
        keep.append(table)
        table_pointer = _ptr(table, _U16)
    status = core.library.nkcolor_lch_rgb16(
        _ptr(source, _U16), _ptr(output, _U16), source.size // 3, _ptr(settings, _F64),
        hsl_pointer, centers_pointer, gaps_pointer,
        _ptr(lightness, _F32), len(lightness), _ptr(chroma, _F32), len(chroma), table_pointer,
    )
    _check(status, "LCH edit")
    return output


def numpy_sincos_f32(core: NativeCore, values: np.ndarray, cosine: bool) -> np.ndarray:
    """NumPy's float32 ``np.sin`` / ``np.cos`` as the library computes it (tests)."""
    source = np.ascontiguousarray(values, dtype=np.float32)
    output = np.empty_like(source)
    status = core.library.nkcolor_numpy_sincos_f32(
        _ptr(source, _F32), _ptr(output, _F32), source.size, 1 if cosine else 0
    )
    _check(status, "sine")
    return output


# ---------------------------------------------------------------------------
# Digital DEE


def dee_analyze(core: NativeCore, image: np.ndarray):
    """``dee_core.analyze``: the decoded luminance and its maximum."""
    from .nikon.dee_core import DeeStatistics

    source = _codes(image)
    height, width = source.shape[:2]
    if height < 2 or width < 2:
        raise ValueError("Digital DEE needs an image of at least 2 by 2 pixels")
    luminance = np.empty((height // 2, width // 2), dtype=np.float32)
    maximum = ctypes.c_float(0.0)
    status = core.library.nkcolor_dee_analyze_rgb16(
        _ptr(source, _U16), height, width, _ptr(luminance, _F32), ctypes.byref(maximum)
    )
    _check(status, "Digital DEE analysis")
    return DeeStatistics(luminance, np.float32(maximum.value), (height, width))


def dee_apply(core: NativeCore, image: np.ndarray, stats, sb_value, gt: int, dh: int) -> np.ndarray:
    """``dee_core.apply_positive`` with the stored SB level ``sb_value``
    (``dee_core._sb_stored(sb)``) and the DLL bytes GT and DH."""
    source = _codes(image)
    height, width = source.shape[:2]
    if tuple(stats.source_shape) != (height, width):
        raise ValueError("the Digital DEE analysis belongs to a different image shape")
    luminance = np.ascontiguousarray(stats.luminance, dtype=np.float32)
    output = np.empty_like(source)
    status = core.library.nkcolor_dee_apply_rgb16(
        _ptr(source, _U16), _ptr(output, _U16), height, width, _ptr(luminance, _F32),
        luminance.shape[0], luminance.shape[1], float(np.float32(stats.maximum)),
        int(gt) & 0xFF, int(dh) & 0xFF, float(np.float32(sb_value)),
    )
    _check(status, "Digital DEE")
    return output


def dee_cubic_weights(core: NativeCore) -> np.ndarray:
    """The upsampling weights of the Rust DEE (``dee_core._W9``), for tests."""
    output = np.empty(9, dtype=np.float32)
    _check(core.library.nkcolor_dee_cubic_weights(_ptr(output, _F32)), "DEE weights")
    return output


def native_for(step: str) -> Optional[NativeCore]:
    """``get_native_core(step)``: None when a test selects the Python reference."""
    return get_native_core(step)


__all__ = [
    "DEE",
    "FUNCTIONS",
    "HIGHLIGHT_RECOVERY",
    "LCH",
    "ROTATION",
    "bind",
    "dee_analyze",
    "dee_apply",
    "dee_cubic_weights",
    "extend_tables",
    "highlight_render",
    "highlight_samples",
    "lch",
    "native_for",
    "numpy_sincos_f32",
    "percentile",
    "rotate_bilinear",
]
