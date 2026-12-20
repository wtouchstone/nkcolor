"""Native capture preparation and roll analysis steps (port step 5, 2026-11-13).

The density bounds, the negative display stretch, the film base finder,
the roll analysis pixel rows, the automatic crop and the test chart
patches run in the native library. Each Rust function gives the same
values as its Python reference, so each step is registered as exact:

- ``density_bounds``: ``nkcolor.density_bounds`` (``_python`` functions);
- ``display_negative``: ``nkcolor_webui.image_primitives._display_negative_python``;
- ``film_base``: ``nkcolor.nikon.roll_negative.find_film_base``;
- ``roll_pixels``: ``nkcolor.roll_grey`` (``_python`` functions);
- ``autocrop``: ``nkcolor_webui.autocrop._detect_python``;
- ``test_chart``: ``nkcolor.test_chart`` (``_python`` functions).

The callers ask ``get_native_core(step)`` first and run the reference only
when that returns None (a test selects it).
"""

from __future__ import annotations

import ctypes
from typing import Optional, Tuple

import numpy as np

from .native_core import NativeCore, register_step

DENSITY_BOUNDS = register_step(
    "density_bounds", "Measures the density limits of a picture for the shared controls."
).name
DISPLAY_NEGATIVE = register_step(
    "display_negative", "Inverts a raw negative for display."
).name
FILM_BASE = register_step("film_base", "Finds the film base of an uncropped scan.").name
FILM_DMAX = register_step("film_dmax", "Finds the maximum negative density of a scan's picture area.").name
ROLL_PIXELS = register_step(
    "roll_pixels", "Reads the roll analysis pixels as densities and finds Nikon's neutral pixels."
).name
AUTOCROP = register_step("autocrop", "Finds the film edges for the automatic crop.").name
TEST_CHART = register_step(
    "test_chart", "Draws the test chart view and finds the chart's patches."
).name

#: The library functions these steps need. ``NativeCore`` refuses a library
#: that lacks one.
FUNCTIONS = (
    "nkcolor_density_bounds",
    "nkcolor_display_negative",
    "nkcolor_film_base_rgb16",
    "nkcolor_film_dmax_rgb16",
    "nkcolor_roll_densities",
    "nkcolor_neutral_mask",
    "nkcolor_autocrop_detect",
    "nkcolor_autocrop_test_blur",
    "nkcolor_autocrop_test_morphology",
    "nkcolor_autocrop_test_contours",
    "nkcolor_autocrop_test_min_area_rect",
    "nkcolor_autocrop_test_fill",
    "nkcolor_chart_warp",
    "nkcolor_chart_view_codes",
    "nkcolor_chart_find_patches",
    "nkcolor_chart_patch_colour",
)

_size = ctypes.c_size_t
_f64 = ctypes.c_double
_u32 = ctypes.c_uint32
_vp = ctypes.c_void_p
_U8 = ctypes.POINTER(ctypes.c_uint8)
_U16 = ctypes.POINTER(ctypes.c_uint16)
_F32 = ctypes.POINTER(ctypes.c_float)
_F64 = ctypes.POINTER(ctypes.c_double)
_I32 = ctypes.POINTER(ctypes.c_int32)
_SIZE = ctypes.POINTER(ctypes.c_size_t)

_SIGNATURES = {
    "nkcolor_density_bounds": (
        _vp, _u32, _size, _size, _size, _size, _f64, _F64, _F64, _F32, _F32, _F32,
    ),
    "nkcolor_display_negative": (
        _vp, _u32, _size, _size, _size, _size, _vp, _u32, _size, _size, _size, _size, _f64, _U8,
    ),
    "nkcolor_film_base_rgb16": (_U16, _size, _size, _size, _size, _f64, _F64, _I32),
    "nkcolor_film_dmax_rgb16": (_U16, _size, _size, _size, _size, _f64, _F64, _I32),
    "nkcolor_roll_densities": (_U16, _size, _size, _F64, _F64, _U8, _F64, _SIZE),
    "nkcolor_neutral_mask": (_U16, _size, _size, _F64, ctypes.c_uint8, _U8),
    "nkcolor_autocrop_detect": (
        _vp, _u32, _size, _size, _size, _size, _size, _size, _size, _f64, _F64,
    ),
    "nkcolor_autocrop_test_blur": (_F32, _size, _size, _size, _F32),
    "nkcolor_autocrop_test_morphology": (_U8, _size, _size, _size, _size, _U8),
    "nkcolor_autocrop_test_contours": (
        _U8, _size, _size, ctypes.POINTER(ctypes.c_int32), _size, _SIZE, _F32, _F32, _F64, _size,
        _SIZE, _SIZE,
    ),
    "nkcolor_autocrop_test_min_area_rect": (
        ctypes.POINTER(ctypes.c_int32), _size, _F32, _F32, ctypes.POINTER(ctypes.c_int32),
    ),
    "nkcolor_autocrop_test_fill": (ctypes.POINTER(ctypes.c_int32), _size, _size, _size, _U8),
    "nkcolor_chart_warp": (
        _vp, _u32, _size, _size, _size, _size, _size, _F64, _size, _size, _vp,
    ),
    "nkcolor_chart_view_codes": (
        _U16, _size, _size, _size, _size, _F64, _size, _size, _F64, _F64, _size, _SIZE,
    ),
    "nkcolor_chart_find_patches": (
        _U16, _size, _size, _size, _size, _F64, _size, _size, _U8, _F64, _F64, _SIZE, _size, _SIZE,
    ),
    "nkcolor_chart_patch_colour": (
        _U16, _size, _size, _size, _size, _F64, _size, _size, _F64, _F64, _SIZE,
    ),
}

#: Sample type codes of ``native/src/prepare.rs``.
_DTYPES = {np.dtype(np.uint8): 1, np.dtype(np.uint16): 2, np.dtype(np.float32): 3}

#: ``find_film_base`` reading states (``FILM_BASE_*`` in ``prepare.rs``).
FILM_BASE_OK = 0
FILM_BASE_TOO_SMALL = 1
FILM_BASE_ON_RAIL = 2
FILM_BASE_WALL = 3
FILM_BASE_SPREAD = 4


def bind(library) -> None:
    """Set the argument types of the step 5 functions (``NativeCore``)."""
    for name, argtypes in _SIGNATURES.items():
        function = getattr(library, name)
        function.argtypes = argtypes
        function.restype = ctypes.c_int


def _check(status: int, what: str) -> None:
    if status == 2:
        raise ValueError(f"native {what}: the input has the wrong size or type")
    if status:
        raise RuntimeError(f"native {what} failed with status {status}")


def _ptr(array: np.ndarray, kind):
    return array.ctypes.data_as(kind)


def picture_view(image: np.ndarray, dtypes=(np.uint8, np.uint16), channels: int = 3):
    """An H by W by C (C >= ``channels``) view the library can step through,
    with its type code and its row and pixel strides in samples.

    A 2-D array of rows (N by C) is read as an N by 1 picture. The view is
    copied only when its samples are not evenly spaced, so a strided view of
    a mapped scan file is read in place, in file order.
    """
    view = np.asarray(image)
    if view.ndim == 2:
        view = view[:, None, :]
    if view.ndim != 3 or view.shape[2] < channels:
        raise ValueError(f"the picture must be an H by W by {channels} image")
    if view.dtype not in tuple(np.dtype(value) for value in dtypes):
        names = " or ".join(np.dtype(value).name for value in dtypes)
        raise TypeError(f"the picture must contain {names} samples")
    item = view.dtype.itemsize
    strides = view.strides
    if (
        strides[2] != item
        or strides[0] < 0
        or strides[1] < 0
        or strides[0] % item
        or strides[1] % item
    ):
        view = np.ascontiguousarray(view)
        strides = view.strides
    return view, _DTYPES[view.dtype], strides[0] // item, strides[1] // item


# ---------------------------------------------------------------------------
# Density bounds


def density_bounds(
    core: NativeCore,
    source: np.ndarray,
    source_max: float,
    *,
    exposures=None,
    shared: bool = False,
    reference=None,
):
    """``measured_density_bounds`` (``shared`` False) or
    ``shared_relative_density_bounds`` (``shared`` True) of an 8-bit or
    16-bit picture."""
    view, dtype, row_stride, pixel_stride = picture_view(source)
    if view.shape[0] == 0 or view.shape[1] == 0:
        raise ValueError("the source has no pixels")
    absolute = np.empty((3, 2), dtype=np.float32)
    exposure_values = None
    if exposures is not None:
        exposure_values = np.ascontiguousarray(np.asarray(exposures, dtype=np.float64).reshape(3))
    reference_values = None
    if reference is not None:
        reference_values = np.ascontiguousarray(np.asarray(reference, dtype=np.float64).reshape(3))
    bounds = np.empty((3, 2), dtype=np.float32) if shared else None
    reference_out = np.empty(3, dtype=np.float32) if shared else None
    status = core.library.nkcolor_density_bounds(
        view.ctypes.data, dtype, view.shape[0], view.shape[1], row_stride, pixel_stride,
        float(source_max),
        None if exposure_values is None else _ptr(exposure_values, _F64),
        None if reference_values is None else _ptr(reference_values, _F64),
        _ptr(absolute, _F32),
        None if bounds is None else _ptr(bounds, _F32),
        None if reference_out is None else _ptr(reference_out, _F32),
    )
    _check(status, "density bounds")
    if shared:
        return bounds, reference_out
    return absolute


# ---------------------------------------------------------------------------
# Negative display stretch


def display_negative(
    core: NativeCore,
    source: np.ndarray,
    display_gamma: float = 1.0,
    reference: Optional[np.ndarray] = None,
) -> np.ndarray:
    """``image_primitives.display_negative``: H by W by 3 uint8."""
    dtypes = (np.uint8, np.uint16, np.float32)
    view, dtype, row_stride, pixel_stride = picture_view(source, dtypes)
    output = np.empty(view.shape[:2] + (3,), dtype=np.uint8)
    measured = None
    if reference is not None and np.asarray(reference).size:
        values = np.asarray(reference)
        values = values.reshape(-1, values.shape[-1]) if values.ndim > 2 else values
        measured = picture_view(values, dtypes)
    status = core.library.nkcolor_display_negative(
        view.ctypes.data, dtype, view.shape[0], view.shape[1], row_stride, pixel_stride,
        None if measured is None else measured[0].ctypes.data,
        0 if measured is None else measured[1],
        0 if measured is None else measured[0].shape[0],
        0 if measured is None else measured[0].shape[1],
        0 if measured is None else measured[2],
        0 if measured is None else measured[3],
        float(display_gamma),
        _ptr(output, _U8),
    )
    _check(status, "display stretch")
    return output


# ---------------------------------------------------------------------------
# Film base


def film_base(core: NativeCore, source16: np.ndarray, divisor: float = 65535.0):
    """``find_film_base`` of a 16-bit scan read as ``code / divisor``.

    Returns the base, the clipped shares, the share on the rail, the largest
    spread and the reading state (``FILM_BASE_*``).
    """
    view, _dtype, row_stride, pixel_stride = picture_view(source16, (np.uint16,))
    if view.shape[0] == 0 or view.shape[1] == 0:
        raise ValueError("the scan has no pixels")
    results = np.empty(8, dtype=np.float64)
    state = ctypes.c_int32(0)
    status = core.library.nkcolor_film_base_rgb16(
        _ptr(view, _U16), view.shape[0], view.shape[1], row_stride, pixel_stride,
        float(divisor), _ptr(results, _F64), ctypes.byref(state),
    )
    _check(status, "film base")
    return results[:3].copy(), results[3:6].copy(), float(results[6]), float(results[7]), int(state.value)


def film_dmax(core: NativeCore, source16: np.ndarray, divisor: float = 65535.0):
    """``find_film_dmax`` of a 16-bit scan read as ``code / divisor``.

    Returns the per-channel linear Dmax transmittance and state (``FILM_BASE_*``).
    """
    view, _dtype, row_stride, pixel_stride = picture_view(source16, (np.uint16,))
    if view.shape[0] == 0 or view.shape[1] == 0:
        raise ValueError("the scan has no pixels")
    results = np.empty(3, dtype=np.float64)
    state = ctypes.c_int32(0)
    status = core.library.nkcolor_film_dmax_rgb16(
        _ptr(view, _U16), view.shape[0], view.shape[1], row_stride, pixel_stride,
        float(divisor), _ptr(results, _F64), ctypes.byref(state),
    )
    _check(status, "film dmax")
    return results.copy(), int(state.value)


# ---------------------------------------------------------------------------
# Roll analysis rows


def _rows(rows: np.ndarray):
    view, _dtype, row_stride, _pixel_stride = picture_view(rows, (np.uint16,))
    if view.shape[1] != 1:
        view = np.ascontiguousarray(view.reshape(-1, 1, view.shape[2]))
        row_stride = view.strides[0] // 2
    return view, row_stride


def roll_densities(
    core: NativeCore,
    rows: np.ndarray,
    subtract=None,
    exposures=None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Which 16-bit RGB rows are readable, and their densities.

    Without ``subtract`` only the mask comes back (None for the densities).
    """
    view, row_stride = _rows(rows)
    count = view.shape[0]
    keep = np.empty(count, dtype=np.uint8)
    kept = ctypes.c_size_t(0)
    if subtract is None:
        status = core.library.nkcolor_roll_densities(
            _ptr(view, _U16), count, row_stride, None, None, _ptr(keep, _U8), None,
            ctypes.byref(kept),
        )
        _check(status, "roll rows")
        return keep.view(np.bool_), None
    subtract_values = np.ascontiguousarray(np.asarray(subtract, dtype=np.float64).reshape(3))
    exposure_values = None
    if exposures is not None:
        exposure_values = np.ascontiguousarray(np.asarray(exposures, dtype=np.float64).reshape(3))
    density = np.empty((count, 3), dtype=np.float64)
    status = core.library.nkcolor_roll_densities(
        _ptr(view, _U16), count, row_stride,
        None if exposure_values is None else _ptr(exposure_values, _F64),
        _ptr(subtract_values, _F64), _ptr(keep, _U8), _ptr(density, _F64), ctypes.byref(kept),
    )
    _check(status, "roll densities")
    return keep.view(np.bool_), density[: kept.value].copy()


def neutral_mask(
    core: NativeCore,
    rows: np.ndarray,
    exposure,
    densities,
    ratio_low: float,
    ratio_high: float,
    reject_limit: float,
    require_both: bool,
) -> np.ndarray:
    """``nikon_neutral_mask`` with ``per_channel``: N by 3 bool."""
    view, row_stride = _rows(rows)
    count = view.shape[0]
    settings = np.concatenate([
        np.asarray(exposure, dtype=np.float64).reshape(3),
        np.asarray(densities, dtype=np.float64).reshape(3),
        np.array([ratio_low, ratio_high, reject_limit], dtype=np.float64),
    ])
    masks = np.empty((count, 3), dtype=np.uint8)
    status = core.library.nkcolor_neutral_mask(
        _ptr(view, _U16), count, row_stride, _ptr(settings, _F64), int(bool(require_both)),
        _ptr(masks, _U8),
    )
    _check(status, "neutral gate")
    return masks.view(np.bool_)


# ---------------------------------------------------------------------------
# Automatic crop


def autocrop(
    core: NativeCore,
    reduced: np.ndarray,
    source_shape: Tuple[int, int],
    scale: float,
) -> Tuple[Tuple[float, float, float, float], float, float]:
    """``autocrop.detect`` of a picture already reduced to the detection
    size: (bounds, confidence, angle)."""
    view = np.asarray(reduced)
    channels = 1 if view.ndim == 2 else view.shape[2]
    if view.ndim == 2:
        view = view[:, :, None]
    if view.ndim != 3 or not (channels == 1 or channels >= 3):
        raise ValueError("the automatic crop needs a grey or RGB picture")
    if view.dtype not in (np.uint8, np.uint16):
        raise TypeError("the automatic crop needs 8-bit or 16-bit samples")
    item = view.dtype.itemsize
    strides = view.strides
    if strides[2] != item or strides[0] < 0 or strides[1] < 0 or strides[0] % item or strides[1] % item:
        view = np.ascontiguousarray(view)
        strides = view.strides
    result = np.empty(6, dtype=np.float64)
    status = core.library.nkcolor_autocrop_detect(
        view.ctypes.data, _DTYPES[view.dtype], view.shape[0], view.shape[1], channels,
        strides[0] // item, strides[1] // item, int(source_shape[0]), int(source_shape[1]),
        float(scale), _ptr(result, _F64),
    )
    _check(status, "automatic crop")
    bounds = tuple(float(value) for value in result[:4])
    return bounds, float(result[4]), float(result[5])


def autocrop_test_blur(core: NativeCore, image: np.ndarray, size: int) -> np.ndarray:
    """The crop's ``cv2.GaussianBlur(image, (size, size), 0)``. For tests."""
    source = np.ascontiguousarray(image, dtype=np.float32)
    output = np.empty_like(source)
    _check(core.library.nkcolor_autocrop_test_blur(
        _ptr(source, _F32), source.shape[0], source.shape[1], int(size), _ptr(output, _F32)
    ), "blur")
    return output


def autocrop_test_morphology(core: NativeCore, mask: np.ndarray, close: int, open_: int) -> np.ndarray:
    """The crop's close then open of a 0/255 mask. For tests."""
    source = np.ascontiguousarray(mask, dtype=np.uint8)
    output = np.empty_like(source)
    _check(core.library.nkcolor_autocrop_test_morphology(
        _ptr(source, _U8), source.shape[0], source.shape[1], int(close), int(open_), _ptr(output, _U8)
    ), "morphology")
    return output


def autocrop_test_contours(core: NativeCore, mask: np.ndarray):
    """The crop's contours of a mask, each with its area, rectangle and box.
    For tests: a list of (points, area, (centre x, y, width, height, angle),
    box) in OpenCV's order."""
    source = np.ascontiguousarray(mask, dtype=np.uint8)
    height, width = source.shape
    capacity = 4 * height * width + 16
    most = height * width + 4
    points = np.empty(2 * capacity, dtype=np.int32)
    counts = np.empty(most, dtype=np.uintp)
    rects = np.empty(5 * most, dtype=np.float32)
    boxes = np.empty(8 * most, dtype=np.float32)
    areas = np.empty(most, dtype=np.float64)
    found, total = ctypes.c_size_t(0), ctypes.c_size_t(0)
    _check(core.library.nkcolor_autocrop_test_contours(
        _ptr(source, _U8), height, width, points.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        capacity, counts.ctypes.data_as(_SIZE), _ptr(rects, _F32), _ptr(boxes, _F32),
        _ptr(areas, _F64), most, ctypes.byref(found), ctypes.byref(total),
    ), "contours")
    result, at = [], 0
    for index in range(found.value):
        count = int(counts[index])
        result.append((
            points[2 * at:2 * (at + count)].reshape(-1, 2).copy(), float(areas[index]),
            rects[5 * index:5 * index + 5].copy(), boxes[8 * index:8 * index + 8].reshape(4, 2).copy(),
        ))
        at += count
    return result


def autocrop_test_min_area_rect(core: NativeCore, points: np.ndarray):
    """The crop's ``minAreaRect``, ``boxPoints`` and ``boundingRect`` of
    integer points. For tests."""
    source = np.ascontiguousarray(np.asarray(points, dtype=np.int32).reshape(-1, 2))
    rect = np.empty(5, dtype=np.float32)
    corners = np.empty((4, 2), dtype=np.float32)
    bounds = np.empty(4, dtype=np.int32)
    i32 = ctypes.POINTER(ctypes.c_int32)
    _check(core.library.nkcolor_autocrop_test_min_area_rect(
        source.ctypes.data_as(i32), len(source), _ptr(rect, _F32), _ptr(corners, _F32),
        bounds.ctypes.data_as(i32),
    ), "rectangle")
    return rect, corners, tuple(int(value) for value in bounds)


def autocrop_test_fill(core: NativeCore, points: np.ndarray, height: int, width: int) -> np.ndarray:
    """The crop's ``cv2.fillConvexPoly(mask, points, 1)``. For tests."""
    source = np.ascontiguousarray(np.asarray(points, dtype=np.int32).reshape(-1, 2))
    mask = np.empty((int(height), int(width)), dtype=np.uint8)
    _check(core.library.nkcolor_autocrop_test_fill(
        source.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(source), int(height), int(width),
        _ptr(mask, _U8),
    ), "polygon fill")
    return mask


# ---------------------------------------------------------------------------
# Test charts


def _inverse(inverse) -> np.ndarray:
    value = np.ascontiguousarray(np.asarray(inverse, dtype=np.float64).reshape(9))
    return value


def chart_warp(core: NativeCore, image: np.ndarray, inverse, size: Tuple[int, int]) -> np.ndarray:
    """``test_chart.warp_view`` of an 8-bit or 16-bit picture; ``inverse``
    is the inverse corner map."""
    source = np.asarray(image)
    out_width, out_height = (int(value) for value in size)
    view = source if source.ndim == 3 else source[:, :, None]
    if view.ndim != 3:
        raise ValueError("the chart view needs an H by W or H by W by C picture")
    if view.dtype not in (np.uint8, np.uint16):
        raise TypeError("the chart view needs 8-bit or 16-bit samples")
    item = view.dtype.itemsize
    strides = view.strides
    if strides[2] != item or strides[0] < 0 or strides[1] < 0 or strides[0] % item or strides[1] % item:
        view = np.ascontiguousarray(view)
        strides = view.strides
    channels = view.shape[2]
    output = np.empty((out_height, out_width, channels), dtype=view.dtype)
    matrix = _inverse(inverse)
    status = core.library.nkcolor_chart_warp(
        view.ctypes.data, _DTYPES[view.dtype], view.shape[0], view.shape[1], channels,
        strides[0] // item, strides[1] // item, _ptr(matrix, _F64), out_width, out_height,
        output.ctypes.data,
    )
    _check(status, "chart view")
    return output.reshape((out_height, out_width) + source.shape[2:])


def _scan(source16: np.ndarray):
    view, _dtype, row_stride, pixel_stride = picture_view(np.asarray(source16)[..., :3], (np.uint16,))
    return view, row_stride, pixel_stride


def chart_view_codes(core: NativeCore, source16: np.ndarray, inverse, size: Tuple[int, int]):
    """``test_chart._chart_view_codes`` from the inverse map and the view
    size before the 2 by 2 average: (codes, places)."""
    view, row_stride, pixel_stride = _scan(source16)
    out_width, out_height = (int(value) for value in size)
    capacity = (out_width // 2) * (out_height // 2)
    codes = np.empty((capacity, 3), dtype=np.float64)
    places = np.empty((capacity, 2), dtype=np.float64)
    found = ctypes.c_size_t(0)
    matrix = _inverse(inverse)
    status = core.library.nkcolor_chart_view_codes(
        _ptr(view, _U16), view.shape[0], view.shape[1], row_stride, pixel_stride,
        _ptr(matrix, _F64), out_width, out_height, _ptr(codes, _F64), _ptr(places, _F64),
        capacity, ctypes.byref(found),
    )
    _check(status, "chart view codes")
    return codes[: found.value].copy(), places[: found.value].copy()


def chart_find_patches(core: NativeCore, source16: np.ndarray, inverse, size: Tuple[int, int]) -> list:
    """``test_chart.find_patches``: a list of patch records."""
    view, row_stride, pixel_stride = _scan(source16)
    out_width, out_height = (int(value) for value in size)
    capacity = max(1, (out_width // 2) * (out_height // 2))
    kinds = np.empty(capacity, dtype=np.uint8)
    rects = np.empty((capacity, 4), dtype=np.float64)
    codes = np.empty((capacity, 3), dtype=np.float64)
    counts = np.empty(capacity, dtype=np.uintp)
    found = ctypes.c_size_t(0)
    matrix = _inverse(inverse)
    status = core.library.nkcolor_chart_find_patches(
        _ptr(view, _U16), view.shape[0], view.shape[1], row_stride, pixel_stride,
        _ptr(matrix, _F64), out_width, out_height, _ptr(kinds, _U8), _ptr(rects, _F64),
        _ptr(codes, _F64), counts.ctypes.data_as(_SIZE), capacity, ctypes.byref(found),
    )
    _check(status, "chart patches")
    return [
        {
            "kind": "grey" if kinds[index] else "color",
            "rect": [float(value) for value in rects[index]],
            "code": [float(value) for value in codes[index]],
            "pixels": int(counts[index]),
        }
        for index in range(found.value)
    ]


def chart_patch_colour(core: NativeCore, source16: np.ndarray, inverse, size: Tuple[int, int], rect):
    """``test_chart.patch_colour``: (mean code, pixel count)."""
    view, row_stride, pixel_stride = _scan(source16)
    out_width, out_height = (int(value) for value in size)
    bounds = np.ascontiguousarray(np.asarray(rect, dtype=np.float64).reshape(4))
    code = np.empty(3, dtype=np.float64)
    count = ctypes.c_size_t(0)
    matrix = _inverse(inverse)
    status = core.library.nkcolor_chart_patch_colour(
        _ptr(view, _U16), view.shape[0], view.shape[1], row_stride, pixel_stride,
        _ptr(matrix, _F64), out_width, out_height, _ptr(bounds, _F64), _ptr(code, _F64),
        ctypes.byref(count),
    )
    if status == 10:
        raise ValueError("the patch covers too few pixels")
    if status == 11:
        raise ValueError("the patch has no histogram peak")
    _check(status, "patch colour")
    return code, int(count.value)
