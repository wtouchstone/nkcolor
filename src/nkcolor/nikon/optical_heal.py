"""Optical (no-infrared) dust detection and PatchMatch healing.

First Python version; the Rust port follows (user direction, 2026-11-11:
production code is Rust). Detection is a clean-room reimplementation of
the documented NegPy behavior (density excess over a robust background,
noise-normalized score, hysteresis growth, wide texture gate); the fill
calls the vendored LightCraft PatchMatch completion through
``native_core.heal_patchmatch`` (MIT OR Apache-2.0, see
``nkcolor/native/third_party/artcraft-inpaint``), then transplants the
surround's grain over the filled pixels.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from nkcolor.native_core import get_native_core, register_step

#: The Rust fill plus the Python detection and grain form this step. The
#: Python parts are the reference; the Rust port follows.
STEP = register_step(
    "optical_heal",
    "Fills optically detected dust with PatchMatch and transplanted grain.",
    exact=False,
).name

try:
    from scipy import ndimage

    _HAVE_SCIPY = True
except ImportError:  # pragma: no cover
    _HAVE_SCIPY = False

#: Detection stride target: long edge of the detection plane.
DETECT_LONG_EDGE = 2241
#: Multi-scale refinement coarse-stride target matching native ``heal.rs`` & UI tile engine.
REFINE_LONG_EDGE = 2000
#: Seed bar in local noise units.
SEED_BAR = 9.0
#: Growth floor in local noise units.
GROW_FLOOR = 2.7
#: Texture gain of the bar multiplier.
TEXTURE_GAIN = 40.0
#: Gentler local thresholds when snapping a user-painted brush hint to dust edges.
PAINT_SEED_BAR = 2.25
PAINT_GROW_FLOOR = 1.30


OPTICAL_DUST_MODELS = ("heuristic", "ml")
DEFAULT_OPTICAL_DUST_MODEL = "ml"
OPTICAL_DUST_ML_VERSION = 6
OPTICAL_DUST_ML_LABEL = f"ML v{OPTICAL_DUST_ML_VERSION}"


def normalize_optical_dust_model(value: object) -> str:
    """Validate and normalize the selectable optical dust detection backend."""
    if value is None:
        return DEFAULT_OPTICAL_DUST_MODEL
    model = str(value).strip().lower() or DEFAULT_OPTICAL_DUST_MODEL
    if model not in OPTICAL_DUST_MODELS:
        raise ValueError(
            f"optical dust model must be one of {OPTICAL_DUST_MODELS!r}, got {value!r}"
        )
    return model


def _require_scipy() -> None:
    if not _HAVE_SCIPY:
        raise RuntimeError("optical healing needs scipy")


def detect_mask(
    rgb: np.ndarray,
    *,
    model: str = DEFAULT_OPTICAL_DUST_MODEL,
    dmax_ceiling: Optional[float] = None,
) -> np.ndarray:
    """Dark-dust defect mask of a linear uint16 RGB image.

    Runs in Rust (``nkcolor_detect_optical_dust`` or
    ``nkcolor_detect_optical_dust_ml`` when ``model='ml'``) when the native
    library is loaded; falls back to Python/scipy only for ``heuristic`` when
    native is absent. When ``dmax_ceiling`` is positive, opaque defects denser
    than ``dmax_ceiling + 0.15`` bypass crowding suppression.
    """
    selected = normalize_optical_dust_model(model)
    native = get_native_core(STEP)
    if selected == "ml":
        if native is None or not getattr(native, "detect_optical_ml", False):
            raise RuntimeError("ML optical dust detection requires native nkcolor_detect_optical_dust_ml")
        return native.detect_optical_dust_ml(rgb, dmax_ceiling=dmax_ceiling)
    if native is not None and getattr(native, "detect_optical", False):
        return native.detect_optical_dust(rgb, dmax_ceiling=dmax_ceiling)
    _require_scipy()
    image = np.asarray(rgb)
    height, width = image.shape[:2]
    stride = max(1, int(round(max(height, width) / DETECT_LONG_EDGE)))
    small = image[::stride, ::stride, :3].astype(np.float32) / 65535.0
    density = -np.log10(np.clip(small.mean(axis=2), 1e-4, 1.0))

    foot = 9
    background = np.maximum(
        ndimage.median_filter(density, size=foot),
        ndimage.grey_opening(density, size=(foot, foot)),
    )
    excess = density - background
    average = ndimage.uniform_filter(excess, size=3)
    median = ndimage.median_filter(excess, size=21)
    sigma = np.maximum(
        ndimage.median_filter(np.abs(excess - median), size=21) * 1.4826, 1e-4
    )
    score = average / sigma

    twin = 129
    mean = ndimage.uniform_filter(density, size=twin)
    texture = np.sqrt(
        np.maximum(ndimage.uniform_filter(density ** 2, size=twin) - mean ** 2, 0.0)
    )
    knee = float(np.median(texture))
    bar = SEED_BAR * (1.0 + np.maximum(0.0, texture - knee) * TEXTURE_GAIN)

    inset = max(8, small.shape[0] // 96, small.shape[1] // 96)
    valid = np.zeros_like(score, dtype=bool)
    valid[inset:-inset, inset:-inset] = True
    grown = ndimage.binary_propagation((score > bar) & valid, mask=score > GROW_FLOOR)
    if stride == 1:
        return grown
    up = np.zeros((height, width), dtype=bool)
    rows = min(grown.shape[0] * stride, height)
    cols = min(grown.shape[1] * stride, width)
    up[:rows, :cols] = np.repeat(np.repeat(grown, stride, axis=0)[:rows], stride, axis=1)[:, :cols]
    return up


def _iter_stroke_disks(
    strokes: Sequence[Mapping], height: int, width: int
):
    """Yield ``(stroke, cy, cx, radius)`` circles along each valid stroke path."""
    long_edge = max(height, width)
    for stroke in strokes or ():
        try:
            points = [
                (float(px) * width - 0.5, float(py) * height - 0.5)
                for px, py in stroke["points"]
            ]
            radius = max(1.0, float(stroke.get("size", 0.008)) * long_edge / 2.0)
        except (KeyError, TypeError, ValueError):
            continue
        if not points:
            continue
        if len(points) == 1:
            points = [points[0], points[0]]
        for (ax, ay), (bx, by) in zip(points[:-1], points[1:]):
            length = float(np.hypot(bx - ax, by - ay))
            steps = max(1, int(length / max(radius / 2.0, 1.0)) + 1)
            for step in range(steps + 1):
                t = step / steps
                yield stroke, ay + (by - ay) * t, ax + (bx - ax) * t, radius


def _stamp_disk_group(
    set_targets: Sequence[np.ndarray],
    clear_targets: Sequence[np.ndarray],
    cy: float,
    cx: float,
    radius: float,
    shape: Tuple[int, int],
) -> None:
    height, width = shape
    y0 = max(0, int(np.floor(cy - radius)))
    y1 = min(height, int(np.ceil(cy + radius)) + 1)
    x0 = max(0, int(np.floor(cx - radius)))
    x1 = min(width, int(np.ceil(cx + radius)) + 1)
    if y1 <= y0 or x1 <= x0:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1]
    disk = (ys - cy) ** 2 + (xs - cx) ** 2 <= radius ** 2
    if not disk.any():
        return
    for arr in set_targets:
        arr[y0:y1, x0:x1][disk] = True
    for arr in clear_targets:
        arr[y0:y1, x0:x1][disk] = False


def rasterize_strokes(
    strokes: Sequence[Mapping], height: int, width: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Paint strokes in order to (add, erase) bool masks at ``height`` x ``width``.

    A stroke is ``{"points": [[x, y], ...], "size": s, "erase": e}`` with
    points normalized 0..1 in uncropped scan coordinates and ``s`` the
    brush diameter as a fraction of the long edge.
    """
    add = np.zeros((height, width), dtype=bool)
    erase = np.zeros((height, width), dtype=bool)
    shape = (height, width)
    for stroke, cy, cx, radius in _iter_stroke_disks(strokes, height, width):
        if stroke.get("erase"):
            _stamp_disk_group((erase,), (add,), cy, cx, radius, shape)
        else:
            _stamp_disk_group((add,), (erase,), cy, cx, radius, shape)
    return add, erase


def rasterize_layered_strokes(
    strokes: Sequence[Mapping], height: int, width: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize chronological add/erase masks across light, dark, and raw strokes.

    Returns ``(add_light, add_dark, raw_add, detect_erase, light_erase, dark_erase)``.
    An erase stroke clears earlier add layers and marks all three erase masks;
    subsequent light or dark add strokes clear only their own erase mask so an
    earlier erase keeps auto-detect and other polarities clipped while allowing
    the newly painted stroke to snap cleanly.
    """
    shape = (height, width)
    add_light = np.zeros(shape, dtype=bool)
    add_dark = np.zeros(shape, dtype=bool)
    raw_add = np.zeros(shape, dtype=bool)
    detect_erase = np.zeros(shape, dtype=bool)
    light_erase = np.zeros(shape, dtype=bool)
    dark_erase = np.zeros(shape, dtype=bool)
    for stroke, cy, cx, radius in _iter_stroke_disks(strokes, height, width):
        if stroke.get("erase"):
            _stamp_disk_group(
                (detect_erase, light_erase, dark_erase),
                (add_light, add_dark, raw_add),
                cy, cx, radius, shape,
            )
        elif stroke.get("raw"):
            _stamp_disk_group((raw_add,), (), cy, cx, radius, shape)
        elif stroke.get("polarity") == "dark":
            _stamp_disk_group((add_dark,), (dark_erase,), cy, cx, radius, shape)
        else:
            _stamp_disk_group((add_light,), (light_erase,), cy, cx, radius, shape)
    return add_light, add_dark, raw_add, detect_erase, light_erase, dark_erase


def _refine_at_stride(
    image: np.ndarray,
    comp: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    stride: int,
    sign: float = 1.0,
) -> np.ndarray:
    """Run local density-excess edge snapping at one scale ``stride``.

    ``sign=+1.0`` snaps light dust (higher optical density than local background);
    ``sign=-1.0`` snaps dark dust/pinholes (lower optical density than background).
    """
    foot = 9
    roi = image[y0:y1:stride, x0:x1:stride, :3].astype(np.float32) / 65535.0
    density = -np.log10(np.clip(roi.mean(axis=2), 1e-4, 1.0))
    if sign < 0.0:
        density = -density
    background = np.maximum(
        ndimage.median_filter(density, size=foot),
        ndimage.grey_opening(density, size=(foot, foot)),
    )
    excess = density - background
    average = ndimage.uniform_filter(excess, size=3)
    if stride == 1:
        # 4-angle 7-px oriented line filter (0, 45, 90, 135 deg) boosts razor-thin
        # hairs/scratches while averaging out isotropic film grain; gated by excess > 0
        # so the mask stays tight to the hair ends.
        k0 = np.zeros((7, 7), dtype=np.float32)
        k0[3, :] = 1.0 / 7.0
        k90 = np.zeros((7, 7), dtype=np.float32)
        k90[:, 3] = 1.0 / 7.0
        k45 = np.eye(7, dtype=np.float32) / 7.0
        k135 = np.fliplr(k45)
        line_max = np.maximum.reduce(
            [ndimage.convolve(excess, k, mode="nearest") for k in (k0, k45, k90, k135)]
        )
        signal = np.where(excess > 0.0, np.maximum(average, line_max * 1.35), average)
    else:
        signal = average
    median = ndimage.median_filter(excess, size=21)
    sigma = np.maximum(
        ndimage.median_filter(np.abs(excess - median), size=21) * 1.4826, 1e-4
    )
    score = signal / sigma
    local_paint_full = comp
    sh, sw = score.shape
    if stride == 1:
        local_paint = local_paint_full
    else:
        local_paint = np.zeros((sh, sw), dtype=bool)
        for dy in range(stride):
            for dx in range(stride):
                sub = local_paint_full[dy::stride, dx::stride]
                local_paint[: sub.shape[0], : sub.shape[1]] |= sub
    seeds = (score >= PAINT_SEED_BAR) & local_paint
    if not seeds.any():
        return np.zeros_like(local_paint_full, dtype=bool)
    st8 = ndimage.generate_binary_structure(2, 2)
    grown = ndimage.binary_propagation(
        seeds, mask=(score >= PAINT_GROW_FLOOR) & local_paint, structure=st8
    )
    grown = ndimage.binary_dilation(grown, structure=st8, iterations=1) & local_paint
    if stride == 1:
        return grown
    rh, rw = local_paint_full.shape
    up = np.repeat(np.repeat(grown, stride, axis=0), stride, axis=1)[:rh, :rw]
    return up & local_paint_full


def refine_painted_mask(
    rgb: np.ndarray,
    painted: np.ndarray,
    sign: float = 1.0,
    full_long_edge: int = 0,
) -> np.ndarray:
    """Snap user-painted brush strokes to the actual dust/hair edges inside them.

    Runs multi-scale density-excess snapping (fine ``stride=1`` for thin hairs
    and coarse ``REFINE_LONG_EDGE`` stride for wide lint/fibers) inside each
    painted region's padded bounding box. ``sign=-1.0`` snaps dark spots.
    Uses the native Rust implementation when available.
    """
    painted = np.asarray(painted, dtype=bool)
    if not painted.any():
        return painted
    image = np.asarray(rgb)
    edge = int(full_long_edge or 0)
    try:
        from nkcolor.native_core import get_native_core

        native = get_native_core(STEP)
        if getattr(native, "refine_dust", False):
            return native.refine_dust_mask(
                image,
                painted,
                sign=sign,
                seed_bar=PAINT_SEED_BAR,
                grow_floor=PAINT_GROW_FLOOR,
                full_long_edge=edge,
            )
    except Exception:
        pass

    _require_scipy()
    height, width = image.shape[:2]
    long_edge = edge if edge > 0 else max(height, width)
    coarse_stride = max(1, int(round(long_edge / REFINE_LONG_EDGE)))
    if coarse_stride <= 1:
        strides = (1,)
    elif coarse_stride == 2:
        strides = (1, 2)
    else:
        strides = (1, 2, coarse_stride)
    labels, count = ndimage.label(painted)
    slices = ndimage.find_objects(labels)
    refined = np.zeros((height, width), dtype=bool)
    pad = 16 * coarse_stride
    for index, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sy, sx = sl
        y0, y1 = max(0, sy.start - pad), min(height, sy.stop + pad)
        x0, x1 = max(0, sx.start - pad), min(width, sx.stop + pad)
        local_comp = labels[y0:y1, x0:x1] == index
        union = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        for stride in strides:
            union |= _refine_at_stride(image, local_comp, y0, y1, x0, x1, stride, sign=sign)
        if union.any():
            refined[y0:y1, x0:x1] |= union
    return refined


def combine_polarity_masks(
    rgb: np.ndarray,
    detected: np.ndarray,
    strokes: Sequence[Mapping],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(light_mask, dark_mask)`` combining auto-detect and snapped strokes."""
    height, width = np.asarray(rgb).shape[:2]
    det = np.asarray(detected, dtype=bool)
    if not strokes:
        return det.copy(), np.zeros((height, width), dtype=bool)
    add_light, add_dark, raw_add, detect_erase, light_erase, dark_erase = rasterize_layered_strokes(
        strokes, height, width
    )
    light_snapped = refine_painted_mask(rgb, add_light, sign=1.0) if add_light.any() else add_light
    dark_snapped = refine_painted_mask(rgb, add_dark, sign=-1.0) if add_dark.any() else add_dark
    light_mask = (det & ~detect_erase) | (light_snapped & ~light_erase) | raw_add
    dark_mask = dark_snapped & ~dark_erase
    return light_mask, dark_mask


def _merge_boxes(boxes: list[Tuple[int, int, int, int]]) -> list[Tuple[int, int, int, int]]:
    """Merge overlapping ``(y0, y1, x0, x1)`` boxes until all boxes are disjoint."""
    merged: list[Tuple[int, int, int, int]] = []
    for box in sorted(boxes):
        y0, y1, x0, x1 = box
        absorbed = False
        for i, (my0, my1, mx0, mx1) in enumerate(merged):
            if y0 <= my1 and y1 >= my0 and x0 <= mx1 and x1 >= mx0:
                merged[i] = (min(y0, my0), max(y1, my1), min(x0, mx0), max(x1, mx1))
                absorbed = True
                break
        if not absorbed:
            merged.append(box)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        next_merged: list[Tuple[int, int, int, int]] = []
        for y0, y1, x0, x1 in merged:
            for i, (my0, my1, mx0, mx1) in enumerate(next_merged):
                if y0 <= my1 and y1 >= my0 and x0 <= mx1 and x1 >= mx0:
                    next_merged[i] = (min(y0, my0), max(y1, my1), min(x0, mx0), max(x1, mx1))
                    changed = True
                    break
            else:
                next_merged.append((y0, y1, x0, x1))
        merged = next_merged
    return merged


def _merged_padded_boxes(
    mask: np.ndarray, pad: int
) -> list[Tuple[int, int, int, int]]:
    """Return disjoint padded bounding boxes covering all connected regions of ``mask``."""
    height, width = mask.shape
    boxes: list[Tuple[int, int, int, int]] = []
    try:
        import cv2

        n_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=4
        )
        for label_idx in range(1, n_labels):
            sx = int(stats[label_idx, cv2.CC_STAT_LEFT])
            sy = int(stats[label_idx, cv2.CC_STAT_TOP])
            sw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            sh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            boxes.append((
                max(0, sy - pad),
                min(height, sy + sh + pad),
                max(0, sx - pad),
                min(width, sx + sw + pad),
            ))
    except ImportError:
        if _HAVE_SCIPY:
            labels, _ = ndimage.label(mask)
            for sl in ndimage.find_objects(labels):
                if sl is not None:
                    sy, sx = sl
                    boxes.append((
                        max(0, sy.start - pad),
                        min(height, sy.stop + pad),
                        max(0, sx.start - pad),
                        min(width, sx.stop + pad),
                    ))
        else:
            ys, xs = np.nonzero(mask)
            if not len(ys):
                return []
            boxes = [(
                max(0, int(ys.min()) - pad),
                min(height, int(ys.max()) + 1 + pad),
                max(0, int(xs.min()) - pad),
                min(width, int(xs.max()) + 1 + pad),
            )]
    return _merge_boxes(boxes)


def _merged_heal_boxes(
    mask: np.ndarray, native: Optional[object] = None
) -> list[Tuple[int, int, int, int]]:
    """Return disjoint PatchMatch-padded ROIs matching ``nkcolor_heal_optical``.

    Each connected component of the 2-px cross-dilated mask gets its own
    ``min(2 * radius, 96) + 4`` search margin so tiny specks read tight boxes
    while wide defects keep the full 96-px PatchMatch window.
    """
    dilated = dilate_mask_cross(mask, iterations=2, native=native)
    height, width = dilated.shape
    boxes: list[Tuple[int, int, int, int]] = []
    try:
        import cv2

        n_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(
            dilated.astype(np.uint8), connectivity=4
        )
        for label_idx in range(1, n_labels):
            sx = int(stats[label_idx, cv2.CC_STAT_LEFT])
            sy = int(stats[label_idx, cv2.CC_STAT_TOP])
            sw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            sh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            radius = max(sh, sw) // 2 + 1
            pad = min(2 * radius, 96) + 4
            boxes.append((
                max(0, sy - pad),
                min(height, sy + sh + pad),
                max(0, sx - pad),
                min(width, sx + sw + pad),
            ))
    except ImportError:
        return _merged_padded_boxes(dilated, 100)
    return _merge_boxes(boxes)


def dilate_mask_cross(
    mask: np.ndarray,
    iterations: int = 2,
    native: Optional[object] = None,
) -> np.ndarray:
    """Apply ``iterations`` rounds of 3x3 cross dilation matching ``nkcolor_heal_optical``."""
    mask_arr = np.asarray(mask, dtype=bool)
    if iterations <= 0 or not mask_arr.any():
        return mask_arr.copy()
    if native is None:
        native = get_native_core(STEP)
    if native is not None and getattr(native, "dilate_mask_cross_fn", False):
        return native.dilate_mask_cross(mask_arr, iterations=int(iterations))
    import cv2

    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return cv2.dilate(
        mask_arr.astype(np.uint8), kernel, iterations=int(iterations)
    ).astype(bool)


def combine_polarity_masks_tiled(
    shape: Tuple[int, int],
    read_tile_fn,
    detected: np.ndarray,
    strokes: Sequence[Mapping],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact full-resolution ``(light_mask, dark_mask)`` by reading only padded stroke ROIs.

    ``read_tile_fn(y0, y1, x0, x1)`` must return an exposure-scaled uint16 RGB
    array matching ``[y0:y1, x0:x1]`` of the full raw image. Each padded ROI
    encloses its connected stroke components by ``>= 16 * coarse_stride`` pixels
    and passes ``max(shape)`` to ``refine_painted_mask`` so results match
    full-image refinement while avoiding reading/scaling an entire 60 MP frame.
    """
    height, width = int(shape[0]), int(shape[1])
    det = np.asarray(detected, dtype=bool)
    if not strokes:
        return det.copy(), np.zeros((height, width), dtype=bool)
    add_light, add_dark, raw_add, detect_erase, light_erase, dark_erase = rasterize_layered_strokes(
        strokes, height, width
    )
    long_edge = max(height, width)
    coarse_stride = max(1, int(round(long_edge / REFINE_LONG_EDGE)))
    pad = max(48, 16 * coarse_stride)

    light_snapped = np.zeros((height, width), dtype=bool)
    dark_snapped = np.zeros((height, width), dtype=bool)
    # Collect union of light/dark boxes so a shared ROI serves both polarities in one read.
    active = add_light | add_dark
    if active.any():
        for y0, y1, x0, x1 in _merged_padded_boxes(active, pad):
            roi_rgb = read_tile_fn(y0, y1, x0, x1)
            sub_light = add_light[y0:y1, x0:x1]
            if sub_light.any():
                light_snapped[y0:y1, x0:x1] |= refine_painted_mask(
                    roi_rgb, sub_light, sign=1.0, full_long_edge=long_edge
                )
            sub_dark = add_dark[y0:y1, x0:x1]
            if sub_dark.any():
                dark_snapped[y0:y1, x0:x1] |= refine_painted_mask(
                    roi_rgb, sub_dark, sign=-1.0, full_long_edge=long_edge
                )

    light_mask = (det & ~detect_erase) | (light_snapped & ~light_erase) | raw_add
    dark_mask = dark_snapped & ~dark_erase
    return light_mask, dark_mask


def downsample_mask(mask: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Any-pixel max-pooling of a bool mask from full resolution to ``target_shape``.

    Preserves thin 1-px hairs that area resizing + thresholding would drop.
    """
    src = np.asarray(mask, dtype=bool)
    sh, sw = src.shape[:2]
    th, tw = int(target_shape[0]), int(target_shape[1])
    if (sh, sw) == (th, tw):
        return src.copy()
    out = np.zeros((th, tw), dtype=bool)
    if th <= 0 or tw <= 0 or not src.any():
        return out
    ys, xs = np.nonzero(src)
    ty = np.minimum(th - 1, (ys * th) // sh)
    tx = np.minimum(tw - 1, (xs * tw) // sw)
    out[ty, tx] = True
    return out


def dilate_and_downsample_mask(
    mask: np.ndarray,
    target_shape: Tuple[int, int],
    iterations: int = 2,
    native: Optional[object] = None,
) -> np.ndarray:
    """Exact sparse equivalent of ``downsample_mask(dilate_mask_cross(mask, iterations), target_shape)``.

    Avoids allocating and dilating a 56+ MP full-resolution boolean array for
    sparse dust masks when building preview overlays.
    """
    mask_arr = np.asarray(mask, dtype=bool)
    sh, sw = mask_arr.shape[:2]
    th, tw = int(target_shape[0]), int(target_shape[1])
    out = np.zeros((th, tw), dtype=bool)
    if th <= 0 or tw <= 0 or not mask_arr.any():
        return out
    iters = int(iterations)
    if (sh, sw) == (th, tw):
        return dilate_mask_cross(mask_arr, iters, native) if iters > 0 else mask_arr.copy()
    ys, xs = np.nonzero(mask_arr)
    if iters <= 0:
        out[np.minimum(th - 1, (ys * th) // sh), np.minimum(tw - 1, (xs * tw) // sw)] = True
        return out
    diamond_count = 2 * iters * (iters + 1) + 1
    if len(ys) * diamond_count <= mask_arr.size // 4:
        for dy in range(-iters, iters + 1):
            max_dx = iters - abs(dy)
            yy = np.clip(ys + dy, 0, sh - 1)
            ty = np.minimum(th - 1, (yy * th) // sh)
            for dx in range(-max_dx, max_dx + 1):
                xx = np.clip(xs + dx, 0, sw - 1)
                tx = np.minimum(tw - 1, (xx * tw) // sw)
                out[ty, tx] = True
        return out
    return downsample_mask(dilate_mask_cross(mask_arr, iters, native), (th, tw))


def combine_mask(
    rgb: np.ndarray,
    detected: np.ndarray,
    strokes: Sequence[Mapping],
) -> np.ndarray:
    """Combine optional full-image auto-detection with edge-snapped paint strokes."""
    light_mask, dark_mask = combine_polarity_masks(rgb, detected, strokes)
    return light_mask | dark_mask


def _nearest_shift(
    clean: np.ndarray,
    hole: np.ndarray,
    limit: int = 60,
    native: Optional[object] = None,
) -> Optional[Tuple[int, int]]:
    if native is not None and getattr(native, "nearest_shift", False):
        return native.nearest_clean_shift(clean, hole, limit)
    ys, xs = np.nonzero(hole)
    if len(ys) == 0:
        return None
    height, width = clean.shape
    dy_min = -int(ys.min())
    dy_max = (height - 1) - int(ys.max())
    dx_min = -int(xs.min())
    dx_max = (width - 1) - int(xs.max())
    for radius in range(1, limit + 1):
        for dy in range(-radius, radius + 1):
            if dy < dy_min or dy > dy_max:
                continue
            for dx in (-radius, radius):
                if dx_min <= dx <= dx_max and bool(clean[ys + dy, xs + dx].all()):
                    return dy, dx
        for dx in range(-radius + 1, radius):
            if dx < dx_min or dx > dx_max:
                continue
            for dy in (-radius, radius):
                if dy_min <= dy <= dy_max and bool(clean[ys + dy, xs + dx].all()):
                    return dy, dx
    return None


def _grain_layer(
    source: np.ndarray,
    filled: np.ndarray,
    hole: np.ndarray,
    native: Optional[object] = None,
) -> np.ndarray:
    """Uniform shifted-residual grain over the hole, 1 px edge crossfade."""
    import cv2

    blur = cv2.GaussianBlur(source, (0, 0), 2.5, borderType=cv2.BORDER_REFLECT)
    residual = source - blur
    residual = residual - residual[~hole].mean(axis=0)
    clean = ~hole
    layer = np.zeros_like(residual)
    shift = _nearest_shift(clean, hole, native=native)
    if shift is not None:
        layer = np.roll(residual, shift=shift, axis=(0, 1))
    out = filled + layer
    edge = cv2.distanceTransform(hole.astype(np.uint8), cv2.DIST_L2, 5)
    alpha = (0.5 - 0.5 * np.cos(np.pi * np.clip(edge / 1.5, 0, 1)))[..., None]
    return filled + alpha * (out - filled)


def heal(rgb: np.ndarray, mask: np.ndarray, native: Optional[object] = None) -> np.ndarray:
    """Fill the masked pixels of linear uint16 RGB with PatchMatch + grain.

    ``native`` is the ``NativeCore``; its ``heal_patchmatch`` does the fill.
    The mask is grown by 2 px first so the fill covers the defect's skirt.
    """
    import cv2

    if native is None or not getattr(native, "heal", False):
        raise RuntimeError("optical healing needs the native library")
    image = np.ascontiguousarray(rgb, dtype=np.uint16)
    mask_arr = np.asarray(mask, dtype=bool)
    if not mask_arr.any():
        return image.copy()
    if getattr(native, "heal_optical_fn", False):
        return native.heal_optical(image, mask_arr)
    height, width = image.shape[:2]
    # Work only inside the tight bounding box of all masked pixels + margin so
    # 60 MP full-res scans never run dilation/labeling/float32 conversion on the
    # whole image.
    row_any = np.flatnonzero(mask_arr.any(axis=1))
    col_any = np.flatnonzero(mask_arr.any(axis=0))
    my0 = max(0, int(row_any[0]) - 4)
    my1 = min(height, int(row_any[-1]) + 5)
    mx0 = max(0, int(col_any[0]) - 4)
    mx1 = min(width, int(col_any[-1]) + 5)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    grown_sub = cv2.dilate(
        mask_arr[my0:my1, mx0:mx1].astype(np.uint8), kernel, iterations=2
    ).astype(bool)
    n_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(
        grown_sub.astype(np.uint8), connectivity=4
    )
    out = image.copy()
    for label_idx in range(1, n_labels):
        sx0 = int(stats[label_idx, cv2.CC_STAT_LEFT])
        sy0 = int(stats[label_idx, cv2.CC_STAT_TOP])
        sw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        sh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        by0, by1 = my0 + sy0, my0 + sy0 + sh
        bx0, bx1 = mx0 + sx0, mx0 + sx0 + sw
        radius = max(by1 - by0, bx1 - bx0) // 2 + 1
        pad = min(2 * radius, 96)
        y0, y1 = max(0, by0 - pad), min(height, by1 + pad)
        x0, x1 = max(0, bx0 - pad), min(width, bx1 + pad)
        # Map grown_sub into [y0:y1, x0:x1] without allocating a full-image grown array.
        box_hole = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        oy0, oy1 = max(y0, my0), min(y1, my1)
        ox0, ox1 = max(x0, mx0), min(x1, mx1)
        if oy1 > oy0 and ox1 > ox0:
            box_hole[oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0] = grown_sub[
                oy0 - my0 : oy1 - my0, ox0 - mx0 : ox1 - mx0
            ]
        if not box_hole.any():
            continue
        box = np.ascontiguousarray(out[y0:y1, x0:x1], dtype=np.float32) / 65535.0
        filled = native.heal_patchmatch(box, box_hole.astype(np.uint8))
        filled = _grain_layer(box, np.asarray(filled, dtype=np.float32), box_hole, native=native)
        out[y0:y1, x0:x1] = np.clip(filled * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    return out


def heal_preview_tiled(
    preview: np.ndarray,
    full_shape: Tuple[int, int],
    read_tile_fn,
    full_mask: np.ndarray,
    native: Optional[object] = None,
) -> np.ndarray:
    """Heal ``full_mask`` at full scan resolution in merged ROIs and project into ``preview``.

    Avoids running 2-px cross dilation and PatchMatch on a downsampled preview
    (where 2 preview pixels inflate to 10-64 full-res pixels and merge isolated
    specks across high-contrast edges like treelines). Reads only the padded
    ROIs around masked pixels via ``read_tile_fn(y0, y1, x0, x1)``.
    """
    if native is None:
        native = get_native_core(STEP)
    if native is None or not getattr(native, "heal", False):
        raise RuntimeError("optical healing needs the native library")
    out = np.ascontiguousarray(preview, dtype=np.uint16).copy()
    mask_arr = np.asarray(full_mask, dtype=bool)
    if not mask_arr.any():
        return out
    fh, fw = int(full_shape[0]), int(full_shape[1])
    if mask_arr.shape != (fh, fw):
        raise ValueError("full_mask must match full_shape")
    if out.shape[:2] == (fh, fw):
        return heal(out, mask_arr, native)
    if not getattr(native, "apply_healed_roi_fn", False):
        # Fallback if an older native library is loaded without the ROI projector.
        down_mask = downsample_mask(dilate_mask_cross(mask_arr, 2, native), out.shape[:2])
        return heal(out, down_mask, native)

    boxes = _merged_heal_boxes(mask_arr, native=native)
    for y0, y1, x0, x1 in boxes:
        sub_mask = np.ascontiguousarray(mask_arr[y0:y1, x0:x1], dtype=bool)
        if not sub_mask.any():
            continue
        orig_roi = np.ascontiguousarray(read_tile_fn(y0, y1, x0, x1), dtype=np.uint16)
        healed_roi = heal(orig_roi, sub_mask, native)
        native.apply_healed_roi_to_preview(orig_roi, healed_roi, y0, x0, (fh, fw), out)
    return out

