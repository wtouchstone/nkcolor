"""Find and measure the patches of a test chart inside 4 corners.

User direction (2026-10-30): on a frame the user clicks the 4 corners of the
chart. A perspective map from those corners crops and straightens the chart
so it fills the marking view, large, with square patches.

The patches are found from a colour histogram (user direction, 2026-11-03:
"no point in having user specifiable boxes on the test chart ... we detect
the color patches WITHOUT doing CV, like just identify the histogram buckets
and get the center of them"; the tool the user means is a vectorscope).
``find_patches`` reads the scan inside the corners as density. Each patch is
flat, so its pixels fill one sharp peak of the density histogram; each peak
is a patch. Its colour is a statistic of the histogram alone: the mean of
every pixel inside the corners that belongs to the peak, wherever it sits
(user direction, 2026-11-04: "we shouldn't be determining test chart color
geometrically but via statistics"). A second histogram, of where that peak's
pixels sit, only places the patch for display and drops colour that is
spread over the chart. A patch must fill its measuring circle about as well
as the other patches do; chart borders and gaps do not. The greys are the patches on one line in density space, where all three
densities rise together, followed through the bend at each end of the
scale. Until 2026-11-03 the user dragged one rectangle per patch. A patch
measured again from its rectangle (``patch_colour``) uses the rectangle only
to pick its peak; the colour is again the peak's statistic over the chart.
``patch_mean``, the plain mean inside a rectangle, is kept for reading
rectangles saved before.

Coordinates. Corners are in source coordinates and patch rectangles in chart
view coordinates; both are fractions of their image's width and height.
``corner_map`` returns the 3 by 3 matrix that maps source to chart view
coordinates: the corners go to the corners of the view, inset by ``MARGIN``
so the chart's edges stay visible. ``view_size`` gives the chart view's
pixel size, with the chart's own proportions.

Inputs are pixels and the user's marks only.

The native library draws the chart view and finds and measures the patches
(port step 5, 2026-11-13: step ``test_chart``). The corner map, its inverse
and the view size stay here. The ``_python`` functions are the reference for
the tests. Two pieces of the reference are written out by name so that NumPy
1.24 and NumPy 2.2 agree with the shipped NumPy 2.2 result: the vector
lengths and dot products (``_length``, ``_dot``, ``_rows_dot``: NumPy 2.2 on
macOS adds the products in order without fused steps; NumPy 1.24 with
OpenBLAS fused them), and the last view pixel of the chart view map
(``_map_view``: every BLAS library computes each coordinate as one fused
multiply-add of the first two terms, then adds the third; Apple's library
sometimes leaves the last pixel of an odd count unfused).
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Sequence, Tuple

import numpy as np

from . import native_prepare
from .native_core import get_native_core


#: "color" is a found patch that is not grey; red, green and blue are kinds
#: of the hand-marked patches saved before 2026-11-03.
KINDS = ("grey", "color", "red", "green", "blue")
#: A patch needs at least this many scan pixels.
MIN_PATCH_PIXELS = 4
#: The chart corners sit this far inside the chart view, as a fraction of it.
MARGIN = 0.04
#: The chart view's long side, in pixels: at least, and at most.
VIEW_MIN, VIEW_MAX = 1200, 2400


def _homography(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    rows = []
    for (x, y), (u, v) in zip(source, target):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _u, _s, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    matrix = vt[-1].reshape(3, 3)
    return matrix / matrix[2, 2]


def _apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    mapped = np.column_stack((points, np.ones(len(points)))) @ np.asarray(matrix, dtype=np.float64).T
    return mapped[:, :2] / mapped[:, 2:3]


def order_corners(corners: Sequence[Sequence[float]]) -> np.ndarray:
    """The 4 corners in the order top left, top right, bottom right, bottom left.

    The user can click them in any order. Raises ValueError when they do not
    outline a convex four-sided shape.
    """
    points = np.asarray(corners, dtype=np.float64)
    if points.shape != (4, 2) or not np.all(np.isfinite(points)):
        raise ValueError("a chart needs 4 corners")
    centre = points.mean(axis=0)
    # Image rows go down, so a rising angle goes clockwise on the screen
    order = np.argsort(np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0]))
    points = points[order]
    start = int(np.argmin(points.sum(axis=1)))
    points = np.roll(points, -start, axis=0)
    crosses = []
    for index in range(4):
        a, b, c = points[index], points[(index + 1) % 4], points[(index + 2) % 4]
        crosses.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    if not all(value > 1e-9 for value in crosses):
        raise ValueError("the 4 corners must outline the chart")
    return points


def corner_map(corners: Sequence[Sequence[float]]) -> np.ndarray:
    """The source-to-chart-view map, in fractions of each image's size."""
    points = order_corners(corners)
    low, high = MARGIN, 1.0 - MARGIN
    target = np.array([[low, low], [high, low], [high, high], [low, high]])
    return _homography(points, target)


def view_size(corners: Sequence[Sequence[float]], width: int, height: int) -> Tuple[int, int]:
    """The chart view's pixel size: the chart's proportions, its long side
    the chart's own pixel size within ``VIEW_MIN`` and ``VIEW_MAX``."""
    points = order_corners(corners) * [float(width), float(height)]
    side = lambda a, b: float(np.hypot(*(points[b] - points[a])))
    across = (side(0, 1) + side(3, 2)) / 2 / (1.0 - 2 * MARGIN)
    down = (side(0, 3) + side(1, 2)) / 2 / (1.0 - 2 * MARGIN)
    scale = min(max(VIEW_MIN / max(across, down), 1.0), VIEW_MAX / max(across, down))
    return max(1, int(round(across * scale))), max(1, int(round(down * scale)))


def _length(vector) -> float:
    """The length of a 2- or 3-vector, its squares added in order."""
    v = np.asarray(vector, dtype=np.float64).reshape(-1)
    total = v[0] * v[0] + v[1] * v[1]
    if v.size == 3:
        total = total + v[2] * v[2]
    return float(np.sqrt(total))


def _dot(a, b) -> float:
    """The dot product of two 3-vectors, added in order."""
    return float((a[0] * b[0] + a[1] * b[1]) + a[2] * b[2])


def _rows_dot(rows: np.ndarray, vector) -> np.ndarray:
    """Each row of an N by 3 array dotted with a 3-vector, added in order."""
    rows = np.asarray(rows, dtype=np.float64)
    return (rows[:, 0] * vector[0] + rows[:, 1] * vector[1]) + rows[:, 2] * vector[2]


def _fma(a: float, b: float, c: float) -> float:
    """``a * b + c`` with one rounding."""
    return float(Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)))


def _map_view(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """``_apply`` for the chart view: each coordinate is
    ``fma(y, m1, x * m0) + m2`` before the division."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    matrix = np.asarray(matrix, dtype=np.float64)
    mapped = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    if len(points):
        x, y = float(points[-1, 0]), float(points[-1, 1])
        for row in range(3):
            mapped[-1, row] = _fma(y, matrix[row, 1], x * matrix[row, 0]) + matrix[row, 2]
    return mapped[:, :2] / mapped[:, 2:3]


def warp_view(image: np.ndarray, transform: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Draw ``image`` through the map into a chart view of ``size`` pixels.

    Bilinear; places outside the image are black. The native library draws
    it (step ``test_chart``) for 8-bit and 16-bit pictures.
    """
    native = get_native_core(native_prepare.TEST_CHART)
    if native is None:
        return _warp_view_python(image, transform, size)
    inverse = np.linalg.inv(np.asarray(transform, dtype=np.float64))
    return native_prepare.chart_warp(native, image, inverse, size)


def _warp_view_python(image: np.ndarray, transform: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    image = np.asarray(image)
    height, width = image.shape[:2]
    out_width, out_height = (int(v) for v in size)
    inverse = np.linalg.inv(np.asarray(transform, dtype=np.float64))
    ys, xs = np.mgrid[0:out_height, 0:out_width]
    view = np.column_stack(((xs.ravel() + 0.5) / out_width, (ys.ravel() + 0.5) / out_height))
    source = _map_view(inverse, view) * [width, height] - 0.5
    x, y = source[:, 0], source[:, 1]
    inside = (x > -1) & (x < width) & (y > -1) & (y < height)
    x0 = np.clip(np.floor(x).astype(np.int64), 0, width - 1)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, height - 1)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    fx = np.clip(x - np.floor(x), 0.0, 1.0)[:, None]
    fy = np.clip(y - np.floor(y), 0.0, 1.0)[:, None]
    pixels = image.reshape(height, width, -1).astype(np.float64)
    top = pixels[y0, x0] * (1 - fx) + pixels[y0, x1] * fx
    bottom = pixels[y1, x0] * (1 - fx) + pixels[y1, x1] * fx
    result = (top * (1 - fy) + bottom * fy) * inside[:, None]
    result = result.reshape(out_height, out_width, -1)
    if np.issubdtype(image.dtype, np.integer):
        result = np.clip(np.round(result), np.iinfo(image.dtype).min, np.iinfo(image.dtype).max)
    return result.astype(image.dtype).reshape((out_height, out_width) + image.shape[2:])


def patch_mean(source16: np.ndarray, transform: np.ndarray, rect: Sequence[float]) -> Tuple[np.ndarray, int]:
    """The mean 16-bit code of the scan pixels inside one chart view rectangle."""
    image = np.asarray(source16)[..., :3]
    height, width = image.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in rect)
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    quad = _apply(np.linalg.inv(np.asarray(transform, dtype=np.float64)), corners) * [width, height]
    left, top = np.floor(quad.min(axis=0)).astype(int)
    right, bottom = np.ceil(quad.max(axis=0)).astype(int)
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    if right <= left or bottom <= top:
        raise ValueError("the patch is outside the image")
    ys, xs = np.mgrid[top:bottom, left:right]
    px, py = xs + 0.5, ys + 0.5
    inside = np.ones(px.shape, dtype=bool)
    area = sum((quad[i][0] * quad[(i + 1) % 4][1] - quad[(i + 1) % 4][0] * quad[i][1]) for i in range(4))
    sign = 1.0 if area >= 0 else -1.0
    for index in range(4):
        a, b = quad[index], quad[(index + 1) % 4]
        cross = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])
        inside &= cross * sign >= 0
    count = int(inside.sum())
    if count < MIN_PATCH_PIXELS:
        raise ValueError("the patch covers too few pixels")
    values = image[top:bottom, left:right][inside].astype(np.float64)
    return values.mean(axis=0), count


def move_rect(rect: Sequence[float], old: np.ndarray, new: np.ndarray) -> list:
    """Move a chart view rectangle from one map to another: the box around its corners."""
    x0, y0, x1, y1 = (float(v) for v in rect)
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    source = _apply(np.linalg.inv(np.asarray(old, dtype=np.float64)), corners)
    moved = _apply(np.asarray(new, dtype=np.float64), source)
    low, high = moved.min(axis=0), moved.max(axis=0)
    return [float(low[0]), float(low[1]), float(high[0]), float(high[1])]


def corners_around(rects: Sequence[Sequence[float]], transform: np.ndarray) -> list:
    """Source corners of a box around rectangles drawn under an older map.

    For marks saved before the corner tool (level guides, saved format v1):
    the box around every rectangle, widened by a quarter of its larger side
    on each side, mapped back to the source. Under the new map from these
    corners each old rectangle moves to a rectangle over the same pixels.
    """
    boxes = np.asarray(rects, dtype=np.float64).reshape(-1, 4)
    if len(boxes):
        low, high = boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)
        pad = 0.25 * float(max(high - low))
        low, high = low - pad, high + pad
    else:
        low, high = np.zeros(2), np.ones(2)
    box = np.array([[low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]])
    source = _apply(np.linalg.inv(np.asarray(transform, dtype=np.float64)), box)
    return [[float(x), float(y)] for x, y in source]


#: Long side of the chart view that ``find_patches`` reads, in pixels.
FIND_SIZE = 360
#: Density histogram cell width.
DENSITY_CELL = 0.025
#: A peak's pixels lie within this density of its centre.
PEAK_RADIUS = 0.04
#: A patch's colour is the mean of the pixels within this density of its
#: peak's centre. Tighter than ``PEAK_RADIUS``: on the XA chart the black
#: patch shares its colour with the chart's black case and gaps, and 0.04
#: took in six times the patch's pixels and read 0.014 thin; 0.02 reads
#: within 0.006 of the hand-marked greys. Below 0.02 patches are missed, so
#: finding keeps 0.04.
COLOUR_RADIUS = 0.02
#: Position histogram cell, and the measuring circle's radius, as fractions
#: of the chart view. A ColorChecker patch is about 0.13 by 0.19 of it.
PLACE_CELL = 0.04
PLACE_RADIUS = 0.05
#: A peak needs this share of the chart's pixels.
MIN_PEAK_SHARE = 0.002
#: A patch fills its circle at least this well, against the median patch.
MIN_FILL = 0.8
#: Greys: at most this far from their line, in density; the line at most this
#: many degrees from equal densities; each step past the line's ends turns
#: at most this many degrees and is at most this long.
GREY_TOLERANCE = 0.035
GREY_ANGLE = 35.0
GREY_BEND = 25.0
GREY_STEP = 0.45


def _view_shape(source16, corners, size) -> Tuple[int, int]:
    """The chart view size, before the 2 by 2 average, for ``_chart_view_codes``."""
    height, width = np.asarray(source16).shape[:2]
    across, down = view_size(corners, width, height)
    scale = size / max(across, down)
    out_width = max(2, 2 * int(round(across * scale)))
    out_height = max(2, 2 * int(round(down * scale)))
    return out_width, out_height


def _chart_view_codes(source16, transform, corners, size):
    """The scan inside the corners as a chart view in the chart's proportions,
    read at twice ``size`` and averaged 2 by 2 to calm the grain. Returns the
    codes and positions (view fractions) of the pixels inside the corners."""
    image = np.asarray(source16)[..., :3]
    out_width, out_height = _view_shape(image, corners, size)
    view = _warp_view_python(image, transform, (out_width, out_height)).astype(np.float64)
    view = view.reshape(out_height // 2, 2, out_width // 2, 2, 3).mean(axis=(1, 3))
    ys, xs = np.mgrid[0:view.shape[0], 0:view.shape[1]]
    fx, fy = (xs + 0.5) / view.shape[1], (ys + 0.5) / view.shape[0]
    inside = (fx > MARGIN) & (fx < 1 - MARGIN) & (fy > MARGIN) & (fy < 1 - MARGIN)
    inside &= np.all(view >= 1.0, axis=2)
    return view[inside], np.column_stack([fx[inside], fy[inside]])


def _peaks(density, minimum):
    """Density histogram cells that hold the most pixels among their 26 neighbours."""
    cells = np.floor(density / DENSITY_CELL).astype(np.int64)
    keys, counts = np.unique(cells, axis=0, return_counts=True)
    lookup = dict(zip(map(tuple, keys), counts))
    around = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    return [
        (np.asarray(key, dtype=np.float64) + 0.5) * DENSITY_CELL
        for key, count in zip(map(tuple, keys), counts)
        if count >= minimum and all(lookup.get((key[0] + a, key[1] + b, key[2] + c), 0) <= count
                                    for a, b, c in around)
    ]


def _grey_chain(points):
    """Indexes of the greys among patch densities, from thin to dense."""
    best = []
    equal = np.ones(3) / np.sqrt(3.0)
    for i in range(len(points)):
        for j in range(len(points)):
            if points[j][1] - points[i][1] < 0.15:
                continue
            direction = (points[j] - points[i]) / _length(points[j] - points[i])
            if np.degrees(np.arccos(np.clip(_dot(direction, equal), -1.0, 1.0))) > GREY_ANGLE:
                continue
            offset = points - points[i]
            distance = np.linalg.norm(offset - np.outer(_rows_dot(offset, direction), direction), axis=1)
            line = sorted(np.flatnonzero(distance < GREY_TOLERANCE), key=lambda k: points[k][1])
            if len(line) > len(best) or (
                len(line) == len(best) and np.ptp(points[line, 1]) > np.ptp(points[best, 1])
            ):
                best = line
    if len(best) < 3:
        return []
    chain = [int(k) for k in best]
    for end in (0, -1):
        while True:
            before, last = (points[chain[1]], points[chain[0]]) if end == 0 else (points[chain[-2]], points[chain[-1]])
            step = (last - before) / _length(last - before)
            options = []
            for k in range(len(points)):
                if k in chain:
                    continue
                move = points[k] - last
                length = _length(move)
                if 0.03 <= length <= GREY_STEP and np.degrees(
                    np.arccos(np.clip(_dot(move, step) / length, -1.0, 1.0))
                ) <= GREY_BEND:
                    options.append((length, k))
            if not options:
                break
            k = min(options)[1]
            if end == 0:
                chain.insert(0, k)
            else:
                chain.append(k)
    return chain


def _peak(density: np.ndarray, centre: np.ndarray, radius: float = PEAK_RADIUS) -> Tuple[np.ndarray, np.ndarray]:
    """Move ``centre`` to the mean of the pixels within ``radius`` of it,
    three times. Returns the peak's centre and its pixels (a mask)."""
    centre = np.asarray(centre, dtype=np.float64)
    for _ in range(3):
        near = np.linalg.norm(density - centre, axis=1) < radius
        if not near.any():
            return centre, near
        centre = density[near].mean(axis=0)
    return centre, np.linalg.norm(density - centre, axis=1) < radius


def patch_colour(source16: np.ndarray, corners: Sequence[Sequence[float]], rect: Sequence[float]) -> Tuple[np.ndarray, int]:
    """A patch's mean 16-bit code from the chart's statistics.

    The pixels inside ``rect`` (chart view fractions) only pick the density
    histogram peak; the value is the mean of every pixel inside the corners
    in that peak. Returns the code and the pixel count. The native library
    measures it (step ``test_chart``).
    """
    native = get_native_core(native_prepare.TEST_CHART)
    if native is None:
        return _patch_colour_python(source16, corners, rect)
    transform = corner_map(corners)
    return native_prepare.chart_patch_colour(
        native, source16, np.linalg.inv(transform), _view_shape(source16, corners, FIND_SIZE), rect
    )


def _patch_colour_python(source16: np.ndarray, corners, rect) -> Tuple[np.ndarray, int]:
    transform = corner_map(corners)
    codes, places = _chart_view_codes(source16, transform, corners, FIND_SIZE)
    x0, y0, x1, y1 = (float(v) for v in rect)
    inside = (places[:, 0] >= x0) & (places[:, 0] <= x1) & (places[:, 1] >= y0) & (places[:, 1] <= y1)
    if inside.sum() < MIN_PATCH_PIXELS:
        raise ValueError("the patch covers too few pixels")
    density = -np.log10(np.maximum(codes, 1.0) / 65535.0)
    _centre, near = _peak(density, np.median(density[inside], axis=0), COLOUR_RADIUS)
    if not near.any():
        raise ValueError("the patch has no histogram peak")
    return codes[near].mean(axis=0), int(near.sum())


def find_patches(source16: np.ndarray, corners: Sequence[Sequence[float]]) -> list:
    """The patches of the chart inside ``corners``, found from histograms.

    Each patch: ``kind`` "grey" or "color", ``rect`` (a square inside the
    patch, chart view fractions, for display), ``code`` (the mean 16-bit code
    of every pixel in its histogram peak) and ``pixels`` (their count). Greys
    come first, thin to dense on the negative. The native library finds them
    (step ``test_chart``).
    """
    native = get_native_core(native_prepare.TEST_CHART)
    if native is None:
        return _find_patches_python(source16, corners)
    transform = corner_map(corners)
    return native_prepare.chart_find_patches(
        native, source16, np.linalg.inv(transform), _view_shape(source16, corners, FIND_SIZE)
    )


def _find_patches_python(source16: np.ndarray, corners) -> list:
    transform = corner_map(corners)
    codes, places = _chart_view_codes(source16, transform, corners, FIND_SIZE)
    if not len(codes):
        return []
    density = -np.log10(np.maximum(codes, 1.0) / 65535.0)
    minimum = max(8, MIN_PEAK_SHARE * len(density))
    found = []
    for seed in _peaks(density, minimum):
        centre, near = _peak(density, seed)
        if not near.any():
            continue
        # From the histogram's own peak cell: the wide peak's mean is already
        # pulled by colour near the patch's
        _centre, colour = _peak(density, seed, COLOUR_RADIUS)
        where = places[near]
        cells, counts = np.unique(np.floor(where / PLACE_CELL).astype(np.int64), axis=0, return_counts=True)
        spot = (cells[np.argmax(counts)] + 0.5) * PLACE_CELL
        for _ in range(3):
            here = np.linalg.norm(where - spot, axis=1) < PLACE_RADIUS
            spot = where[here].mean(axis=0)
        members = np.flatnonzero(near)[here]
        if len(members) < minimum:
            continue
        # The place only decides whether this is a patch and where to draw
        # it; the colour is the whole peak's
        if not colour.any():
            continue
        patch = {"density": density[colour].mean(axis=0), "code": codes[colour].mean(axis=0),
                 "center": spot, "count": int(len(members)), "pixels": int(colour.sum())}
        same = [other for other in found if _length(other["center"] - spot) < PLACE_RADIUS]
        if same:
            if same[0]["count"] >= patch["count"]:
                continue
            # Remove that patch by identity. ``found.remove`` compared the
            # patches as dicts of arrays and raised ValueError whenever the
            # patch was not the first one (found in port step 5, 2026-11-13).
            found = [other for other in found if other is not same[0]]
        found.append(patch)
    if not found:
        return []
    typical = float(np.median([patch["count"] for patch in found]))
    found = [patch for patch in found if patch["count"] >= MIN_FILL * typical]
    greys = _grey_chain(np.array([patch["density"] for patch in found])) if found else []
    order = greys + [k for k in range(len(found)) if k not in greys]
    half = PLACE_RADIUS * 0.7
    result = []
    for k in order:
        patch = found[k]
        x, y = (float(v) for v in patch["center"])
        result.append({
            "kind": "grey" if k in greys else "color",
            "rect": [x - half, y - half, x + half, y + half],
            "code": [float(v) for v in patch["code"]],
            "pixels": int(patch["pixels"]),
        })
    return result


__all__ = [
    "KINDS", "MARGIN", "corner_map", "corners_around", "find_patches", "move_rect", "order_corners",
    "patch_colour", "patch_mean", "view_size", "warp_view",
]
