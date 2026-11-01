"""Measure test chart patches that the user marks by hand.

User direction (2026-10-30): the user marks test charts by hand. On a frame
the user clicks the 4 corners of the chart. A perspective map from those
corners crops and straightens the chart so it fills the marking view, large,
with square patches. On that chart view the user drags one rectangle per
patch: grey patches, and the red, green, and blue primaries. Each patch is
the average of every scan pixel inside its rectangle, mapped back to the
scan through the inverse map.

Coordinates. Corners are in source coordinates and patch rectangles in chart
view coordinates; both are fractions of their image's width and height.
``corner_map`` returns the 3 by 3 matrix that maps source to chart view
coordinates: the corners go to the corners of the view, inset by ``MARGIN``
so the chart's edges stay visible. ``view_size`` gives the chart view's
pixel size, with the chart's own proportions.

Inputs are pixels and the user's marks only.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


KINDS = ("grey", "red", "green", "blue")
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


def warp_view(image: np.ndarray, transform: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Draw ``image`` through the map into a chart view of ``size`` pixels.

    Bilinear; places outside the image are black.
    """
    image = np.asarray(image)
    height, width = image.shape[:2]
    out_width, out_height = (int(v) for v in size)
    inverse = np.linalg.inv(np.asarray(transform, dtype=np.float64))
    ys, xs = np.mgrid[0:out_height, 0:out_width]
    view = np.column_stack(((xs.ravel() + 0.5) / out_width, (ys.ravel() + 0.5) / out_height))
    source = _apply(inverse, view) * [width, height] - 0.5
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


__all__ = [
    "KINDS", "MARGIN", "corner_map", "corners_around", "move_rect", "order_corners", "patch_mean",
    "view_size", "warp_view",
]
