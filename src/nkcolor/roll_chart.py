"""Find color test charts on a roll's frames.

User direction (2026-10-30): the roll analysis detects color test charts,
together with each frame's light, so a chart frame still says whether it was
lit by daylight or tungsten. From a chart it finds two targets: the grey
scale and the red, green, and blue primaries. The user sees which patches it
used for each.

The roll analysis collects ``chart_image`` for each frame: the picture area
as scanned, reduced by block means to at most ``CHART_IMAGE_LONG_SIDE``
pixels on its long side. The detector reads only that image.

Method, measured on five Vision3 250D frames with an X-Rite ColorChecker
Passport and on 39 frames without a chart (2026-10-30). The detector finds a
24-patch ColorChecker: 4 rows of 6 square patches on one square grid.

1. Read the image as density. Find small regions whose density is uniform
   (local spread below ``UNIFORM_SPREAD``) and that are near square.
2. Find the grid: the patch spacing and angle that most pairs of similar
   regions agree on, then the largest connected set of regions on that grid.
3. Take the 4 by 6 window of the grid that holds the most regions. A chart
   needs ``MIN_PATCHES`` of 24 (fingers can cover a few). On the chart frames
   all 24 were found; without a chart the best window held 10.
4. Sample each patch as the median density of a square at its centre that
   follows the grid axes (``SAMPLE_RADIUS``). The grey scale
   is the long edge row whose six patches lie closest to one line in density
   space (spread off the line over spread along it below ``MAX_GREY_LINE``;
   0.011 to 0.014 on the chart frames, 0.37 to 0.46 for the opposite row).
   White is its densest patch on the negative; the six must fall in order.
5. The row next to the grey row holds blue, green, and red at the white end.
   Each must stand out from the grey scale most in its own channel; this
   also confirms the grey row and its direction.

Inputs are pixels only. The method has no film type, stock, or metadata.

The Rust core (``native/src/roll.rs``) runs the same steps when the native
library is present (2026-11-03); this module is the reference and the
fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .native_core import get_native_core


#: The longest side of the collected chart image, in pixels.
CHART_IMAGE_LONG_SIDE = 384
#: Local density spread (3 by 3, summed over channels) below which a pixel is
#: inside a uniform patch.
UNIFORM_SPREAD = 0.03
#: The fewest grid patches, of 24, that count as a chart.
MIN_PATCHES = 18
#: The largest spread off the line, over spread along it, for the grey row.
MAX_GREY_LINE = 0.05
#: A patch is sampled within this fraction of the grid spacing of its centre,
#: along each grid axis. The test charts are out of focus: measured on the
#: five chart frames (2026-10-30), density is flat to 0.30 of the spacing
#: (0.004 from the centre, the noise) and the blur into the chart's black
#: border starts at 0.32 (0.10 off at 0.38). User direction: crop in on the
#: squares so the blur does not enter the sample.
SAMPLE_RADIUS = 0.22
#: How far a region's centre may sit from a grid point, in grid spacings.
GRID_TOLERANCE = 0.22
METHOD = "colorchecker24"
PRIMARIES = ("blue", "green", "red")
CHANNEL = {"red": 0, "green": 1, "blue": 2}


@dataclass(frozen=True)
class ChartPatch:
    """One chart patch: its centre in chart-image pixels and its density."""

    center: Tuple[float, float]
    density: Tuple[float, float, float]

    def to_mapping(self) -> dict:
        return {"center": list(self.center), "density": list(self.density)}


@dataclass(frozen=True)
class ChartDetection:
    """Whether a frame shows a color test chart, where, and its targets.

    ``box`` is (left, top, right, bottom) as fractions of the chart image.
    ``grey`` runs from white to black. ``primaries`` maps red, green, and
    blue to their patches. ``axes`` holds the two grid steps in chart-image
    pixels, so a caller can draw each patch. ``sample_radius`` is the half
    size of the sampled square, in grid steps, so a caller draws what was
    sampled. Centres are in chart-image
    pixel coordinates, where pixel (0, 0) covers [0, 1) by [0, 1).
    """

    found: bool
    confidence: float
    box: Optional[Tuple[float, float, float, float]]
    method: str
    image_size: Tuple[int, int] = (0, 0)
    axes: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0))
    grey: Tuple[ChartPatch, ...] = ()
    primaries: Mapping[str, ChartPatch] = field(default_factory=dict)
    sample_radius: float = SAMPLE_RADIUS

    def to_mapping(self) -> dict:
        return {
            "found": self.found,
            "confidence": self.confidence,
            "box": None if self.box is None else list(self.box),
            "method": self.method,
            "image_size": list(self.image_size),
            "axes": [list(axis) for axis in self.axes],
            "grey": [patch.to_mapping() for patch in self.grey],
            "primaries": {name: patch.to_mapping() for name, patch in self.primaries.items()},
            "sample_radius": self.sample_radius,
        }


def chart_image(picture: np.ndarray) -> np.ndarray:
    """Reduce a 16-bit picture area by whole-block means for chart detection."""
    image = np.asarray(picture)[..., :3]
    if image.ndim != 3 or not image.size:
        raise ValueError("a chart image needs an H by W by 3 picture")
    block = chart_block(image.shape)
    height = image.shape[0] // block * block
    width = image.shape[1] // block * block
    if not height or not width:
        raise ValueError("the picture is smaller than one block")
    native = _native()
    if native is not None and image.dtype == np.uint16:
        return native.roll_chart_image(image, block)
    blocks = image[:height, :width].astype(np.float64).reshape(
        height // block, block, width // block, block, 3
    )
    return np.round(blocks.mean(axis=(1, 3))).astype(np.uint16)


def _native():
    native = get_native_core()
    return native if native is not None and native.analysis else None


def chart_block(shape: Sequence[int]) -> int:
    """The block size that ``chart_image`` uses for a picture of this shape."""
    return max(1, math.ceil(max(int(shape[0]), int(shape[1])) / CHART_IMAGE_LONG_SIDE))


def _box_mean(values: np.ndarray, radius: int) -> np.ndarray:
    size = 2 * radius + 1
    padded = np.pad(values, ((radius + 1, radius), (radius + 1, radius), (0, 0)), mode="edge")
    total = padded.cumsum(0).cumsum(1)
    return (total[size:, size:] - total[:-size, size:] - total[size:, :-size]
            + total[:-size, :-size]) / (size * size)


def _regions(mask: np.ndarray) -> List[np.ndarray]:
    """Four-connected regions of a mask, as arrays of (y, x)."""
    height, width = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
    regions = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        seen[y, x] = True
        stack, members = [(y, x)], []
        while stack:
            cy, cx = stack.pop()
            members.append((cy, cx))
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        regions.append(np.asarray(members))
    return regions


def _patch_regions(density: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Centres (x, y) and areas of the uniform, near-square regions."""
    mean = _box_mean(density, 1)
    spread = np.sqrt(np.maximum(_box_mean(density * density, 1) - mean * mean, 0.0).sum(axis=2))
    centres, areas = [], []
    for members in _regions(spread < UNIFORM_SPREAD):
        area = len(members)
        if area < 6:
            continue
        height = np.ptp(members[:, 0]) + 1
        width = np.ptp(members[:, 1]) + 1
        if min(height, width) / max(height, width) < 0.6 or area / (height * width) < 0.55:
            continue
        centres.append((members[:, 1].mean() + 0.5, members[:, 0].mean() + 0.5))
        areas.append(area)
    return np.asarray(centres, dtype=np.float64).reshape(-1, 2), np.asarray(areas, dtype=np.float64)


def _neighbour_pairs(centres, areas):
    """Pairs of similar regions at a plausible grid spacing: (angle mod 90, distance)."""
    side = np.sqrt(areas)
    pairs = []
    for index in range(len(centres)):
        offset = centres - centres[index]
        distance = np.hypot(offset[:, 0], offset[:, 1])
        ratio = np.maximum(areas / areas[index], areas[index] / areas)
        near = (ratio < 2.0) & (distance > 1.4 * side[index]) & (distance < 3.2 * side[index])
        for other in np.nonzero(near)[0]:
            angle = math.degrees(math.atan2(offset[other, 1], offset[other, 0])) % 90.0
            pairs.append((angle, distance[other]))
    return pairs


def _grid(centres, areas):
    """The grid step vectors that most region pairs agree on, or None."""
    pairs = _neighbour_pairs(centres, areas)
    if not pairs:
        return None
    votes: Dict[Tuple[int, int], int] = {}
    for angle, distance in pairs:
        key = (int(round(angle / 3.0)) % 30, int(round(distance / 0.5)))
        votes[key] = votes.get(key, 0) + 1

    def support(key):
        return sum(votes.get(((key[0] + da) % 30, key[1] + dd), 0)
                   for da in (-1, 0, 1) for dd in (-1, 0, 1))

    best = max(sorted(votes), key=support)
    reference = best[0] * 3.0
    angles, distances = [], []
    for angle, distance in pairs:
        bin_angle = int(round(angle / 3.0)) % 30
        if (min((bin_angle - best[0]) % 30, (best[0] - bin_angle) % 30) <= 1
                and abs(int(round(distance / 0.5)) - best[1]) <= 1):
            angles.append(reference + ((angle - reference + 45.0) % 90.0 - 45.0))
            distances.append(distance)
    theta = math.radians(float(np.median(angles)))
    pitch = float(np.median(distances))
    return (np.array([math.cos(theta), math.sin(theta)]) * pitch,
            np.array([-math.sin(theta), math.cos(theta)]) * pitch, pitch)


def _largest_group(centres, areas, step_u, step_v, pitch):
    """The seed region and its largest connected set of grid cells."""
    basis = np.linalg.inv(np.column_stack((step_u, step_v)))
    best = None
    for seed in range(len(centres)):
        coords = (centres - centres[seed]) @ basis.T
        rounded = np.round(coords)
        similar = np.maximum(areas / areas[seed], areas[seed] / areas) < 2.5
        on_grid = np.all(np.abs(coords - rounded) < GRID_TOLERANCE, axis=1) & similar
        cells = {(int(u), int(v)) for u, v in rounded[on_grid]}
        group, stack = {(0, 0)}, [(0, 0)]
        while stack:
            u, v = stack.pop()
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    cell = (u + du, v + dv)
                    if cell in cells and cell not in group:
                        group.add(cell)
                        stack.append(cell)
        if best is None or len(group) > len(best[1]):
            best = (seed, group)
    return centres[best[0]], best[1]


def _best_window(group):
    """The 6 by 4 or 4 by 6 window of grid cells that holds the most regions."""
    us = [cell[0] for cell in group]
    vs = [cell[1] for cell in group]
    best = None
    for columns, rows in ((6, 4), (4, 6)):
        for u0 in range(min(us) - columns + 1, max(us) + 1):
            for v0 in range(min(vs) - rows + 1, max(vs) + 1):
                count = sum((u0 + i, v0 + j) in group for i in range(columns) for j in range(rows))
                if best is None or count > best[0]:
                    best = (count, u0, v0, columns, rows)
    return best


def _sample(density, centre, step_u, step_v):
    """Median density of the pixels within ``SAMPLE_RADIUS`` grid steps of a centre."""
    height, width = density.shape[:2]
    reach = SAMPLE_RADIUS * (np.abs(step_u) + np.abs(step_v))
    x0, y0 = np.floor(centre - reach).astype(int)
    x1, y1 = np.ceil(centre + reach).astype(int)
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]
    offset = np.stack((xs + 0.5 - centre[0], ys + 0.5 - centre[1]), axis=-1)
    grid = offset @ np.linalg.inv(np.column_stack((step_u, step_v))).T
    inside = np.all(np.abs(grid) <= SAMPLE_RADIUS, axis=-1)
    if not inside.any():
        return None
    return np.median(density[y0:y1, x0:x1][inside], axis=0)


def _line_ratio(values: np.ndarray) -> float:
    """Spread off the best line through the points, over spread along it."""
    centred = values - values.mean(axis=0)
    singular = np.linalg.svd(centred, compute_uv=False)
    return float(np.sqrt((singular[1:] ** 2).sum()) / max(singular[0], 1e-9))


def _not_found(image_size) -> ChartDetection:
    return ChartDetection(found=False, confidence=0.0, box=None, method=METHOD, image_size=image_size)


def _from_native(values: np.ndarray, image_size) -> ChartDetection:
    """A detection from the native core's flat result."""
    if not values[0]:
        return _not_found(image_size)

    def patch(index: int) -> ChartPatch:
        row = values[10 + 5 * index:15 + 5 * index]
        return ChartPatch(center=(float(row[0]), float(row[1])),
                          density=(float(row[2]), float(row[3]), float(row[4])))

    return ChartDetection(
        found=True,
        confidence=float(values[1]),
        box=tuple(float(v) for v in values[2:6]),
        method=METHOD,
        image_size=image_size,
        axes=((float(values[6]), float(values[7])), (float(values[8]), float(values[9]))),
        grey=tuple(patch(index) for index in range(6)),
        primaries={name: patch(6 + index) for index, name in enumerate(("red", "green", "blue"))},
    )


def detect(image: np.ndarray) -> ChartDetection:
    """Look for a 24-patch color checker in a chart image."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("chart detection needs an H by W by 3 image")
    image_size = (int(image.shape[1]), int(image.shape[0]))
    native = _native()
    if native is not None and image.dtype == np.uint16:
        return _from_native(native.roll_chart_detect(image), image_size)
    return _detect_python(image, image_size)


def _detect_python(image: np.ndarray, image_size) -> ChartDetection:
    density = -np.log10(np.maximum(image[..., :3].astype(np.float64) / 65535.0, 1e-4))
    centres, areas = _patch_regions(density)
    if len(centres) < MIN_PATCHES:
        return _not_found(image_size)
    grid = _grid(centres, areas)
    if grid is None:
        return _not_found(image_size)
    step_u, step_v, pitch = grid
    origin, group = _largest_group(centres, areas, step_u, step_v, pitch)
    count, u0, v0, columns, rows = _best_window(group)
    if count < MIN_PATCHES:
        return _not_found(image_size)

    def centre(i, j):
        return origin + (u0 + i) * step_u + (v0 + j) * step_v

    patches = {}
    for i in range(columns):
        for j in range(rows):
            value = _sample(density, centre(i, j), step_u, step_v)
            if value is None:
                return _not_found(image_size)
            patches[(i, j)] = value
    if columns == 6:
        edges = {"first": ([(i, 0) for i in range(6)], (0, 1)),
                 "last": ([(i, rows - 1) for i in range(6)], (0, -1))}
    else:
        edges = {"first": ([(0, j) for j in range(6)], (1, 0)),
                 "last": ([(columns - 1, j) for j in range(6)], (-1, 0))}
    ratios = {name: _line_ratio(np.array([patches[c] for c in cells])) for name, (cells, _s) in edges.items()}
    name = min(ratios, key=ratios.get)
    cells, (di, dj) = edges[name]
    greys = [patches[c] for c in cells]
    if greys[0].mean() < greys[-1].mean():
        cells, greys = cells[::-1], greys[::-1]
    means = np.array([g.mean() for g in greys])
    if ratios[name] >= MAX_GREY_LINE or not np.all(np.diff(means) < 0):
        return _not_found(image_size)
    order = np.argsort(means)
    axis = np.array(greys)[order]
    primaries = {}
    for name, cell in zip(PRIMARIES, cells[:3]):
        target = (cell[0] + di, cell[1] + dj)
        value = patches[target]
        grey = np.array([np.interp(value.mean(), means[order], axis[:, k]) for k in range(3)])
        if int(np.argmax(value - grey)) != CHANNEL[name]:
            return _not_found(image_size)
        primaries[name] = ChartPatch(
            center=tuple(float(v) for v in centre(*target)),
            density=tuple(float(v) for v in value),
        )
    corners = np.array([centre(i, j) for i in (-0.5, columns - 0.5) for j in (-0.5, rows - 0.5)])
    left, top = corners.min(axis=0)
    right, bottom = corners.max(axis=0)
    width, height = image_size
    return ChartDetection(
        found=True,
        confidence=float(count / 24.0),
        box=(float(max(0.0, left / width)), float(max(0.0, top / height)),
             float(min(1.0, right / width)), float(min(1.0, bottom / height))),
        method=METHOD,
        image_size=image_size,
        axes=(tuple(float(v) for v in step_u), tuple(float(v) for v in step_v)),
        grey=tuple(ChartPatch(center=tuple(float(v) for v in centre(*c)),
                              density=tuple(float(v) for v in g)) for c, g in zip(cells, greys)),
        primaries={name: primaries[name] for name in ("red", "green", "blue")},
    )


__all__ = [
    "CHART_IMAGE_LONG_SIDE", "ChartDetection", "ChartPatch", "MIN_PATCHES", "SAMPLE_RADIUS",
    "chart_block", "chart_image", "detect",
]
