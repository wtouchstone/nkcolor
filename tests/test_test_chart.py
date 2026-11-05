"""Hand-marked test chart patches (user direction, 2026-10-30).

The user clicks the chart's 4 corners; a perspective map crops and
straightens the chart into a large view, where the patches are marked.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from nkcolor.test_chart import (
    MARGIN, corner_map, corners_around, move_rect, order_corners, patch_mean, view_size, warp_view,
)


W, H = 300, 200


def _map(matrix, x, y):
    u, v, w = matrix @ [x, y, 1.0]
    return u / w, v / w


# A chart seen at an angle: its edges converge
QUAD = [(0.30, 0.30), (0.70, 0.32), (0.72, 0.66), (0.28, 0.70)]


def test_the_corners_go_to_the_view_corners_in_any_click_order():
    for order in ([0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0]):
        matrix = corner_map([QUAD[i] for i in order])
        mapped = [_map(matrix, *point) for point in QUAD]
        low, high = MARGIN, 1 - MARGIN
        assert np.allclose(mapped, [(low, low), (high, low), (high, high), (low, high)], atol=1e-9)
    assert np.allclose(order_corners([QUAD[i] for i in (2, 0, 3, 1)]), QUAD)


def test_corners_that_do_not_outline_a_chart_are_refused():
    with pytest.raises(ValueError):
        corner_map(QUAD[:3])
    with pytest.raises(ValueError):
        corner_map([(0.1, 0.1), (0.5, 0.1), (0.9, 0.1), (0.5, 0.5)])  # three in a line
    with pytest.raises(ValueError):
        corner_map([(0.1, 0.1), (0.1, 0.1), (0.9, 0.9), (0.1, 0.9)])  # two the same


def test_the_view_keeps_the_chart_proportions_and_is_large():
    # A 60 by 90 pixel chart, upright
    corners = [(0.4, 0.3), (0.6, 0.3), (0.6, 0.75), (0.4, 0.75)]
    width, height = view_size(corners, W, H)
    assert max(width, height) == 1200
    assert width / height == pytest.approx(60 / 90, abs=0.01)
    # A large chart keeps its own pixels (with the margin) up to the most
    assert max(view_size(corners, W * 20, H * 20)) == round(1800 / (1 - 2 * MARGIN))
    assert max(view_size(corners, W * 40, H * 40)) == 2400


def test_the_view_draws_the_chart_straight():
    # A rotated square patch of one value on a background of another
    image = np.full((H, W, 3), 1000, np.uint16)
    angle = math.radians(12)
    cx, cy, half = 150, 100, 40
    ys, xs = np.mgrid[0:H, 0:W] + 0.5
    u = (xs - cx) * math.cos(angle) + (ys - cy) * math.sin(angle)
    v = -(xs - cx) * math.sin(angle) + (ys - cy) * math.cos(angle)
    image[(np.abs(u) <= half) & (np.abs(v) <= half)] = (30000, 20000, 10000)
    c, s = math.cos(angle), math.sin(angle)
    corners = [((cx + half * (a * c - b * s)) / W, (cy + half * (a * s + b * c)) / H)
               for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    matrix = corner_map(corners)
    size = view_size(corners, W, H)
    view = warp_view(image, matrix, size)
    assert view.shape == (size[1], size[0], 3) and view.dtype == np.uint16
    inner = int(size[0] * (MARGIN + 0.02)), int(size[0] * (1 - MARGIN - 0.02))
    assert np.allclose(view[inner[0]:inner[1], inner[0]:inner[1]], (30000, 20000, 10000), atol=1)
    assert np.allclose(view[:int(size[1] * MARGIN * 0.5)], 1000, atol=1)
    # A rectangle on the view averages the scan pixels inside it
    mean, count = patch_mean(image, matrix, (0.2, 0.2, 0.8, 0.8))
    assert np.allclose(mean, (30000, 20000, 10000)) and count > 1500
    mean, _count = patch_mean(image, matrix, (0.0, 0.0, 0.03, 0.03))
    assert np.allclose(mean, 1000)
    with pytest.raises(ValueError):
        patch_mean(image, np.eye(3), (2.0, 2.0, 3.0, 3.0))


def test_old_guide_marks_move_onto_corners_over_the_same_pixels():
    """Marks saved before the corner tool keep reading the same scan pixels."""
    image = (np.arange(H * W * 3, dtype=np.uint32).reshape(H, W, 3) % 60000).astype(np.uint16)
    old = np.array([[0.98, -0.02, 0.02], [-0.01, 0.98, 0.015], [0.0, 0.0, 1.0]])  # a shear from guides
    rects = [[0.30, 0.32, 0.31, 0.34], [0.30, 0.36, 0.31, 0.38], [0.33, 0.32, 0.34, 0.34]]
    corners = corners_around(rects, old)
    new = corner_map(corners)
    for rect in rects:
        moved = move_rect(rect, old, new)
        before, count_before = patch_mean(image, old, rect)
        after, count_after = patch_mean(image, new, moved)
        assert count_after == count_before and np.allclose(after, before)
        # The moved rectangle is the same box, only larger
        assert moved[2] - moved[0] > (rect[2] - rect[0]) * 5


def _synthetic_chart(rng, noise=60.0):
    """A 4 by 6 chart on a dark surround: 6 greys whose densities bend at
    both ends, 18 coloured patches, black gaps; then grain."""
    height, width = 400, 600
    image = np.full((height, width, 3), 60000.0)
    left, top, pitch = 90, 60, 70
    green = np.linspace(0.55, 1.45, 6)
    greys = np.column_stack([0.82 * green - 0.02 * (green - 1.0) ** 2 * 4, green, 0.95 * green + 0.06])
    colours = rng.uniform(0.3, 1.5, (18, 3))
    colours[:, 0] += 0.4  # well off the grey line
    densities = list(greys) + list(colours)
    image[top - 10:top + 4 * pitch + 10, left - 10:left + 6 * pitch + 10] = 65535 * 10 ** -1.9
    for index, value in enumerate(densities):
        row, column = (3, index) if index < 6 else divmod(index - 6, 6)
        y, x = top + row * pitch, left + column * pitch
        image[y + 6:y + pitch - 6, x + 6:x + pitch - 6] = 65535 * 10 ** -np.asarray(value)
    image += rng.normal(0, noise, image.shape)
    corners = [[(left - 10) / width, (top - 10) / height], [(left + 6 * pitch + 10) / width, (top - 10) / height],
               [(left + 6 * pitch + 10) / width, (top + 4 * pitch + 10) / height],
               [(left - 10) / width, (top + 4 * pitch + 10) / height]]
    return np.clip(np.round(image), 0, 65535).astype(np.uint16), corners, greys


def test_the_patches_and_greys_are_found_from_histograms():
    """User direction (2026-11-03): find the patches from the histogram, no
    boxes. All 24 patches; the 6 greys, thin to dense, at their densities."""
    from nkcolor.test_chart import find_patches

    image, corners, greys = _synthetic_chart(np.random.default_rng(3))
    patches = find_patches(image, corners)
    assert len(patches) == 24
    found = [p for p in patches if p["kind"] == "grey"]
    assert len(found) == 6 and patches[:6] == found
    density = -np.log10(np.array([p["code"] for p in found]) / 65535.0)
    assert np.allclose(density, greys, atol=0.01)
    assert all(p["pixels"] > 100 for p in patches)


def test_a_patch_colour_is_its_histogram_peak_over_the_chart():
    """User direction (2026-11-04): "we shouldn't be determining test chart
    color geometrically but via statistics". A rectangle only picks the peak:
    a tiny one in a grey patch gives the whole peak's colour and pixel count."""
    from nkcolor.test_chart import find_patches, patch_colour

    image, corners, greys = _synthetic_chart(np.random.default_rng(5))
    first = find_patches(image, corners)[0]
    x0, y0, x1, y1 = first["rect"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    code, pixels = patch_colour(image, corners, (cx - 0.012, cy - 0.012, cx + 0.012, cy + 0.012))
    assert np.allclose(-np.log10(code / 65535.0), greys[0], atol=0.01)
    assert pixels == first["pixels"] and pixels > 100


XA = Path(__file__).resolve().parents[2] / "images/nikon-capture/ls50/250d test charts xa"


@pytest.mark.skipif(not XA.exists(), reason="the XA chart roll is not present")
def test_the_xa_chart_greys_match_the_hand_marked_greys(tmp_path):
    """Frame 018 of the XA 250D chart roll; the corners are the chart's, and
    the grey densities are the user's hand-marked patches (2026-10-30)."""
    from nkcolor.nikon.edit import NikonEditSession
    from nkcolor.test_chart import find_patches

    path = XA / "Olympus XA Vision3 250D Lake Valhalla (018).tiff"
    editor = NikonEditSession(path, cache_root=tmp_path, preview_qualities=(), verify=False)
    corners = [[0.3371, 0.153], [0.3357, 0.4516], [0.4716, 0.4531], [0.473, 0.1545]]
    patches = find_patches(np.asarray(editor.sources["editor"])[..., :3], corners)
    marked = [[0.598, 0.693, 0.633], [0.769, 0.922, 0.867], [0.907, 1.115, 1.052],
              [1.014, 1.268, 1.218], [1.092, 1.363, 1.321], [1.151, 1.428, 1.388]]
    found = -np.log10(np.array([p["code"] for p in patches if p["kind"] == "grey"]) / 65535.0)
    assert len(patches) == 24
    assert np.allclose(found, marked, atol=0.01)
