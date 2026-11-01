"""Color test chart detection (user direction, 2026-10-30).

The fixture holds two crops of collected chart images: an X-Rite
ColorChecker Passport on Vision3 250D (frame 018 of the chart roll) and a
scene without a chart (Amsterdam roll).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nkcolor.roll_chart import CHART_IMAGE_LONG_SIDE, chart_block, chart_image, detect


FIXTURE = Path(__file__).with_name("fixtures-colorchecker-chart-image.npz")


def _fixture(name):
    with np.load(FIXTURE) as saved:
        return saved[name]


def test_the_chart_image_keeps_the_layout_within_the_size_limit():
    picture = np.zeros((600, 900, 3), np.uint16)
    picture[:300, :450] = 40000
    image = chart_image(picture)
    assert image.dtype == np.uint16 and image.shape == (200, 300, 3)
    assert chart_block(picture.shape) == 3
    assert max(image.shape[:2]) <= CHART_IMAGE_LONG_SIDE
    assert image[0, 0].tolist() == [40000] * 3 and image[-1, -1].tolist() == [0] * 3
    assert chart_image(np.ones((100, 150, 3), np.uint16)).shape == (100, 150, 3)
    with pytest.raises(ValueError):
        chart_image(np.ones((10, 10), np.uint16))


def _targets(detection):
    return {
        "grey": [tuple(np.round(p.center).astype(int)) for p in detection.grey],
        **{name: tuple(np.round(p.center).astype(int)) for name, p in detection.primaries.items()},
    }


def test_the_checker_gives_its_grey_scale_and_primaries():
    detection = detect(_fixture("chart"))
    assert detection.found and detection.confidence == 1.0 and detection.method == "colorchecker24"
    # The grey scale runs white to black: densest to thinnest on the negative.
    greens = [p.density[1] for p in detection.grey]
    assert len(greens) == 6 and greens == sorted(greens, reverse=True)
    targets = _targets(detection)
    # In this crop the grey scale is one column, white at the top; blue,
    # green, and red sit in the next column, beside the three lightest greys.
    columns = {x for x, _y in targets["grey"]}
    assert max(columns) - min(columns) <= 2
    for name, grey in zip(("blue", "green", "red"), targets["grey"][:3]):
        x, y = targets[name]
        assert abs(y - grey[1]) <= 2 and 6 <= x - grey[0] <= 14
    # Each primary stands out most in its own channel against the greys.
    assert detection.primaries["red"].density[0] - detection.primaries["red"].density[1] > \
        detection.grey[2].density[0] - detection.grey[2].density[1]
    mapping = detection.to_mapping()
    assert mapping["image_size"] == [95, 100] and len(mapping["grey"]) == 6
    assert set(mapping["primaries"]) == {"red", "green", "blue"}


@pytest.mark.parametrize("turn", [1, 2, 3])
@pytest.mark.parametrize("mirror", [False, True])
def test_the_checker_is_found_in_any_quarter_turn_or_mirror(turn, mirror):
    image = np.rot90(_fixture("chart"), turn)
    if mirror:
        image = image[:, ::-1]
    detection = detect(np.ascontiguousarray(image))
    assert detection.found
    reference = detect(_fixture("chart"))
    # The same patches are found: compare their densities.
    for found, expected in zip(detection.grey, reference.grey):
        assert np.allclose(found.density, expected.density, atol=0.02)
    for name in ("red", "green", "blue"):
        assert np.allclose(detection.primaries[name].density, reference.primaries[name].density, atol=0.02)


def test_a_scene_without_a_chart_has_none():
    detection = detect(_fixture("scene"))
    assert detection.to_mapping()["found"] is False
    assert detect(np.full((60, 80, 3), 30000, np.uint16)).found is False
    rng = np.random.default_rng(1)
    assert detect(rng.integers(1000, 60000, (80, 120, 3)).astype(np.uint16)).found is False


def test_a_patch_is_sampled_inside_its_blurred_edge_along_the_grid_axes():
    # User report (2026-10-30): the charts are out of focus, so the edge of a
    # patch blends into the black border. The sample stays inside the flat
    # centre, along the tilted grid, and the detection says how big it is.
    from nkcolor import roll_chart

    angle = np.radians(20.0)
    step_u = np.array([np.cos(angle), np.sin(angle)]) * 20.0
    step_v = np.array([-np.sin(angle), np.cos(angle)]) * 20.0
    centre = np.array([30.0, 30.0])
    ys, xs = np.mgrid[0:60, 0:60]
    offset = np.stack((xs + 0.5 - centre[0], ys + 0.5 - centre[1]), axis=-1)
    grid = offset @ np.linalg.inv(np.column_stack((step_u, step_v))).T
    reach = np.abs(grid).max(axis=-1)
    density = np.where(reach <= 0.30, 0.8, 2.0)[..., None] * np.ones(3)

    value = roll_chart._sample(density, centre, step_u, step_v)

    assert np.allclose(value, 0.8)
    assert roll_chart.SAMPLE_RADIUS < 0.30
    detection = detect(_fixture("chart"))
    assert detection.to_mapping()["sample_radius"] == roll_chart.SAMPLE_RADIUS
