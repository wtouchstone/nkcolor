from __future__ import annotations

import numpy as np
import pytest

from nkcolor.image.pyramid import block_average, block_average_python, build_pyramid
from nkcolor.nikon.edit import cap_long_edge


@pytest.mark.parametrize(
    "shape,target",
    [
        ((37, 53, 3), 20),
        ((48, 64, 3), 16),
        ((61, 47, 3), 13),
        ((8, 10, 3), 100),
    ],
)
def test_python_reduction_is_pixel_stable(shape, target):
    image = np.random.default_rng(20260912 + shape[0]).integers(
        0, 65_536, size=shape, dtype=np.uint16
    )

    expected = block_average_python(image.copy(), target)
    actual = block_average_python(image, target)

    assert np.array_equal(actual, expected)


@pytest.mark.parametrize(
    "shape,target",
    [
        ((37, 53, 3), 20),
        ((48, 64, 3), 16),
        ((61, 47, 3), 13),
        ((8, 10, 3), 100),
    ],
)
def test_selected_reduction_backend_is_pixel_exact_with_the_reference(
    shape, target
):
    image = np.random.default_rng(20261012 + shape[0]).integers(
        0, 65_536, size=shape, dtype=np.uint16
    )

    expected = block_average_python(image, target)
    actual = block_average(image, target)

    assert np.array_equal(actual, expected)


def test_reduction_preserves_current_crop_and_round_rules():
    image = np.asarray(
        [
            [[0, 1, 2], [1, 2, 3], [600, 600, 600], [700, 700, 700], [65_535] * 3],
            [[2, 3, 4], [3, 4, 5], [800, 800, 800], [900, 900, 900], [65_535] * 3],
            [[1000] * 3, [1100] * 3, [1200] * 3, [1300] * 3, [65_535] * 3],
            [[1400] * 3, [1500] * 3, [1600] * 3, [1700] * 3, [65_535] * 3],
            [[65_535] * 3] * 5,
        ],
        dtype=np.uint16,
    )

    reduced = block_average_python(image, target=2)

    assert reduced.shape == (2, 2, 3)
    assert np.array_equal(
        reduced,
        np.asarray(
            [
                [[2, 2, 4], [750, 750, 750]],
                [[1250, 1250, 1250], [1450, 1450, 1450]],
            ],
            dtype=np.uint16,
        ),
    )


def test_no_reduction_returns_the_original_array():
    image = np.zeros((8, 10, 3), dtype=np.uint16)

    assert block_average_python(image, 100) is image
    assert block_average(image, 100) is image


def test_named_pyramid_matches_three_independent_existing_reductions():
    image = np.random.default_rng(20260915).integers(
        0, 65_536, size=(73, 101, 3), dtype=np.uint16
    )
    targets = {"thumbnail": 31, "editor": 59}

    pyramid = build_pyramid(image, targets)

    assert tuple(pyramid) == tuple(targets)
    for name, target in targets.items():
        assert np.array_equal(pyramid[name], block_average(image, target))


def test_cap_long_edge_reduces_only_when_larger_than_target():
    rgb = np.arange(60 * 100 * 3, dtype=np.uint16).reshape(60, 100, 3)
    assert cap_long_edge(rgb, None) is rgb
    assert cap_long_edge(rgb, 0) is rgb
    assert cap_long_edge(rgb, 100) is rgb
    assert cap_long_edge(rgb, 200) is rgb

    small_rgb = cap_long_edge(rgb, 50)
    assert max(small_rgb.shape[:2]) == 50
    assert small_rgb.shape == (30, 50, 3)
    assert small_rgb.dtype == np.uint16

    ir = np.arange(60 * 100, dtype=np.uint16).reshape(60, 100)
    small_ir = cap_long_edge(ir, 50)
    assert small_ir.shape == (30, 50)
    assert small_ir.dtype == np.uint16
