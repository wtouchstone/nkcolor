from __future__ import annotations

import numpy as np
import pytest

from nkcolor.image import (
    block_average,
    block_average_python,
    build_pyramid,
    evaluate_curve,
    evaluate_curve_python,
    rgb16_to_rgb8,
    rgb16_to_rgb8_python,
)
from nkcolor.native_core import get_native_core


def test_curve_has_the_saved_exact_float32_result():
    values = np.asarray(
        (-0.1, 0.0, 0.1, 0.2, 0.25, 0.5, 0.55, 0.75, 0.9, 1.0, 1.1),
        dtype=np.float32,
    )
    points = ((0.0, 0.0), (0.2, 0.05), (0.55, 0.8), (1.0, 1.0))
    expected_bits = np.asarray(
        (
            0,
            0,
            1013874771,
            1028443341,
            1037134741,
            1060877185,
            1061997773,
            1064180892,
            1065149241,
            1065353216,
            1065353216,
        ),
        dtype=np.uint32,
    )

    assert np.array_equal(evaluate_curve_python(values, points).view(np.uint32), expected_bits)
    assert np.array_equal(evaluate_curve(values, points).view(np.uint32), expected_bits)


@pytest.mark.parametrize("position", (0.125, 0.25, 0.5, 0.875))
def test_a_straight_added_curve_point_is_an_exact_noop(position):
    values = np.linspace(0.0, 1.0, 65_536, dtype=np.float32)
    points = ((0.0, 0.0), (position, position), (1.0, 1.0))

    assert np.array_equal(evaluate_curve_python(values, points), values)
    assert np.array_equal(evaluate_curve(values, points), values)


def test_block_average_has_the_saved_exact_pixels():
    image = np.arange(5 * 7 * 3, dtype=np.uint16).reshape(5, 7, 3)
    expected = np.asarray(
        (
            ((12, 13, 14), (18, 19, 20), (24, 25, 26)),
            ((54, 55, 56), (60, 61, 62), (66, 67, 68)),
        ),
        dtype=np.uint16,
    )

    assert np.array_equal(block_average_python(image, 3), expected)
    assert np.array_equal(block_average(image, 3), expected)


def test_image_pyramid_reduces_each_level_directly_from_the_source():
    image = np.arange(8 * 12 * 3, dtype=np.uint16).reshape(8, 12, 3)
    expected_small = block_average_python(image, 3)
    expected_medium = block_average_python(image, 6)

    pyramid = build_pyramid(image, {"small": 3, "medium": 6, "full": 20})

    assert np.array_equal(pyramid["small"], expected_small)
    assert np.array_equal(pyramid["medium"], expected_medium)
    assert pyramid["full"] is image


def test_public_image_primitives_match_the_saved_python_path():
    native = get_native_core()
    if native is None:
        pytest.skip("the native core library is not built")
    random = np.random.default_rng(20260917)
    values = random.uniform(-0.2, 1.2, size=(127, 131)).astype(np.float32)
    points = ((0.0, 0.0), (0.2, 0.08), (0.55, 0.7), (1.0, 1.0))
    image = random.integers(0, 65_536, size=(47, 59, 3), dtype=np.uint16)

    assert np.array_equal(
        evaluate_curve(values, points), evaluate_curve_python(values, points)
    )
    assert np.array_equal(block_average(image, 17), block_average_python(image, 17))
    assert np.array_equal(rgb16_to_rgb8(image), rgb16_to_rgb8_python(image))


def test_rgb16_to_rgb8_uses_the_saved_rounding_values():
    values = np.asarray((0, 128, 129, 256, 257, 65_407, 65_535), dtype=np.uint16)
    image = np.repeat(values.reshape(1, -1, 1), 3, axis=2)

    converted = rgb16_to_rgb8_python(image)

    assert converted[0, :, 0].tolist() == [0, 0, 1, 1, 1, 255, 255]


def test_rgb16_to_rgb8_keeps_exact_values_across_work_strips():
    random = np.random.default_rng(20260913)
    image = random.integers(0, 65_536, size=(1100, 1400, 3), dtype=np.uint16)
    expected = ((image.astype(np.uint32) + 128) // 257).astype(np.uint8)

    assert np.array_equal(rgb16_to_rgb8_python(image), expected)
