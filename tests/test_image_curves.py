from __future__ import annotations

import numpy as np
import pytest

from nkcolor.image.curves import (
    _evaluate_curve_python,
    evaluate_curve,
    evaluate_curve_exact,
    evaluate_curve_python,
    identity_curve,
    is_identity_curve,
    normalize_curve,
)
from nkcolor.native_core import get_native_core


def test_identity_curve_values_match_the_existing_editor():
    from nkcolor.nikon.edit import identity_curve as old_identity_curve

    assert identity_curve() == old_identity_curve()


def test_normal_curve_validation_matches_the_existing_editor():
    points = ((0, 0), (0.2, 0.1), (0.4, 0.6), (1, 1))

    assert normalize_curve(points) == (
        (0.0, 0.0),
        (0.2, 0.1),
        (0.4, 0.6),
        (1.0, 1.0),
    )


@pytest.mark.parametrize(
    "points, message",
    [
        (((0, 0),), "a curve needs at least two points"),
        (((0, 0), (0.5, float("nan")), (1, 1)), "curve points must be finite"),
        (((0, 0), (0.5, 1.1), (1, 1)), "curve points must be between 0 and 1"),
        (((0, 0), (0.5, 0.2), (0.4, 1)), "curve input positions must increase"),
        (((0, 0), (0.5, 0.8), (1, 0.7)), "curve output values must not decrease"),
    ],
)
def test_normal_curve_validation_preserves_current_rejections(points, message):
    with pytest.raises(ValueError, match=message):
        normalize_curve(points)


def test_python_curve_evaluation_is_stable():
    values = np.linspace(-0.1, 1.1, 1003, dtype=np.float32).reshape(17, 59)
    points = ((0.0, 0.0), (0.18, 0.05), (0.47, 0.7), (1.0, 1.0))

    first = evaluate_curve_python(values, points)
    second = evaluate_curve_python(values.copy(), points)

    assert np.array_equal(first, second)


def test_selected_curve_backend_matches_the_exact_public_backend():
    values = np.linspace(-0.1, 1.1, 1003, dtype=np.float32).reshape(17, 59)
    points = ((0.0, 0.0), (0.18, 0.05), (0.47, 0.7), (1.0, 1.0))

    expected = evaluate_curve_exact(values, points)
    actual = evaluate_curve(values, points)

    assert np.array_equal(actual, expected)


def test_a_straight_added_normal_point_is_an_exact_noop():
    values = np.random.default_rng(20260912).random((37, 41, 3), dtype=np.float32)
    points = ((0.0, 0.0), (0.37, 0.37), (0.8, 0.8), (1.0, 1.0))

    actual = evaluate_curve(values, points)

    assert is_identity_curve(normalize_curve(points))
    assert actual is values
    assert np.array_equal(actual, values)


def test_exact_evaluator_preserves_legacy_identity_curve_rounding():
    values = np.random.default_rng(20260912).random((37, 41, 3), dtype=np.float32)
    points = ((0.0, 0.0), (0.37, 0.37), (0.8, 0.8), (1.0, 1.0))

    native = get_native_core()
    # The Python reference of the exact path also evaluates an identity curve
    expected = (
        native.curve_f32(values, points)
        if native is not None
        else _evaluate_curve_python(values, points)
    )
    actual = evaluate_curve_exact(values, points)

    assert np.array_equal(actual, expected)
