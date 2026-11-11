"""The Rust colour fringe correction matches the Python reference (2026-11-11).

User: all production code is Rust; test the Rust code against the Python
reference, and report how close it gets when it cannot match to the bit.
The two use the same steps in the same precision but sum some float32 values
in another order, so a mask pixel near its threshold can fall the other way.
Stated agreement on these pictures: the same areas measured, detail counts
within 0.1%, scale within 1 ppm, loss within 0.01, the same blur, and the
corrected pictures within 1/255 for all but 1 pixel in 10,000. On the six
full-size frames of 2026-11-11 the scale agreed within 0.001 ppm and the
output within 32 of 65535.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from nkcolor import lens_fringe as lf
from nkcolor.native_core import get_native_core

from test_lens_fringe import _picture, _scaled, _scene


@pytest.fixture(scope="module")
def native():
    result = get_native_core(lf.STEP)
    if result is None or not getattr(result, "fringe", False):
        pytest.skip("the native core library with the colour fringe correction is not built")
    return result


def _reference_apply(image, measurement, px=1.0):
    native = lf._native
    lf._native = lambda: None
    try:
        return lf.apply(image, measurement, px)
    finally:
        lf._native = native


def _assert_close_measurements(native_result, reference):
    have = native_result.counts >= lf.LEAST_PIXELS
    assert np.array_equal(have, reference.counts >= lf.LEAST_PIXELS)
    assert np.all(np.abs(native_result.counts - reference.counts) <= 1e-3 * np.maximum(reference.counts, 1))
    assert native_result.scale == pytest.approx(reference.scale, abs=1e-6)
    assert np.abs(native_result.loss - reference.loss).max() < 0.01
    assert native_result.blur == reference.blur
    assert native_result.grey == pytest.approx(reference.grey, abs=1e-6)
    assert native_result.shape == reference.shape


def _assert_close_pictures(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == np.uint16
    difference = np.abs(a.astype(np.int32) - b.astype(np.int32))
    assert (difference > 257).mean() < 1e-4
    assert difference.max() < 10 * 257


@pytest.fixture(scope="module")
def pictures():
    base = _scene()
    return {
        "matching": _picture(base, base, base),
        "soft red": _picture(cv2.GaussianBlur(base, (0, 0), 1.6), base, base),
        "larger red": _picture(_scaled(base, 1.0006), base, base),
    }


@pytest.mark.parametrize("name", ["matching", "soft red", "larger red"])
def test_the_measurement_matches_the_reference(name, pictures, native):
    image = pictures[name]
    _assert_close_measurements(lf.measure(image), lf._measure_python(image, 1.0))


@pytest.mark.parametrize("name", ["soft red", "larger red"])
def test_the_correction_matches_the_reference(name, pictures, native):
    image = pictures[name]
    measured = lf._measure_python(image, 1.0)
    _assert_close_pictures(lf.apply(image, measured), _reference_apply(image, measured))


def test_a_reduced_copy_matches_the_reference(pictures, native):
    image = pictures["soft red"]
    measured = lf._measure_python(image, 1.0)
    small = cv2.resize(image, (900, 600), interpolation=cv2.INTER_AREA)
    _assert_close_pictures(lf.apply(small, measured, 0.5), _reference_apply(small, measured, 0.5))


def test_a_fourth_channel_and_a_strided_view_are_kept(pictures, native):
    image = pictures["soft red"]
    measured = lf.measure(image)
    four = np.concatenate([image, np.full(image.shape[:2] + (1,), 1234, np.uint16)], axis=2)
    out = lf.apply(four, measured)
    assert out.shape == four.shape and np.all(out[..., 3] == 1234)
    assert np.array_equal(out[..., :3], lf.apply(image, measured))
    view = four[..., :3]
    assert not view.flags.c_contiguous
    assert np.array_equal(lf.apply(view, measured), lf.apply(image, measured))
    again = lf.measure(view)
    assert again.scale == measured.scale and np.array_equal(again.loss, measured.loss)


def test_the_native_code_gives_the_same_result_every_time(pictures, native):
    image = pictures["soft red"]
    a = lf.measure(image)
    b = lf.measure(image.copy())
    assert a.scale == b.scale and np.array_equal(a.loss, b.loss) and np.array_equal(a.counts, b.counts)
    assert np.array_equal(lf.apply(image, a), lf.apply(image.copy(), b))


def test_the_native_measurement_round_trips(pictures, native):
    measured = lf.measure(pictures["soft red"])
    again = lf.FringeMeasurement.from_mapping(measured.to_mapping())
    assert again.scale == pytest.approx(measured.scale, abs=1e-6)
    assert np.allclose(again.loss, measured.loss, atol=1e-4)
