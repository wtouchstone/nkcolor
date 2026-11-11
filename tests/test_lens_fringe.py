"""Colour fringe correction measured from the picture (nkcolor.lens_fringe).

These tests run the Python reference. ``test_lens_fringe_native.py`` compares
the Rust core with it.
"""

import cv2
import numpy as np
import pytest

from nkcolor import lens_fringe as lf


@pytest.fixture(autouse=True)
def reference(monkeypatch):
    monkeypatch.setattr(lf, "_native", lambda: None)


def _scene(shape=(1200, 1800), seed=3):
    """A grey sky with thin dark lines and blobs, in linear light."""
    rng = np.random.default_rng(seed)
    h, w = shape
    base = np.full((h, w), 0.55, np.float32)
    for _ in range(260):
        x0, y0 = rng.integers(0, w), rng.integers(0, h)
        x1, y1 = x0 + rng.integers(-300, 300), y0 + rng.integers(-300, 300)
        cv2.line(base, (int(x0), int(y0)), (int(x1), int(y1)), 0.06, int(rng.integers(2, 5)), cv2.LINE_AA)
    for _ in range(60):
        cv2.circle(base, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(4, 14)), 0.08, -1,
                   cv2.LINE_AA)
    return base


def _picture(red, green, blue, grain=0.004, seed=5):
    rng = np.random.default_rng(seed)
    lin = np.stack([red * 0.9, green, blue * 1.1], axis=2)
    lin = lin + rng.normal(0, grain, lin.shape).astype(np.float32) * np.sqrt(np.maximum(lin, 1e-4))
    return lf.from_linear(lin)


def _scaled(channel, factor):
    h, w = channel.shape
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    m = np.float32([[factor, 0, cx - cx * factor], [0, factor, cy - cy * factor]])
    return cv2.warpAffine(channel, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def _fringe(image):
    """Mean colour off grey beside detail: |red/green - grey| + |blue/green - grey|."""
    lin = lf.to_linear(image)
    g = lin[..., 1]
    detail = np.abs(g - cv2.GaussianBlur(g, (0, 0), 3)) > 0.03
    detail = cv2.dilate(detail.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    r = np.abs(lin[..., 0] / 0.9 - g)[detail].mean()
    b = np.abs(lin[..., 2] / 1.1 - g)[detail].mean()
    return float(r + b)


def test_a_picture_with_matching_channels_is_left_alone():
    base = _scene()
    image = _picture(base, base, base)
    measured = lf.measure(image)
    assert np.median(measured.loss) < 0.05
    out = lf.apply(image, measured)
    change = np.abs(out.astype(np.int32) - image).mean() / 257.0
    assert change < 0.3


def test_a_soft_red_channel_is_measured_and_corrected():
    base = _scene()
    image = _picture(cv2.GaussianBlur(base, (0, 0), 1.6), base, base)
    measured = lf.measure(image)
    assert np.median(measured.loss[0][measured.counts > 0]) > 0.25
    assert np.median(measured.loss[1][measured.counts > 0]) < 0.08
    assert measured.blur[0] >= 1.0
    before, after = _fringe(image), _fringe(lf.apply(image, measured))
    assert after < 0.6 * before


def test_a_larger_red_image_is_measured_as_a_scale_about_the_centre():
    base = _scene()
    image = _picture(_scaled(base, 1.0006), base, base)  # red 600 ppm larger
    measured = lf.measure(image)
    assert measured.scale[0] == pytest.approx(1.0006, abs=1.5e-4)
    assert measured.scale[1] == pytest.approx(1.0, abs=1.0e-4)
    before, after = _fringe(image), _fringe(lf.apply(image, measured))
    assert after < before


def test_the_measurement_round_trips_and_rejects_other_data():
    base = _scene((600, 900))
    image = _picture(cv2.GaussianBlur(base, (0, 0), 1.2), base, base)
    measured = lf.measure(image)
    again = lf.FringeMeasurement.from_mapping(measured.to_mapping())
    assert again.scale == pytest.approx(measured.scale, abs=1e-6)
    assert np.allclose(again.loss, measured.loss, atol=1e-4)
    assert again.grey == pytest.approx(measured.grey, abs=1e-4)
    with pytest.raises(ValueError):
        lf.FringeMeasurement.from_mapping({"format": "something else"})


def test_a_reduced_copy_is_corrected_with_the_full_size_measurement():
    base = _scene()
    image = _picture(cv2.GaussianBlur(base, (0, 0), 1.6), base, base)
    measured = lf.measure(image)
    small = cv2.resize(image, (900, 600), interpolation=cv2.INTER_AREA)
    out = lf.apply(small, measured, px=0.5)
    assert out.shape == small.shape and out.dtype == np.uint16
    assert _fringe(out) <= _fringe(small)


def test_the_same_pixels_give_the_same_result():
    base = _scene((600, 900))
    image = _picture(cv2.GaussianBlur(base, (0, 0), 1.6), base, base)
    a, b = lf.correct(image), lf.correct(image.copy())
    assert np.array_equal(a, b)


def test_red_and_blue_with_the_same_fault_measure_the_same():
    """OpenCV multiplies its phase-correlation inputs by the window in place
    when the square needs no padding. The reference passed green's detail
    without a copy, so blue, measured after red, saw green windowed twice
    (found 2026-11-11 while porting to Rust). The interior squares here are
    270 pixels, a size OpenCV does not pad."""
    base = _scene((1308, 1800))
    larger = _scaled(base, 1.0006)
    rng = np.random.default_rng(7)
    shared = rng.normal(0, 0.004, base.shape).astype(np.float32)
    green = base * (1 + rng.normal(0, 0.004, base.shape).astype(np.float32))
    image = lf.from_linear(np.stack([larger * 0.9 * (1 + shared), green, larger * 1.1 * (1 + shared)], axis=2))
    measured = lf.measure(image)
    assert measured.scale[0] == pytest.approx(measured.scale[1], abs=2e-7)
