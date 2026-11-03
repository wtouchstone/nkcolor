"""The Rust roll analysis and banding match the Python reference (2026-11-03).

User: port roll analysis to Rust. Each Rust function is compared with the
Python module it replaces, on the same input. Banding, the chart detector and
the light split must agree to the last bit. The grey-scale search smooths
with a sum that NumPy hands to the platform's BLAS, so it must agree to
1e-12 and pick the same points.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nkcolor import banding_frame, roll_chart, roll_grey, roll_light
from nkcolor.native_core import get_native_core


@pytest.fixture(scope="module")
def native():
    result = get_native_core()
    if result is None or not result.analysis:
        pytest.skip("the native core library with roll analysis is not built")
    return result


def _python(monkeypatch, *modules):
    for module in modules:
        monkeypatch.setattr(module, "_native", lambda: None)


def _banded_scan(seed=3, height=600, width=1440, channels=3):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    scene = 2000 + 30000 * (0.3 * x / width + 0.7 * y / height)
    pattern = 1 + 0.01 * np.sin(2 * np.pi * (x % 36) / 36)[..., None] * np.array([1.0, 0.6, 0.3])
    image = scene[..., None] * pattern * rng.normal(1, 0.004, (height, width, 3))
    if channels == 4:
        image = np.concatenate([image, np.full((height, width, 1), 1234.0)], axis=2)
    return np.clip(np.rint(image), 0, 65535).astype(np.uint16)


@pytest.mark.parametrize("channels", [3, 4])
def test_banding_matches_python_to_the_bit(channels, native, monkeypatch):
    image = _banded_scan(channels=channels)
    view = image[..., :3] if channels == 4 else image
    measured = banding_frame.measure(view)
    corrected = banding_frame.apply(view, measured)
    _python(monkeypatch, banding_frame)
    reference = banding_frame.measure(view)
    assert np.array_equal(measured.table, reference.table)
    assert np.array_equal(measured.counts, reference.counts)
    assert np.array_equal(corrected, banding_frame.apply(view, reference))
    assert measured.counts.any()


def test_banding_corrects_in_place(native):
    image = _banded_scan()
    measured = banding_frame.measure(image)
    expected = banding_frame.apply(image, measured)
    banding_frame.apply(image, measured, out=image)
    assert np.array_equal(image, expected)


FIXTURE = Path(__file__).with_name("fixtures-colorchecker-chart-image.npz")


def test_chart_image_and_detection_match_python(native, monkeypatch):
    rng = np.random.default_rng(4)
    picture = rng.integers(0, 65536, (700, 1000, 3), dtype=np.uint16)
    with np.load(FIXTURE) as saved:
        images = [saved["chart"], saved["scene"]]
    images += [np.ascontiguousarray(np.rot90(images[0], turn)) for turn in (1, 2, 3)]
    native_image = roll_chart.chart_image(picture)
    found = [roll_chart.detect(image).to_mapping() for image in images]
    _python(monkeypatch, roll_chart)
    assert np.array_equal(native_image, roll_chart.chart_image(picture))
    assert found == [roll_chart.detect(image).to_mapping() for image in images]
    assert [value["found"] for value in found] == [True, False, True, True, True]


def _light_frame(rng, red_shift, blue_shift, count=20000):
    green = rng.uniform(0.0, 1.4, count)
    red = 0.7 * green + red_shift + rng.normal(0, 0.03, count)
    blue = green + blue_shift + rng.normal(0, 0.03, count)
    return np.column_stack((red, green, blue))


def test_light_detection_matches_python(native, monkeypatch):
    rng = np.random.default_rng(11)
    frames = [_light_frame(rng, 0.0, 0.0) for _ in range(5)]
    frames += [_light_frame(rng, 0.12, -0.15) for _ in range(3)]
    found = roll_light.detect(frames)
    _python(monkeypatch, roll_light)
    assert found == roll_light.detect(frames)
    assert found.tungsten == (False,) * 5 + (True,) * 3


def _grey_frame(rng, count=40000):
    green = rng.uniform(0.0, 1.2, count)
    red = 0.9 * green + 0.05 * green ** 2 + rng.normal(0, 0.03, count)
    blue = 1.2 * green - 0.1 * green ** 2 + rng.normal(0, 0.03, count)
    return np.column_stack((red, green, blue))


def test_grey_scale_matches_python(native, monkeypatch):
    rng = np.random.default_rng(7)
    frames = [_grey_frame(rng) for _ in range(4)]
    rendered = [rng.integers(0, 65536, (len(f), 3), dtype=np.uint16) for f in frames]
    weights = [roll_grey.neutral_weights_codes(r) for r in rendered]
    scale = roll_grey.grey_scale(frames, weights=weights)
    _python(monkeypatch, roll_grey)
    for found, r in zip(weights, rendered):
        assert np.array_equal(found, roll_grey.neutral_weights_codes(r))
    reference = roll_grey.grey_scale(frames, weights=weights)
    assert len(scale.green) == len(reference.green) and scale.frame_count == reference.frame_count
    for name in ("green", "red", "blue", "share"):
        assert np.allclose(getattr(scale, name), getattr(reference, name), rtol=0, atol=1e-12)


def test_grey_scale_refuses_what_python_refuses(native):
    with pytest.raises(ValueError, match="no picture pixels"):
        roll_grey.grey_scale([np.zeros((0, 3))])
    with pytest.raises(ValueError, match="one weight per pixel"):
        roll_grey.grey_scale([np.ones((4, 3))], weights=[np.ones(3)])
