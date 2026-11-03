"""Multi-line banding measured from one scan's own pixels."""

import numpy as np
import pytest

from nkcolor import banding_frame as bf


def _scene(height=1200, width=2880, seed=3):
    """A smooth negative with a gradient, film grain and no 36-line structure."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    base = np.exp(np.log(400.0) + (np.log(50000.0) - np.log(400.0)) * (0.3 * x / width + 0.7 * y / height))
    grain = np.exp(rng.normal(0.0, 0.02, (height, width, 3)))
    return base[..., None] * grain * np.array([1.0, 0.8, 0.6])


def _banded(scene):
    """Each CCD row reads off by an amount that falls with the signal level."""
    lines = np.arange(scene.shape[1]) % 36
    row = lines // 12
    strength = np.array([0.012, -0.010, -0.002])[row]
    level = np.clip(scene, 1, None)
    factor = np.exp(strength[None, :, None] * (2000.0 / (level + 2000.0)) + 0.001 * (row[None, :, None] - 1))
    return np.clip(np.rint(scene * factor), 0, 65535).astype(np.uint16)


def _pattern_rms(image, truth):
    ratio = np.log(np.maximum(image.astype(np.float64), 1)) - np.log(np.maximum(truth, 1))
    profile = np.median(ratio, axis=0)  # one value per scan line, per colour
    lines = np.arange(image.shape[1]) % 36
    fold = np.stack([profile[lines == k].mean(axis=0) for k in range(36)])
    fold -= fold.mean(axis=0)
    return float(np.sqrt((fold ** 2).mean()))


def test_measure_and_apply_remove_a_level_dependent_line_pattern():
    scene = _scene()
    banded = _banded(scene)
    before = _pattern_rms(banded, scene)
    measured = bf.measure(banded)
    corrected = bf.apply(banded, measured)
    after = _pattern_rms(corrected, scene)

    assert before > 0.002
    assert after < before / 5
    assert corrected.dtype == np.uint16 and corrected.shape == banded.shape


def test_a_scan_without_a_pattern_is_left_nearly_unchanged():
    scene = np.clip(np.rint(_scene()), 0, 65535).astype(np.uint16)
    corrected = bf.correct(scene)
    change = np.abs(np.log(np.maximum(corrected, 1.0)) - np.log(np.maximum(scene, 1.0)))
    assert float(np.median(change)) < 0.001


def test_infrared_and_clipped_samples_are_kept_and_the_record_round_trips():
    banded = _banded(_scene())
    with_ir = np.concatenate([banded, np.full(banded.shape[:2] + (1,), 777, np.uint16)], axis=2)
    with_ir[5, 7, :3] = 65000
    measured = bf.measure(with_ir)
    corrected = bf.apply(with_ir, measured)
    assert np.all(corrected[..., 3] == 777)
    assert list(corrected[5, 7, :3]) == [65000, 65000, 65000]

    again = bf.FrameBanding.from_mapping(measured.to_mapping())
    assert again.shape == measured.shape
    assert np.allclose(again.table, measured.table, atol=1e-6)
    assert np.array_equal(again.counts, measured.counts)
    assert measured.summary()["levels"]


def test_a_measurement_does_not_fit_a_scan_of_another_size():
    measured = bf.measure(_banded(_scene()))
    with pytest.raises(ValueError):
        bf.apply(_banded(_scene(height=1000)), measured)
