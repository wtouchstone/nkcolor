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


def _growing(scene):
    """As _banded, but the pattern grows 4 times from the left edge to the
    right edge and falls from the top edge (North Cascades frame 005,
    2026-11-21)."""
    height, width = scene.shape[:2]
    lines = np.arange(width) % 36
    row = lines // 12
    strength = np.array([0.012, -0.010, -0.002])[row]
    across = 0.5 + 1.5 * np.arange(width) / (width - 1)
    down = 1.0 + 1.0 * np.exp(-np.arange(height) / (0.15 * height))
    size = down[:, None] * (strength * across)[None, :]
    return np.clip(np.rint(scene * np.exp(size)[..., None]), 0, 65535).astype(np.uint16)


def _corner_rms(image, truth, rows, columns):
    return _pattern_rms(image[rows, columns], truth[rows, columns])


def test_a_pattern_that_grows_left_to_right_is_removed_at_the_right_edge():
    """Defect, 2026-11-21: one value per quarter of the height left the top
    right corner of North Cascades frame 005 banded."""
    scene = _scene(height=2240, width=5976)
    banded = _growing(scene)
    measured = bf.measure(banded)
    corrected = bf.apply(banded, measured)
    corner = (slice(0, 560), slice(5976 - 744, 5976))
    before = _corner_rms(banded, scene, *corner)
    after = _corner_rms(corrected, scene, *corner)
    assert measured.table.shape[1:3] == bf.grid_size(2240, 5976) == (4, 8)
    assert before > 0.01
    assert after < before / 8
    one_column = bf.apply(banded, bf.measure(banded, segments=1))
    # 2.7 times better here; the corner cell holds few levels of this
    # synthetic gradient, and the rest come from the whole-width quarter.
    assert after < _corner_rms(one_column, scene, *corner) / 2


def test_a_cell_without_samples_takes_its_quarter_of_the_height():
    scene = _scene(height=1120, width=2976)
    banded = _banded(scene)
    banded[:560, 1488:] = 65535  # clipped: no samples in the top right cells
    measured = bf.measure(banded)
    quarters = bf.measure(banded, bands=bf.COARSE_BANDS, segments=1)
    assert measured.table.shape[1:3] == (2, 4)
    assert not measured.counts[:, 0, 2:].any()
    # The top band's centre is row 280: the second quarter.
    assert np.array_equal(measured.table[:, 0, 3], quarters.table[:, 1, 0])


def test_a_level_a_cell_did_not_measure_takes_its_quarter_of_the_height():
    """Defect, 2026-11-21: 500T Canon Beach roll 2 frame 014. A cell that
    measured only bright levels gave its dark pixels its nearest measured
    level (0.3%); the pattern there is about 5% at dark levels. The quarter
    measured them."""
    banded = _banded(_scene(height=2240, width=2976))
    measured = bf.measure(banded)
    quarters = bf.measure(banded, bands=bf.COARSE_BANDS, segments=1)
    bands, segments = measured.table.shape[1:3]
    checked = 0
    for c in range(3):
        for b in range(bands):
            quarter = min(((b * 2240 + 1120) // bands) * bf.COARSE_BANDS // 2240, bf.COARSE_BANDS - 1)
            for s_ in range(segments):
                for level in range(bf.LEVELS):
                    if measured.counts[c, b, s_, level] == 0 and quarters.counts[c, quarter, 0, level] > 0:
                        assert np.array_equal(
                            measured.table[c, b, s_, :, level], quarters.table[c, quarter, 0, :, level]
                        )
                        checked += 1
    assert checked > 0


def test_one_segment_and_four_bands_is_the_quarter_measurement():
    banded = _banded(_scene())
    grid = bf.measure(banded, bands=4, segments=1)
    assert grid.table.shape == (3, 4, 1, 36, bf.LEVELS)
    assert grid.counts.any()


def test_a_measurement_does_not_fit_a_scan_of_another_size():
    measured = bf.measure(_banded(_scene()))
    with pytest.raises(ValueError):
        bf.apply(_banded(_scene(height=1000)), measured)
