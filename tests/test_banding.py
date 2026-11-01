import json

import numpy as np
import pytest

import nkcolor.banding as banding_module
from nkcolor.banding import (
    BandingCalibration,
    CcdGeometry,
    apply_banding_correction,
    calibrate_banding_pair,
    ccd_record_path,
    merge_banding_calibrations,
)


CCD_ROWS, LINES_PER_ROW = 3, 2
PERIOD = CCD_ROWS * LINES_PER_ROW
#: Scanner X address of the CCD's first pixel in the tests' default window.
ORIGIN = 518


def _geometry(height, origin=ORIGIN, curves=True, ccd_rows=CCD_ROWS):
    return CcdGeometry(
        dpi=4000, rows=height, ccd_rows=ccd_rows, lines_per_row=LINES_PER_ROW,
        first_block_line=0, row_curves=curves,
        address_first=origin + height - 1, address_step=-1,
    )


def _scene(height, width, seed=0, low=0.003, high=0.95):
    rng = np.random.default_rng(seed)
    y = np.arange(height, dtype=np.float64)[:, None, None]
    x = np.arange(width, dtype=np.float64)[None, :, None]
    channel_scale = np.array([0.70, 0.52, 0.36])[None, None, :]
    base = 0.08 + 0.55 * x / max(1, width - 1) + 0.25 * y / max(1, height - 1)
    texture = 0.04 * np.sin(x / 13.0 + y / 29.0) + 0.03 * np.cos(y / 7.0 - x / 41.0)
    scene = (base + texture) * channel_scale
    scene = scene + rng.normal(0.0, 0.002, scene.shape)
    return np.clip(scene, low, high)


def _line_gain(position, address, signal):
    """The scanner's own response: by block line, CCD place and signal.

    Roughly +-2 percent. It grows along the CCD and bends with the signal, so
    a single number per line cannot follow it.
    """
    shape = np.sin(2.0 * np.pi * position / PERIOD) * 0.02 + 0.006 * (position % 2)
    color = np.array([1.0, 0.8, 1.3])
    along = 0.5 + (address - ORIGIN) / 1000.0
    bend = 0.3 + 1.4 * signal * (1.0 - signal)
    return np.exp(shape * color * along * bend)


def _to_u16(value):
    return np.rint(np.clip(value, 0, 1) * 65535).astype(np.uint16)


def _band(clean, geometry):
    """Apply the scanner's response to a clean scan with ``geometry``."""
    positions = geometry.positions(0, clean.shape[1])
    addresses = geometry.addresses(0, clean.shape[0])[:, None, None].astype(np.float64)
    gain = np.empty_like(clean)
    for position in range(PERIOD):
        columns = positions == position
        gain[:, columns] = _line_gain(position, addresses, clean[:, columns])
    return clean * gain


def _pair(*, shift=(2, -3), height=900, width=700, seed=0, origin=ORIGIN, **scene):
    """Return a banded multi-line scan, its Super Fine pair, the truth and the record."""
    pad = 8
    full = _scene(height + 2 * pad, width + 2 * pad, seed, **scene)
    clean = full[pad:pad + height, pad:pad + width]
    # Super Fine's first pixel shows the film at multi-line row and column ``shift``.
    moved = full[pad + shift[0]:pad + shift[0] + height, pad + shift[1]:pad + shift[1] + width]
    geometry = _geometry(height, origin)
    return _to_u16(_band(clean, geometry)), _to_u16(moved), _to_u16(clean), geometry


def _pattern_error(image, clean, geometry):
    """Largest spread of the block pattern in any band of rows, green."""
    ratio = np.log(np.maximum(image, 1.0)) - np.log(np.maximum(clean, 1.0))
    positions = geometry.positions(0, image.shape[1])
    worst = 0.0
    for rows in np.array_split(np.arange(image.shape[0]), 4):
        profile = ratio[rows].mean(axis=0)[:, 1]
        folded = np.array([profile[positions == k].mean() for k in range(PERIOD)])
        worst = max(worst, float(np.ptp(folded)))
    return worst


def test_a_pair_gives_a_correction_keyed_on_the_ccd():
    multi, single, clean, geometry = _pair()
    calibration = calibrate_banding_pair(multi, single, geometry)

    assert calibration.period == PERIOD
    assert calibration.registration == (2, -3)
    assert calibration.address_knots == (512, 1024, 1536)
    corrected = apply_banding_correction(multi, calibration, geometry)
    before = _pattern_error(multi, clean, geometry)
    after = _pattern_error(corrected, clean, geometry)
    assert before > 0.02
    assert after < before * 0.1


def test_one_calibration_corrects_a_scan_of_another_window_and_film():
    multi, single, _clean, geometry = _pair(shift=(0, 0))
    calibration = calibrate_banding_pair(multi, single, geometry)
    # Another roll: other film, a window 150 addresses along the CCD, and a
    # scan that starts at another feed position. The CCD record keys it.
    other_multi, _single, other_clean, other = _pair(
        seed=5, height=600, width=500, origin=ORIGIN + 150
    )
    corrected = apply_banding_correction(other_multi, calibration, other)
    assert _pattern_error(corrected, other_clean, other) < (
        _pattern_error(other_multi, other_clean, other) * 0.1
    )


def test_a_merge_keeps_what_each_calibration_measured():
    # The first frame is dark, the second bright. Each reaches only its own
    # signal levels; the merge holds both.
    dark = _pair(low=0.003, high=0.12)
    bright = _pair(seed=3, low=0.2, high=0.95)
    first = calibrate_banding_pair(*dark[0:2], dark[3])
    second = calibrate_banding_pair(*bright[0:2], bright[3])
    merged = merge_banding_calibrations(second, first)

    measured_first = first.samples_array() > 0
    measured_second = second.samples_array() > 0
    np.testing.assert_array_equal(
        merged.samples_array() > 0, measured_first | measured_second
    )
    # A cell both measured comes from the newer one.
    both = measured_first & measured_second
    response = merged.response_array()
    np.testing.assert_allclose(
        response.transpose(0, 2, 3, 1)[both],
        second.response_array().transpose(0, 2, 3, 1)[both],
    )
    for multi, single, clean, geometry in (dark, bright):
        corrected = apply_banding_correction(multi, merged, geometry)
        assert _pattern_error(corrected, clean, geometry) < (
            _pattern_error(multi, clean, geometry) * 0.15
        )


def test_a_merge_drops_a_calibration_of_another_ccd_layout():
    multi, single, _clean, geometry = _pair()
    calibration = calibrate_banding_pair(multi, single, geometry)
    other = calibrate_banding_pair(multi, single, _geometry(multi.shape[0], curves=False))
    assert merge_banding_calibrations(calibration, other) == calibration
    assert merge_banding_calibrations(calibration, None) == calibration


def test_unmeasured_signal_levels_are_held_at_the_nearest_measured_one():
    multi, single, _clean, geometry = _pair(low=0.2, high=0.95)
    calibration = calibrate_banding_pair(multi, single, geometry)
    response = calibration.response_array()
    samples = calibration.samples_array()
    first = int(np.flatnonzero(samples[1, 0] > 0)[0])
    assert first > 0
    for level in range(first):
        np.testing.assert_allclose(response[1, :, 0, level], response[1, :, 0, first])


def test_correction_keeps_extra_channels_and_can_work_in_place():
    multi, single, _clean, geometry = _pair()
    calibration = calibrate_banding_pair(multi, single, geometry)
    infrared = np.full(multi.shape[:2] + (1,), 12345, dtype=np.uint16)
    rgbi = np.concatenate([multi, infrared], axis=2)
    original = rgbi.copy()

    copied = apply_banding_correction(rgbi, calibration, geometry)
    np.testing.assert_array_equal(rgbi, original)
    np.testing.assert_array_equal(copied[..., 3], infrared[..., 0])

    in_place = apply_banding_correction(rgbi, calibration, geometry, out=rgbi)
    assert in_place is rgbi
    np.testing.assert_array_equal(rgbi, copied)


def test_the_stored_table_gives_the_same_pixels_as_the_direct_formula(monkeypatch):
    multi, single, _clean, geometry = _pair()
    calibration = calibrate_banding_pair(multi, single, geometry)
    table = apply_banding_correction(multi, calibration, geometry)
    monkeypatch.setattr(banding_module, "_MAX_TABLE_ENTRIES", 1)
    monkeypatch.setattr(banding_module, "_STRIP_ROWS", 37)
    direct = apply_banding_correction(multi, calibration, geometry)
    assert np.abs(table.astype(np.int64) - direct.astype(np.int64)).max() <= 1


def test_calibration_round_trips_through_json():
    multi, single, _clean, geometry = _pair()
    calibration = calibrate_banding_pair(multi, single, geometry)
    loaded = BandingCalibration.from_mapping(
        json.loads(json.dumps(calibration.to_mapping()))
    )
    assert loaded == calibration


def test_a_scan_of_another_ccd_layout_is_refused():
    multi, single, _clean, geometry = _pair()
    calibration = calibrate_banding_pair(multi, single, geometry)
    for other in (
        _geometry(multi.shape[0], curves=False),
        _geometry(multi.shape[0], ccd_rows=2),
    ):
        assert not calibration.accepts(other)
        with pytest.raises(ValueError, match="another CCD layout"):
            apply_banding_correction(multi, calibration, other)
    with pytest.raises(ValueError, match="another scan"):
        apply_banding_correction(multi, calibration, _geometry(multi.shape[0] + 1))


def test_a_single_row_scan_has_no_pattern_to_calibrate():
    multi, single, _clean, _geometry_ = _pair()
    with pytest.raises(ValueError, match="one CCD row"):
        calibrate_banding_pair(multi, single, _geometry(multi.shape[0], ccd_rows=1))


def test_mismatched_or_invalid_pairs_are_refused():
    multi, single, _clean, geometry = _pair()
    with pytest.raises(ValueError, match="same pixel type"):
        calibrate_banding_pair(multi, single.astype(np.float32), geometry)
    with pytest.raises(ValueError, match="three channels"):
        calibrate_banding_pair(multi[..., :2], single[..., :2], geometry)
    with pytest.raises(TypeError):
        calibrate_banding_pair(multi.astype(np.int16), single.astype(np.int16), geometry)
    with pytest.raises(TypeError, match="CCD record"):
        calibrate_banding_pair(multi, single, None)


def test_serialized_calibration_is_validated():
    multi, single, _clean, geometry = _pair()
    value = calibrate_banding_pair(multi, single, geometry).to_mapping()
    for change in (
        {"version": 2},
        {"ccd_rows": 1},
        {"address_knots": [1024, 512, 1536]},
        {"registration": [1]},
    ):
        with pytest.raises(ValueError):
            BandingCalibration.from_mapping({**value, **change})
    shifted = json.loads(json.dumps(value))
    shifted["log_response"][0][0][0][0] += 0.01
    with pytest.raises(ValueError, match="zero mean"):
        BandingCalibration.from_mapping(shifted)
    with pytest.raises(ValueError):
        BandingCalibration.from_mapping({"version": 3})


def test_the_ccd_record_reads_what_nkscan_writes(tmp_path):
    # The text of nkscan's own test, io::tests::a_ccd_record_places_every_column_and_row_on_the_ccd
    text = (
        "format=nkscan-ccd-v1\ndpi=2000\nrows=5\nccd_rows=3\nlines_per_row=12\n"
        "first_block_line=0\nrow_curves=applied\naddress_first=526\naddress_step=-2\n"
    )
    scan = tmp_path / "scan_3.tiff"
    ccd_record_path(scan).write_text(text)
    assert ccd_record_path(scan) == tmp_path / "scan_3_ccd.txt"
    geometry = CcdGeometry.read(ccd_record_path(scan))
    assert geometry.period == 36
    assert geometry.row_curves
    np.testing.assert_array_equal(geometry.addresses(0, 5), [526, 524, 522, 520, 518])
    positions = geometry.positions(0, 72)
    np.testing.assert_array_equal(positions // geometry.lines_per_row, np.arange(72) % 36 // 12)
    with pytest.raises(ValueError, match="format"):
        CcdGeometry.parse(text.replace("nkscan-ccd-v1", "nkscan-ccd-v0"))
    with pytest.raises(ValueError, match="incomplete"):
        CcdGeometry.parse(text.replace("row_curves=applied", "row_curves=maybe"))
