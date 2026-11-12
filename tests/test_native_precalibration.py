"""The Rust per-pixel steps before Nikon's tables match Python to the bit (2026-11-03).

User: continue the Rust port. The exposure scale, the pre-calibration curves
and matrix, and the scan-code conversion around them are compared with the
Python reference on the same input.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from nkcolor import capture
from nkcolor.native_core import get_native_core
from nkcolor.nikon import precalibration
from nkcolor.nikon.precalibration import PrecalibrationSettings, correct_linear


@pytest.fixture(scope="module")
def native():
    result = get_native_core()
    if result is None or not result.precalibration:
        pytest.skip("the native core library with the pre-calibration steps is not built")
    return result


def _settings(bounds):
    return PrecalibrationSettings(
        curves=(((0.0, 0.0), (0.3, 0.42), (1.0, 1.0)),
                ((0.0, 0.0), (1.0, 1.0)),
                ((0.0, 0.05), (0.5, 0.45), (0.8, 0.9), (1.0, 1.0))),
        matrix=np.array([[1.05, -0.03, -0.02], [-0.01, 1.0, 0.01], [0.0, -0.04, 1.04]]),
        density_bounds=None if bounds is None else np.array([[-0.02, 1.9], [-0.01, 2.1], [0.0, 2.2]]),
        analysis_rect=None,
    )


REFERENCE = np.array([0.015, 0.013, 0.028], dtype=np.float32)
SPAN = np.array([0.96, 1.42, 1.41], dtype=np.float32)


@pytest.mark.parametrize("bounds", [None, "bounds"])
def test_correct_linear_matches_python(bounds, native, monkeypatch):
    rng = np.random.default_rng(5)
    linear = rng.uniform(0.0, 1.0, (64, 97, 3)).astype(np.float32)
    linear[0, :3] = [0.0, 1.0, 1e-7]
    settings = _settings(bounds)
    found = correct_linear(linear, settings, REFERENCE, SPAN, 14)
    monkeypatch.setattr(precalibration, "native_precalibration", lambda: None)
    expected = correct_linear(linear, settings, REFERENCE, SPAN, 14)
    assert found.dtype == expected.dtype == np.float32
    assert np.array_equal(found, expected)


def test_corrected_codes_match_python(native, monkeypatch):
    rng = np.random.default_rng(6)
    source = rng.integers(0, 65536, (50, 70, 3), dtype=np.uint16)
    settings = _settings("bounds")
    scale, ratio, maximum = np.float32(16383 / 65535), np.array([1.1, 0.97, 1.0], np.float32), 16383
    correction = native.correction_arguments(settings, REFERENCE, SPAN, 14)
    found = native.corrected_codes(source, correction, scale, ratio, maximum)
    codes = np.clip(np.floor(source.astype(np.float32) * scale * ratio), 0, maximum).astype(np.uint16)
    monkeypatch.setattr(precalibration, "native_precalibration", lambda: None)
    corrected = correct_linear(codes.astype(np.float32) / maximum, settings, REFERENCE, SPAN, 14)
    assert np.array_equal(found, np.rint(corrected * maximum).astype(np.uint16))


def test_a_float64_input_stays_on_the_python_path(native):
    settings = _settings(None)
    assert native.correction_arguments(settings, REFERENCE.astype(np.float64), SPAN, 14) is None


@pytest.mark.parametrize("channels", [3, 4])
def test_exposure_scale_matches_python(channels, native, monkeypatch):
    rng = np.random.default_rng(7)
    stored = rng.integers(0, 65536, (300, 211, channels), dtype=np.uint16)
    rgb = stored[..., :3]
    manifest = {"scan": {}}
    factors = np.array([1.37, 0.81, 1.0])
    monkeypatch.setattr(capture, "nikon_exposure_scale", lambda _manifest: factors)
    found = capture.to_nikon_exposures(rgb, manifest)
    monkeypatch.setattr(capture, "get_native_core", lambda *_args: None)
    assert np.array_equal(found, capture.to_nikon_exposures(rgb, manifest))


def test_meter_reference_and_span_match_python(native, monkeypatch):
    from nkcolor.nikon import frame_context

    rng = np.random.default_rng(8)
    linear = (rng.integers(0, 65536, (61, 83, 3)) / 65535).astype(np.float32)
    linear[5, 5] = 0.0
    rect = (3, 4, 50, 70)
    other = np.array([0.02, 0.01, 0.03])
    found = (frame_context.density_reference(linear, rect),
             frame_context.density_span(linear, rect, other))
    monkeypatch.setattr(frame_context, "_native_percentiles", lambda *_args: None)
    expected = (frame_context.density_reference(linear, rect),
                frame_context.density_span(linear, rect, other))
    for value, reference in zip(found, expected):
        assert value.dtype == reference.dtype == np.float32
        assert np.array_equal(value, reference)


def test_exposure_scale_reads_a_mapped_scan_in_blocks_and_matches_python(native, monkeypatch, tmp_path):
    """Performance trace, 2026-11-05: the library reads a mapped scan block by
    block in file order. Blocks of 256 rows, each large enough for the worker
    threads, and a short last block give the same values as Python."""
    import tifffile

    rng = np.random.default_rng(11)
    stored = rng.integers(0, 65536, (600, 1400, 4), dtype=np.uint16)
    tifffile.imwrite(tmp_path / "scan.tiff", stored, photometric="rgb", extrasamples=["unspecified"])
    mapped = tifffile.memmap(tmp_path / "scan.tiff", mode="r")[..., :3]
    manifest = {"scan": {}}
    factors = np.array([1.37, 0.81, 1.0])
    monkeypatch.setattr(capture, "nikon_exposure_scale", lambda _manifest: factors)
    found = capture.to_nikon_exposures(mapped, manifest)
    monkeypatch.setattr(capture, "get_native_core", lambda *_args: None)
    assert np.array_equal(found, capture.to_nikon_exposures(stored[..., :3], manifest))


def test_a_mapped_image_is_copied_into_memory_in_order(tmp_path):
    from nkcolor import native_core

    path = tmp_path / "image.npy"
    np.save(path, np.arange(2 * 5 * 4, dtype=np.uint16).reshape(2, 5, 4))
    mapped = np.load(path, mmap_mode="r")
    assert native_core.file_backed(mapped[..., :3]) and not native_core.file_backed(np.asarray(mapped[..., :3]).copy())
    copied = native_core._in_memory(mapped[..., :3])
    assert not native_core.file_backed(copied) and copied.flags.c_contiguous
    assert np.array_equal(copied, mapped[..., :3])
    plain = np.zeros((2, 2, 3), np.uint16)
    assert native_core._in_memory(plain) is plain


def _rolloff():
    from nkcolor.nikon import assets, builder

    master, templates = builder.load_characteristic_resource(assets.ASSETS / "md3-resource-0x100CE578.bin")
    return precalibration.ShadowRolloff.for_frame(
        master, templates, REFERENCE, np.array([1.9, 1.0, 2.4]), np.array([1.0, 1.0, 1.0]),
    )


def test_shadow_rolloff_matches_python(native, monkeypatch):
    """User direction, 2026-11-12: the shadow colour roll-off in Rust gives
    the bits of the Python reference, below film base and above Nikon's
    curve ends included."""
    rng = np.random.default_rng(7)
    linear = rng.uniform(0.0, 1.0, (64, 97, 3)).astype(np.float32)
    linear[0, :4] = [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1e-7, 0.5, 1.0], [0.97, 0.99, 0.95]]
    settings = dataclasses.replace(_settings(None), shadow_rolloff=True)
    rolloff = _rolloff()
    found = correct_linear(linear, settings, REFERENCE, SPAN, 14, rolloff=rolloff)
    monkeypatch.setattr(precalibration, "native_precalibration", lambda: None)
    expected = correct_linear(linear, settings, REFERENCE, SPAN, 14, rolloff=rolloff)
    assert np.array_equal(found, expected)
    assert not np.array_equal(found, correct_linear(linear, _settings(None), REFERENCE, SPAN, 14))


def test_shadow_rolloff_leaves_greys_alone():
    """A grey has one exposure in all three channels, so it does not move;
    a coloured pixel near film base fades toward grey."""
    from nkcolor.nikon.grey_line import NikonCurves

    rolloff = _rolloff()
    curves = NikonCurves(*_characteristic())
    greys = []
    for step in (0.05, 0.2, 0.6, 1.5):
        greys.append([float(curves.density(c, curves.exposure(c, rolloff.base[c]) + step)) - rolloff.base[c]
                      for c in range(3)])
    greys = np.asarray(greys, dtype=np.float32)
    assert np.allclose(precalibration.shadow_rolloff(greys, rolloff), greys, atol=2e-6)
    coloured = greys + np.array([0.0, 0.0, 0.08], dtype=np.float32)
    moved = precalibration.shadow_rolloff(coloured, rolloff)
    spread = lambda values: values[:, 2] - values[:, 1]
    assert np.all(spread(moved - greys) < spread(coloured - greys))
    assert spread(moved - greys)[0] < 0.5 * spread(coloured - greys)[0]


def _characteristic():
    from nkcolor.nikon import assets, builder

    return builder.load_characteristic_resource(assets.ASSETS / "md3-resource-0x100CE578.bin")
