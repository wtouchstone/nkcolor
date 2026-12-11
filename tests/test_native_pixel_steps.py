"""Highlight recovery and Digital DEE run in Rust, byte for byte.

User direction, 2026-11-11: port the shipping work code to Rust "with VERY
robust tests to ensure parity". Port step 3 moves the full-size pixel steps.
Here: highlight recovery (the extended tables, the white point samples and
percentile, the render) and Digital DEE (analysis and the pixel pass). Each
test compares the native path with the Python reference on the same input:
random images over many seeds, extremes, odd and tiny sizes, real LS-50 and
LS-8000 captures through the real call sites. The DEE tests also cover
NumPy's float32 sine and cosine, which the LCH port copies.

Run them under the workspace interpreter (NumPy 1.24) and the shipped build
interpreter (NumPy 2.2): the references must agree with Rust under both.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nkcolor import native_core, native_pixels
from nkcolor.nikon import custom_recovery, dee, dee_core
from nkcolor.nikon.dee import DeeSettings

REPO = Path(__file__).resolve().parents[2]
LS50_FRAME = (REPO / "images/nikon-capture/ls50/vision3 500t xa berlin roll (low res)"
              / "Olympus XA Vision3 500T Berlin (006).tiff")
LS8000_FRAME = (REPO / "images/nikon-capture/ls8000/500t canon beach ls800"
                / "ETRSi Vision3 500T Cannon Beach(000).tiff")
SHAPES = [(1, 1), (2, 3), (7, 9), (8, 8), (9, 17), (64, 63), (129, 200), (300, 7)]


@pytest.fixture(scope="module")
def native():
    result = native_core.get_native_core(native_pixels.HIGHLIGHT_RECOVERY)
    if result is None:
        pytest.skip("the test run selects the Python references")
    return result


def bits(array: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(array)
    return array.view({2: np.uint16, 4: np.uint32, 8: np.uint64}[array.dtype.itemsize])


def reference(function, *args, **kwargs):
    with native_core.python_reference_for_tests():
        return function(*args, **kwargs)


def extended_tables(generator, entries: int) -> np.ndarray:
    """Tables like ``extended_tables``: rising, with some values above white."""
    base = np.sort(generator.uniform(0.0, 70_000.0, (3, entries)), axis=1)
    base[:, : entries // 8] = 0.0
    return base


# ---------------------------------------------------------------------------
# Highlight recovery


def test_steps_are_registered_exact():
    steps = native_core.native_steps()
    for name in ("rotation", "highlight_recovery", "lch", "dee"):
        assert steps[name].exact is True


@pytest.mark.parametrize("seed", range(12))
def test_recover_matches_reference(native, seed):
    generator = np.random.default_rng(seed)
    entries = int(generator.choice([4096, 16384, 65536]))
    tables = extended_tables(generator, entries)
    headroom = float(generator.choice([1.0, 1.0001, 1.07, 1.15]))
    for shape in SHAPES:
        codes = generator.integers(0, entries, shape + (3,), dtype=np.uint16)
        expected = reference(custom_recovery.recover, codes, tables, headroom)
        actual = custom_recovery.recover(codes, tables, headroom)
        assert actual.dtype == np.uint16
        np.testing.assert_array_equal(actual, expected)


def test_recover_rounds_halves_to_even(native):
    # Normalized linear pre-output values (1.0 == 65535); headroom=1.0 is identity
    tables = np.tile(np.array([0.5 / 65535.0, 1.5 / 65535.0, 2.5 / 65535.0, -3.0, 65534.5 / 65535.0, 65535.5 / 65535.0, 10.0], np.float64), (3, 1))
    codes = np.arange(7, dtype=np.uint16)[None, :, None].repeat(3, axis=2)
    expected = reference(custom_recovery.recover, codes, tables, 1.0)
    np.testing.assert_array_equal(custom_recovery.recover(codes, tables, 1.0), expected)
    np.testing.assert_array_equal(expected[0, :, 0], [0, 2, 2, 0, 65534, 65535, 65535])


def test_recover_refuses_a_code_outside_the_table(native):
    with pytest.raises(ValueError):
        native_pixels.highlight_render(
            native,
            np.full((1, 1, 3), 9, np.uint16),
            np.zeros((3, 4), np.float64),
            1.0,
            np.zeros((3, 4), np.uint16),
            np.arange(65536, dtype=np.uint16),
        )


@pytest.mark.parametrize("seed", range(12))
def test_white_point_samples_match_reference(native, seed):
    generator = np.random.default_rng(100 + seed)
    tables = extended_tables(generator, 16384)
    # Ties: many codes share a value, so the block medians meet equal values.
    tables[:, ::3] = np.round(tables[:, ::3], -3)
    for shape in SHAPES + [(128, 1000), (5, 1000), (1000, 5)]:
        codes = generator.integers(0, 16384, shape + (3,), dtype=np.uint16)
        expected = reference(custom_recovery.code_samples, codes, tables)
        actual = custom_recovery.code_samples(codes, tables)
        np.testing.assert_array_equal(bits(actual), bits(expected))
        assert reference(custom_recovery.headroom_from_samples, expected) == \
            custom_recovery.headroom_from_samples(actual)


@pytest.mark.parametrize("q", [0.0, 0.05, 25.0, 50.0, 99.9, 99.95, 100.0])
def test_percentile_matches_numpy(native, q):
    generator = np.random.default_rng(int(q * 100))
    for size in (1, 2, 3, 7, 1000, 2001, 31_250):
        values = generator.uniform(0.0, 80_000.0, size)
        values[::5] = values[0]
        assert native_pixels.percentile(native, values, q) == float(np.percentile(values, q))


def test_headroom_limits_match_reference(native):
    for top in (10.0, 65535.0, 66000.0, 70000.0, 90000.0):
        samples = np.linspace(0.0, top, 4001)
        assert custom_recovery.headroom_from_samples(samples) == \
            reference(custom_recovery.headroom_from_samples, samples)


@pytest.mark.parametrize("seed", range(6))
def test_extended_tables_match_reference(native, seed):
    generator = np.random.default_rng(200 + seed)
    for entries in (4096, 16384, 65536):
        unclipped = np.sort(generator.uniform(-100.0, 90_000.0, (3, entries)), axis=1)
        rendered = np.clip(np.rint(unclipped), 0, 65535).astype(np.uint16)
        fixed_top, slope = float(generator.integers(60000, 65536)), float(generator.uniform(1, 40))
        actual = native_pixels.extend_tables(native, unclipped, rendered, fixed_top, slope)
        expected = rendered.astype(np.float64)
        over = unclipped > 65535
        fixed_extended = fixed_top + (unclipped - 65535) * slope
        continued = 65535 * np.power(np.maximum(fixed_extended, 0.0) / 65535, 1.0 / 2.2)
        expected[over] = continued[over]
        np.testing.assert_array_equal(bits(actual), bits(expected))


@pytest.mark.parametrize("frame", [LS50_FRAME, LS8000_FRAME], ids=["ls50", "ls8000"])
def test_real_frames_with_highlight_recovery(native, frame):
    """The editor preview and the full-size render with highlight recovery."""
    if not frame.exists():
        pytest.skip("the capture is not present")
    from nkcolor.nikon.edit import EditSettings, NikonEditSession

    settings = EditSettings.from_mapping({"highlight_recovery": True})
    session = NikonEditSession(frame, verify=False)
    preview, _ = session.render_preview_inversion(settings, quality="editor")
    with native_core.python_reference_for_tests():
        reference_session = NikonEditSession(frame, verify=False)
        expected, _ = reference_session.render_preview_inversion(settings, quality="editor")
    np.testing.assert_array_equal(preview, expected)
    bounds = (0.1, 0.05, 0.9, 0.97)
    full, metadata = session.render_full_base(settings, recovery_bounds=bounds)
    with native_core.python_reference_for_tests():
        full_expected, expected_metadata = reference_session.render_full_base(
            settings, recovery_bounds=bounds
        )
    assert metadata["highlight_headroom"] == expected_metadata["highlight_headroom"]
    np.testing.assert_array_equal(full, full_expected)


# ---------------------------------------------------------------------------
# Digital DEE


DEE_SETTINGS = [
    (0, 0, 0), (1, 0, 0), (0, 1, 0), (50, 0, 0), (0, 50, 128), (30, 70, 20),
    (100, 100, 255), (100, 0, 255), (0, 100, 0), (1, 1, 1), (80, 20, 200), (64, 64, 64),
]


def dee_inputs(seed: int):
    generator = np.random.default_rng(300 + seed)
    yield generator.integers(0, 65536, (61, 83, 3), dtype=np.uint16)
    yield np.full((40, 40, 3), 65535, np.uint16)
    yield np.zeros((33, 18, 3), np.uint16)
    rows, columns = np.indices((97, 131))
    smooth = np.stack((columns * 400, rows * 600, (rows + columns) * 250), axis=2)
    yield np.clip(smooth + generator.normal(0, 900, smooth.shape), 0, 65535).astype(np.uint16)
    for shape in ((2, 2), (3, 2), (2, 17), (17, 2), (16, 16), (31, 33), (64, 64)):
        yield generator.integers(0, 65536, shape + (3,), dtype=np.uint16)


def test_dee_weights_match_reference(native):
    np.testing.assert_array_equal(bits(native_pixels.dee_cubic_weights(native)), bits(dee_core._W9))


@pytest.mark.parametrize("seed", range(3))
def test_dee_analysis_matches_reference(native, seed):
    for image in dee_inputs(seed):
        actual = dee.analyze(image)
        expected = reference(dee.analyze, image)
        np.testing.assert_array_equal(bits(actual.luminance), bits(expected.luminance))
        assert bits(np.float32(actual.maximum)) == bits(np.float32(expected.maximum))
        assert actual.source_shape == expected.source_shape


@pytest.mark.parametrize("seed", range(3))
def test_dee_matches_reference(native, seed):
    for image in dee_inputs(seed):
        for shadow, highlight, threshold in DEE_SETTINGS:
            settings = DeeSettings(True, shadow, highlight, threshold)
            expected = reference(dee.apply, image, settings)
            np.testing.assert_array_equal(dee.apply(image, settings), expected)


def test_dee_accepts_an_analysis_from_either_side(native):
    image = np.random.default_rng(7).integers(0, 65536, (50, 70, 3), dtype=np.uint16)
    settings = DeeSettings(True, 60, 40, 90)
    from_python = reference(dee.analyze, image)
    expected = reference(dee.apply, image, settings, analysis=from_python)
    np.testing.assert_array_equal(dee.apply(image, settings, analysis=from_python), expected)
    with pytest.raises(ValueError):
        dee.apply(image[:-2], settings, analysis=from_python)


@pytest.mark.parametrize("frame", [LS50_FRAME, LS8000_FRAME], ids=["ls50", "ls8000"])
def test_dee_on_real_positives(native, frame):
    if not frame.exists():
        pytest.skip("the capture is not present")
    from nkcolor.nikon.edit import EditSettings, NikonEditSession

    session = NikonEditSession(frame, verify=False)
    positive, _ = session.render_preview_inversion(EditSettings.from_mapping({}), quality="editor")
    positive = np.ascontiguousarray(positive)
    analysis = dee.analyze(positive)
    expected_analysis = reference(dee.analyze, positive)
    np.testing.assert_array_equal(bits(analysis.luminance), bits(expected_analysis.luminance))
    for shadow, highlight, threshold in ((50, 0, 0), (30, 70, 20), (100, 100, 255)):
        settings = DeeSettings(True, shadow, highlight, threshold)
        expected = reference(dee.apply, positive, settings, analysis=expected_analysis)
        np.testing.assert_array_equal(dee.apply(positive, settings, analysis=analysis), expected)


# ---------------------------------------------------------------------------
# NumPy's float32 sine and cosine (used by the LCH port)


def test_numpy_float32_sine_and_cosine(native):
    generator = np.random.default_rng(11)
    dense = np.arange(0, 0x41000000, 997, dtype=np.uint32)  # every 997th float to 8
    values = np.concatenate([
        dense.view(np.float32), -dense.view(np.float32),
        (generator.uniform(-1, 1, 400_000) * 10.0 ** generator.uniform(-20, 6, 400_000)).astype(np.float32),
        np.array([0.0, -0.0, np.pi, -np.pi, 71476.0625, 71476.07, 117435.992, 117436.0, 3e38,
                  np.inf, -np.inf, np.nan], np.float32),
    ])
    with np.errstate(invalid="ignore"):
        for cosine, function in ((False, np.sin), (True, np.cos)):
            actual = native_pixels.numpy_sincos_f32(native, values, cosine)
            np.testing.assert_array_equal(bits(actual), bits(function(values)))
