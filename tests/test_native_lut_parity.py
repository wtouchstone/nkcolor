"""The light conversion and the 8-bit conversion run in Rust, byte for byte.

User direction, 2026-11-11: port the shipping work code to Rust "with VERY
robust tests to ensure parity". Step 1 puts ``light_conversion.apply_lut`` on
the native ``rgb16_lut`` and the server's 8-bit conversions on the native
``rgb16_to_rgb8``. Each test compares the native path with the Python
reference on the same input: random images over many seeds, extremes, odd
sizes, views with other strides, 3 and 4 channels, and real LS-50 and
LS-8000 captures through the real call sites.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nkcolor import native_core
from nkcolor.image import rgb16_to_rgb8, rgb16_to_rgb8_python
from nkcolor.nikon import light_conversion
from nkcolor.nikon.light_conversion import apply_lut, apply_lut_python

REPO = Path(__file__).resolve().parents[2]
LS50_FRAME = (REPO / "images/nikon-capture/ls50/vision3 500t xa berlin roll (low res)"
              / "Olympus XA Vision3 500T Berlin (006).tiff")
LS8000_FRAME = (REPO / "images/nikon-capture/ls8000/500t canon beach ls800"
                / "ETRSi Vision3 500T Cannon Beach(000).tiff")
SEEDS = range(40)
SHAPES = [(1, 1), (1, 17), (17, 1), (2, 3), (97, 89), (256, 255), (3, 1031)]


@pytest.fixture(scope="module")
def native():
    """The loaded native core. A missing library fails these tests, unless
    the test run selects the Python references (then there is nothing to
    compare, and the tests skip)."""
    result = native_core.get_native_core("light_conversion")
    if result is None:
        pytest.skip("the test run selects the Python references")
    return result


def _numpy_8bit(image: np.ndarray) -> np.ndarray:
    """The NumPy expression that the server used before 2026-11-11."""
    return ((np.asarray(image).astype(np.uint32) + 128) // 257).astype(np.uint8)


def _random_tables(rng, entries: int = 65536) -> np.ndarray:
    return rng.integers(0, 65536, (3, entries), dtype=np.uint16)


def _assert_same_lut(image, tables):
    found = apply_lut(image, tables)
    expected = apply_lut_python(image, tables)
    with native_core.python_reference_for_tests():
        through_reference = apply_lut(image, tables)
    assert found.dtype == expected.dtype == np.uint16
    assert found.shape == expected.shape == np.asarray(image).shape[:-1] + (3,)
    assert found.tobytes() == expected.tobytes() == through_reference.tobytes()
    return found


def _assert_same_8bit(image):
    found = rgb16_to_rgb8(image)
    expected = _numpy_8bit(image)
    assert found.dtype == expected.dtype == np.uint8
    assert found.shape == expected.shape
    assert found.tobytes() == expected.tobytes() == rgb16_to_rgb8_python(image).tobytes()
    return found


# --- The light conversion tables (rgb16_lut) ---------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("channels", [3, 4])
def test_light_conversion_matches_python_on_random_images(native, seed, channels):
    rng = np.random.default_rng(20261111 + seed)
    height, width = SHAPES[seed % len(SHAPES)]
    image = rng.integers(0, 65536, (height, width, channels), dtype=np.uint16)
    _assert_same_lut(image, _random_tables(rng))


@pytest.mark.parametrize("shape", [(1, 1, 3), (1, 211, 3), (211, 1, 3), (101, 103, 3),
                                   (101, 103, 4), (0, 5, 3), (5, 0, 4), (7, 3), (1, 3)])
def test_light_conversion_matches_python_on_odd_sizes(native, shape):
    rng = np.random.default_rng(sum(shape) + len(shape))
    image = rng.integers(0, 65536, shape, dtype=np.uint16)
    _assert_same_lut(image, _random_tables(rng))


@pytest.mark.parametrize("value", [0, 1, 32767, 32768, 65534, 65535])
def test_light_conversion_matches_python_on_flat_images(native, value):
    rng = np.random.default_rng(value)
    image = np.full((31, 37, 3), value, dtype=np.uint16)
    _assert_same_lut(image, _random_tables(rng))


def test_light_conversion_matches_python_on_every_code(native):
    """A gradient through all 65,536 codes in each channel, in three orders."""
    codes = np.arange(65536, dtype=np.uint16)
    image = np.stack([codes, codes[::-1], np.roll(codes, 12345)], axis=-1).reshape(256, 256, 3)
    rng = np.random.default_rng(65536)
    for tables in (
        _random_tables(rng),
        np.tile(codes, (3, 1)),
        np.zeros((3, 65536), dtype=np.uint16),
        np.full((3, 65536), 65535, dtype=np.uint16),
        np.stack([codes[::-1], codes, codes // 2]),
    ):
        found = _assert_same_lut(image, tables)
        for channel in range(3):
            assert np.array_equal(found[..., channel], tables[channel][image[..., channel]])


def test_light_conversion_matches_python_on_the_real_table_builders(native):
    """The tables that the light and film-process conversions build."""
    from nkcolor.nikon import assets, builder, process_correction

    rng = np.random.default_rng(7)
    image = rng.integers(0, 65536, (64, 80, 4), dtype=np.uint16)
    base = np.array([0.31, 0.62, 0.98])
    _assert_same_lut(image, light_conversion.code_lut(base, light_conversion.shift_for("sunlight")))
    _assert_same_lut(image, light_conversion.code_lut(base, light_conversion.shift_for("tungsten")))
    master, templates = builder.load_characteristic_resource(
        assets.ASSETS / "md3-resource-0x100CE578.bin"
    )
    correction = process_correction.for_frame("ecn2", False, "tungsten", "daylight")
    tables = process_correction.tables(
        correction, master, templates, np.array([0.003, 0.05, 0.1]),
        builder.DEFAULT_DENSITIES + np.array([0.25, 0.21, 0.55]),
    )
    _assert_same_lut(image, tables)


def _views(image: np.ndarray):
    yield "transposed", image.transpose(1, 0, 2)
    yield "every second row and third column", image[::2, ::3]
    yield "rows reversed", image[::-1]
    yield "columns reversed", image[:, ::-1]
    yield "Fortran order", np.asfortranarray(image)
    yield "first three of four channels", image[..., :3]
    yield "channels reversed", image[..., 2::-1] if image.shape[2] == 3 else image[..., 3:0:-1]
    yield "big-endian samples", image.astype(">u2")
    read_only = image.view()
    read_only.flags.writeable = False
    yield "read-only", read_only


@pytest.mark.parametrize("seed", range(6))
def test_light_conversion_matches_python_on_views_with_other_strides(native, seed):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 65536, (53, 47, 3 + seed % 2), dtype=np.uint16)
    tables = _random_tables(rng)
    for name, view in _views(image):
        assert apply_lut(view, tables).tobytes() == apply_lut_python(view, tables).tobytes(), name


def test_light_conversion_matches_python_on_a_mapped_scan(native, tmp_path):
    rng = np.random.default_rng(3)
    stored = rng.integers(0, 65536, (300, 211, 4), dtype=np.uint16)
    np.save(tmp_path / "scan.npy", stored)
    mapped = np.load(tmp_path / "scan.npy", mmap_mode="r")
    tables = _random_tables(rng)
    assert native_core.file_backed(mapped[..., :3])
    _assert_same_lut(mapped, tables)
    _assert_same_lut(mapped[100:200, 7:150], tables)


def test_light_conversion_matches_python_on_short_tables(native):
    rng = np.random.default_rng(11)
    tables = _random_tables(rng, 4096)
    image = rng.integers(0, 4096, (40, 50, 3), dtype=np.uint16)
    _assert_same_lut(image, tables)


def test_light_conversion_refuses_a_code_past_the_table_like_python(native):
    tables = np.zeros((3, 100), dtype=np.uint16)
    image = np.full((2, 2, 3), 100, dtype=np.uint16)
    with pytest.raises(IndexError):
        apply_lut_python(image, tables)
    with pytest.raises(RuntimeError):
        apply_lut(image, tables)


def test_light_conversion_refuses_other_sample_types(native):
    tables = np.zeros((3, 65536), dtype=np.uint16)
    with pytest.raises(TypeError):
        apply_lut(np.zeros((2, 2, 3), dtype=np.float32), tables)
    with pytest.raises(TypeError):
        apply_lut(np.zeros((2, 2, 3), dtype=np.uint16), tables.astype(np.float64))
    with pytest.raises(TypeError):
        apply_lut(np.zeros((2, 2, 2), dtype=np.uint16), tables)


def test_light_conversion_matches_python_on_the_gpu(native, monkeypatch):
    if not native.gpu_available():
        pytest.skip("this computer has no GPU compute")
    rng = np.random.default_rng(5)
    tables = _random_tables(rng)
    monkeypatch.setattr(native, "acceleration", {
        "operations": {"rgb16_lut": {"backend": "gpu", "minimum_pixels": 0}},
    })
    for shape in [(1, 1, 3), (97, 89, 3), (512, 384, 4)]:
        image = rng.integers(0, 65536, shape, dtype=np.uint16)
        direct = native.gpu_rgb16_lut(np.ascontiguousarray(image[..., :3]), tables)
        assert direct.tobytes() == apply_lut_python(image, tables).tobytes()
        _assert_same_lut(image, tables)


# --- The 8-bit conversion (rgb16_to_rgb8) ------------------------------------------


def test_8bit_conversion_matches_numpy_on_every_code(native):
    codes = np.arange(65536, dtype=np.uint16)
    image = np.stack([codes, codes[::-1], np.roll(codes, 777)], axis=-1).reshape(256, 256, 3)
    found = _assert_same_8bit(image)
    assert np.array_equal(found[..., 0].reshape(-1), np.round(codes / 257.0).astype(np.uint8))


@pytest.mark.parametrize("seed", SEEDS)
def test_8bit_conversion_matches_numpy_on_random_images(native, seed):
    rng = np.random.default_rng(1111 + seed)
    height, width = SHAPES[seed % len(SHAPES)]
    _assert_same_8bit(rng.integers(0, 65536, (height, width, 3), dtype=np.uint16))


@pytest.mark.parametrize("shape", [(1, 1, 3), (1, 211, 3), (211, 1, 3), (101, 103, 3), (0, 4, 3)])
@pytest.mark.parametrize("value", [0, 128, 129, 385, 386, 65407, 65408, 65535])
def test_8bit_conversion_matches_numpy_on_flat_images_and_rounding_edges(native, shape, value):
    _assert_same_8bit(np.full(shape, value, dtype=np.uint16))


@pytest.mark.parametrize("seed", range(6))
def test_8bit_conversion_matches_numpy_on_views_with_other_strides(native, seed):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 65536, (53, 47, 4), dtype=np.uint16)
    for name, view in _views(image[..., :3]):
        if view.dtype != np.uint16:
            continue  # rgb16_to_rgb8 takes native-order uint16 only, in both paths
        assert rgb16_to_rgb8(view).tobytes() == _numpy_8bit(view).tobytes(), name
    for name, view in _views(image):
        if view.dtype == np.uint16 and view.shape[2] == 3:
            assert rgb16_to_rgb8(view).tobytes() == _numpy_8bit(view).tobytes(), name


def test_8bit_conversion_matches_numpy_on_the_gpu(native, monkeypatch):
    if not native.gpu_available():
        pytest.skip("this computer has no GPU compute")
    rng = np.random.default_rng(9)
    monkeypatch.setattr(native, "acceleration", {
        "operations": {"rgb16_to_rgb8": {"backend": "gpu", "minimum_pixels": 0}},
    })
    for shape in [(1, 1, 3), (97, 89, 3), (512, 384, 3)]:
        _assert_same_8bit(rng.integers(0, 65536, shape, dtype=np.uint16))


# --- Real captures through the real call sites -------------------------------------


def _sessions(path: Path):
    """A native and a Python-reference edit session with the film-process
    conversion on, so that ``light_source`` runs ``apply_lut``."""
    from nkcolor.nikon import process_correction
    from nkcolor.nikon import roll_negative
    from nkcolor.nikon.edit import NikonEditSession

    probe = NikonEditSession(path)
    reading = roll_negative.find_film_base(np.asarray(probe.sources["editor"], dtype=np.float64) / 65535)
    base = roll_negative.normalized_density(reading.value, probe.frame_context.captured_exposures)
    conversion = roll_negative.RollConversion(
        base=base, process=process_correction.for_frame("ecn2", False, "tungsten", "daylight")
    )
    native_session = NikonEditSession(path, roll_conversion=conversion)
    with native_core.python_reference_for_tests():
        reference_session = NikonEditSession(path, roll_conversion=conversion)
        reference_session.light_variant()
    return native_session, reference_session


@pytest.fixture(scope="module", params=[
    pytest.param(LS50_FRAME, id="LS-50"),
    pytest.param(LS8000_FRAME, id="LS-8000"),
])
def capture_sessions(request, native):
    if not request.param.exists():
        pytest.skip(f"{request.param} is not present")
    return _sessions(request.param)


def test_real_capture_light_conversion_matches_python(capture_sessions):
    from nkcolor.nikon.edit import EditSettings

    native_session, reference_session = capture_sessions
    settings = EditSettings.from_mapping({"cms": False})
    native_variant = native_session.light_variant()
    reference_variant = reference_session.light_variant()
    assert native_variant.source_tables is not None and native_variant.meter_tables is not None
    assert np.array_equal(native_variant.source_tables, reference_variant.source_tables)
    # The meter conversion runs inside light_variant
    assert native_variant.context.reference.tobytes() == reference_variant.context.reference.tobytes()
    assert native_variant.context.span.tobytes() == reference_variant.context.span.tobytes()
    for quality in ("draft", "display", "editor"):
        source = native_session.sources[quality]
        found = native_session.light_source(source, settings)
        with native_core.python_reference_for_tests():
            expected = reference_session.light_source(source, settings)
        assert found.tobytes() == expected.tobytes(), quality
        assert found.tobytes() == apply_lut_python(source, native_variant.source_tables).tobytes()


def test_real_capture_full_resolution_rows_match_python(capture_sessions):
    """A band of full-resolution rows, as ``render_full_inversion`` passes it,
    and a column view of it."""
    from nkcolor.nikon.edit import EditSettings

    native_session, _reference = capture_sessions
    settings = EditSettings.from_mapping({"cms": False})
    tables = native_session.light_variant().source_tables
    full = native_session.full_source
    try:
        for band in (full[:300], full[-257:], full[100:400, 3::2]):
            assert native_session.light_source(band, settings).tobytes() == \
                apply_lut_python(band, tables).tobytes()
    finally:
        native_session.release_full_source()


def test_real_capture_preview_render_matches_python(capture_sessions):
    """The whole Edit preview chain with the conversion on, then the 8-bit view."""
    from nkcolor.nikon.edit import EditSettings

    native_session, reference_session = capture_sessions
    settings = EditSettings.from_mapping({"cms": False})
    found, _ = native_session.render_preview_inversion(settings, quality="display")
    with native_core.python_reference_for_tests():
        expected, _ = reference_session.render_preview_inversion(settings, quality="display")
    assert found.tobytes() == expected.tobytes()
    eight = rgb16_to_rgb8(found)
    assert eight.tobytes() == _numpy_8bit(expected).tobytes()


def test_the_native_path_runs_and_the_test_block_runs_python(native, monkeypatch):
    """The comparisons above compare two different implementations."""
    calls = []
    original = type(native).optimized_rgb16_lut

    def counted(self, image, tables):
        calls.append(np.asarray(image).shape)
        return original(self, image, tables)

    monkeypatch.setattr(type(native), "optimized_rgb16_lut", counted)
    image = np.zeros((4, 5, 4), dtype=np.uint16)
    tables = np.zeros((3, 65536), dtype=np.uint16)
    apply_lut(image, tables)
    assert calls == [(4, 5, 3)]
    with native_core.python_reference_for_tests():
        apply_lut(image, tables)
    assert calls == [(4, 5, 3)]
