import numpy as np
import pytest

from nkcolor.native_core import get_native_core
from nkcolor.nikon import builder
from nkcolor.image import (
    block_average_python,
    evaluate_curve_python,
    rgb16_to_rgb8_python,
)
from nkcolor.nikon.lookup import apply_rgb_tables_python
from nkcolor.emulation.curve import (
    HI_PCT,
    LO_BASE_OFFSET,
    LO_BLEND_W,
    LO_PCT,
    NIKON_INSET,
    apply_curve,
    load_curve,
    placement,
)
from nkcolor.emulation.density import normalize_density, to_density
from nkcolor.emulation.pipeline import DEFAULT_CURVE


@pytest.fixture(scope="module")
def native():
    result = get_native_core()
    if result is None:
        pytest.skip("the native core library is not built")
    return result


@pytest.mark.parametrize("shape,target", [((37, 53, 3), 20), ((48, 64, 3), 16)])
def test_native_block_average_matches_python(shape, target, native):
    random = np.random.default_rng(20260908 + shape[0])
    image = random.integers(0, 65_536, size=shape, dtype=np.uint16)
    step = max(1, int(round(max(shape[:2]) / float(target))))

    expected = block_average_python(image, target)
    actual = native.block_average(image, step)

    assert np.array_equal(actual, expected)


def test_native_rgb_lookup_matches_python(native):
    random = np.random.default_rng(20260909)
    image = random.integers(0, 16_384, size=(113, 127, 3), dtype=np.uint16)
    tables = random.integers(0, 65_536, size=(3, 16_384), dtype=np.uint16)

    expected = apply_rgb_tables_python(image, tables)
    actual = native.rgb16_lut(image, tables)

    assert np.array_equal(actual, expected)


def test_gpu_rgb_lookup_matches_cpu_when_available(native):
    if not native.gpu_available():
        pytest.skip("no compute adapter is available")
    random = np.random.default_rng(20260914)
    image = random.integers(0, 16_384, size=(513, 517, 3), dtype=np.uint16)
    tables = random.integers(0, 65_536, size=(3, 16_384), dtype=np.uint16)

    expected = native.rgb16_lut(image, tables)
    actual = native.gpu_rgb16_lut(image, tables)

    assert np.array_equal(actual, expected)


def test_gpu_rgb16_to_rgb8_matches_cpu_when_available(native):
    if not native.gpu_available():
        pytest.skip("no compute adapter is available")
    image = np.arange(65_536, dtype=np.uint16).reshape(1, -1, 1)
    image = np.repeat(image, 3, axis=2)

    expected = native.rgb16_to_rgb8(image)
    actual = native.gpu_rgb16_to_rgb8(image)

    assert np.array_equal(actual, expected)


def test_native_rgb16_to_rgb8_matches_python_for_every_code(native):
    image = np.arange(65_536, dtype=np.uint16).reshape(1, -1, 1)
    image = np.repeat(image, 3, axis=2)

    expected = rgb16_to_rgb8_python(image)
    actual = native.rgb16_to_rgb8(image)

    assert np.array_equal(actual, expected)


def test_native_scan_scaling_matches_python(native):
    random = np.random.default_rng(20260916)
    image = random.integers(0, 65_536, size=(313, 317, 3), dtype=np.uint16)
    native_max = 16_383
    source_scale = np.float32(native_max / 65_535)
    ratios = np.asarray((1.2345, 0.875, 2.1), dtype=np.float32)
    expected = image.astype(np.float32) * source_scale
    expected *= ratios.reshape(1, 1, 3)
    expected = np.clip(np.floor(expected), 0, native_max).astype(np.uint16)

    actual = native.scale_scan_codes(image, source_scale, ratios, native_max)

    assert np.array_equal(actual, expected)


def test_native_editor_curve_matches_python(native):
    random = np.random.default_rng(20260917)
    values = random.uniform(-0.2, 1.2, size=(401, 409)).astype(np.float32)
    points = ((0.0, 0.0), (0.2, 0.08), (0.55, 0.7), (1.0, 1.0))

    expected = evaluate_curve_python(values, points)
    actual = native.curve_f32(values, points)

    assert np.array_equal(actual, expected)


@pytest.mark.parametrize("input_bits,output_bits", [(8, 8), (14, 14), (16, 16)])
def test_native_builder_finish_matches_python(input_bits, output_bits, native):
    random = np.random.default_rng(20260911 + input_bits)
    preoutput = random.integers(0, 65_536, size=(3, 65_536), dtype=np.uint16)
    fixed = random.integers(0, 65_536, size=65_536, dtype=np.uint16)

    expected = builder._finish_builder_tables_python(
        preoutput, fixed, input_bits, output_bits
    )
    actual = native.finish_builder_tables(
        preoutput, fixed, input_bits, output_bits
    )

    assert np.array_equal(actual, expected)


def test_native_prescan_analyzer_matches_python(native):
    random = np.random.default_rng(20260912)
    image = random.integers(100, 62_000, size=(73, 89, 3), dtype=np.uint16)
    image[:5, :, 0] //= 8
    image[-4:, :, 2] = 65_000
    rect = (3, 7, 68, 81)
    exposure = np.asarray((59_536, 43_137, 31_992), dtype=np.float64)
    densities = builder.DEFAULT_DENSITIES

    expected = builder._analyze_prescan_python(image, exposure, densities, rect)
    values = native.analyze_prescan(image, rect, exposure, densities)

    assert tuple(values) == expected.binary_order()


def test_native_preoutput_builder_matches_python(native):
    control_x = np.tile(np.linspace(0.2, 3.3, 32), (3, 1))
    control_y = np.vstack(
        [
            np.linspace(-3.5, 0.1, 32),
            np.linspace(-3.4, 0.2, 32),
            np.linspace(-3.3, 0.3, 32),
        ]
    )
    scalars = np.asarray(
        [
            [-0.69, -2.94, 1.9, -2.90, 1.0, 1.32, 0.23],
            [-0.69, -2.94, 1.9, -2.94, 1.0, 1.98, 0.66],
            [-0.69, -2.94, 1.9, -2.62, 1.0, 2.13, 0.88],
        ],
        dtype=np.float64,
    )
    parameters = builder.BuilderParameters(
        densities=np.zeros(3),
        final_exposures=(1, 1, 1),
        control_x=control_x,
        control_y=control_y,
        top=scalars[0, 0],
        bottom=scalars[0, 1],
        contrast=scalars[0, 2],
        channel_end=scalars[:, 3],
        channel_mix=scalars[:, 4],
        density_at_top=scalars[:, 5],
        high_density=scalars[:, 6],
    )

    expected = builder._build_preoutput_tables_python(parameters)
    actual = native.build_preoutput_tables(scalars, control_x, control_y)

    assert np.array_equal(actual, expected)


def test_native_emulation_curve_matches_python(native):
    random = np.random.default_rng(20260913)
    density = random.uniform(-0.2, 2.8, size=(117, 139, 3)).astype(np.float64)
    curve = load_curve(str(DEFAULT_CURVE))
    low = np.asarray((-0.04, -0.08, -0.08), dtype=np.float64)
    high = np.asarray((1.01, 1.26, 1.13), dtype=np.float64)

    expected = np.rint(
        np.clip(apply_curve(density, curve, (low, high)), 0.0, 1.0) * 65_535.0
    ).astype(np.uint16)
    actual = native.emulation_curve(density, low, high, curve.x, curve.y)

    assert np.array_equal(actual, expected)


def test_native_default_emulation_matches_python(native):
    random = np.random.default_rng(20260915)
    source = random.integers(4, 65_533, size=(211, 257, 3), dtype=np.uint16)
    curve = load_curve(str(DEFAULT_CURVE))
    density_lut = to_density(
        np.arange(65_536, dtype=np.float32) / np.float32(65_535),
        effective_bits=14,
    ).astype(np.float32)
    density = density_lut[source]
    normalized, _reference = normalize_density(density)
    anchors = placement(normalized, curve, applied_crop=0.0)
    expected = np.rint(
        np.clip(apply_curve(normalized, curve, anchors), 0.0, 1.0) * 65_535.0
    ).astype(np.uint16)
    height, width = source.shape[:2]
    dy = min(int(round(height * NIKON_INSET[0])), (height - 1) // 2)
    dx = min(int(round(width * NIKON_INSET[1])), (width - 1) // 2)
    actual = native.emulation_default(
        source,
        density_lut,
        curve.x,
        curve.y,
        (dy, dx, height - dy, width - dx),
        0.1,
        LO_PCT,
        HI_PCT,
        LO_BLEND_W,
        LO_BASE_OFFSET,
    )

    assert np.array_equal(actual, expected)
