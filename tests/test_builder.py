import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from nkcolor.nikon import builder as nikonmd3


RESOURCE = (
    Path(__file__).resolve().parents[1]
    / "src/nkcolor/assets/nikon/md3-resource-0x100CE578.bin"
)
BUILDER_FIXTURE = Path(__file__).with_name("fixtures-nikon-builder-20260902.bin")
LS8000_BUILDER_FIXTURE = Path(__file__).with_name(
    "fixtures-nikon-builder-ls8000-20260910.bin"
)
FIXED_OUTPUT_TABLE = (
    Path(__file__).resolve().parents[1]
    / "src/nkcolor/assets/nikon/nikon-negative-fixed-output-u16le.bin"
)
LS8000_RESOURCE = (
    Path(__file__).resolve().parents[1]
    / "src/nkcolor/assets/nikon/md3-ls8000-characteristic.bin"
)
LS8000_FIXED_OUTPUT_TABLE = (
    Path(__file__).resolve().parents[1]
    / "src/nkcolor/assets/nikon/nikon-ls8000-negative-fixed-output-u16le.bin"
)
BASELINE_OUTPUTS = json.loads(
    Path(__file__).with_name("baseline-outputs-v1.json").read_text()
)


def _read_builder_fixture(path=BUILDER_FIXTURE):
    data = path.read_bytes()
    assert data[:8] == b"NBLD\x01\x00\x00\x00"
    offset = 12

    def take():
        nonlocal offset
        length, = struct.unpack_from("<I", data, offset)
        offset += 4
        value = data[offset : offset + length]
        offset += length
        return value

    descriptor_before = take()
    pixels = take()
    characteristic = take()
    result, = struct.unpack_from("<i", data, offset)
    offset += 4
    descriptor_after = take()
    tables = take()
    assert offset == len(data)
    return descriptor_before, pixels, characteristic, result, descriptor_after, tables


def test_analyzer_matches_ls5000_binary_on_synthetic_picture():
    """Expected values came from direct execution of LS5000.md3:0x100100d0."""
    rng = np.random.default_rng(20260831)
    pixels = rng.integers(100, 62000, size=(37, 41, 3), dtype=np.uint16)
    pixels[:4, :, 0] //= 8
    pixels[-3:, :, 2] = 65000

    result = nikonmd3.analyze_prescan(pixels, rect=(3, 4, 33, 36))

    assert result.binary_order() == (
        256.0, 382.0, 261.0,
        61801.0, 61762.0, 61983.0,
        2292.0, 2264.0, 906.0,
        61801.0, 61762.0, 61983.0,
    )


def test_analyzer_matches_ls8000_binary_on_synthetic_picture():
    """Expected values came from direct execution of LS8000.md3:0x10011c30."""
    rng = np.random.default_rng(20260910)
    pixels = rng.integers(100, 62000, size=(37, 41, 3), dtype=np.uint16)
    pixels[:4, :, 0] //= 8
    pixels[-3:, :, 2] = 65000
    base = np.asarray((275778, 339801, 282416), dtype=np.float64)
    meter = np.asarray((457678, 3298679, 9845379), dtype=np.float64)

    result = nikonmd3.analyze_prescan(
        pixels,
        exposure=base / meter,
        rect=(3, 4, 33, 36),
        variant=nikonmd3.LS8000_BUILDER,
    )

    assert result.binary_order() == (
        539.0, 304.0, 212.0,
        61999.0, 61907.0, 61879.0,
        1605.0, 4478.0, 8715.0,
        61995.0, 61907.0, 61879.0,
    )


def test_characteristic_resource_and_shift_match_binary_layout():
    master, templates = nikonmd3.load_characteristic_resource(RESOURCE)
    assert master[:4].tolist() == [-3.5, -3.4142, -3.2142, -3.0]
    assert templates[:, 0].tolist() == [0.316, 0.737, 0.886]

    shifted_master, shifted = nikonmd3.shift_characteristic(
        master, templates, [0.4, 0.8, 1.0]
    )
    assert np.array_equal(shifted_master, master)
    assert shifted[:, 0].tolist() == [0.4, 0.8, 1.0]
    assert np.allclose(np.diff(shifted, axis=1), np.diff(templates, axis=1))


def test_characteristic_interpolation_holds_ends_and_duplicate_spans():
    master, templates = nikonmd3.load_characteristic_resource(RESOURCE)
    red = templates[0]
    assert nikonmd3.interpolate_characteristic(red, master, red[0] - 1) == master[0]
    assert nikonmd3.interpolate_characteristic(red, master, red[-1] + 1) == master[-1]
    # Red starts with six duplicate x values.  The binary returns the previous
    # y value when it encounters an equal adjacent pair.
    assert nikonmd3.interpolate_characteristic(red, master, red[0]) == master[5]


def test_final_scan_exposure_matches_live_nikon_builder_capture():
    """The values come from the paired LS-5000 capture on 2026-09-02."""
    result = nikonmd3.final_scan_exposures(
        base_exposures=[59536, 43137, 31992],
        meter_exposures=[98805, 171731, 171807],
        balanced_high=[64459, 56935, 46018],
    )
    assert result == (100454, 197670, 244673)


def test_first_negative_meter_exposure_matches_live_capture():
    result = nikonmd3.negative_meter_exposures([59536, 43137, 31992])
    assert result == (98805, 171731, 171807)


def test_portable_builder_matches_every_table_word_from_live_nikon_capture():
    """The fixture is the paired Coolscan V (LS-50) capture from 2026-09-02."""
    before, raw_pixels, characteristic, result, after, captured_tables = (
        _read_builder_fixture()
    )
    assert result == 0
    width, height = struct.unpack_from("<2I", before, 0)
    rect = struct.unpack_from("<4I", before, 8)
    base_exposures = struct.unpack_from("<3I", before, 0x1C)
    meter_exposures = struct.unpack_from("<3I", before, 0x28)

    # Nikon stores four 16-bit values per pixel here.  The capture ends after
    # the final blue value, so restore the unused final padding value.
    pixels = np.frombuffer(raw_pixels + b"\0\0", dtype="<u2").reshape(
        height, width, 4
    )[:, :, :3].copy()
    ranges = nikonmd3.analyze_prescan(
        pixels,
        exposure=base_exposures,
        densities=nikonmd3.DEFAULT_DENSITIES,
        rect=rect,
    )
    assert ranges.binary_order() == (
        5512.0, 2876.0, 4228.0,
        64459.0, 56935.0, 46018.0,
        5512.0, 2876.0, 4228.0,
        64459.0, 56935.0, 46018.0,
    )

    resource = np.frombuffer(characteristic, dtype="<f8").reshape(4, 32)
    parameters = nikonmd3.derive_builder_parameters(
        resource[0],
        resource[1:],
        nikonmd3.DEFAULT_DENSITIES,
        ranges,
        base_exposures,
        meter_exposures,
    )
    assert parameters.final_exposures == struct.unpack_from("<3I", after, 0x34)
    assert np.allclose(
        parameters.densities,
        struct.unpack_from("<3d", after, 0x40),
        rtol=0.0,
        atol=3e-16,
    )
    assert np.allclose(
        parameters.curve_scalars(),
        [
            [-0.6957789097032341, -2.9435, 1.9, -2.904866145121817,
             1.0, 1.3206236914191598, 0.22718900988696136],
            [-0.6957789097032341, -2.9435, 1.9, -2.9435,
             1.0, 1.9871831824750552, 0.6610927391999634],
            [-0.6957789097032341, -2.9435, 1.9, -2.6186595558551944,
             1.0, 2.1334174473648466, 0.8835450273660727],
        ],
        rtol=0.0,
        atol=5e-15,
    )

    fixed = nikonmd3.load_fixed_output_table(FIXED_OUTPUT_TABLE)
    actual = nikonmd3.build_builder_tables(parameters, fixed)
    expected = np.frombuffer(captured_tables, dtype="<u2").reshape(3, 16384)
    assert np.array_equal(actual, expected)
    assert hashlib.sha256(actual.tobytes()).hexdigest() == (
        BASELINE_OUTPUTS["nikon_tables"]["ls50_builder_tables_u16le"]
    )

    unclipped = nikonmd3.build_unclipped_preoutput_tables(parameters)
    exact_preoutput = nikonmd3.build_preoutput_tables(parameters)
    assert np.array_equal(
        np.clip(unclipped, 0, 65535).astype(np.uint16),
        exact_preoutput,
    )
    assert np.any(unclipped > 65535)


def test_portable_builder_matches_every_ls8000_table_word():
    """The fixture is the captured LS-8000 builder record from 2026-09-10."""
    before, raw_pixels, characteristic, result, after, captured_tables = (
        _read_builder_fixture(LS8000_BUILDER_FIXTURE)
    )
    assert result == 0
    width, height = struct.unpack_from("<2I", before, 0)
    rect = struct.unpack_from("<4I", before, 8)
    base_exposures = np.asarray(struct.unpack_from("<3I", before, 0x1C))
    meter_exposures = np.asarray(struct.unpack_from("<3I", before, 0x28))
    pixels = np.frombuffer(raw_pixels, dtype="<u2").reshape(height, width, 3).copy()

    ranges = nikonmd3.analyze_prescan(
        pixels,
        exposure=base_exposures / meter_exposures,
        densities=nikonmd3.DEFAULT_DENSITIES,
        rect=rect,
        variant=nikonmd3.LS8000_BUILDER,
    )
    assert ranges.binary_order() == (
        2282.0, 4294.0, 6966.0,
        34122.0, 57586.0, 56450.0,
        2282.0, 4294.0, 6966.0,
        34122.0, 57586.0, 56450.0,
    )

    resource = np.frombuffer(characteristic, dtype="<f8").reshape(4, 32)
    parameters = nikonmd3.derive_builder_parameters(
        resource[0],
        resource[1:],
        nikonmd3.DEFAULT_DENSITIES,
        ranges,
        base_exposures,
        meter_exposures,
        variant=nikonmd3.LS8000_BUILDER,
    )
    assert parameters.final_exposures == struct.unpack_from("<3I", after, 0x34)
    assert np.allclose(
        parameters.densities,
        struct.unpack_from("<3d", after, 0x40),
        rtol=0.0,
        atol=3e-16,
    )

    disk_master, disk_templates = nikonmd3.load_characteristic_resource(
        LS8000_RESOURCE,
        expected_sha256=nikonmd3.LS8000_RESOURCE_SHA256,
    )
    assert np.array_equal(resource[0], disk_master)
    assert np.array_equal(resource[1:], disk_templates)
    fixed = nikonmd3.load_fixed_output_table(
        LS8000_FIXED_OUTPUT_TABLE,
        expected_sha256=nikonmd3.LS8000_FIXED_OUTPUT_TABLE_SHA256,
    )
    actual = nikonmd3.build_builder_tables(parameters, fixed)
    expected = np.frombuffer(captured_tables, dtype="<u2").reshape(3, 16384)
    assert np.array_equal(actual, expected)
    assert hashlib.sha256(actual.tobytes()).hexdigest() == (
        BASELINE_OUTPUTS["nikon_tables"]["ls8000_builder_tables_u16le"]
    )


def test_black_point_override_keeps_nikon_exact_by_default_and_moves_only_the_black():
    """The test chart correction's roll black point (2026-10-30) is optional;
    without it the builder stays Nikon's."""
    before, raw_pixels, characteristic, _result, _after, _tables = _read_builder_fixture()
    width, height = struct.unpack_from("<2I", before, 0)
    rect = struct.unpack_from("<4I", before, 8)
    base_exposures = struct.unpack_from("<3I", before, 0x1C)
    meter_exposures = struct.unpack_from("<3I", before, 0x28)
    pixels = np.frombuffer(raw_pixels + b"\0\0", dtype="<u2").reshape(height, width, 4)[:, :, :3].copy()
    ranges = nikonmd3.analyze_prescan(pixels, exposure=base_exposures, densities=nikonmd3.DEFAULT_DENSITIES, rect=rect)
    resource = np.frombuffer(characteristic, dtype="<f8").reshape(4, 32)
    args = (resource[0], resource[1:], nikonmd3.DEFAULT_DENSITIES, ranges, base_exposures, meter_exposures)
    exact = nikonmd3.derive_builder_parameters(*args)
    same = nikonmd3.derive_builder_parameters(*args, black_densities=exact.high_density)
    assert np.array_equal(same.channel_end, exact.channel_end) and same.top == exact.top
    moved = nikonmd3.derive_builder_parameters(*args, black_densities=exact.high_density + 0.05)
    assert np.array_equal(moved.control_x, exact.control_x)
    assert np.all(moved.channel_end > exact.channel_end)
    # 2026-11-23 (user direction: "we should not be clipping the black
    # point"): a black denser than the frame's thinnest pixel leaves full
    # scale at that pixel, so the pixel is not clipped flat at the black
    assert np.array_equal(moved.high_density, exact.high_density)
    assert moved.final_exposures == tuple(
        int(v) for v in np.trunc(np.asarray(base_exposures, dtype=np.float64) * 10.0 ** exact.high_density)
    )
    # 2026-11-08 (user report: "shadows still blue purple"): a black thinner
    # than the frame's thinnest pixel sits at full scale, in the table and in
    # the scan exposure, so it is reachable
    black = exact.high_density - 0.05
    thinner = nikonmd3.derive_builder_parameters(*args, black_densities=black)
    assert np.array_equal(thinner.high_density, black)
    assert thinner.final_exposures == tuple(
        int(v) for v in np.trunc(np.asarray(base_exposures, dtype=np.float64) * 10.0 ** black)
    )


def _black_fixture_args():
    before, raw_pixels, characteristic, _result, _after, _tables = _read_builder_fixture()
    width, height = struct.unpack_from("<2I", before, 0)
    rect = struct.unpack_from("<4I", before, 8)
    base_exposures = struct.unpack_from("<3I", before, 0x1C)
    meter_exposures = struct.unpack_from("<3I", before, 0x28)
    pixels = np.frombuffer(raw_pixels + b"\0\0", dtype="<u2").reshape(height, width, 4)[:, :, :3].copy()
    ranges = nikonmd3.analyze_prescan(pixels, exposure=base_exposures, densities=nikonmd3.DEFAULT_DENSITIES, rect=rect)
    resource = np.frombuffer(characteristic, dtype="<f8").reshape(4, 32)
    return pixels, ranges, (resource[0], resource[1:], nikonmd3.DEFAULT_DENSITIES, ranges, base_exposures, meter_exposures)


def test_no_meter_pixel_passes_full_scale_with_a_roll_black():
    """User direction, 2026-11-23: "we should not be clipping the black
    point". With a roll black, no meter code, inside Nikon's rectangle or
    out of it, lands past full scale, on either builder; the black and the
    curves do not move."""
    pixels, ranges, args = _black_fixture_args()
    base = np.asarray(args[4], dtype=np.float64)
    meter = np.asarray(args[5], dtype=np.float64)
    whole = nikonmd3.thinnest_meter_codes(pixels)
    assert np.all(whole >= np.asarray(ranges.high))
    for variant in (nikonmd3.SMALL_SCANNER_BUILDER, nikonmd3.LS8000_BUILDER):
        plain = nikonmd3.derive_builder_parameters(*args, variant=variant)
        for shift in (0.0, 0.05, 0.3):
            black = np.asarray(plain.high_density) + shift
            no_meter = nikonmd3.derive_builder_parameters(*args, variant=variant, black_densities=black)
            params = nikonmd3.derive_builder_parameters(
                *args, variant=variant, black_densities=black, meter_high=whole
            )
            assert np.array_equal(params.channel_end, no_meter.channel_end)
            assert np.array_equal(params.control_y, no_meter.control_y)
            assert params.top == no_meter.top and params.bottom == no_meter.bottom
            # The whole meter's thinnest code, at the chosen exposure, fits
            selected = np.asarray(params.final_exposures, dtype=np.float64)
            assert np.all(whole * selected / meter <= 65535.0 * (1 + 1e-9)), (variant.name, shift)
            assert np.all(np.asarray(params.high_density) <= np.log10(65535.0 / (whole * base / meter)) + 1e-12)


def test_the_whole_meter_widens_full_scale_only_with_a_roll_black():
    _pixels, ranges, args = _black_fixture_args()
    exact = nikonmd3.derive_builder_parameters(*args)
    wide = np.asarray(ranges.high, dtype=np.float64) * 1.2
    # Nikon's own path never reads it
    ignored = nikonmd3.derive_builder_parameters(*args, meter_high=wide)
    assert ignored.final_exposures == exact.final_exposures
    assert np.array_equal(ignored.high_density, exact.high_density)
    black = np.asarray(exact.high_density) + 0.05
    widened = nikonmd3.derive_builder_parameters(*args, black_densities=black, meter_high=wide)
    assert np.allclose(widened.high_density, np.asarray(exact.high_density) - np.log10(1.2))


def test_thinnest_meter_codes_skip_the_rail():
    codes = np.zeros((2, 3, 3), dtype=np.uint16)
    codes[0, 0] = (65535, 400, 65535)
    codes[0, 1] = (30000, 65535, 20)
    codes[1, 2] = (100, 41000, 65535)
    assert nikonmd3.thinnest_meter_codes(codes).tolist() == [30000.0, 41000.0, 20.0]
    # A channel with every code on the rail says nothing: code 1
    assert nikonmd3.thinnest_meter_codes(np.full((1, 1, 3), 65535, dtype=np.uint16)).tolist() == [1.0, 1.0, 1.0]


def test_balance_override_keeps_nikon_exact_by_default_and_moves_only_red_and_blue():
    """The editor's manual colour balance (2026-11-02) is optional; without it
    the builder stays Nikon's. With Nikon's own shifts it gives Nikon's result."""
    before, raw_pixels, characteristic, _result, _after, _tables = _read_builder_fixture()
    width, height = struct.unpack_from("<2I", before, 0)
    rect = struct.unpack_from("<4I", before, 8)
    base_exposures = struct.unpack_from("<3I", before, 0x1C)
    meter_exposures = struct.unpack_from("<3I", before, 0x28)
    pixels = np.frombuffer(raw_pixels + b"\0\0", dtype="<u2").reshape(height, width, 4)[:, :, :3].copy()
    ranges = nikonmd3.analyze_prescan(pixels, exposure=base_exposures, densities=nikonmd3.DEFAULT_DENSITIES, rect=rect)
    resource = np.frombuffer(characteristic, dtype="<f8").reshape(4, 32)
    args = (resource[0], resource[1:], nikonmd3.DEFAULT_DENSITIES, ranges, base_exposures, meter_exposures)
    exact = nikonmd3.derive_builder_parameters(*args)
    red_shift = float(np.median(exact.control_y[1] - exact.control_y[0]))
    blue_shift = float(np.median(exact.control_y[2] - exact.control_y[1]))
    same = nikonmd3.derive_builder_parameters(*args, balance_shifts=(red_shift, blue_shift))
    assert np.allclose(same.control_y, exact.control_y, rtol=0.0, atol=1e-12)
    assert np.array_equal(
        nikonmd3.build_preoutput_tables(same), nikonmd3.build_preoutput_tables(exact)
    )
    off = nikonmd3.derive_builder_parameters(*args, balance=False)
    zero = nikonmd3.derive_builder_parameters(*args, balance_shifts=(0.0, 0.0))
    assert np.array_equal(zero.control_y, off.control_y)
    assert np.array_equal(zero.control_y[1], exact.control_y[1])
    moved = nikonmd3.derive_builder_parameters(*args, balance_shifts=(red_shift + 0.1, blue_shift))
    assert np.allclose(moved.control_y[0], exact.control_y[0] - 0.1, rtol=0.0, atol=1e-12)
    assert np.array_equal(moved.control_y[1], exact.control_y[1])
    assert np.allclose(moved.control_y[2], exact.control_y[2], rtol=0.0, atol=1e-12)
