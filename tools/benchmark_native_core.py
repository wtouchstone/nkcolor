#!/usr/bin/env python3
"""Compare the Python reference and Rust core image operations."""

from __future__ import annotations

import argparse
import hashlib
from statistics import median
from time import perf_counter

import numpy as np

from nkcolor.native_core import get_native_core
from nkcolor.nikon import builder
from nkcolor.image import block_average_python, evaluate_curve_python, rgb16_to_rgb8_python
from nkcolor.nikon.lookup import apply_rgb_tables_python


def measure(function, repeats):
    samples = []
    result = None
    for _ in range(repeats):
        started = perf_counter()
        result = function()
        samples.append((perf_counter() - started) * 1000.0)
    return result, median(samples)


def report(name, python_result, python_ms, rust_result, rust_ms):
    if not np.array_equal(python_result, rust_result):
        raise RuntimeError(f"{name} changed pixels")
    digest = hashlib.sha256(rust_result.tobytes()).hexdigest()[:16]
    print(
        f"{name}: python={python_ms:.3f} ms rust={rust_ms:.3f} ms "
        f"speedup={python_ms / rust_ms:.2f}x sha256={digest}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, default=1536)
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()

    native = get_native_core()
    if native is None:
        raise SystemExit("Build and install the nkcolor native library first.")

    random = np.random.default_rng(20260908)
    image = random.integers(
        0, 65_536, size=(args.height, args.width, 3), dtype=np.uint16
    )
    native_codes = np.right_shift(image, 2)
    native_tables = random.integers(0, 65_536, size=(3, 16_384), dtype=np.uint16)
    fixed = random.integers(0, 65_536, size=65_536, dtype=np.uint16)
    preoutput = random.integers(0, 65_536, size=(3, 65_536), dtype=np.uint16)
    meter = random.integers(100, 62_000, size=(425, 281, 3), dtype=np.uint16)
    exposure = np.asarray((59_536, 43_137, 31_992), dtype=np.float64)
    densities = builder.DEFAULT_DENSITIES
    rect = (50, 36, 375, 245)

    python_result, python_ms = measure(
        lambda: block_average_python(image, 1000), args.repeats
    )
    step = max(1, int(round(max(image.shape[:2]) / 1000.0)))
    rust_result, rust_ms = measure(
        lambda: native.block_average(image, step), args.repeats
    )
    report("block_average", python_result, python_ms, rust_result, rust_ms)

    curve_points = ((0.0, 0.0), (0.2, 0.08), (0.55, 0.7), (1.0, 1.0))
    curve_input = image[..., 0].astype(np.float32) / np.float32(65_535.0)
    python_result, python_ms = measure(
        lambda: evaluate_curve_python(curve_input, curve_points), args.repeats
    )
    rust_result, rust_ms = measure(
        lambda: native.curve_f32(curve_input, curve_points), args.repeats
    )
    report("editor_curve", python_result, python_ms, rust_result, rust_ms)

    python_result, python_ms = measure(
        lambda: apply_rgb_tables_python(native_codes, native_tables), args.repeats
    )
    rust_result, rust_ms = measure(
        lambda: native.rgb16_lut(native_codes, native_tables), args.repeats
    )
    report("nikon_table_lookup", python_result, python_ms, rust_result, rust_ms)

    python_result, python_ms = measure(
        lambda: rgb16_to_rgb8_python(image), args.repeats
    )
    rust_result, rust_ms = measure(
        lambda: native.rgb16_to_rgb8(image), args.repeats
    )
    report("rgb16_to_rgb8", python_result, python_ms, rust_result, rust_ms)

    python_result, python_ms = measure(
        lambda: builder._finish_builder_tables_python(preoutput, fixed, 14, 14),
        args.repeats,
    )
    rust_result, rust_ms = measure(
        lambda: native.finish_builder_tables(preoutput, fixed, 14, 14),
        args.repeats,
    )
    report("builder_finish", python_result, python_ms, rust_result, rust_ms)

    python_ranges, python_ms = measure(
        lambda: builder._analyze_prescan_python(meter, exposure, densities, rect),
        args.repeats,
    )
    rust_values, rust_ms = measure(
        lambda: native.analyze_prescan(meter, rect, exposure, densities),
        args.repeats,
    )
    expected_values = np.asarray(python_ranges.binary_order())
    report("prescan_analyzer", expected_values, python_ms, rust_values, rust_ms)

    control_x = np.tile(np.linspace(0.2, 3.3, 32), (3, 1))
    control_y = np.vstack([np.linspace(-3.5 + c * 0.1, 0.1 + c * 0.1, 32) for c in range(3)])
    scalars = np.asarray(
        [
            [-0.69, -2.94, 1.9, -2.90, 1.0, 1.32, 0.23],
            [-0.69, -2.94, 1.9, -2.94, 1.0, 1.98, 0.66],
            [-0.69, -2.94, 1.9, -2.62, 1.0, 2.13, 0.88],
        ]
    )
    parameters = builder.BuilderParameters(
        np.zeros(3), (1, 1, 1), control_x, control_y,
        scalars[0, 0], scalars[0, 1], scalars[0, 2], scalars[:, 3],
        scalars[:, 4], scalars[:, 5], scalars[:, 6],
    )
    python_result, python_ms = measure(
        lambda: builder._build_preoutput_tables_python(parameters), args.repeats
    )
    rust_result, rust_ms = measure(
        lambda: native.build_preoutput_tables(scalars, control_x, control_y),
        args.repeats,
    )
    report("preoutput_builder", python_result, python_ms, rust_result, rust_ms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
