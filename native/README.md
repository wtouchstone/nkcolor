# nkcolor native core

This library runs exact image operations without Python array intermediates.
It contains the captured Nikon CML4 operations, preview reduction, RGB table
application, output edits, display conversion, and the final Nikon builder
table combination. Python loads it when the platform library is present. The
Python implementations remain the reference and fallback.

Since 2026-11-03 it also runs the roll analysis (`roll.rs`: light split,
neutral weights, grey-scale search; the chart detector was removed on
2026-11-03) and the per-frame
banding measurement and correction (`banding.rs`). `npy.rs` reproduces
NumPy's own arithmetic order (block-wise pairwise sums, linear percentiles,
`interp`), so these match the Python reference with NumPy 2 to the bit,
except the grey-scale smoothing: NumPy hands that sum to the platform's BLAS,
and the two agree to about 1e-15. `analysis.rs` holds their C entry points.
Run `pytest tests/test_native_analysis.py` for the comparison.

`precalibration.rs` (2026-11-03) runs the per-pixel steps before Nikon's
tables: the scan put at Nikon Scan's exposures, the pre-calibration density
curves and matrix with the scan-code conversion around them, and the meter
image's 0.1 and 99.9 density percentiles. These match the Python reference
to the bit in NumPy 1 and NumPy 2 (the percentile follows the running
NumPy's float32 or float64 interpolation). Run
`pytest tests/test_native_precalibration.py` for the comparison.

Run the Rust component tests with `cargo test --release`. Run the cross-language
tests with `pytest tests/test_native_core.py`. Run the performance comparison
with `python tools/benchmark_native_core.py`.
