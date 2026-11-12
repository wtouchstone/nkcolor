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

`fringe.rs` (2026-11-11) runs the colour fringe correction of the Edit tab
"Lens correction": the measurement and the correction of `nkcolor.lens_fringe`.
It writes the OpenCV operations of the reference in Rust (Gaussian blur, area
reduction, resampling on OpenCV's 1/32 pixel grid, phase correlation with a
mixed-radix Fourier transform). It is close to the reference but not bit for
bit: on six full-size frames the scale agreed within 0.001 ppm, the loss
within 0.0002 and the corrected picture within 32 of 65535. It uses at most
two threads (`parallel::run_small`). Run `pytest tests/test_lens_fringe_native.py`
for the comparison.

`formats/` (2026-11-11) reads, checks and writes the packed TIFF. It holds
the reader and the writer of `nkcolor.packed_tiff` and
`nkcolor.packed_reader`, the member cache, the verification receipts and the
file hashes of a capture folder. Python calls it through one C entry point,
`nkcolor_formats_call`, from `nkcolor.native_formats`. It copies the parts of
Python's `json` and `zipfile` and of `tifffile` that these files use, so the
files it writes are the same bytes as the Python reference writes. Reads go
in bounded 4 MiB blocks; no file is loaded whole. Run
`pytest tests/test_packed_native_parity.py` for the comparison.

`codecs/` (2026-11-11) holds the server's image codecs and reductions:
OpenCV's area reduction (`resize.rs`), the JPEG writer and reader of
libjpeg-turbo (`jpeg.rs`), the PNG files of OpenCV with libpng and of the
server's `encode_png` (`png.rs`, with the C zlib 1.3.1 of `libz-sys`), the
export TIFF of tifffile (`tiff.rs`, with libdeflate 1.25, the LZW of
imagecodecs and zstd 1.5.7) and the WebP export (`webp.rs`, with libwebp
1.6.0 in `third_party/libwebp`, compiled by `build.rs`). Python calls it
through `nkcolor.native_codecs`. Every file and every reduced picture is the
same bytes as the Python reference in `nkcolor.codecs_reference` (OpenCV
4.12, imagecodecs 2026.8.16, tifffile 2026.8.23), on ARM and on x86-64.
OpenCV's area reduction differs between the two: its ARM build fuses a
scalar multiply and add, and `resize.rs` does the same on ARM only. Run
`pytest tests/test_native_codecs.py` for the comparison. The Windows
cross-build needs `rustup component add llvm-tools` for `llvm-lib`.

Run the Rust component tests with `cargo test --release`. Run the cross-language
tests with `pytest tests/test_native_core.py`. Run the performance comparison
with `python tools/benchmark_native_core.py`.
