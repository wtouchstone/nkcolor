# Rust core

All production image work runs in the Rust library under `native/src`. Python
keeps the public interface, capture loading, settings validation, and the
reference implementations that the tests compare with. The server needs the
native library. It never changes to Python without a word. A Python reference
runs only in tests (`NKCOLOR_TEST_PYTHON_REFERENCE`, or
`native_core.python_reference_for_tests()`) or through the `pythonReference`
preference for a step registered as not exact (`native_core.register_step(...,
exact=False)`). `NKCOLOR_DISABLE_NATIVE_CORE=1` treats the library as missing,
for tests. `/api/status` reports, under `native`, the library and the
implementation of each step.

## Ported components

Each port gives the same bytes as its Python reference.

| Component | Rust (file or function) | Exact comparison |
| --- | --- | --- |
| Preview reduction | `nkcolor_block_average_rgb16` | All output pixels |
| Nikon meter analysis | `nkcolor_analyze_prescan_rgb16`, `_variant_` | All 12 measured limits |
| Nikon's frame setup tables | `builder.rs`: `nkcolor_build_preoutput_tables`, `nkcolor_finish_builder_tables` | Every table word |
| Nikon RGB table application | `nkcolor_rgb16_lut` | All output pixels |
| Scan exposure scaling | `nkcolor_scale_scan_codes`, `analysis.rs`: `nkcolor_scale_exposures_rgb16` | All output codes |
| Pre-calibration curves and matrix | `precalibration.rs`; entry points `nkcolor_correct_linear_f32`, `nkcolor_corrected_codes_rgb16`, `nkcolor_meter_percentiles_f32` in `analysis.rs` | All output values |
| Shadow colour roll-off | `rolloff.rs` (also compiled for the browser) | All output values |
| Roll film base, prepare | `prepare.rs`: `nkcolor_film_base_rgb16`, `nkcolor_roll_densities`, `nkcolor_neutral_mask`, `nkcolor_density_bounds` | Every value |
| Roll grey scale, light, slopes | `roll.rs`, `analysis.rs`: `nkcolor_roll_neutral_weights`, `nkcolor_roll_grey_scale`, `nkcolor_roll_light`, `nkcolor_roll_slope_factors` | Grey scale to about 1e-15 (the NumPy reference sums through BLAS) |
| Test chart | `chart.rs`: `nkcolor_chart_find_patches`, `_patch_colour`, `_warp`, `_view_codes` | All output values |
| Editor curve evaluation | `nkcolor_curve_f32` | All output values |
| Output curves and grading | `nkcolor_output_edit_rgb16` | All output pixels |
| LCH and HSL output edits | `lch.rs`: `nkcolor_lch_rgb16` | All output pixels |
| 16-bit display conversion | `nkcolor_rgb16_to_rgb8` | Every 16-bit code |
| Highlight recovery | `nkcolor_highlight_render_rgb16`, `_samples_rgb16`, `_extend_tables`, `nkcolor_percentile_f64` | All pixels, samples and table values |
| Digital DEE | `dee.rs`: `nkcolor_dee_analyze_rgb16`, `nkcolor_dee_apply_rgb16` | Analysis values, all output pixels |
| Nikon CML4 | `nkcolor_cml4_apply`, `nkcolor_cml4_apply_variant` | All output pixels |
| Slide tables | `slides.rs`: `nkcolor_slide_tables` | Every table entry |
| Banding | `banding.rs`: `nkcolor_banding_measure`, `nkcolor_banding_apply` | All output pixels |
| Colour fringe correction | `fringe.rs`: `nkcolor_fringe_measure`, `nkcolor_fringe_apply` | All output pixels |
| Automatic crop | `autocrop/`: `nkcolor_autocrop_detect` | Detected edges |
| Fine rotation (bilinear) | `nkcolor_rotate_bilinear` | All output pixels |
| Pixels-only emulation | `emulation.rs`: `nkcolor_emulation_curve_rgb16`, `nkcolor_emulation_default_rgb16` | All output pixels |
| Packed TIFF and caches | `formats/`: `nkcolor_formats_call` | Same file bytes as the Python writer |
| Export encoders | `codecs/`: TIFF, PNG, JPEG, WebP, Grayscale, ICC embed, resize | Encoded bytes |

The LCH port copies NumPy's float32 `np.sin` and `np.cos` algorithm, because
NumPy does not call the C library for them. Run the pixel tests under the
workspace interpreter (NumPy 1.24) and the shipped build interpreter (NumPy
2.2). Several Python references write out NumPy 2.2's order of operations so
that both NumPy versions give the shipped result.

Tests: Rust unit tests check each operation alone.
`tests/test_native_core.py` and `tests/test_native_pixel_steps.py` compare
Rust with the Python reference on deterministic data. The frame setup fixtures (`tests/fixtures-nikon-builder-*`)
check every Nikon table word against a captured Nikon result.

## Performance test

```sh
PYTHONPATH=src python tools/benchmark_native_core.py
```

It reports the median Python and Rust time for each component, after it
checks every output.

## Threads and GPU

- Native steps first copy a memory-mapped scan into memory on one thread, in
  file order (`native_core._in_memory`). Parallel reads of a mapped 375 MB
  scan took about 40 s per frame on a Windows hard disk, against 3.4 s for
  the same file in memory.

- The CPU pool uses at most eight threads and leaves two logical processors
  for the server and foreground work. `NKCOLOR_CPU_THREADS` sets another
  count (`native/src/parallel.rs`).
- Background work such as the colour fringe correction uses a second pool of
  at most two threads.
- The Web UI launcher runs a one-time CPU and GPU check of the Nikon RGB
  table application and the 16-bit to 8-bit conversion against the CPU
  result. It stores the choice in the operating system's nkcolor cache
  folder. `NKCOLOR_DISABLE_GPU=1` forces the CPU path. An adapter without
  compute-shader support is skipped. The CPU path is always available.
