# Rust core

The Rust library accelerates exact image operations. Python keeps the public
interface, capture loading, settings validation, and reference implementations.
The program uses Python automatically when the native library is absent.

## Ported components

| Component | Rust function | Exact comparison |
| --- | --- | --- |
| Preview reduction | `nkcolor_block_average_rgb16` | All output pixels |
| Nikon meter analysis | `nkcolor_analyze_prescan_rgb16` | All 12 measured limits |
| Intermediate builder tables | `nkcolor_build_preoutput_tables` | Every table word |
| Final builder table combination | `nkcolor_finish_builder_tables` | Every table word |
| Nikon RGB table application | `nkcolor_rgb16_lut` | All output pixels |
| Normal scan exposure scaling | `nkcolor_scale_scan_codes` | All output codes |
| Editor curve evaluation | `nkcolor_curve_f32` | All output values |
| Output curves and grading | `nkcolor_output_edit_rgb16` | All output pixels |
| 16-bit display conversion | `nkcolor_rgb16_to_rgb8` | Every possible 16-bit code |
| Pixels-only curve application | `nkcolor_emulation_curve_rgb16` | All output pixels |
| Normal pixels-only inversion | `nkcolor_emulation_default_rgb16` | All output pixels |
| Nikon CML4 | `nkcolor_cml4_apply` | All output pixels |
| Fine rotation (bilinear) | `nkcolor_rotate_bilinear` | All output pixels |
| Highlight recovery render | `nkcolor_highlight_render_rgb16` | All output pixels |
| Highlight white point | `nkcolor_highlight_samples_rgb16`, `nkcolor_percentile_f64` | Every sample, the white point |
| Highlight recovery tables | `nkcolor_highlight_extend_tables` | Every table value |
| LCH and HSL output edits | `nkcolor_lch_rgb16` | All output pixels |
| Digital DEE | `nkcolor_dee_analyze_rgb16`, `nkcolor_dee_apply_rgb16` | Analysis values, all output pixels |

The pixel steps of port step 3 (2026-11-11) are bound in
`src/nkcolor/native_pixels.py`. Their tests are
`tests/test_native_pixel_steps.py` (highlight recovery, DEE, NumPy's float32
sine and cosine), `nkcolor-webui/tests/test_native_rotation.py` and
`nkcolor-webui/tests/test_native_lch.py`. Run them under the workspace
interpreter (NumPy 1.24) and the shipped build interpreter (NumPy 2.2).
The LCH port copies NumPy's float32 `np.sin` and `np.cos` algorithm, because
NumPy does not call the C library for them.

Rust unit tests check each operation in isolation. `tests/test_native_core.py`
compares Rust with the Python reference on deterministic data. The existing
builder fixture checks every generated Nikon table word against a captured
Nikon result. The existing edit test checks the complete rendered image hash.

## Performance test

Run:

```sh
PYTHONPATH=src python tools/benchmark_native_core.py
```

The test reports the median Python and Rust time for each component. It also
checks every output before it reports a result. Use
`NKCOLOR_DISABLE_NATIVE_CORE=1` to test the Python fallback.

The Web UI launcher also runs a one-time local CPU and GPU test. It checks two
compute shaders against the CPU result. It stores the selected operations in
the operating system's nkcolor cache folder. `NKCOLOR_DISABLE_GPU=1` forces the
CPU path. An adapter without compute-shader support is reported and skipped
before a pipeline is created. The CPU path always remains available.

The GPU test covers the Nikon RGB table application and the final 16-bit to
8-bit conversion. The selected CPU path uses one bounded Rust thread pool for
large arrays. By default, this pool uses at most eight threads and leaves two
logical processors for the server and foreground work. `NKCOLOR_CPU_THREADS`
can set a different native thread count.

## Remaining Python work

Custom pre-calibration matrix work and the remaining Nikon density correction
still run in Python. These floating-point operations affect final integer
pixels. Port each operation only with a direct result comparison and a complete
render comparison.
