# nkcolor architecture

## System split

- `nkscan` owns scanner access: commands, metering, exposure, focus, film
  transport, infrared and dust removal. Its nkcolor fork changes are in
  `nkscan/NKCOLOR.md`.
- `nkcolor` owns colour. `nkcolor.nikon` is the exact Nikon reconstruction
  from full capture evidence. `nkcolor.emulation` is the fitted pixels-only
  approximation for a TIFF without that evidence. `nkcolor.nikon` never
  imports `nkcolor.emulation`.
- `nkcolor-webui` owns projects, scheduling, caches, saved edits, the output
  edits, and the browser.

Normal scans use `nkscan`. Nikon Scan is only a calibration and validation
tool. The only normal input and capture output is the nkcolor packed TIFF
(`capture-format.md`). Capture data stays out of Git.

## Image path

```text
packed TIFF (scan, meter images, exposures, scanner records)
  -> scanner profile and immutable frame context
  -> film process correction, density curves, crosstalk matrix,
     shadow colour roll-off (pre-calibration)
  -> Nikon's frame setup: exposures and tables from the corrected meter
  -> Nikon's tables on the scan, optional highlight recovery,
     optional LS-5000 black rules on an LS-8000 frame
  -> Digital DEE (ROC and GEM stay off)
  -> optional Nikon CMS (CML4)
  -> post-CMS 16-bit image, handed to the Web UI
```

A slide goes through Nikon's slide tables in place of the negative path.
nkcolor ends at the post-CMS 16-bit image: `NikonEditSession.render_post_cms()`
for a reduced preview and `render_full_base()` at full size. The output edits
(tone curves with Nikon's Curves gamma, brightness, contrast, RGB balance,
temperature, HSL, LCH and grading) live in `nkcolor_webui.output_edit`.

## Components

`COMPONENTS.toml` at the workspace root is the source of truth for each
component's paths, public interface, required tests and lock state. Run
`tools/check_component_boundaries.py --changed-file <path>` before a change.

| Area | Modules |
|---|---|
| Acquisition | `acquire.py` runs the `nkscan` command line. `capture.py` packages its output and reads the meter record (`analyzer_rect=`). |
| Packed TIFF | `packed_tiff.py`, `packed_reader.py`, `native_formats.py`; Rust `native/src/formats/` |
| Image primitives | `nkcolor.image`: curves, reduced sizes, 16-bit to 8-bit |
| Scanner profiles and assets | `nikon/profiles.py` (families, asset hashes, meter rectangle, CMS profile), `nikon/assets.py` (`NikonAssetCache`) |
| Frame context | `nikon/frame_context.py`: meter pixels, exposures, profile, analysis rectangle, density reference; read-only arrays |
| Pre-calibration | `nikon/process_correction.py` (film base, slopes, light, lift), `nikon/roll_negative.py` (roll film base), `nikon/grey_line.py` (Nikon's grey line, chart path, one neutralizing curve), `roll_grey.py` (roll grey scale), `roll_light.py` (tungsten frames), `test_chart.py`, `density_curves.py`, `density_bounds.py`, `nikon/precalibration.py` (curves, matrix, shadow roll-off, `PrecalibrationModel`) |
| Nikon's frame setup | `nikon/builder.py`, `nikon/build_cache.py`; Rust `native/src/builder.rs` |
| Inversion | `nikon/inversion.py` (`NikonRenderer`), `nikon/custom_recovery.py` (highlight recovery, not Nikon's), `nikon/ls5000_black.py` (optional, not Nikon's) |
| Slides | `nikon/slides.py`; Rust `native/src/slides.rs` |
| Enhancement | `nikon/enhancement.py`, `nikon/dee.py`, `nikon/dee_core.py`; Rust `native/src/dee.rs`. `roc.py` and `gem.py` hold unverified code that the stage does not run. |
| Nikon CMS | `nikon/cml4.py`; Rust in `native/src/lib.rs` |
| Editor | `nikon/edit.py` (`EditSettings`, `NikonEditSession`), `nikon/pipeline.py` |
| Per-frame corrections | `banding_frame.py` (multi-line CCD banding from the scan's own pixels), `lens_fringe.py` (colour fringe); Rust `banding.rs`, `fringe.rs` |
| Export encoders | Rust `native/src/codecs/` (TIFF, PNG, JPEG, WebP, gray, ICC, resize) |
| Native bridge | `native_core.py`, `native_pixels.py`, `native_codecs.py`, `native_prepare.py`, `acceleration.py` |
| Pixels-only emulation | `nkcolor.emulation` (`emulation.md`) |

## Native library

All production image work runs in the Rust library under `native/src`
(`rust-core.md`). The server needs it. When it does not load, each image step
stops with the reason (HTTP 503 in the Web UI). The Python modules are the
references for the tests. A Python reference runs only in tests
(`NKCOLOR_TEST_PYTHON_REFERENCE`) or for a step registered as not exact.

## nkscan

- `nkcolor nikon acquire <folder> --nkscan <path>` runs the `nkscan` command
  line (`acquire.py`). Build it in `nkscan/` with
  `cargo build --release --features cli`.
- Use the nkcolor fork of nkscan, not the PyPI release. The meter evidence
  (`scan --meter`, `--nikon-meter`, the meter record) exists only in the
  fork.
- The Web UI uses the `nkscan` Python binding for discovery and previews and
  the command line for final scans (`nkcolor_webui/scanner.py`).
- nkscan's infrared dust removal follows openICE (`nkscan/src/dust.rs`). It
  calibrates from a reduced copy of the main pass's red and infrared, not
  from Nikon's separate low-resolution pass (`nkscan/src/scan/clean.rs`). It
  does not try to match Nikon's Digital ICE bit for bit.
