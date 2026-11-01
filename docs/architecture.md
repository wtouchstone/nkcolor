# nkcolor architecture

`nkcolor` owns color processing. It does not control the scanner or the Web
UI. The Python interfaces define the required results. The optional Rust code
must produce the same results.

## Main Nikon path

```text
packed capture
  -> scanner profile and immutable frame context
  -> pre-calibration model and Nikon tables
  -> Nikon inversion
  -> optional Nikon CMS
  -> shared output edits
  -> preview or full-resolution pixels
```

The exact Nikon path does not import the pixels-only emulation path.

## Image primitives

`nkcolor.image` owns operations that are useful to more than one color path.
It validates and evaluates curves. It builds reduced image sizes. It also
converts 16-bit RGB pixels to 8-bit RGB pixels with the saved rounding rule.

This component does not own Nikon state or output settings. Its public
functions are exported from `nkcolor.image`. Its state is `stable` in
`COMPONENTS.toml`.

## Output edits

nkcolor has no output-edit stage. It ends with the post-CMS 16-bit image:
`NikonEditSession.render_post_cms()` for a reduced preview and
`render_full_base()` at full size. `EditSettings` ignores the saved `output`
object.

The output edits (tone curves with Nikon's Curves gamma, brightness, contrast,
RGB balance, temperature, LCh edits, and grading) live in the Web UI package
`nkcolor_webui.output_edit` (user direction, 2026-10-09). The Web UI applies
them after nkcolor. That package does not import nkcolor. Its `native.py`
adapter alone reaches for the optional native kernels `curve_f32` and
`output_edit` in this library.

## Nikon scanner profiles and assets

`nkcolor.nikon.profiles` maps a supported scanner family to its verified
builder variant, asset hashes, meter rectangle, and CMS profile.
`nkcolor.nikon.assets` loads the matching immutable tables once and shares
them through `NikonAssetCache`.

Profiles and assets do not own frame pixels or edit state. This component is
`stable`. The underlying Nikon builder data and builder implementation are
`locked`.

## Nikon frame context

`nkcolor.nikon.frame_context` extracts the fixed data for one capture. A
`NikonFrameContext` holds the meter pixels, exposure values, scanner profile,
analysis rectangle, density reference, and captured Nikon evidence. Its arrays
are read-only.

`NikonFrameContextCache` reuses this immutable data. The context does not own
preview images, output edits, or render caches. This component is `stable`.

## Nikon pre-calibration

`nkcolor.nikon.precalibration` owns the edits that must run before Nikon builds
its inversion tables. `PrecalibrationSettings` contains the density curves,
crosstalk matrix, shared density bounds, and analysis rectangle.
`PrecalibrationBuilder` combines those settings with a frame context.

The result is one immutable `PrecalibrationModel`. It contains the completed
Nikon tables and the values needed by inversion. Output edits do not enter this
model. This component is `stable`.

## Nikon inversion

`nkcolor.nikon.inversion` applies one `PrecalibrationModel` to scan pixels.
`NikonRenderer` scales the scanner codes, applies pre-calibration correction,
uses the completed Nikon tables, and can apply highlight recovery. It can call
Nikon CMS as a separate optional stage.

The renderer does not own image caches or Web UI state. This component is
`stable`. The Nikon CMS implementation and its reference assets are `locked`.

## Nikon editor

`nkcolor.nikon.edit` coordinates preview sources, frame context,
pre-calibration, inversion, CMS, and output edits. `EditSettings` is the input
settings object. `NikonEditSession` owns one capture session and its local
caches.

The editor delegates each calculation to the component that owns it. It uses
`prepare_output` and `apply_output` for the final output stage. This component
remains `open`.

## Native processing

`nkcolor.native_core` is a checked bridge to the optional Rust library under
`native/src`. It accelerates exact image, meter, table, and output operations.
Each caller keeps a Python reference path. A source install can run without the
native library.

The native component must match the Python results exactly. Its state is
`stable`. See `rust-core.md` for its tests and performance command.

## Pixels-only emulation

`nkcolor.emulation` handles images that do not have a complete Nikon capture.
It uses only image pixels. It does not use Nikon meter data, scanner state, or
Nikon CMS.

This result is an approximation. The emulation component remains separate
from the exact Nikon components. Its state is `open`.

## Lock summary

- `stable`: image primitives, output rendering, Nikon profiles and assets,
  frame context, pre-calibration, inversion, and native processing.
- `locked`: the Nikon builder, Nikon CMS, and their reference assets.
- `open`: the Nikon editor, Nikon pipeline, Nikon build cache, and pixels-only
  emulation.

`COMPONENTS.toml` is the source of truth for paths, public interfaces, tests,
and lock state.
