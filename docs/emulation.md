# Pixels-only emulation, and where the Nikon assets come from

## When the emulation runs

`nkcolor.emulation` is a frozen, fitted approximation of Nikon Scan's
CMS-off negative render. It reads only the pixels of one TIFF. It uses no
meter scan, no scanner state and no Nikon colour management. The exact Nikon
path (`nkcolor.nikon`) never imports it.

The Web UI uses it for a negative that lacks complete Nikon evidence: a plain
TIFF, a capture from a scanner that the exact path does not support, or a
capture whose meter scan ended early (`nkcolor_webui/file_editor.py`,
`FileEditSession`; the warning texts are in `nikon_evidence.py`). A slide in
`FileEditSession` gets Nikon's slide tables, or keeps its pixels when it has
none. The native library runs the default render
(`nkcolor_emulation_default_rgb16`).

What it reproduces: Nikon Scan 4, negative, gamma 2.2, CMS off. The paired
scans it was fitted on cannot separate the CMS colour stage, so it has no
CMS-on form.

## Density model

Code: `nkcolor/src/nkcolor/emulation/density.py`, `io.py`.

- Scan density per channel is `d_k = D_dye,k + c_k`, with
  `c_k = D_base,k - log10(I0_k)`. The LED strength `I0_k` and the film base
  `D_base,k` merge into one unknown constant per channel. Work in density
  differences and both drop out, so the render does not depend on the scan's
  white balance or the film base.
- A sensor dark offset is additive in intensity. Subtract it from the linear
  values before the logarithm. The per-channel density constant does not
  absorb it.

## The curve

Code: `nkcolor/src/nkcolor/emulation/curve.py`. Asset:
`nkcolor/src/nkcolor/assets/emulation/nikon-ls50-negative-cmsoff.json`
(`pipeline.DEFAULT_CURVE`).

- One 1-D curve per channel, measured from a linear positive LS-50 scan
  against Nikon's own CMS-off render. The residual of 0.89 / 0.98 / 1.10 %
  of full scale matches the grain of two separate scans, so the inversion has
  no channel mixing to model.
- The curve is stored against log density above film base.
- A curve and its placement are one object. Rebuild the curve whenever the
  placement rule changes, in the placement's own coordinate.

## Placement

Each frame is normalized to its own low and high density before the curve
applies (`placement`, `analysis_region`).

- Percentiles `LO_PCT = 0.00067`, `HI_PCT = 99.54659`.
- The high end is measured inside Nikon's fixed analysis rectangle,
  `NIKON_INSET = (0.10554, 0.06607)` of the frame per side. The low end is
  measured on the whole frame and blends toward the measured film base
  (`LO_BLEND_W = 0.13264`, `LO_BASE_OFFSET = -0.40`). The two low-end
  constants are nearly degenerate: only their product is well defined.
- Measure the anchors on the uncorrected frame and freeze them. Otherwise the
  per-channel normalization removes any correction being tuned.

The six placement constants were searched together, with the curve rebuilt in
each configuration's own coordinate, on 18 training frames only, with six
restarts. Result against Nikon's renders:

| | train lightness / colour | holdout lightness / colour |
|---|---|---|
| previous constants | 1.19 / 2.31 % | 0.61 / 1.07 % |
| current constants | 1.07 / 2.00 % | 0.57 / 0.97 % |

Anchors recovered from Nikon's renders, then regressed on pixel features,
predicted Nikon's anchors better but made the render twice as bad (holdout
1.12 % to 2.05 %). They absorb the misfit of the curve family. Do not use
them while the curve family fits Nikon only to 0.84 % rms.

## Where the Nikon assets come from

nkcolor ships Nikon's tables and profiles in its package
(`nkcolor/src/nkcolor/assets/`). The repository licence does not cover them.

| Asset | Origin |
|---|---|
| `nikon/md3-resource-0x100CE578.bin` | byte copy of `LS5000.md3:0x100ce578`, colour-negative characteristic |
| `nikon/md3-resource-0x100CE978.bin` | byte copy of `LS5000.md3:0x100ce978`, B&W-negative characteristic |
| `nikon/md3-ls8000-characteristic.bin` | byte copy of `LS8000.md3` file offset `0xd1158` |
| `nikon/nikon-negative-fixed-output-u16le.bin` | captured from Nikon's frame setup in `LS5000.md3` (built at `0x100111c0`) |
| `nikon/nikon-ls8000-negative-fixed-output-u16le.bin` | the LS-8000 fixed output table |
| `nikon/cml4/cml4-*stage1*`, `cml4-*stage2*` | captured from CML4 on Windows (capture `nikon-cml4-nksrgb-20260902-201544.zip`, see `receipt.json`). They cannot be made from the profiles without a port of CML4's table building. The LS-4000 needs a new capture. |
| `nikon/cml4/lch-*` | match a formula exactly |
| `nikon/cml4/NksRGB.icm`, `NKGrayG22.icm` | file copies from Nikon's Profiles folder |
| `nikon/enhancement/setter-curves.json` | emulation of the `DRAGNKL1.dll` setter functions |
| `film/kodak-vision3-500t-grey.json` | traced from the Kodak 5219 data sheet (`tools/trace_kodak_grey_curve.py`) |
| `emulation/nikon-ls50-negative-cmsoff.json` | the measured emulation curve above |
| `emulation/nikon-ls50-negative-cmsoff-hermite.json` | an earlier Hermite fit; no code loads it |

Each Nikon table is checked by SHA-256 when it loads (`builder.py`,
`cml4.py`).
