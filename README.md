# nkcolor

`nkcolor` contains two separate color-negative inversion paths.

## 1. Pixels-only emulation

This path accepts one nkcolor packed TIFF. It uses the earlier fitted Nikon Scan
approximation. It does not use Nikon color management or scanner metadata.

```sh
nkcolor emulate negative.tiff -o positive.tiff
```

## 2. Full Nikon reconstruction

This path uses the recovered Nikon meter, builder, inversion, and optional
Nikon sRGB stages. It reads the capture data from one packed TIFF.

Render an existing capture:

```sh
nkcolor nikon render frame-0001.tiff -o positive.tiff
nkcolor nikon render frame-0001.tiff -o positive-srgb.tiff --cms nikon-srgb
```

Acquire packed TIFF files with the `nkscan` command:

```sh
nkcolor nikon acquire scans/session-001 --nkscan ../nkscan/target/release/nkscan
```

Validate a packed TIFF and every stored hash:

```sh
nkcolor validate scans/session-001/frame-0001.tiff
```

## Repository layout

```text
src/nkcolor/nikon/       Exact Nikon reconstruction
src/nkcolor/emulation/   Earlier fitted pixels-only approach
src/nkcolor/assets/      Fixed tables and fitted calibration data
docs/                    Architecture and capture format
../images/               Test scans, outside this repository (see images/README.md there)
tests/                   Independent checks for both paths
```

The scanner driver lives in the separate sibling repository `../nkscan`.
Install that repository or provide its compiled command with `--nkscan`.
See `docs/nkscan-dependency.md` for the fork setup.

The packaged Nikon tables come from Nikon Scan 4. Review
`src/nkcolor/assets/README.md` before public distribution.

## Development

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
```
