# Digital ROC, GEM, and DEE reference data

This folder will hold the measured Nikon input and output pairs written by
`nkcolor/tools/capture_digital_enhancement.py` on a Windows computer. Each
case is one `<feature>-<index>.npz` file with these arrays:

- `input`: the 16-bit RGB pixels fed to Nikon's processor.
- `output`: the 16-bit RGB pixels Nikon returned.
- `meta`: a JSON object with `feature`, `control`, `path`
  (`preview` or `final`), `kind` (for example `gradient`,
  `color-patches`, `grain-sample`, `edge-sample`, or `real-scan`),
  `input_sha256`, and the two processor addresses.

`manifest.jsonl` lists every file with the same metadata. The files validate
the independent implementation. They are not runtime image inputs. Never add
Ultramax pairs: Ultramax is a strict holdout.
