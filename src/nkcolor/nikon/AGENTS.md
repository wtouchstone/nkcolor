# Locked Nikon reference components

Read the workspace `RULES.md` before each task.

`builder.py`, `cml4.py`, `profiles.py`, `assets.py`, `frame_context.py`,
`precalibration.py`, `inversion.py`, and `assets/nikon/cml4/` are locked.
Change one only when the user explicitly names that component and asks to
change it. `nkcolor/native/src/builder.rs` is part of the builder lock.

The Nikon builder public interface is `BuilderCapture`, `BuilderVariant`,
`AnalyzerRanges`, `BuilderParameters`, `analyze_prescan`,
`derive_builder_parameters`, `finish_builder_tables`, and
`build_builder_tables`. Run `test_builder.py`, `test_meter_encoding.py`, and
`test_native_core.py` after an authorized change. Compare both saved table
hashes.

The Nikon CMS public interface is `NikonCML4`. Run `test_cml4_native.py` and
the Nikon editor pixel checks after an authorized change.

The profile, frame-context, Pre-calibration, and inversion public interfaces
and required tests are listed in `COMPONENTS.toml`. Run every listed test and
compare all exact table and pixel hashes after an authorized change.

Other files in this directory are not locked by this instruction.
