# LightCraft inpaint (PatchMatch completion + membrane fill)

Unmodified copies of three files from LightCraft
(`github.com/storytold/lightcraft`, `crates/develop` via the `craft-libs`
git dependency at rev `b2d2a1e948c43d95aa769edc06fe6b869edc39`):

- `inpaint.rs` (from `crates/develop/src/inpaint.rs`)
- `membrane.rs` (from `crates/develop/src/inpaint/membrane.rs`)
- `patchmatch.rs` (from `crates/develop/src/inpaint/patchmatch.rs`)

Content-aware hole filling (`complete`, `complete_with`) and the smooth
harmonic fallback (`membrane_fill`), used here for the optical dust/heal
path. License: MIT OR Apache-2.0 at your option (`LICENSE-MIT`,
`LICENSE-APACHE`). Copyright (c) 2026 ArtCraft Team and the LightCraft
contributors; required notices are in LightCraft's `NOTICE`.
