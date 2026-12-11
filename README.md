# nkcolor

How Nikon Scan turns a colour negative into a picture.

1. The scanner shines light through the film. It measures how much light gets
   through, for red, green and blue separately.
2. Nikon takes a quick, small scan of the frame first.
3. Nikon finds the thinnest and the densest parts of the frame, in each
   colour.
4. Nikon sets how much light each colour gets in the real scan.
5. Nikon converts the light reading into density: how dark the film is.
6. Nikon converts density into exposure: how much light hit the film in the
   camera. It uses one fixed film curve for this.
7. The thinnest part of the frame becomes black. The densest part becomes
   white.
8. Nikon lines up the three colours so that grey comes out grey.
9. Nikon sets the contrast.
10. Nikon turns exposure into brightness. Thin film becomes dark. Dense film
    becomes bright.
11. Nikon applies a fixed tone curve. It is the same for every frame.
12. Nikon works out steps 5 to 11 once, from the quick scan. Then it applies
    them to the real scan.
13. Each colour goes through these steps on its own. The colours do not mix.

Optional steps:

- During the scan, Digital ICE removes dust and scratches. It uses an
  infrared scan.
- After the steps above, Digital GEM reduces grain, Digital ROC restores faded
  colour, and Digital DEE brings out shadows and highlights. nkcolor runs an
  exact copy of DEE. It does not run GEM or ROC yet.
- Last, Nikon colour management mixes the colours to correct the scanner's
  colour. It converts the picture to a standard colour space such as sRGB.

What nkcolor adds:

- Pre-calibration, before step 2: an optional correction of the raw negative
  for film that Nikon's fixed curve does not expect, such as ECN-2 film. It
  changes the quick scan and the real scan alike, so Nikon then works on the
  corrected negative.
- Slides: no inversion. Nikon applies a small fixed table to each colour,
  and nkcolor does the same.
- A scan without the quick-scan data uses an older approximation that reads
  only the pixels.

More: `docs/architecture.md` (components, nkscan), `docs/rust-core.md`,
`docs/capture-format.md`, `docs/emulation.md`, and the workspace
`docs/NIKON-RECONSTRUCTION.md`.

## Acknowledgements

- **[nkscan](https://github.com/activexray/nkscan)** by activexray (MIT / Apache-2.0) — the Nikon Coolscan scanner driver and capture source used alongside `nkcolor`.
- **Native image and compute libraries (`native/`):** [libwebp](https://chromium.googlesource.com/webm/libwebp) 1.6.0 (`native/third_party/libwebp/`, BSD-3-Clause), [zlib](https://zlib.net/) (`libz-sys`), [libdeflate](https://github.com/ebiggers/libdeflate) (`libdeflate-sys`), [Zstandard](https://facebook.github.io/zstd/) (`zstd-sys`), `miniz_oxide`, [wgpu](https://wgpu.rs/), `rayon`, and `sha2`.
- **Python libraries:** [NumPy](https://numpy.org/) and [tifffile](https://github.com/cgohlke/tifffile) by Christoph Gohlke.
- **Nikon data files:** Bundled Nikon Scan lookup tables and colour-management profiles (`src/nkcolor/assets/nikon/`) belong to Nikon Corporation and are not covered by the MIT licence in `LICENSE`.

