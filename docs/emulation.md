# Pixels-only emulation

This package preserves the earlier fitted Nikon Scan approximation. It accepts
only the pixels in one TIFF. It uses no scanner metadata and no Nikon color
management.

The code lives under `src/nkcolor/emulation/`. Its fitted curve lives under
`src/nkcolor/assets/emulation/`.

This path is frozen as a fallback. New Nikon reconstruction work belongs under
`src/nkcolor/nikon/`.
