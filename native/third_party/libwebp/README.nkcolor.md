# libwebp 1.6.0 (encoder parts)

Unmodified copy of libwebp 1.6.0 (`src/dec`, `src/dsp`, `src/enc`,
`src/utils`, `src/webp`, `sharpyuv`), taken from the `libwebp-sys` 0.14.4
crate, which vendors the upstream release. License: `COPYING` (BSD) and
`PATENTS`.

`../../build.rs` compiles it into the nkcolor native library. It compiles
each `*_sse41.c` file with SSE4.1 and each `*_avx2.c` file with AVX2, and
the rest for the base processor, as libwebp's own CMake build does, so that
libwebp picks the vector code when the processor runs it. imagecodecs
2026.8.16 uses the same libwebp version; the native WebP export gives the
same bytes (`nkcolor/tests/test_native_codecs.py`).
