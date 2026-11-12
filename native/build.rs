//! Builds the C library that the native core links: libwebp 1.6.0 (the
//! WebP export, port step 4, 2026-11-11).
//!
//! The vector code of libwebp is compiled file by file, as libwebp's own
//! CMake build does: SSE4.1 and AVX2 files get their instruction sets, and
//! every other file is built for the base processor. libwebp then chooses
//! the vector code at run time. A global SSE4.1 flag would let the compiler
//! use SSE4.1 anywhere and break older processors.

use std::path::{Path, PathBuf};

fn sources(directory: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(directory)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", directory.display()))
        .map(|entry| entry.expect("directory entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.extension().and_then(|value| value.to_str()) == Some("c") {
            out.push(path);
        }
    }
}

fn main() {
    let root = PathBuf::from("third_party/libwebp");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=third_party/libwebp");
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let x86 = arch == "x86_64" || arch == "x86";
    let mut files = Vec::new();
    for directory in ["src/dsp", "src/enc", "src/utils", "sharpyuv"] {
        sources(&root.join(directory), &mut files);
    }
    let configure = |build: &mut cc::Build| {
        build.include(&root).define("NDEBUG", "1").define("WEBP_USE_THREAD", "1").warnings(false);
        if x86 {
            build.define("WEBP_HAVE_SSE2", "1");
            build.define("WEBP_HAVE_SSE41", "1");
            build.define("WEBP_HAVE_AVX2", "1");
        }
        if build.get_compiler().is_like_msvc() {
            build.flag("-D_CRT_SECURE_NO_WARNINGS");
        }
    };
    let mut base = cc::Build::new();
    configure(&mut base);
    let mut sse41 = cc::Build::new();
    configure(&mut sse41);
    let mut avx2 = cc::Build::new();
    configure(&mut avx2);
    let (mut have_sse41, mut have_avx2) = (false, false);
    for file in files {
        let name = file.file_name().and_then(|value| value.to_str()).unwrap_or_default().to_owned();
        if x86 && name.ends_with("_sse41.c") {
            sse41.file(&file);
            have_sse41 = true;
        } else if x86 && name.ends_with("_avx2.c") {
            avx2.file(&file);
            have_avx2 = true;
        } else {
            base.file(&file);
        }
    }
    // One archive for all objects: the dispatch code and the vector code
    // refer to each other.
    if have_sse41 {
        sse41.flag("-msse4.1");
        base.objects(sse41.compile_intermediates());
    }
    if have_avx2 {
        avx2.flag("-mavx2");
        base.objects(avx2.compile_intermediates());
    }
    base.compile("nkcolor_webp");
}
