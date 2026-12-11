//! Image codecs and reductions for the server (port step 4, 2026-11-11).
//!
//! The server encoded, decoded and reduced its pictures through OpenCV,
//! imagecodecs, tifffile and zlib from Python. This module holds the Rust
//! code that replaces those calls:
//!
//! - `resize`: OpenCV's `INTER_AREA` reduction and the block averages of the
//!   preview sizes;
//! - `jpeg`: the JPEG writer and reader of libjpeg-turbo;
//! - `png`: the PNG files of OpenCV with libpng, and of the server's own
//!   `encode_png`, with the same C zlib;
//! - `tiff`: the export TIFF of tifffile with libdeflate, LZW and zstd;
//! - `webp`: the WebP export of imagecodecs with libwebp 1.6.0;
//! - `icc`: the colour profile in an exported PNG, JPEG or WebP file.
//!
//! Python reaches it through `nkcolor.native_codecs`. An encoder returns its
//! file in a `CodecBuffer` that Python frees with `nkcolor_codec_free`. On an
//! error the buffer holds the error text in UTF-8 and the status is not zero.

use std::ffi::c_void;
use std::slice;

pub mod gray;
pub mod icc;
pub mod jpeg;
pub mod png;
pub mod resize;
pub mod tiff;
pub mod webp;
pub mod zlib;

const OK: i32 = 0;
const INVALID_POINTER: i32 = 1;
const FAILED: i32 = 2;

/// Version of the codec functions that `nkcolor.native_codecs` checks.
#[unsafe(no_mangle)]
pub extern "C" fn nkcolor_codecs_version() -> u32 {
    1
}

/// Bytes that Rust allocated for Python. Free them with `nkcolor_codec_free`.
#[repr(C)]
pub struct CodecBuffer {
    data: *mut u8,
    length: usize,
    capacity: usize,
}

impl CodecBuffer {
    fn from_vec(mut bytes: Vec<u8>) -> CodecBuffer {
        let buffer = CodecBuffer { data: bytes.as_mut_ptr(), length: bytes.len(), capacity: bytes.capacity() };
        std::mem::forget(bytes);
        buffer
    }
}

/// Free a buffer that a codec function returned.
///
/// # Safety
///
/// `buffer` must come from a codec function and must be freed only once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_codec_free(buffer: CodecBuffer) {
    if !buffer.data.is_null() {
        drop(unsafe { Vec::from_raw_parts(buffer.data, buffer.length, buffer.capacity) });
    }
}

fn answer(out: *mut CodecBuffer, result: Result<Vec<u8>, String>) -> i32 {
    if out.is_null() {
        return INVALID_POINTER;
    }
    let (status, bytes) = match result {
        Ok(bytes) => (OK, bytes),
        Err(message) => (FAILED, message.into_bytes()),
    };
    unsafe { out.write(CodecBuffer::from_vec(bytes)) };
    status
}

/// Reduce an 8-bit or 16-bit picture as OpenCV's `INTER_AREA` does.
///
/// `depth` is 8 or 16. `stride` counts samples between rows. The output is
/// packed: `target_height` rows of `target_width * channels` samples.
///
/// # Safety
///
/// `source` must address `height` rows of `stride` samples, and `output`
/// `target_width * target_height * channels` samples, of the given depth.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_resize_area(
    source: *const c_void,
    depth: u32,
    width: usize,
    height: usize,
    channels: usize,
    stride: usize,
    output: *mut c_void,
    target_width: usize,
    target_height: usize,
    inverse_scale_x: f64,
    inverse_scale_y: f64,
) -> i32 {
    if source.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    if width == 0 || height == 0 || channels == 0 || stride < width * channels {
        return 3;
    }
    let source_len = (height - 1) * stride + width * channels;
    let output_len = target_width * target_height * channels;
    let result = match depth {
        8 => {
            let data = unsafe { slice::from_raw_parts(source as *const u8, source_len) };
            let out = unsafe { slice::from_raw_parts_mut(output as *mut u8, output_len) };
            let picture = resize::Picture { data, width, height, channels, stride };
            resize::resize_area(&picture, out, target_width, target_height, inverse_scale_x, inverse_scale_y)
        }
        16 => {
            let data = unsafe { slice::from_raw_parts(source as *const u16, source_len) };
            let out = unsafe { slice::from_raw_parts_mut(output as *mut u16, output_len) };
            let picture = resize::Picture { data, width, height, channels, stride };
            resize::resize_area(&picture, out, target_width, target_height, inverse_scale_x, inverse_scale_y)
        }
        _ => return 3,
    };
    if result.is_err() { 3 } else { OK }
}

/// Block averages of a 16-bit picture with any number of channels: each
/// output sample is the mean of a `step` by `step` block, rounded half to
/// even, as `ndarray.mean` followed by `np.rint` gives. Partial blocks at
/// the right and bottom are dropped.
///
/// # Safety
///
/// `source` must address `height` rows of `stride` samples; `output` must
/// address `(height / step) * (width / step) * channels` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_block_average_u16(
    source: *const u16,
    width: usize,
    height: usize,
    channels: usize,
    stride: usize,
    step: usize,
    output: *mut u16,
) -> i32 {
    if source.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    if width == 0 || height == 0 || channels == 0 || step == 0 || step > width || step > height
        || stride < width * channels
    {
        return 3;
    }
    let data = unsafe { slice::from_raw_parts(source, (height - 1) * stride + width * channels) };
    let out_w = width / step;
    let out_h = height / step;
    let out = unsafe { slice::from_raw_parts_mut(output, out_w * out_h * channels) };
    resize::block_average(data, stride, channels, step, out, out_w, out_h);
    OK
}

/// Sequential single-pass multi-level block averages over a strided u16 view.
///
/// # Safety
///
/// `source` must address `height` rows with `row_stride` and `pixel_stride`
/// sample strides covering `width` pixels of `channels` samples each. `steps`
/// and `outputs` must each address `level_count` entries, with `outputs[i]`
/// sized for `(height / steps[i]) * (width / steps[i]) * channels` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_block_average_pyramid_u16(
    source: *const u16,
    width: usize,
    height: usize,
    channels: usize,
    row_stride: usize,
    pixel_stride: usize,
    level_count: usize,
    steps: *const usize,
    outputs: *const *mut u16,
) -> i32 {
    if source.is_null() || (level_count > 0 && (steps.is_null() || outputs.is_null())) {
        return INVALID_POINTER;
    }
    if width == 0 || height == 0 || channels == 0 || pixel_stride < channels {
        return 3;
    }
    if level_count == 0 {
        return OK;
    }
    let step_slice = unsafe { slice::from_raw_parts(steps, level_count) };
    let out_ptrs = unsafe { slice::from_raw_parts(outputs, level_count) };
    let mut out_slices: Vec<&mut [u16]> = Vec::with_capacity(level_count);
    for (&step, &ptr) in step_slice.iter().zip(out_ptrs.iter()) {
        if ptr.is_null() {
            return INVALID_POINTER;
        }
        if step == 0 || step > width || step > height {
            return 3;
        }
        let out_w = width / step;
        let out_h = height / step;
        let Some(len) = out_w.checked_mul(out_h).and_then(|v| v.checked_mul(channels)) else {
            return 3;
        };
        out_slices.push(unsafe { slice::from_raw_parts_mut(ptr, len) });
    }
    unsafe {
        resize::block_average_pyramid(
            source,
            width,
            height,
            channels,
            row_stride,
            pixel_stride,
            step_slice,
            &mut out_slices,
        );
    }
    OK
}

/// Encode an 8-bit RGB picture as a baseline JPEG file (libjpeg-turbo).
///
/// `luma_h` and `luma_v` are the luma sampling factors: (1, 1) for 4:4:4,
/// (2, 1) for 4:2:2 and (2, 2) for 4:2:0. `optimize` is 1 for optimized
/// Huffman tables.
///
/// # Safety
///
/// `source` must address `height` rows of `stride` bytes; `out` must be
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_jpeg_encode(
    source: *const u8,
    width: usize,
    height: usize,
    stride: usize,
    quality: i32,
    luma_h: u32,
    luma_v: u32,
    optimize: u32,
    out: *mut CodecBuffer,
) -> i32 {
    if source.is_null() || width == 0 || height == 0 || stride < width * 3 {
        return answer(out, Err("The picture for the JPEG file is empty.".into()));
    }
    let data = unsafe { slice::from_raw_parts(source, (height - 1) * stride + width * 3) };
    let picture = jpeg::Picture8 { data, width, height, stride, channels: 3 };
    let options = jpeg::EncodeOptions {
        quality,
        luma_h: luma_h as usize,
        luma_v: luma_v as usize,
        optimize: optimize != 0,
    };
    answer(out, jpeg::encode(&picture, &options).map_err(|error| sentence(error)))
}

/// Encode an 8-bit gray picture as a baseline JPEG file, as
/// `imagecodecs.jpeg8_encode` writes a two-dimensional picture (2026-11-13).
/// `optimize` is 1 for optimized Huffman tables.
///
/// # Safety
///
/// `source` must address `height` rows of `stride` bytes; `out` must be
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_jpeg_encode_gray(
    source: *const u8,
    width: usize,
    height: usize,
    stride: usize,
    quality: i32,
    optimize: u32,
    out: *mut CodecBuffer,
) -> i32 {
    if source.is_null() || width == 0 || height == 0 || stride < width {
        return answer(out, Err("The picture for the JPEG file is empty.".into()));
    }
    let data = unsafe { slice::from_raw_parts(source, (height - 1) * stride + width) };
    let picture = jpeg::Picture8 { data, width, height, stride, channels: 1 };
    let options = jpeg::EncodeOptions { quality, luma_h: 1, luma_v: 1, optimize: optimize != 0 };
    answer(out, jpeg::encode(&picture, &options).map_err(|error| sentence(error)))
}

/// Decode a baseline JPEG file to packed 8-bit RGB (libjpeg-turbo defaults).
///
/// # Safety
///
/// `data` must address `length` bytes; `out`, `width` and `height` must be
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_jpeg_decode(
    data: *const u8,
    length: usize,
    out: *mut CodecBuffer,
    width: *mut usize,
    height: *mut usize,
) -> i32 {
    if data.is_null() || width.is_null() || height.is_null() {
        return answer(out, Err("The JPEG data is missing.".into()));
    }
    let bytes = unsafe { slice::from_raw_parts(data, length) };
    match jpeg::decode(bytes) {
        Ok(decoded) => {
            unsafe {
                width.write(decoded.width);
                height.write(decoded.height);
            }
            answer(out, Ok(decoded.pixels))
        }
        Err(error) => answer(out, Err(sentence(error))),
    }
}

/// An error text as a full sentence.
fn sentence(text: &str) -> String {
    let mut chars = text.chars();
    let mut result = match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    };
    if !result.ends_with('.') {
        result.push('.');
    }
    result
}

/// Encode an RGB picture as a PNG file, as OpenCV 4.12 with libpng 1.6.43
/// writes it. `depth` is 8 or 16; `filters` is a libpng filter mask, or 0
/// for libpng's default.
///
/// # Safety
///
/// `source` must address `width * height * 3` samples of the given depth.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_png_encode(
    source: *const c_void,
    depth: u32,
    width: usize,
    height: usize,
    level: i32,
    strategy: i32,
    filters: u32,
    out: *mut CodecBuffer,
) -> i32 {
    if source.is_null() || width == 0 || height == 0 {
        return answer(out, Err("The picture for the PNG file is empty.".into()));
    }
    let count = width * height * 3;
    let samples = match depth {
        8 => png::Samples::Eight(unsafe { slice::from_raw_parts(source as *const u8, count) }),
        16 => png::Samples::Sixteen(unsafe { slice::from_raw_parts(source as *const u16, count) }),
        _ => return answer(out, Err("A PNG file has 8 or 16 bits per sample.".into())),
    };
    let options = png::LibpngOptions { level, strategy, filters: filters as u8 };
    answer(out, png::encode_libpng(samples, width, height, 3, &options))
}

/// Encode a gray picture as a PNG file (colour type 0), as OpenCV writes a
/// two-dimensional picture (2026-11-13). The arguments are those of
/// `nkcolor_png_encode`.
///
/// # Safety
///
/// `source` must address `width * height` samples of the given depth.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nkcolor_png_encode_gray(
    source: *const c_void,
    depth: u32,
    width: usize,
    height: usize,
    level: i32,
    strategy: i32,
    filters: u32,
    out: *mut CodecBuffer,
) -> i32 {
    if source.is_null() || width == 0 || height == 0 {
        return answer(out, Err("The picture for the PNG file is empty.".into()));
    }
    let count = width * height;
    let samples = match depth {
        8 => png::Samples::Eight(unsafe { slice::from_raw_parts(source as *const u8, count) }),
        16 => png::Samples::Sixteen(unsafe { slice::from_raw_parts(source as *const u16, count) }),
        _ => return answer(out, Err("A PNG file has 8 or 16 bits per sample.".into())),
    };
    let options = png::LibpngOptions { level, strategy, filters: filters as u8 };
    answer(out, png::encode_libpng(samples, width, height, 1, &options))
}

/// Encode an 8-bit RGB picture as the server's `encode_png` does.
///
/// # Safety
///
/// `source` must address `width * height * 3` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_png_encode_simple(
    source: *const u8,
    width: usize,
    height: usize,
    level: i32,
    out: *mut CodecBuffer,
) -> i32 {
    if source.is_null() || width == 0 || height == 0 {
        return answer(out, Err("The picture for the PNG file is empty.".into()));
    }
    let data = unsafe { slice::from_raw_parts(source, width * height * 3) };
    answer(out, png::encode_simple(data, width, height, level))
}

/// Encode an RGB picture as the export TIFF. `compression` is 0 (none),
/// 1 (Deflate), 2 (LZW) or 3 (Zstandard). With a path (UTF-8, not
/// terminated), the file is written there and `out` holds nothing; without
/// one, `out` holds the file.
///
/// # Safety
///
/// `source` must address `width * height * 3` samples of the given depth;
/// `path` must address `path_length` bytes or be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_tiff_encode(
    source: *const c_void,
    depth: u32,
    width: usize,
    height: usize,
    compression: u32,
    path: *const u8,
    path_length: usize,
    out: *mut CodecBuffer,
) -> i32 {
    unsafe { tiff_entry(source, depth, width, height, 3, compression, path, path_length, None, out) }
}

/// The export TIFF with a colour profile (tag 34675). The other arguments
/// are those of `nkcolor_tiff_encode`.
///
/// # Safety
///
/// As `nkcolor_tiff_encode`; `icc` must address `icc_length` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_tiff_encode_icc(
    source: *const c_void,
    depth: u32,
    width: usize,
    height: usize,
    compression: u32,
    path: *const u8,
    path_length: usize,
    icc: *const u8,
    icc_length: usize,
    out: *mut CodecBuffer,
) -> i32 {
    if icc.is_null() || icc_length == 0 {
        return answer(out, Err("The colour profile is empty.".into()));
    }
    let profile = unsafe { slice::from_raw_parts(icc, icc_length) };
    unsafe { tiff_entry(source, depth, width, height, 3, compression, path, path_length, Some(profile), out) }
}

/// The Grayscale export TIFF: one sample per pixel (2026-11-13). The
/// arguments are those of `nkcolor_tiff_encode_icc`; `icc` may be null.
///
/// # Safety
///
/// `source` must address `width * height` samples of the given depth;
/// `path` must address `path_length` bytes or be null; `icc` must address
/// `icc_length` bytes or be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_tiff_encode_gray(
    source: *const c_void,
    depth: u32,
    width: usize,
    height: usize,
    compression: u32,
    path: *const u8,
    path_length: usize,
    icc: *const u8,
    icc_length: usize,
    out: *mut CodecBuffer,
) -> i32 {
    let profile = (!icc.is_null() && icc_length > 0).then(|| unsafe { slice::from_raw_parts(icc, icc_length) });
    unsafe { tiff_entry(source, depth, width, height, 1, compression, path, path_length, profile, out) }
}

/// # Safety
///
/// `source` must address `width * height * channels` samples of the given
/// depth; `path` must address `path_length` bytes or be null.
#[allow(clippy::too_many_arguments)]
unsafe fn tiff_entry(
    source: *const c_void,
    depth: u32,
    width: usize,
    height: usize,
    channels: usize,
    compression: u32,
    path: *const u8,
    path_length: usize,
    icc: Option<&[u8]>,
    out: *mut CodecBuffer,
) -> i32 {
    if source.is_null() || width == 0 || height == 0 {
        return answer(out, Err("The picture for the TIFF file is empty.".into()));
    }
    let count = width * height * channels;
    let picture = match depth {
        8 => tiff::Picture::Eight(unsafe { slice::from_raw_parts(source as *const u8, count) }),
        16 => tiff::Picture::Sixteen(unsafe { slice::from_raw_parts(source as *const u16, count) }),
        _ => return answer(out, Err("A TIFF export has 8 or 16 bits per sample.".into())),
    };
    let compression = match compression {
        0 => tiff::Compression::None,
        1 => tiff::Compression::Deflate,
        2 => tiff::Compression::Lzw,
        3 => tiff::Compression::Zstd,
        _ => return answer(out, Err("The TIFF compression is not known.".into())),
    };
    if path.is_null() {
        let result =
            tiff::encode_tiff(picture, width, height, channels, compression, icc).map(|parts| parts.concat());
        return answer(out, result);
    }
    let bytes = unsafe { slice::from_raw_parts(path, path_length) };
    let Ok(text) = std::str::from_utf8(bytes) else {
        return answer(out, Err("The TIFF path is not valid text.".into()));
    };
    let result = tiff::write_tiff(std::path::Path::new(text), picture, width, height, channels, compression, icc);
    answer(out, result.map(|()| Vec::new()))
}

/// Nikon Scan's Grayscale picture from an RGB picture (2026-11-13):
/// `gray = (2 * R + 5 * G + B) >> 3` for each pixel, in integers.
///
/// `StdFilters2.dll`, "No-CMS ColorSpace Filter",
/// `CStratoFilterColorSpace::ProcessTile` at `0x1001a9a0` (the RGB to gray
/// case at `0x1001ae91`); `docs/research/37-grayscale-output.md`. `depth`
/// is 8 or 16; `out` receives `width * height` samples of the same depth.
///
/// # Safety
///
/// `source` must address `width * height * 3` samples of the given depth.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_gray_from_rgb(
    source: *const c_void,
    depth: u32,
    width: usize,
    height: usize,
    out: *mut CodecBuffer,
) -> i32 {
    if source.is_null() || width == 0 || height == 0 {
        return answer(out, Err("The picture for the Grayscale conversion is empty.".into()));
    }
    let count = width * height * 3;
    let result = match depth {
        8 => Ok(gray::from_rgb(unsafe { slice::from_raw_parts(source as *const u8, count) })),
        16 => {
            let gray = gray::from_rgb(unsafe { slice::from_raw_parts(source as *const u16, count) });
            Ok(gray.iter().flat_map(|value| value.to_ne_bytes()).collect())
        }
        _ => Err("The Grayscale conversion takes 8 or 16 bits per sample.".into()),
    };
    answer(out, result)
}

/// Put an ICC colour profile into an encoded PNG (`kind` 0), JPEG (1) or
/// WebP (2) file. `width` and `height` are the picture's size (WebP needs
/// them for its canvas).
///
/// # Safety
///
/// `file` must address `file_length` bytes and `icc` `icc_length` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_icc_embed(
    kind: u32,
    file: *const u8,
    file_length: usize,
    icc: *const u8,
    icc_length: usize,
    width: usize,
    height: usize,
    out: *mut CodecBuffer,
) -> i32 {
    if file.is_null() || icc.is_null() {
        return answer(out, Err("The file or the colour profile is missing.".into()));
    }
    let data = unsafe { slice::from_raw_parts(file, file_length) };
    let profile = unsafe { slice::from_raw_parts(icc, icc_length) };
    answer(out, icc::embed(kind, data, profile, width, height))
}

/// Encode an 8-bit RGB picture as a WebP file (imagecodecs settings).
///
/// # Safety
///
/// `source` must address `height` rows of `stride` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_webp_encode(
    source: *const u8,
    width: usize,
    height: usize,
    stride: usize,
    quality: f32,
    method: i32,
    lossless: u32,
    out: *mut CodecBuffer,
) -> i32 {
    if source.is_null() || width == 0 || height == 0 || stride < width * 3 {
        return answer(out, Err("The picture for the WebP file is empty.".into()));
    }
    let data = unsafe { slice::from_raw_parts(source, (height - 1) * stride + width * 3) };
    answer(out, webp::encode(data, width, height, stride, quality, method, lossless != 0))
}
