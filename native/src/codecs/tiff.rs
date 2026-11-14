//! The export TIFF as `tifffile.imwrite(path, image, photometric="rgb",
//! compression=..., predictor=compression != "none", metadata=None)` writes
//! it (tifffile 2026.8.23 with imagecodecs 2026.8.16).
//!
//! - Layout: the IFD after the header, the tag values in tag order on word
//!   boundaries, the strips from the next 16-byte boundary, one after the
//!   other.
//! - Strips: one strip without compression; with compression, strips of
//!   `262144 // row bytes` rows (at least one row).
//! - Predictor 2 (horizontal differencing per channel) before compression.
//! - Grayscale (2026-11-13): one sample per pixel, as `photometric=
//!   "minisblack"` writes it: one BitsPerSample value, PhotometricInterpretation
//!   1, SamplesPerPixel 1 and no PlanarConfiguration tag.
//! - Deflate: libdeflate 1.25 at level 6 in a zlib wrapper (compression tag
//!   32946). LZW: the encoder of imagecodecs (`imcd_lzw_encode`). Zstandard:
//!   zstd 1.5.7 at level 3 (tag 50000).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::parallel;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Compression {
    None,
    Deflate,
    Lzw,
    Zstd,
}

impl Compression {
    fn tag(self) -> u16 {
        match self {
            Compression::None => 1,
            Compression::Deflate => 32946,
            Compression::Lzw => 5,
            Compression::Zstd => 50000,
        }
    }
}

/// A picture: `height` rows of `width * channels` samples, RGB or gray.
#[derive(Clone, Copy)]
pub enum Picture<'a> {
    Eight(&'a [u8]),
    Sixteen(&'a [u16]),
}

impl Picture<'_> {
    fn sample_bytes(&self) -> usize {
        match self {
            Picture::Eight(_) => 1,
            Picture::Sixteen(_) => 2,
        }
    }

    /// Rows `first..last` as little-endian bytes, with predictor 2 when
    /// `predict` is true.
    fn strip(&self, width: usize, channels: usize, first: usize, last: usize, predict: bool) -> Strip {
        let samples = width * channels;
        match self {
            Picture::Eight(data) => {
                let mut out = data[first * samples..last * samples].to_vec();
                if predict {
                    for row in out.chunks_exact_mut(samples) {
                        for x in (channels..samples).rev() {
                            row[x] = row[x].wrapping_sub(row[x - channels]);
                        }
                    }
                }
                Strip::Bytes(out)
            }
            Picture::Sixteen(data) => {
                let rows = &data[first * samples..last * samples];
                let mut values = rows.to_vec();
                if predict {
                    for row in values.chunks_exact_mut(samples) {
                        for x in (channels..samples).rev() {
                            row[x] = row[x].wrapping_sub(row[x - channels]);
                        }
                    }
                }
                Strip::Words(values)
            }
        }
    }
}

/// The samples of a strip, 8 or 16 bits.
pub enum Strip {
    Bytes(Vec<u8>),
    Words(Vec<u16>),
}

impl Strip {
    /// The strip as little-endian bytes (TIFF byte order "II"), without a
    /// copy on a little-endian computer.
    fn bytes(&self) -> std::borrow::Cow<'_, [u8]> {
        match self {
            Strip::Bytes(bytes) => std::borrow::Cow::Borrowed(bytes),
            Strip::Words(words) => {
                #[cfg(target_endian = "little")]
                {
                    // SAFETY: u16 has no padding; a u8 view of the same
                    // memory is always aligned.
                    let view = unsafe {
                        std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 2)
                    };
                    std::borrow::Cow::Borrowed(view)
                }
                #[cfg(not(target_endian = "little"))]
                {
                    std::borrow::Cow::Owned(words.iter().flat_map(|v| v.to_le_bytes()).collect())
                }
            }
        }
    }
}

/// `tifffile`'s limit for a classic TIFF before it changes to BigTIFF.
const CLASSIC_LIMIT: u64 = (1u64 << 32) - (1u64 << 25);

fn compress(data: &[u8], compression: Compression) -> Result<Vec<u8>, String> {
    match compression {
        Compression::None => Ok(data.to_vec()),
        Compression::Deflate => deflate_zlib(data, 6),
        Compression::Lzw => Ok(lzw_encode(data)),
        Compression::Zstd => zstd(data, 3),
    }
}

/// `imagecodecs.deflate_encode(data)`: libdeflate's zlib format.
pub fn deflate_zlib(data: &[u8], level: i32) -> Result<Vec<u8>, String> {
    unsafe {
        let compressor = libdeflate_sys::libdeflate_alloc_compressor(level);
        if compressor.is_null() {
            return Err("libdeflate could not start its compressor.".into());
        }
        let bound = libdeflate_sys::libdeflate_zlib_compress_bound(compressor, data.len());
        let mut out = vec![0u8; bound];
        let written = libdeflate_sys::libdeflate_zlib_compress(
            compressor,
            data.as_ptr() as *const _,
            data.len(),
            out.as_mut_ptr() as *mut _,
            out.len(),
        );
        libdeflate_sys::libdeflate_free_compressor(compressor);
        if written == 0 {
            return Err("libdeflate could not compress a TIFF strip.".into());
        }
        out.truncate(written);
        Ok(out)
    }
}

/// `imagecodecs.zstd_encode(data)`: `ZSTD_compress` at level 3.
pub fn zstd(data: &[u8], level: i32) -> Result<Vec<u8>, String> {
    unsafe {
        let bound = zstd_sys::ZSTD_compressBound(data.len());
        let mut out = vec![0u8; bound];
        let written = zstd_sys::ZSTD_compress(
            out.as_mut_ptr() as *mut _,
            out.len(),
            data.as_ptr() as *const _,
            data.len(),
            level,
        );
        if zstd_sys::ZSTD_isError(written) != 0 {
            return Err("Zstandard could not compress a TIFF strip.".into());
        }
        out.truncate(written);
        Ok(out)
    }
}

const LZW_CLEAR: u32 = 256;
const LZW_EOI: u32 = 257;
const LZW_FIRST: i32 = 258;
const LZW_HASH_SIZE: usize = 7349;
const LZW_HASH_STEP: i64 = 257;
const LZW_CHECK_GAP: i64 = 10000;

/// `imcd_lzw_encode` of imagecodecs 2026.8.16 (MSB-first TIFF LZW with the
/// table reset when the compression ratio stops improving).
pub fn lzw_encode(src: &[u8]) -> Vec<u8> {
    let mut dst: Vec<u8> = Vec::with_capacity(src.len() * 141 / 100 + 3);
    // `dstbyte` is a C int that only ever shifts left; only its low bits
    // reach the output, so a wrapping u32 gives the same bytes.
    let mut dstbyte: u32;
    let mut bitc: u32;
    let mut bitw: u32 = 9;
    macro_rules! write_dst {
        () => {
            dst.push((dstbyte >> bitc) as u8)
        };
    }
    bitc = 1;
    dstbyte = LZW_CLEAR;
    write_dst!();
    if src.is_empty() {
        dstbyte = ((dstbyte << bitw) | LZW_EOI) << 8;
        bitc += bitw;
        write_dst!();
        bitc -= 8;
        write_dst!();
        return dst;
    }
    let mut hash_keys = vec![-1i32; LZW_HASH_SIZE];
    let mut hash_values = vec![0i32; LZW_HASH_SIZE];
    let mut nextcode = LZW_FIRST;
    let mut omega = src[0] as i32;
    let mut incount_base: i64 = 0;
    let mut outcount_base: i64 = 1;
    let mut checkpoint: i64 = LZW_CHECK_GAP;
    let mut enc_ratio: i64 = 0;
    let write_code = |dst: &mut Vec<u8>, dstbyte: &mut u32, bitc: &mut u32, bitw: u32, code: u32| {
        *dstbyte = (dstbyte.wrapping_shl(bitw)) | code;
        *bitc = bitc.wrapping_add(bitw).wrapping_sub(8);
        dst.push((*dstbyte >> *bitc) as u8);
        if *bitc >= 8 {
            *bitc -= 8;
            dst.push((*dstbyte >> *bitc) as u8);
        }
    };
    let mut srcindex = 1usize;
    'outer: while srcindex < src.len() {
        let k = src[srcindex] as i32;
        let hashkey = (omega << 8) | k;
        let mut hashcode = ((hashkey as i64 * LZW_HASH_STEP) % LZW_HASH_SIZE as i64) as usize;
        while hash_keys[hashcode] >= 0 {
            if hash_keys[hashcode] == hashkey {
                omega = hash_values[hashcode];
                srcindex += 1;
                continue 'outer;
            }
            hashcode += 1;
            if hashcode == LZW_HASH_SIZE {
                hashcode = 0;
            }
        }
        hash_keys[hashcode] = hashkey;
        hash_values[hashcode] = nextcode;
        nextcode += 1;
        write_code(&mut dst, &mut dstbyte, &mut bitc, bitw, omega as u32);
        omega = k;
        if nextcode == 4096 {
            write_code(&mut dst, &mut dstbyte, &mut bitc, bitw, LZW_CLEAR);
            hash_keys.iter_mut().for_each(|key| *key = -1);
            nextcode = LZW_FIRST;
            bitw = 9;
            incount_base = srcindex as i64;
            outcount_base = dst.len() as i64;
            enc_ratio = 0;
            checkpoint = srcindex as i64 + LZW_CHECK_GAP;
        } else {
            match nextcode {
                512 => bitw = 10,
                1024 => bitw = 11,
                2048 => bitw = 12,
                _ => {}
            }
            if srcindex as i64 >= checkpoint {
                let incount = srcindex as i64 - incount_base;
                let outcount = dst.len() as i64 - outcount_base;
                checkpoint = srcindex as i64 + LZW_CHECK_GAP;
                if outcount > 0 {
                    let ratio = if incount > 0x007f_ffff {
                        let r = outcount >> 8;
                        if r == 0 { 0x7fff_ffff } else { incount / r }
                    } else {
                        (incount << 8) / outcount
                    };
                    if ratio <= enc_ratio {
                        write_code(&mut dst, &mut dstbyte, &mut bitc, bitw, LZW_CLEAR);
                        hash_keys.iter_mut().for_each(|key| *key = -1);
                        nextcode = LZW_FIRST;
                        bitw = 9;
                        incount_base = srcindex as i64;
                        outcount_base = dst.len() as i64;
                        enc_ratio = 0;
                    } else {
                        enc_ratio = ratio;
                    }
                }
            }
        }
        srcindex += 1;
    }
    write_code(&mut dst, &mut dstbyte, &mut bitc, bitw, omega as u32);
    match nextcode {
        511 => bitw = 10,
        1023 => bitw = 11,
        2047 => bitw = 12,
        _ => {}
    }
    dstbyte = ((dstbyte.wrapping_shl(bitw)) | LZW_EOI).wrapping_shl(8);
    bitc += bitw;
    write_dst!();
    if bitc >= 8 {
        bitc -= 8;
        write_dst!();
        if bitc >= 8 {
            bitc -= 8;
            write_dst!();
        }
    }
    dst
}

enum Value {
    Short(Vec<u16>),
    Long(Vec<u32>),
    Rational(u32, u32),
    Ascii(&'static [u8]),
    Undefined(Vec<u8>),
}

impl Value {
    fn dtype(&self) -> u16 {
        match self {
            Value::Short(_) => 3,
            Value::Long(_) => 4,
            Value::Rational(..) => 5,
            Value::Ascii(_) => 2,
            Value::Undefined(_) => 7,
        }
    }

    fn count(&self) -> u32 {
        match self {
            Value::Short(items) => items.len() as u32,
            Value::Long(items) => items.len() as u32,
            Value::Rational(..) => 1,
            Value::Ascii(text) => text.len() as u32,
            Value::Undefined(bytes) => bytes.len() as u32,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        match self {
            Value::Short(items) => items.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Value::Long(items) => items.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Value::Rational(a, b) => [a.to_le_bytes(), b.to_le_bytes()].concat(),
            Value::Ascii(text) => text.to_vec(),
            Value::Undefined(bytes) => bytes.clone(),
        }
    }
}

/// Header, IFD and tag values for the given strips; the strips start at the
/// returned offset.
#[allow(clippy::too_many_arguments)]
fn header(
    width: usize,
    height: usize,
    channels: usize,
    bits: u16,
    compression: Compression,
    rows_per_strip: usize,
    counts: &[u64],
    icc: Option<&[u8]>,
) -> Result<(Vec<u8>, u64), String> {
    let strips = counts.len();
    let build = |offsets: &[u32]| -> Vec<(u16, Value)> {
        let mut tags = vec![
            (256, Value::Long(vec![width as u32])),
            (257, Value::Long(vec![height as u32])),
            (258, Value::Short(vec![bits; channels])),
            (259, Value::Short(vec![compression.tag()])),
            // RGB, or gray with black at zero
            (262, Value::Short(vec![if channels == 1 { 1 } else { 2 }])),
            (273, Value::Long(offsets.to_vec())),
            (277, Value::Short(vec![channels as u16])),
            (278, Value::Long(vec![rows_per_strip as u32])),
            (279, Value::Long(counts.iter().map(|&c| c as u32).collect())),
            (282, Value::Rational(1, 1)),
            (283, Value::Rational(1, 1)),
        ];
        // tifffile writes PlanarConfiguration only for several samples
        if channels > 1 {
            tags.push((284, Value::Short(vec![1])));
        }
        tags.push((296, Value::Short(vec![1])));
        tags.push((305, Value::Ascii(b"tifffile.py\0")));
        if compression != Compression::None {
            tags.push((317, Value::Short(vec![2])));
        }
        // The colour profile, tag 34675 (2026-11-13)
        if let Some(icc) = icc {
            tags.push((34675, Value::Undefined(icc.to_vec())));
        }
        tags
    };
    let encode = |tags: &[(u16, Value)]| -> Vec<u8> {
        let mut ifd = Vec::new();
        ifd.extend_from_slice(&(tags.len() as u16).to_le_bytes());
        let mut values: Vec<(usize, Vec<u8>)> = Vec::new();
        for (index, (code, value)) in tags.iter().enumerate() {
            let bytes = value.bytes();
            ifd.extend_from_slice(&code.to_le_bytes());
            ifd.extend_from_slice(&value.dtype().to_le_bytes());
            ifd.extend_from_slice(&value.count().to_le_bytes());
            if bytes.len() <= 4 {
                let mut field = bytes.clone();
                field.resize(4, 0);
                ifd.extend_from_slice(&field);
            } else {
                ifd.extend_from_slice(&[0; 4]);
                values.push((2 + index * 12 + 8, bytes));
            }
        }
        ifd.extend_from_slice(&[0; 4]);
        for (field, bytes) in values {
            if ifd.len() % 2 == 1 {
                ifd.push(0);
            }
            let pointer = (8 + ifd.len()) as u32;
            ifd[field..field + 4].copy_from_slice(&pointer.to_le_bytes());
            ifd.extend_from_slice(&bytes);
        }
        if ifd.len() % 2 == 1 {
            ifd.push(0);
        }
        let mut file = b"II\x2a\x00\x08\x00\x00\x00".to_vec();
        file.extend_from_slice(&ifd);
        file
    };
    // The header size does not depend on the offset values.
    let probe = encode(&build(&vec![0; strips]));
    let start = probe.len() as u64;
    let data_offset = start + (16 - start % 16) % 16;
    let total: u64 = counts.iter().sum();
    if data_offset + total > u32::MAX as u64 {
        return Err("The picture is too large for a classic TIFF file.".into());
    }
    let mut offsets = Vec::with_capacity(strips);
    let mut position = data_offset;
    for &count in counts {
        offsets.push(position as u32);
        position += count;
    }
    let mut file = encode(&build(&offsets));
    file.resize(data_offset as usize, 0);
    Ok((file, data_offset))
}

/// Write the export TIFF to `path`. `channels` is 3 (RGB) or 1 (gray).
pub fn write_tiff(
    path: &Path,
    picture: Picture<'_>,
    width: usize,
    height: usize,
    channels: usize,
    compression: Compression,
    icc: Option<&[u8]>,
) -> Result<(), String> {
    let failed = |error: std::io::Error| format!("The file {} cannot be written: {error}.", path.display());
    if compression == Compression::None {
        // Write the rows straight from the picture: no second full copy.
        check(picture, width, height, channels)?;
        let row_bytes = width * channels * picture.sample_bytes();
        let bits = (picture.sample_bytes() * 8) as u16;
        let (head, _) =
            header(width, height, channels, bits, compression, height, &[(row_bytes * height) as u64], icc)?;
        let file = File::create(path).map_err(failed)?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        writer.write_all(&head).map_err(failed)?;
        let samples = width * height * channels;
        match picture {
            Picture::Eight(data) => writer.write_all(&data[..samples]).map_err(failed)?,
            #[cfg(target_endian = "little")]
            Picture::Sixteen(data) => {
                // SAFETY: a u8 view of u16 samples; no padding, always aligned.
                let view = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, samples * 2) };
                writer.write_all(view).map_err(failed)?;
            }
            #[cfg(not(target_endian = "little"))]
            Picture::Sixteen(_) => {
                let block = (4 << 20) / row_bytes.max(1) + 1;
                let mut first = 0;
                while first < height {
                    let last = (first + block).min(height);
                    writer.write_all(&picture.strip(width, channels, first, last, false).bytes()).map_err(failed)?;
                    first = last;
                }
            }
        }
        return writer.flush().map_err(failed);
    }
    let parts = encode_tiff(picture, width, height, channels, compression, icc)?;
    let file = File::create(path).map_err(failed)?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);
    for part in parts {
        writer.write_all(&part).map_err(failed)?;
    }
    writer.flush().map_err(failed)
}

fn check(picture: Picture<'_>, width: usize, height: usize, channels: usize) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("The picture for the TIFF file is empty.".into());
    }
    if channels != 1 && channels != 3 {
        return Err("The TIFF picture must be RGB or gray.".into());
    }
    let available = match picture {
        Picture::Eight(data) => data.len(),
        Picture::Sixteen(data) => data.len(),
    };
    if available < width * height * channels {
        return Err("The TIFF picture buffer is too small.".into());
    }
    if (width * height * channels * picture.sample_bytes()) as u64 > CLASSIC_LIMIT {
        return Err("The picture is too large for a classic TIFF file.".into());
    }
    Ok(())
}

/// The export TIFF as a list of byte parts (header, then each strip).
pub fn encode_tiff(
    picture: Picture<'_>,
    width: usize,
    height: usize,
    channels: usize,
    compression: Compression,
    icc: Option<&[u8]>,
) -> Result<Vec<Vec<u8>>, String> {
    check(picture, width, height, channels)?;
    let samples = width * height * channels;
    let sample_bytes = picture.sample_bytes();
    let row_bytes = width * channels * sample_bytes;
    let bits = (sample_bytes * 8) as u16;
    if compression == Compression::None {
        let strip = picture.strip(width, channels, 0, height, false).bytes().into_owned();
        let (head, _) = header(width, height, channels, bits, compression, height, &[strip.len() as u64], icc)?;
        return Ok(vec![head, strip]);
    }
    let rows_per_strip = (262_144 / row_bytes).clamp(1, height);
    let strips = height.div_ceil(rows_per_strip);
    let encode = |index: usize| -> Result<Vec<u8>, String> {
        let first = index * rows_per_strip;
        let last = (first + rows_per_strip).min(height);
        compress(&picture.strip(width, channels, first, last, true).bytes(), compression)
    };
    let parts: Vec<Result<Vec<u8>, String>> = if parallel::should_parallel(samples) {
        parallel::run(|| (0..strips).into_par_iter().map(encode).collect())
    } else {
        (0..strips).map(encode).collect()
    };
    let parts: Vec<Vec<u8>> = parts.into_iter().collect::<Result<_, _>>()?;
    let counts: Vec<u64> = parts.iter().map(|part| part.len() as u64).collect();
    let (head, _) = header(width, height, channels, bits, compression, rows_per_strip, &counts, icc)?;
    let mut out = Vec::with_capacity(parts.len() + 1);
    out.push(head);
    out.extend(parts);
    Ok(out)
}
