//! Put an ICC colour profile into an encoded PNG, JPEG or WebP file
//! (2026-11-13).
//!
//! User, 2026-11-13: "why the hell do exported files not have a color
//! profile. fix that". The export encoders give the same bytes as OpenCV and
//! imagecodecs; this step adds the profile to their finished file, so the
//! pixels and the encoders stay as they were.
//!
//! - PNG: an `iCCP` chunk right after `IHDR` (PNG 1.2, section 11.3.3.3).
//! - JPEG: `APP2` segments named `ICC_PROFILE` after `SOI` and any `APP0`
//!   (ICC.1:2010, annex B.4).
//! - WebP: the extended layout: `VP8X` with the ICC flag, then `ICCP`, then
//!   the image chunk (WebP container specification).
//!
//! TIFF writes its profile as tag 34675 in `tiff.rs`.

use super::zlib;

pub const PNG: u32 = 0;
pub const JPEG: u32 = 1;
pub const WEBP: u32 = 2;

/// The profile name in the PNG `iCCP` chunk.
const PNG_PROFILE_NAME: &[u8] = b"ICC Profile";
/// Profile bytes in one JPEG `APP2` segment: 65,535 less the length field,
/// the `ICC_PROFILE\0` name, and the two counters.
const JPEG_CHUNK: usize = 65_535 - 2 - 12 - 2;

pub fn embed(kind: u32, file: &[u8], icc: &[u8], width: usize, height: usize) -> Result<Vec<u8>, String> {
    if icc.len() < 128 || &icc[36..40] != b"acsp" {
        return Err("The colour profile is not an ICC profile.".into());
    }
    match kind {
        PNG => embed_png(file, icc),
        JPEG => embed_jpeg(file, icc),
        WEBP => embed_webp(file, icc, width, height),
        _ => Err("The file type for the colour profile is not known.".into()),
    }
}

fn embed_png(file: &[u8], icc: &[u8]) -> Result<Vec<u8>, String> {
    const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
    // The signature, then IHDR: length 13, type, data, CRC
    let after_ihdr = SIGNATURE.len() + 4 + 4 + 13 + 4;
    if file.len() < after_ihdr || &file[..8] != SIGNATURE || &file[12..16] != b"IHDR" {
        return Err("The file is not a PNG file.".into());
    }
    if chunk_names(&file[8..]).any(|name| name == *b"iCCP" || name == *b"sRGB") {
        return Err("The PNG file already has a colour profile.".into());
    }
    let mut data = PNG_PROFILE_NAME.to_vec();
    data.push(0); // the end of the name
    data.push(0); // compression method 0, zlib
    data.extend_from_slice(&zlib::compress(icc, 9)?);
    let mut out = Vec::with_capacity(file.len() + data.len() + 12);
    out.extend_from_slice(&file[..after_ihdr]);
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(b"iCCP");
    out.extend_from_slice(&data);
    let crc = zlib::crc32(zlib::crc32(0, b"iCCP"), &data);
    out.extend_from_slice(&crc.to_be_bytes());
    out.extend_from_slice(&file[after_ihdr..]);
    Ok(out)
}

/// The chunk names of a PNG file after its signature.
fn chunk_names(mut rest: &[u8]) -> impl Iterator<Item = [u8; 4]> + '_ {
    std::iter::from_fn(move || {
        if rest.len() < 12 {
            return None;
        }
        let length = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize;
        let name = [rest[4], rest[5], rest[6], rest[7]];
        rest = rest.get(12 + length..).unwrap_or(&[]);
        Some(name)
    })
}

fn embed_jpeg(file: &[u8], icc: &[u8]) -> Result<Vec<u8>, String> {
    if file.len() < 4 || file[0] != 0xFF || file[1] != 0xD8 {
        return Err("The file is not a JPEG file.".into());
    }
    // Keep SOI and an APP0 (JFIF) segment first, as JFIF requires
    let mut at = 2;
    if file.len() >= at + 4 && file[at] == 0xFF && file[at + 1] == 0xE0 {
        let length = u16::from_be_bytes([file[at + 2], file[at + 3]]) as usize;
        at += 2 + length;
        if at > file.len() {
            return Err("The JPEG file ends inside its first segment.".into());
        }
    }
    let chunks: Vec<&[u8]> = icc.chunks(JPEG_CHUNK).collect();
    if chunks.len() > 255 {
        return Err("The colour profile is too large for a JPEG file.".into());
    }
    let mut out = Vec::with_capacity(file.len() + icc.len() + 18 * chunks.len());
    out.extend_from_slice(&file[..at]);
    for (index, chunk) in chunks.iter().enumerate() {
        out.extend_from_slice(&[0xFF, 0xE2]);
        out.extend_from_slice(&((2 + 12 + 2 + chunk.len()) as u16).to_be_bytes());
        out.extend_from_slice(b"ICC_PROFILE\0");
        out.push((index + 1) as u8);
        out.push(chunks.len() as u8);
        out.extend_from_slice(chunk);
    }
    out.extend_from_slice(&file[at..]);
    Ok(out)
}

fn embed_webp(file: &[u8], icc: &[u8], width: usize, height: usize) -> Result<Vec<u8>, String> {
    if file.len() < 20 || &file[..4] != b"RIFF" || &file[8..12] != b"WEBP" {
        return Err("The file is not a WebP file.".into());
    }
    let image = &file[12..];
    let name = &image[..4];
    if name != b"VP8 " && name != b"VP8L" {
        return Err("The WebP file is not a simple lossy or lossless file.".into());
    }
    if width == 0 || height == 0 || width > 1 << 24 || height > 1 << 24 {
        return Err("The WebP picture size is not valid.".into());
    }
    let mut body = Vec::with_capacity(image.len() + icc.len() + 40);
    body.extend_from_slice(b"WEBP");
    // VP8X: flags (ICC 0x20), three reserved bytes, canvas width and height
    // less one, 24 bits each
    let mut vp8x = vec![0x20, 0, 0, 0];
    vp8x.extend_from_slice(&((width - 1) as u32).to_le_bytes()[..3]);
    vp8x.extend_from_slice(&((height - 1) as u32).to_le_bytes()[..3]);
    push_riff_chunk(&mut body, b"VP8X", &vp8x);
    push_riff_chunk(&mut body, b"ICCP", icc);
    body.extend_from_slice(image);
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

fn push_riff_chunk(out: &mut Vec<u8>, name: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(name);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    if data.len() % 2 == 1 {
        out.push(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile() -> Vec<u8> {
        let mut icc = vec![0u8; 131];
        icc[36..40].copy_from_slice(b"acsp");
        icc
    }

    #[test]
    fn a_jpeg_profile_follows_jfif_and_keeps_the_rest() {
        let file = [0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0xAA, 0xBB, 0xFF, 0xDB, 0xFF, 0xD9];
        let out = embed(JPEG, &file, &profile(), 1, 1).unwrap();
        assert_eq!(&out[..8], &file[..8]);
        assert_eq!(&out[8..10], &[0xFF, 0xE2]);
        assert_eq!(&out[12..24], b"ICC_PROFILE\0");
        assert_eq!(&out[24..26], &[1, 1]);
        assert_eq!(&out[out.len() - 4..], &file[8..]);
    }

    #[test]
    fn a_webp_file_becomes_extended_with_an_even_profile_chunk() {
        let mut file = b"RIFF\x0e\x00\x00\x00WEBPVP8L\x02\x00\x00\x00\x2f\x00".to_vec();
        let size = (file.len() - 8) as u32;
        file[4..8].copy_from_slice(&size.to_le_bytes());
        let out = embed(WEBP, &file, &profile(), 300, 200).unwrap();
        assert_eq!(&out[12..16], b"VP8X");
        assert_eq!(out[20], 0x20);
        assert_eq!(&out[24..27], &299u32.to_le_bytes()[..3]);
        assert_eq!(&out[27..30], &199u32.to_le_bytes()[..3]);
        assert_eq!(&out[30..34], b"ICCP");
        // 131 profile bytes and one pad byte, then the image chunk
        assert_eq!(&out[38 + 132..42 + 132], b"VP8L");
        assert_eq!(u32::from_le_bytes([out[4], out[5], out[6], out[7]]) as usize, out.len() - 8);
    }

    #[test]
    fn a_file_that_is_not_an_icc_profile_is_refused() {
        assert!(embed(PNG, b"\x89PNG\r\n\x1a\n", &[0u8; 200], 1, 1).is_err());
    }
}
