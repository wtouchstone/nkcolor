//! PNG files as the server wrote them.
//!
//! - `encode_libpng` repeats what OpenCV 4.12's PNG writer asks libpng
//!   1.6.43 to do: the IHDR chunk, the row filter that libpng picks by the
//!   minimum sum of absolute differences (`png_write_find_filter`), the zlib
//!   window that libpng shrinks for small pictures (`png_deflate_claim`,
//!   `optimize_cmf`), and IDAT chunks of 8,192 bytes cut where libpng cuts
//!   them (`png_compress_IDAT`). zlib is the same C library (1.3.1).
//! - `encode_simple` repeats the server's own `encode_png`: filter type 0 on
//!   every row and one IDAT chunk from `zlib.compress`.

use super::zlib;

pub const FILTER_NONE: u8 = 0x08;
pub const FILTER_SUB: u8 = 0x10;
pub const FILTER_UP: u8 = 0x20;
pub const FILTER_AVG: u8 = 0x40;
pub const FILTER_PAETH: u8 = 0x80;
pub const ALL_FILTERS: u8 = FILTER_NONE | FILTER_SUB | FILTER_UP | FILTER_AVG | FILTER_PAETH;

const ZBUF_SIZE: usize = 8192;

/// The settings OpenCV passes to libpng.
#[derive(Clone, Copy, Debug)]
pub struct LibpngOptions {
    /// zlib level, 0 to 9.
    pub level: i32,
    /// zlib strategy (OpenCV always sets one).
    pub strategy: i32,
    /// libpng filter mask; zero means libpng's default (all filters for
    /// RGB at 8 or 16 bits).
    pub filters: u8,
}

/// A picture to write: `height` rows of `width * channels` samples.
pub enum Samples<'a> {
    Eight(&'a [u8]),
    Sixteen(&'a [u16]),
}

fn push_chunk(out: &mut Vec<u8>, name: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(name);
    out.extend_from_slice(data);
    let crc = zlib::crc32(zlib::crc32(0, name), data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn ihdr(width: usize, height: usize, depth: u8, color_type: u8) -> [u8; 13] {
    let mut buffer = [0u8; 13];
    buffer[..4].copy_from_slice(&(width as u32).to_be_bytes());
    buffer[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    buffer[8] = depth;
    buffer[9] = color_type;
    buffer
}

const SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

#[inline]
fn weight(value: u8) -> usize {
    if value < 128 { value as usize } else { 256 - value as usize }
}

/// The row filters of libpng 1.6.43 with their early stop.
struct Filters {
    mask: u8,
    bpp: usize,
    prev: Vec<u8>,
    row: Vec<u8>,
    try_row: Vec<u8>,
    best: Vec<u8>,
}

impl Filters {
    fn none_sum(&self) -> usize {
        self.row[1..].iter().map(|&v| weight(v)).sum()
    }

    fn sub(&mut self, lmins: usize) -> usize {
        let n = self.row.len() - 1;
        let bpp = self.bpp.min(n);
        self.try_row[0] = 1;
        let mut sum = 0usize;
        for i in 0..bpp {
            let v = self.row[1 + i];
            self.try_row[1 + i] = v;
            sum += weight(v);
        }
        for i in bpp..n {
            let v = self.row[1 + i].wrapping_sub(self.row[1 + i - self.bpp]);
            self.try_row[1 + i] = v;
            sum += weight(v);
            if sum > lmins {
                break;
            }
        }
        sum
    }

    fn up(&mut self, lmins: usize) -> usize {
        let n = self.row.len() - 1;
        self.try_row[0] = 2;
        let mut sum = 0usize;
        for i in 0..n {
            let v = self.row[1 + i].wrapping_sub(self.prev[1 + i]);
            self.try_row[1 + i] = v;
            sum += weight(v);
            if sum > lmins {
                break;
            }
        }
        sum
    }

    fn avg(&mut self, lmins: usize) -> usize {
        let n = self.row.len() - 1;
        let bpp = self.bpp.min(n);
        self.try_row[0] = 3;
        let mut sum = 0usize;
        for i in 0..bpp {
            let v = (self.row[1 + i] as i32 - (self.prev[1 + i] as i32 / 2)) as u8;
            self.try_row[1 + i] = v;
            sum += weight(v);
        }
        for i in bpp..n {
            let average = (self.prev[1 + i] as i32 + self.row[1 + i - self.bpp] as i32) / 2;
            let v = (self.row[1 + i] as i32 - average) as u8;
            self.try_row[1 + i] = v;
            sum += weight(v);
            if sum > lmins {
                break;
            }
        }
        sum
    }

    fn paeth(&mut self, lmins: usize) -> usize {
        let n = self.row.len() - 1;
        let bpp = self.bpp.min(n);
        self.try_row[0] = 4;
        let mut sum = 0usize;
        for i in 0..bpp {
            let v = self.row[1 + i].wrapping_sub(self.prev[1 + i]);
            self.try_row[1 + i] = v;
            sum += weight(v);
        }
        for i in bpp..n {
            let b = self.prev[1 + i] as i32;
            let c = self.prev[1 + i - self.bpp] as i32;
            let a = self.row[1 + i - self.bpp] as i32;
            let p = b - c;
            let pc = a - c;
            let pa = p.abs();
            let pb = pc.abs();
            let pc = (p + pc).abs();
            let predictor = if pa <= pb && pa <= pc {
                a
            } else if pb <= pc {
                b
            } else {
                c
            };
            let v = (self.row[1 + i] as i32 - predictor) as u8;
            self.try_row[1 + i] = v;
            sum += weight(v);
            if sum > lmins {
                break;
            }
        }
        sum
    }

    /// `png_write_find_filter`: the filtered row to compress.
    fn choose(&mut self) -> &[u8] {
        let mask = self.mask;
        let only = |filter: u8| mask == filter;
        self.best.copy_from_slice(&self.row);
        let mut mins = usize::MAX - 256;
        if mask & FILTER_NONE != 0 && mask != FILTER_NONE {
            mins = self.none_sum();
        }
        type Setup = fn(&mut Filters, usize) -> usize;
        let steps: [(u8, Setup); 4] = [
            (FILTER_SUB, Filters::sub),
            (FILTER_UP, Filters::up),
            (FILTER_AVG, Filters::avg),
            (FILTER_PAETH, Filters::paeth),
        ];
        for (filter, setup) in steps {
            if only(filter) {
                setup(self, usize::MAX);
                self.best.copy_from_slice(&self.try_row);
            } else if mask & filter != 0 {
                let sum = setup(self, mins);
                if sum < mins {
                    mins = sum;
                    self.best.copy_from_slice(&self.try_row);
                }
            }
        }
        &self.best
    }
}

/// Write a PNG file as OpenCV 4.12 and libpng 1.6.43 write it. `channels`
/// is 3 (RGB, in that order in memory) or 1 (gray, colour type 0, as
/// `cv2.imencode` writes a two-dimensional picture; 2026-11-13).
pub fn encode_libpng(
    samples: Samples<'_>,
    width: usize,
    height: usize,
    channels: usize,
    options: &LibpngOptions,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || (channels != 3 && channels != 1) {
        return Err("The PNG picture must be a non-empty RGB or gray picture.".into());
    }
    if width > 0x7FFF_FFFF || height > 0x7FFF_FFFF {
        return Err("The picture is too large for a PNG file.".into());
    }
    let (depth, sample_bytes) = match samples {
        Samples::Eight(data) => {
            if data.len() < width * height * channels {
                return Err("The PNG picture buffer is too small.".into());
            }
            (8u8, 1usize)
        }
        Samples::Sixteen(data) => {
            if data.len() < width * height * channels {
                return Err("The PNG picture buffer is too small.".into());
            }
            (16u8, 2usize)
        }
    };
    let row_bytes = width * channels * sample_bytes;
    let mut out = Vec::with_capacity(row_bytes * height / 2 + 1024);
    out.extend_from_slice(&SIGNATURE);
    let colour_type = if channels == 1 { 0 } else { 2 };
    push_chunk(&mut out, b"IHDR", &ihdr(width, height, depth, colour_type));

    // png_write_IHDR: no filter set means all filters for 8 and 16 bits.
    let mut mask = if options.filters == 0 { ALL_FILTERS } else { options.filters };
    // png_write_start_row.
    if height == 1 {
        mask &= !(FILTER_UP | FILTER_AVG | FILTER_PAETH);
    }
    if width == 1 {
        mask &= !(FILTER_SUB | FILTER_AVG | FILTER_PAETH);
    }
    if mask == 0 {
        mask = FILTER_NONE;
    }
    // png_image_size and png_deflate_claim.
    let image_size: u64 = if row_bytes < 32768 && height < 32768 {
        (row_bytes as u64 + 1) * height as u64
    } else {
        0xFFFF_FFFF
    };
    let mut window_bits = 15;
    if image_size <= 16384 {
        let mut half_window = 1u64 << (window_bits - 1);
        while image_size + 262 <= half_window {
            half_window >>= 1;
            window_bits -= 1;
        }
    }
    let mut stream = zlib::Deflate::new(options.level, window_bits, 8, options.strategy)?;
    let mut zbuffer = vec![0u8; ZBUF_SIZE];
    let mut zfill = 0usize; // bytes of zbuffer in use
    let mut have_idat = false;

    let mut filters = Filters {
        mask,
        bpp: channels * sample_bytes,
        prev: vec![0u8; row_bytes + 1],
        row: vec![0u8; row_bytes + 1],
        try_row: vec![0u8; row_bytes + 1],
        best: vec![0u8; row_bytes + 1],
    };

    let write_idat = |out: &mut Vec<u8>, data: &mut [u8], have_idat: &mut bool| {
        if !*have_idat {
            optimize_cmf(data, image_size);
        }
        if !data.is_empty() {
            push_chunk(out, b"IDAT", data);
        }
        *have_idat = true;
    };

    for y in 0..height {
        match samples {
            Samples::Eight(data) => {
                filters.row[1..].copy_from_slice(&data[y * row_bytes..(y + 1) * row_bytes]);
            }
            Samples::Sixteen(data) => {
                let line = &data[y * width * channels..(y + 1) * width * channels];
                for (pair, value) in filters.row[1..].chunks_exact_mut(2).zip(line) {
                    pair.copy_from_slice(&value.to_be_bytes());
                }
            }
        }
        filters.row[0] = 0;
        let filtered = filters.choose().to_vec();
        // png_compress_IDAT with Z_NO_FLUSH, and Z_FINISH after the last row.
        let mut input: &[u8] = &filtered;
        loop {
            let (status, left_in, left_out) =
                stream.step(input, &mut zbuffer[zfill..], zlib::Z_NO_FLUSH);
            input = &input[input.len() - left_in..];
            zfill = ZBUF_SIZE - left_out;
            if left_out == 0 {
                write_idat(&mut out, &mut zbuffer[..], &mut have_idat);
                zfill = 0;
            }
            if status != zlib::Z_OK {
                return Err(format!("zlib failed with status {status} in the PNG data."));
            }
            if input.is_empty() {
                break;
            }
        }
        if mask & (FILTER_UP | FILTER_AVG | FILTER_PAETH) != 0 {
            std::mem::swap(&mut filters.prev, &mut filters.row);
        }
    }
    loop {
        let (status, _left_in, left_out) = stream.step(&[], &mut zbuffer[zfill..], zlib::Z_FINISH);
        zfill = ZBUF_SIZE - left_out;
        if left_out == 0 {
            write_idat(&mut out, &mut zbuffer[..], &mut have_idat);
            zfill = 0;
            if status == zlib::Z_OK {
                continue;
            }
        }
        if status == zlib::Z_STREAM_END {
            let size = zfill;
            write_idat(&mut out, &mut zbuffer[..size], &mut have_idat);
            break;
        }
        if status != zlib::Z_OK {
            return Err(format!("zlib failed with status {status} at the end of the PNG data."));
        }
    }
    push_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// libpng's `optimize_cmf`.
fn optimize_cmf(data: &mut [u8], data_size: u64) {
    if data.len() < 2 || data_size > 16384 {
        return;
    }
    let mut cmf = data[0] as u32;
    if (cmf & 0x0f) == 8 && (cmf & 0xf0) <= 0x70 {
        let mut cinfo = cmf >> 4;
        let mut half_window = 1u64 << (cinfo + 7);
        if data_size <= half_window {
            loop {
                half_window >>= 1;
                cinfo -= 1;
                if !(cinfo > 0 && data_size <= half_window) {
                    break;
                }
            }
            cmf = (cmf & 0x0f) | (cinfo << 4);
            data[0] = cmf as u8;
            let mut tmp = (data[1] as u32) & 0xe0;
            tmp += 0x1f - ((cmf << 8) + tmp) % 0x1f;
            data[1] = tmp as u8;
        }
    }
}

/// The server's `encode_png`: 8-bit RGB, filter type 0 on every row, one
/// IDAT chunk from `zlib.compress(rows, level)`.
pub fn encode_simple(data: &[u8], width: usize, height: usize, level: i32) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || data.len() < width * height * 3 {
        return Err("The PNG picture must be a non-empty RGB picture.".into());
    }
    let row_bytes = width * 3;
    let mut rows = vec![0u8; (row_bytes + 1) * height];
    for y in 0..height {
        rows[y * (row_bytes + 1) + 1..(y + 1) * (row_bytes + 1)]
            .copy_from_slice(&data[y * row_bytes..(y + 1) * row_bytes]);
    }
    let compressed = zlib::compress(&rows, level)?;
    let mut out = Vec::with_capacity(compressed.len() + 64);
    out.extend_from_slice(&SIGNATURE);
    push_chunk(&mut out, b"IHDR", &ihdr(width, height, 8, 2));
    push_chunk(&mut out, b"IDAT", &compressed);
    push_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}
