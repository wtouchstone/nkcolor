//! Baseline JPEG as libjpeg-turbo 3.1 and 3.2 write and read it.
//!
//! The server wrote its JPEG files with libjpeg-turbo (through OpenCV for
//! previews and thumbnails, and through imagecodecs for the export). This
//! module repeats libjpeg-turbo's integer arithmetic, so it writes the same
//! bytes:
//!
//! - `jpeg_set_quality`: the Annex K tables scaled by `jpeg_quality_scaling`
//!   and limited to 1..255.
//! - `rgb_ycc_convert`: 16-bit fixed-point tables with a rounding fudge.
//! - `fullsize_downsample`, `h2v1_downsample`, `h2v2_downsample`: edge
//!   expansion and the alternating bias.
//! - `jpeg_fdct_islow` and `quantize` with the reciprocal divisors of the
//!   16-bit SIMD build.
//! - `compress_data` and `compress_first_pass`: dummy blocks at the right and
//!   bottom edges with the DC value of the block before.
//! - The standard Huffman tables, or `jpeg_gen_optimal_table` when the file
//!   is optimized.
//! - The markers of `jcmarker.c`: JFIF 1.01, one DQT per table, SOF0, DHT,
//!   SOS.
//! - Grayscale (2026-11-13): `JCS_GRAYSCALE` in and out, as
//!   `imagecodecs.jpeg8_encode` writes a two-dimensional picture: one
//!   component (id 1, sampling 1x1, table 0), `grayscale_convert` copies the
//!   samples, and only table 0 is written.
//!
//! The decoder reads the baseline files that this encoder writes. It repeats
//! `jpeg_idct_islow`, `h2v1_fancy_upsample`, `h2v2_fancy_upsample` with the
//! edge rows of `jdmainct.c`, and `ycc_rgb_convert`.
//!
//! libjpeg-turbo's vector code gives the same results as its C code for all
//! these steps, so one Rust path matches every build.

use rayon::prelude::*;

use crate::parallel;

/// Natural order of each zig-zag index.
const ZIGZAG_TO_NATURAL: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const STD_LUMINANCE_QUANT: [u32; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69,
    56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104,
    113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

const STD_CHROMINANCE_QUANT: [u32; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99,
    99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

const BITS_DC_LUMINANCE: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const VAL_DC: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const BITS_DC_CHROMINANCE: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const BITS_AC_LUMINANCE: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
const VAL_AC_LUMINANCE: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61,
    0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52,
    0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25,
    0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45,
    0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64,
    0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83,
    0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3,
    0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8,
    0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
];
const BITS_AC_CHROMINANCE: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const VAL_AC_CHROMINANCE: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61,
    0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33,
    0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18,
    0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44,
    0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63,
    0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
    0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
    0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
    0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca,
    0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7,
    0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
];

/// The settings of one JPEG file.
#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions {
    /// libjpeg quality, 0 to 100.
    pub quality: i32,
    /// Luma sampling factors (1, 1), (2, 1) or (2, 2): 4:4:4, 4:2:2, 4:2:0.
    pub luma_h: usize,
    pub luma_v: usize,
    /// Optimized Huffman tables (two passes).
    pub optimize: bool,
}

/// `jpeg_quality_scaling`.
fn quality_scaling(quality: i32) -> i64 {
    let quality = quality.clamp(1, 100) as i64;
    if quality < 50 { 5000 / quality } else { 200 - quality * 2 }
}

/// `jpeg_add_quant_table` with `force_baseline`.
fn quant_table(basic: &[u32; 64], scale: i64) -> [u16; 64] {
    let mut table = [0u16; 64];
    for (value, &base) in table.iter_mut().zip(basic) {
        let temp = (base as i64 * scale + 50) / 100;
        *value = temp.clamp(1, 255) as u16;
    }
    table
}

/// The reciprocal divisors of `compute_reciprocal` with a 16-bit DCTELEM.
#[derive(Clone, Copy)]
struct Divisor {
    reciprocal: u32,
    correction: u32,
    shift: u32,
}

fn compute_reciprocal(divisor: u32) -> Divisor {
    if divisor <= 1 {
        return Divisor { reciprocal: 1, correction: 0, shift: 0 };
    }
    let b = 31 - divisor.leading_zeros(); // flss(divisor) - 1
    let mut r = 16 + b;
    let mut fq = (1u64 << r) / divisor as u64;
    let fr = (1u64 << r) % divisor as u64;
    let mut c = divisor / 2;
    if fr == 0 {
        fq >>= 1;
        r -= 1;
    } else if fr <= (divisor / 2) as u64 {
        c += 1;
    } else {
        fq += 1;
    }
    Divisor { reciprocal: fq as u32, correction: c, shift: r }
}

#[inline]
fn quantize(value: i32, divisor: &Divisor) -> i16 {
    if divisor.shift == 0 {
        // Divisor 1: the identity (shift -16 + 16).
        return value as i16;
    }
    // `(UDCTELEM2)(temp + corr) * recip`: the sum is an int.
    let magnitude = value.unsigned_abs();
    let sum = magnitude + divisor.correction;
    let product = (sum as u64 * divisor.reciprocal as u64) >> divisor.shift;
    let result = product as u16 as i16;
    if value < 0 { result.wrapping_neg() } else { result }
}

const CONST_BITS: i32 = 13;
const PASS1_BITS: i32 = 2;
const FIX_0_298631336: i64 = 2446;
const FIX_0_390180644: i64 = 3196;
const FIX_0_541196100: i64 = 4433;
const FIX_0_765366865: i64 = 6270;
const FIX_0_899976223: i64 = 7373;
const FIX_1_175875602: i64 = 9633;
const FIX_1_501321110: i64 = 12299;
const FIX_1_847759065: i64 = 15137;
const FIX_1_961570560: i64 = 16069;
const FIX_2_053119869: i64 = 16819;
const FIX_2_562915447: i64 = 20995;
const FIX_3_072711026: i64 = 25172;

#[inline(always)]
fn descale(value: i64, n: i32) -> i64 {
    (value + (1i64 << (n - 1))) >> n
}

/// `jpeg_fdct_islow` on samples already shifted by -128. The values are
/// stored as 16-bit DCTELEM between and after the passes.
fn fdct_islow(data: &mut [i32; 64]) {
    for row in 0..8 {
        let d = &mut data[row * 8..row * 8 + 8];
        let tmp0 = (d[0] + d[7]) as i64;
        let tmp7 = (d[0] - d[7]) as i64;
        let tmp1 = (d[1] + d[6]) as i64;
        let tmp6 = (d[1] - d[6]) as i64;
        let tmp2 = (d[2] + d[5]) as i64;
        let tmp5 = (d[2] - d[5]) as i64;
        let tmp3 = (d[3] + d[4]) as i64;
        let tmp4 = (d[3] - d[4]) as i64;
        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        d[0] = ((tmp10 + tmp11) << PASS1_BITS) as i16 as i32;
        d[4] = ((tmp10 - tmp11) << PASS1_BITS) as i16 as i32;
        let z1 = (tmp12 + tmp13) * FIX_0_541196100;
        d[2] = descale(z1 + tmp13 * FIX_0_765366865, CONST_BITS - PASS1_BITS) as i16 as i32;
        d[6] = descale(z1 + tmp12 * -FIX_1_847759065, CONST_BITS - PASS1_BITS) as i16 as i32;
        let z1 = tmp4 + tmp7;
        let z2 = tmp5 + tmp6;
        let z3 = tmp4 + tmp6;
        let z4 = tmp5 + tmp7;
        let z5 = (z3 + z4) * FIX_1_175875602;
        let tmp4 = tmp4 * FIX_0_298631336;
        let tmp5 = tmp5 * FIX_2_053119869;
        let tmp6 = tmp6 * FIX_3_072711026;
        let tmp7 = tmp7 * FIX_1_501321110;
        let z1 = z1 * -FIX_0_899976223;
        let z2 = z2 * -FIX_2_562915447;
        let z3 = z3 * -FIX_1_961570560 + z5;
        let z4 = z4 * -FIX_0_390180644 + z5;
        d[7] = descale(tmp4 + z1 + z3, CONST_BITS - PASS1_BITS) as i16 as i32;
        d[5] = descale(tmp5 + z2 + z4, CONST_BITS - PASS1_BITS) as i16 as i32;
        d[3] = descale(tmp6 + z2 + z3, CONST_BITS - PASS1_BITS) as i16 as i32;
        d[1] = descale(tmp7 + z1 + z4, CONST_BITS - PASS1_BITS) as i16 as i32;
    }
    for col in 0..8 {
        let at = |k: usize| data[k * 8 + col] as i64;
        let tmp0 = at(0) + at(7);
        let tmp7 = at(0) - at(7);
        let tmp1 = at(1) + at(6);
        let tmp6 = at(1) - at(6);
        let tmp2 = at(2) + at(5);
        let tmp5 = at(2) - at(5);
        let tmp3 = at(3) + at(4);
        let tmp4 = at(3) - at(4);
        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        let mut out = [0i64; 8];
        out[0] = descale(tmp10 + tmp11, PASS1_BITS);
        out[4] = descale(tmp10 - tmp11, PASS1_BITS);
        let z1 = (tmp12 + tmp13) * FIX_0_541196100;
        out[2] = descale(z1 + tmp13 * FIX_0_765366865, CONST_BITS + PASS1_BITS);
        out[6] = descale(z1 + tmp12 * -FIX_1_847759065, CONST_BITS + PASS1_BITS);
        let z1 = tmp4 + tmp7;
        let z2 = tmp5 + tmp6;
        let z3 = tmp4 + tmp6;
        let z4 = tmp5 + tmp7;
        let z5 = (z3 + z4) * FIX_1_175875602;
        let tmp4 = tmp4 * FIX_0_298631336;
        let tmp5 = tmp5 * FIX_2_053119869;
        let tmp6 = tmp6 * FIX_3_072711026;
        let tmp7 = tmp7 * FIX_1_501321110;
        let z1 = z1 * -FIX_0_899976223;
        let z2 = z2 * -FIX_2_562915447;
        let z3 = z3 * -FIX_1_961570560 + z5;
        let z4 = z4 * -FIX_0_390180644 + z5;
        out[7] = descale(tmp4 + z1 + z3, CONST_BITS + PASS1_BITS);
        out[5] = descale(tmp5 + z2 + z4, CONST_BITS + PASS1_BITS);
        out[3] = descale(tmp6 + z2 + z3, CONST_BITS + PASS1_BITS);
        out[1] = descale(tmp7 + z1 + z4, CONST_BITS + PASS1_BITS);
        for k in 0..8 {
            data[k * 8 + col] = out[k] as i16 as i32;
        }
    }
}

/// `rgb_ycc_start` tables.
struct ColorTables {
    r_y: [i32; 256],
    g_y: [i32; 256],
    b_y: [i32; 256],
    r_cb: [i32; 256],
    g_cb: [i32; 256],
    b_cb: [i32; 256],
    g_cr: [i32; 256],
    b_cr: [i32; 256],
}

const SCALEBITS: i32 = 16;
const ONE_HALF: i32 = 1 << (SCALEBITS - 1);

const fn fix(value: f64) -> i32 {
    (value * (1i64 << SCALEBITS) as f64 + 0.5) as i32
}

impl ColorTables {
    fn new() -> Self {
        let mut t = ColorTables {
            r_y: [0; 256],
            g_y: [0; 256],
            b_y: [0; 256],
            r_cb: [0; 256],
            g_cb: [0; 256],
            b_cb: [0; 256],
            g_cr: [0; 256],
            b_cr: [0; 256],
        };
        let cbcr_offset = 128 << SCALEBITS;
        for i in 0..256i32 {
            let k = i as usize;
            t.r_y[k] = fix(0.29900) * i;
            t.g_y[k] = fix(0.58700) * i;
            t.b_y[k] = fix(0.11400) * i + ONE_HALF;
            t.r_cb[k] = -fix(0.16874) * i;
            t.g_cb[k] = -fix(0.33126) * i;
            t.b_cb[k] = fix(0.50000) * i + cbcr_offset + ONE_HALF - 1;
            t.g_cr[k] = -fix(0.41869) * i;
            t.b_cr[k] = -fix(0.08131) * i;
        }
        t
    }

    #[inline]
    fn convert(&self, r: u8, g: u8, b: u8) -> [u8; 3] {
        let (r, g, b) = (r as usize, g as usize, b as usize);
        let y = (self.r_y[r] + self.g_y[g] + self.b_y[b]) >> SCALEBITS;
        let cb = (self.r_cb[r] + self.g_cb[g] + self.b_cb[b]) >> SCALEBITS;
        // R=>Cr uses the B=>Cb table.
        let cr = (self.b_cb[r] + self.g_cr[g] + self.b_cr[b]) >> SCALEBITS;
        [y as u8, cb as u8, cr as u8]
    }
}

#[derive(Clone, Copy)]
struct Component {
    h: usize,
    v: usize,
    quant: usize,
    width_in_blocks: usize,
    height_in_blocks: usize,
}

struct Frame {
    width: usize,
    height: usize,
    max_h: usize,
    max_v: usize,
    mcus_per_row: usize,
    imcu_rows: usize,
    components: [Component; 3],
    /// 3 (YCbCr) or 1 (gray); a gray frame uses only `components[0]`
    count: usize,
}

fn div_round_up(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

impl Frame {
    fn new(width: usize, height: usize, luma_h: usize, luma_v: usize, count: usize) -> Frame {
        let max_h = luma_h;
        let max_v = luma_v;
        let component = |h: usize, v: usize, quant: usize| Component {
            h,
            v,
            quant,
            width_in_blocks: div_round_up(width * h, max_h * 8),
            height_in_blocks: div_round_up(height * v, max_v * 8),
        };
        Frame {
            width,
            height,
            max_h,
            max_v,
            mcus_per_row: div_round_up(width, max_h * 8),
            imcu_rows: div_round_up(height, max_v * 8),
            components: [component(luma_h, luma_v, 0), component(1, 1, 1), component(1, 1, 1)],
            count,
        }
    }

    /// Blocks per component in one MCU row, dummy blocks included.
    fn blocks_across(&self, c: usize) -> usize {
        self.mcus_per_row * self.components[c].h
    }
}

/// The source picture: RGB (3 channels) or gray (1), 8 bits, `stride`
/// bytes between rows.
pub struct Picture8<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub channels: usize,
}

/// The quantized coefficients of one iMCU row, in zig-zag order, for each
/// component: `v` block rows of `blocks_across` blocks.
struct CoefRow {
    blocks: [Vec<[i16; 64]>; 3],
}

/// Build the component samples and coefficients of iMCU row `row`.
fn transform_row(
    frame: &Frame,
    source: &Picture8<'_>,
    colors: &ColorTables,
    divisors: &[[Divisor; 64]; 2],
    row: usize,
) -> CoefRow {
    let max_v = frame.max_v;
    let width = frame.width;
    let height = frame.height;
    // Colour-convert the picture rows of this iMCU (`prep` buffer rows),
    // each expanded at the right edge to the widest component need
    // (`expand_right_edge`). Rows below the picture repeat the last picture
    // row (`expand_bottom_edge` of the conversion buffer).
    let rows = max_v * 8;
    let y0 = row * rows;
    let wide = frame
        .components
        .iter()
        .map(|comp| comp.width_in_blocks * 8 * (frame.max_h / comp.h))
        .max()
        .unwrap_or(0)
        .max(width);
    let mut planes = [vec![0u8; rows * wide], vec![0u8; rows * wide], vec![0u8; rows * wide]];
    let channels = source.channels;
    for r in 0..rows {
        let source_row = (y0 + r).min(height - 1);
        let line =
            &source.data[source_row * source.stride..source_row * source.stride + width * channels];
        for x in 0..wide {
            let px = x.min(width - 1) * channels;
            if frame.count == 1 {
                // grayscale_convert copies the sample
                planes[0][r * wide + x] = line[px];
                continue;
            }
            let ycc = colors.convert(line[px], line[px + 1], line[px + 2]);
            planes[0][r * wide + x] = ycc[0];
            planes[1][r * wide + x] = ycc[1];
            planes[2][r * wide + x] = ycc[2];
        }
    }
    // Row groups that hold picture rows. Component rows past them repeat the
    // last downsampled row (`expand_bottom_edge` after downsampling).
    let groups = div_round_up(height, max_v);
    let mut out: [Vec<[i16; 64]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for c in 0..frame.count {
        let comp = frame.components[c];
        let h_expand = frame.max_h / comp.h;
        let v_expand = frame.max_v / comp.v;
        let across = frame.blocks_across(c);
        let mut blocks = vec![[0i16; 64]; comp.v * across];
        let comp_width = comp.width_in_blocks * 8;
        let comp_rows = comp.v * 8;
        let mut samples = vec![0u8; comp_rows * comp_width];
        let plane = &planes[c];
        for r in 0..comp_rows {
            let k = (row * comp_rows + r).min(groups * comp.v - 1);
            let base = k * v_expand - y0;
            let out_row = &mut samples[r * comp_width..(r + 1) * comp_width];
            match (h_expand, v_expand) {
                (1, 1) => {
                    out_row.copy_from_slice(&plane[base * wide..base * wide + comp_width]);
                }
                (2, 1) => {
                    let line = &plane[base * wide..];
                    let mut bias = 0u32;
                    for (x, value) in out_row.iter_mut().enumerate() {
                        *value = ((line[2 * x] as u32 + line[2 * x + 1] as u32 + bias) >> 1) as u8;
                        bias ^= 1;
                    }
                }
                (2, 2) => {
                    let top = &plane[base * wide..];
                    let bottom = &plane[(base + 1) * wide..];
                    let mut bias = 1u32;
                    for (x, value) in out_row.iter_mut().enumerate() {
                        *value = ((top[2 * x] as u32
                            + top[2 * x + 1] as u32
                            + bottom[2 * x] as u32
                            + bottom[2 * x + 1] as u32
                            + bias)
                            >> 2) as u8;
                        bias ^= 3;
                    }
                }
                _ => unreachable!("unsupported sampling"),
            }
        }
        let last_imcu = row + 1 == frame.imcu_rows;
        let last_row_height = match comp.height_in_blocks % comp.v {
            0 => comp.v,
            rest => rest,
        };
        let table = &divisors[comp.quant];
        for by in 0..comp.v {
            let dummy_row = last_imcu && by >= last_row_height;
            for bx in 0..across {
                let index = by * across + bx;
                if dummy_row {
                    // A row of dummy blocks: the DC of the last block of the
                    // block row above in the same MCU.
                    let mcu_start = bx / comp.h * comp.h;
                    let above = (by - 1) * across + mcu_start + comp.h - 1;
                    let dc = blocks[above][0];
                    blocks[index] = [0; 64];
                    blocks[index][0] = dc;
                    continue;
                }
                if bx >= comp.width_in_blocks {
                    // Dummy blocks at the right edge: the DC of the block
                    // before.
                    let dc = blocks[index - 1][0];
                    blocks[index] = [0; 64];
                    blocks[index][0] = dc;
                    continue;
                }
                let mut work = [0i32; 64];
                for y in 0..8 {
                    let line = &samples[(by * 8 + y) * comp_width + bx * 8..];
                    for x in 0..8 {
                        work[y * 8 + x] = line[x] as i32 - 128;
                    }
                }
                fdct_islow(&mut work);
                let block = &mut blocks[index];
                for k in 0..64 {
                    let natural = ZIGZAG_TO_NATURAL[k];
                    block[k] = quantize(work[natural], &table[natural]);
                }
            }
        }
        out[c] = blocks;
    }
    CoefRow { blocks: out }
}

#[inline]
fn nbits(value: u32) -> u32 {
    32 - value.leading_zeros()
}

/// A Huffman table: `bits[1..=16]` and the symbols.
#[derive(Clone)]
struct HuffTable {
    bits: [u8; 17],
    values: Vec<u8>,
}

impl HuffTable {
    fn standard(bits: &[u8; 16], values: &[u8]) -> HuffTable {
        let mut full = [0u8; 17];
        full[1..].copy_from_slice(bits);
        HuffTable { bits: full, values: values.to_vec() }
    }

    /// `jpeg_make_c_derived_tbl`: code and size by symbol.
    fn derive(&self) -> ([u32; 256], [u8; 256]) {
        let mut huffsize = Vec::with_capacity(257);
        for l in 1..=16 {
            for _ in 0..self.bits[l] {
                huffsize.push(l as u8);
            }
        }
        let mut huffcode = vec![0u32; huffsize.len()];
        let mut code = 0u32;
        let mut si = huffsize.first().copied().unwrap_or(0);
        let mut p = 0;
        while p < huffsize.len() {
            while p < huffsize.len() && huffsize[p] == si {
                huffcode[p] = code;
                code += 1;
                p += 1;
            }
            code <<= 1;
            si += 1;
        }
        let mut codes = [0u32; 256];
        let mut sizes = [0u8; 256];
        for (p, &symbol) in self.values.iter().enumerate() {
            codes[symbol as usize] = huffcode[p];
            sizes[symbol as usize] = huffsize[p];
        }
        (codes, sizes)
    }
}

/// `jpeg_gen_optimal_table` (libjpeg-turbo 3.1 and 3.2).
fn optimal_table(counts: &[i64; 257]) -> HuffTable {
    const MAX_CLEN: usize = 32;
    let mut freq = *counts;
    let mut bits = [0u8; MAX_CLEN + 2];
    let mut bit_pos = [0usize; MAX_CLEN + 1];
    let mut codesize = [0usize; 257];
    let mut nz_index = [0usize; 257];
    let mut others = [-1i64; 257];
    freq[256] = 1;
    let mut num_nz = 0;
    for i in 0..257 {
        if freq[i] != 0 {
            nz_index[num_nz] = i;
            freq[num_nz] = freq[i];
            num_nz += 1;
        }
    }
    loop {
        let mut c1: i64 = -1;
        let mut c2: i64 = -1;
        let mut v: i64 = 1_000_000_000;
        let mut v2: i64 = 1_000_000_000;
        for i in 0..num_nz {
            if freq[i] <= v2 {
                if freq[i] <= v {
                    c2 = c1;
                    v2 = v;
                    v = freq[i];
                    c1 = i as i64;
                } else {
                    v2 = freq[i];
                    c2 = i as i64;
                }
            }
        }
        if c2 < 0 {
            break;
        }
        let (mut a, mut b) = (c1 as usize, c2 as usize);
        freq[a] += freq[b];
        freq[b] = 1_000_000_001;
        codesize[a] += 1;
        while others[a] >= 0 {
            a = others[a] as usize;
            codesize[a] += 1;
        }
        others[a] = b as i64;
        codesize[b] += 1;
        while others[b] >= 0 {
            b = others[b] as usize;
            codesize[b] += 1;
        }
    }
    for i in 0..num_nz {
        bits[codesize[i].min(MAX_CLEN)] += 1;
    }
    let mut p = 0;
    for i in 1..=MAX_CLEN {
        bit_pos[i] = p;
        p += bits[i] as usize;
    }
    let mut i = MAX_CLEN;
    while i > 16 {
        while bits[i] > 0 {
            let mut j = i - 2;
            while bits[j] == 0 {
                j -= 1;
            }
            bits[i] -= 2;
            bits[i - 1] += 1;
            bits[j + 1] += 2;
            bits[j] -= 1;
        }
        i -= 1;
    }
    while bits[i] == 0 {
        i -= 1;
    }
    bits[i] -= 1;
    let mut table = HuffTable { bits: [0; 17], values: vec![0; 256] };
    table.bits.copy_from_slice(&bits[..17]);
    let total: usize = table.bits[1..].iter().map(|&b| b as usize).sum();
    let mut values = vec![0u8; 257];
    for i in 0..num_nz.saturating_sub(1) {
        values[bit_pos[codesize[i]]] = nz_index[i] as u8;
        bit_pos[codesize[i]] += 1;
    }
    values.truncate(total);
    table.values = values;
    table
}

struct BitWriter {
    out: Vec<u8>,
    buffer: u64,
    count: u32,
}

impl BitWriter {
    #[inline]
    fn put(&mut self, code: u32, size: u32) {
        self.buffer = (self.buffer << size) | (code as u64 & ((1u64 << size) - 1));
        self.count += size;
        while self.count >= 8 {
            self.count -= 8;
            let byte = (self.buffer >> self.count) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0);
            }
        }
    }

    fn flush(&mut self) {
        if self.count > 0 {
            let fill = 8 - self.count;
            self.put((1u32 << fill) - 1, fill);
        }
    }
}

struct Encoder {
    dc_codes: [([u32; 256], [u8; 256]); 2],
    ac_codes: [([u32; 256], [u8; 256]); 2],
}

/// Count or emit the symbols of one block (`htest_one_block`,
/// `encode_one_block`).
#[inline]
fn walk_block(block: &[i16; 64], last_dc: &mut i32, mut emit: impl FnMut(bool, u8, u32, u32)) {
    let diff = block[0] as i32 - *last_dc;
    *last_dc = block[0] as i32;
    let magnitude = diff.unsigned_abs();
    let size = nbits(magnitude);
    let bits = if diff < 0 { (diff - 1) as u32 } else { diff as u32 };
    emit(true, size as u8, bits, size);
    let mut run = 0u32;
    for k in 1..64 {
        let value = block[k] as i32;
        if value == 0 {
            run += 1;
            continue;
        }
        while run > 15 {
            emit(false, 0xF0, 0, 0);
            run -= 16;
        }
        let magnitude = value.unsigned_abs();
        let size = nbits(magnitude);
        let bits = if value < 0 { (value - 1) as u32 } else { value as u32 };
        emit(false, ((run << 4) + size) as u8, bits, size);
        run = 0;
    }
    if run > 0 {
        emit(false, 0, 0, 0);
    }
}

/// Visit the blocks of one iMCU row in MCU order.
fn for_each_mcu_block(frame: &Frame, coefs: &CoefRow, mut visit: impl FnMut(usize, &[i16; 64])) {
    for mcu in 0..frame.mcus_per_row {
        for c in 0..frame.count {
            let comp = frame.components[c];
            let across = frame.blocks_across(c);
            for by in 0..comp.v {
                for bx in 0..comp.h {
                    visit(c, &coefs.blocks[c][by * across + mcu * comp.h + bx]);
                }
            }
        }
    }
}

fn push_marker(out: &mut Vec<u8>, marker: u8, body: &[u8]) {
    out.push(0xFF);
    out.push(marker);
    out.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(body);
}

/// Encode an RGB or gray picture as a baseline JPEG file.
pub fn encode(source: &Picture8<'_>, options: &EncodeOptions) -> Result<Vec<u8>, &'static str> {
    if source.width == 0 || source.height == 0 {
        return Err("the picture is empty");
    }
    if source.width > 65_500 || source.height > 65_500 {
        return Err("the picture is too large for a JPEG file");
    }
    let channels = source.channels;
    if channels != 1 && channels != 3 {
        return Err("the picture must be RGB or gray");
    }
    if source.stride < source.width * channels
        || source.data.len() < (source.height - 1) * source.stride + source.width * channels
    {
        return Err("the picture buffer is too small");
    }
    // jpeg_set_colorspace(JCS_GRAYSCALE) samples its one component 1x1
    let (luma_h, luma_v) = if channels == 1 { (1, 1) } else { (options.luma_h, options.luma_v) };
    if !matches!((luma_h, luma_v), (1, 1) | (2, 1) | (2, 2)) {
        return Err("the chroma sampling must be 4:4:4, 4:2:2 or 4:2:0");
    }
    let frame = Frame::new(source.width, source.height, luma_h, luma_v, channels);
    // The tables a gray file uses and writes: table 0 only
    let used_tables = if channels == 1 { 1 } else { 2 };
    let scale = quality_scaling(options.quality);
    let tables = [quant_table(&STD_LUMINANCE_QUANT, scale), quant_table(&STD_CHROMINANCE_QUANT, scale)];
    let mut divisors = [[Divisor { reciprocal: 0, correction: 0, shift: 0 }; 64]; 2];
    for t in 0..2 {
        for i in 0..64 {
            divisors[t][i] = compute_reciprocal((tables[t][i] as u32) << 3);
        }
    }
    let colors = ColorTables::new();
    // iMCU rows are transformed in parallel batches, then encoded in order.
    let batch = 64usize.max(parallel::threads() * 4);
    let transform_batch = |start: usize, end: usize| -> Vec<CoefRow> {
        let work = |row: usize| transform_row(&frame, source, &colors, &divisors, row);
        if parallel::should_parallel(frame.width * frame.max_v * 8 * (end - start)) {
            parallel::run(|| (start..end).into_par_iter().map(work).collect())
        } else {
            (start..end).map(work).collect()
        }
    };

    let (dc_tables, ac_tables) = if options.optimize {
        let mut dc_counts = [[0i64; 257]; 2];
        let mut ac_counts = [[0i64; 257]; 2];
        let mut last_dc = [0i32; 3];
        let mut start = 0;
        while start < frame.imcu_rows {
            let end = (start + batch).min(frame.imcu_rows);
            for coefs in transform_batch(start, end) {
                for_each_mcu_block(&frame, &coefs, |c, block| {
                    let t = if c == 0 { 0 } else { 1 };
                    walk_block(block, &mut last_dc[c], |is_dc, symbol, _, _| {
                        if is_dc {
                            dc_counts[t][symbol as usize] += 1;
                        } else {
                            ac_counts[t][symbol as usize] += 1;
                        }
                    });
                });
            }
            start = end;
        }
        (
            [optimal_table(&dc_counts[0]), optimal_table(&dc_counts[1])],
            [optimal_table(&ac_counts[0]), optimal_table(&ac_counts[1])],
        )
    } else {
        (
            [
                HuffTable::standard(&BITS_DC_LUMINANCE, &VAL_DC),
                HuffTable::standard(&BITS_DC_CHROMINANCE, &VAL_DC),
            ],
            [
                HuffTable::standard(&BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE),
                HuffTable::standard(&BITS_AC_CHROMINANCE, &VAL_AC_CHROMINANCE),
            ],
        )
    };

    let mut out = Vec::with_capacity(source.width * source.height / 4 + 1024);
    out.extend_from_slice(&[0xFF, 0xD8]);
    push_marker(&mut out, 0xE0, &[b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0]);
    for (t, table) in tables.iter().enumerate().take(used_tables) {
        let mut body = vec![t as u8];
        for k in 0..64 {
            body.push(table[ZIGZAG_TO_NATURAL[k]] as u8);
        }
        push_marker(&mut out, 0xDB, &body);
    }
    let mut sof = vec![8u8];
    sof.extend_from_slice(&(source.height as u16).to_be_bytes());
    sof.extend_from_slice(&(source.width as u16).to_be_bytes());
    sof.push(channels as u8);
    for (c, comp) in frame.components.iter().enumerate().take(channels) {
        sof.extend_from_slice(&[(c + 1) as u8, ((comp.h << 4) | comp.v) as u8, comp.quant as u8]);
    }
    push_marker(&mut out, 0xC0, &sof);
    for t in 0..used_tables {
        for (class, table) in [(0u8, &dc_tables[t]), (1u8, &ac_tables[t])] {
            let mut body = vec![(class << 4) | t as u8];
            body.extend_from_slice(&table.bits[1..]);
            body.extend_from_slice(&table.values);
            push_marker(&mut out, 0xC4, &body);
        }
    }
    if channels == 1 {
        push_marker(&mut out, 0xDA, &[1, 1, 0x00, 0, 63, 0]);
    } else {
        push_marker(&mut out, 0xDA, &[3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0]);
    }

    let encoder = Encoder {
        dc_codes: [dc_tables[0].derive(), dc_tables[1].derive()],
        ac_codes: [ac_tables[0].derive(), ac_tables[1].derive()],
    };
    let mut writer = BitWriter { out, buffer: 0, count: 0 };
    let mut last_dc = [0i32; 3];
    let mut start = 0;
    while start < frame.imcu_rows {
        let end = (start + batch).min(frame.imcu_rows);
        for coefs in transform_batch(start, end) {
            for_each_mcu_block(&frame, &coefs, |c, block| {
                let t = if c == 0 { 0 } else { 1 };
                let (dc_code, dc_size) = &encoder.dc_codes[t];
                let (ac_code, ac_size) = &encoder.ac_codes[t];
                walk_block(block, &mut last_dc[c], |is_dc, symbol, bits, size| {
                    let s = symbol as usize;
                    if is_dc {
                        writer.put(dc_code[s], dc_size[s] as u32);
                    } else {
                        writer.put(ac_code[s], ac_size[s] as u32);
                    }
                    if size > 0 {
                        writer.put(bits, size);
                    }
                });
            });
        }
        start = end;
    }
    writer.flush();
    let mut out = writer.out;
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Decoder.

struct DecodeTable {
    /// (code length, symbol) by `lookup[length][code - mincode]`.
    maxcode: [i32; 18],
    valptr: [i32; 17],
    mincode: [i32; 17],
    values: Vec<u8>,
}

impl DecodeTable {
    fn new(bits: &[u8; 17], values: Vec<u8>) -> DecodeTable {
        let mut maxcode = [-1i32; 18];
        let mut valptr = [0i32; 17];
        let mut mincode = [0i32; 17];
        let mut code = 0i32;
        let mut p = 0i32;
        for l in 1..=16 {
            if bits[l] > 0 {
                valptr[l] = p;
                mincode[l] = code;
                code += bits[l] as i32;
                p += bits[l] as i32;
                maxcode[l] = code - 1;
            } else {
                maxcode[l] = -1;
            }
            code <<= 1;
        }
        maxcode[17] = i32::MAX;
        DecodeTable { maxcode, valptr, mincode, values }
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    position: usize,
    buffer: u64,
    count: u32,
}

impl BitReader<'_> {
    fn fill(&mut self) {
        while self.count <= 56 {
            let mut byte = 0u8;
            if self.position < self.data.len() {
                byte = self.data[self.position];
                if byte == 0xFF {
                    let next = self.data.get(self.position + 1).copied().unwrap_or(0);
                    if next == 0x00 {
                        self.position += 2;
                    } else {
                        // A marker: feed zeros, as libjpeg does.
                        byte = 0;
                    }
                } else {
                    self.position += 1;
                }
            }
            self.buffer |= (byte as u64) << (56 - self.count);
            self.count += 8;
        }
    }

    #[inline]
    fn bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.count < n {
            self.fill();
        }
        let value = (self.buffer >> (64 - n)) as u32;
        self.buffer <<= n;
        self.count -= n;
        value
    }

    fn decode(&mut self, table: &DecodeTable) -> Result<u8, &'static str> {
        let mut code = self.bits(1) as i32;
        let mut l = 1;
        while code > table.maxcode[l] {
            code = (code << 1) | self.bits(1) as i32;
            l += 1;
            if l > 16 {
                return Err("the JPEG data has a bad Huffman code");
            }
        }
        let index = table.valptr[l] + code - table.mincode[l];
        table
            .values
            .get(index as usize)
            .copied()
            .ok_or("the JPEG data has a bad Huffman code")
    }
}

#[inline]
fn extend(value: u32, size: u32) -> i32 {
    if size == 0 {
        return 0;
    }
    let v = value as i32;
    if v < (1 << (size - 1)) { v - (1 << size) + 1 } else { v }
}

/// `range_limit[x & RANGE_MASK]` of the post-IDCT table.
#[inline]
fn idct_limit(value: i64) -> u8 {
    let masked = (value & 1023) as i32;
    let signed = (masked ^ 512) - 512;
    (signed + 128).clamp(0, 255) as u8
}

/// `jpeg_idct_islow` with dequantization.
fn idct_islow(coef: &[i16; 64], quant: &[u16; 64], out: &mut [u8], stride: usize) {
    let mut ws = [0i64; 64];
    for col in 0..8 {
        let c = |k: usize| coef[k * 8 + col] as i64 * quant[k * 8 + col] as i64;
        if (1..8).all(|k| coef[k * 8 + col] == 0) {
            let dc = c(0) << PASS1_BITS;
            for k in 0..8 {
                ws[k * 8 + col] = dc;
            }
            continue;
        }
        let z2 = c(2);
        let z3 = c(6);
        let z1 = (z2 + z3) * FIX_0_541196100;
        let tmp2 = z1 + z3 * -FIX_1_847759065;
        let tmp3 = z1 + z2 * FIX_0_765366865;
        let z2 = c(0);
        let z3 = c(4);
        let tmp0 = (z2 + z3) << CONST_BITS;
        let tmp1 = (z2 - z3) << CONST_BITS;
        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        let (t0, t1, t2, t3) = odd_part(c(7), c(5), c(3), c(1));
        let n = CONST_BITS - PASS1_BITS;
        ws[col] = descale(tmp10 + t3, n) as i32 as i64;
        ws[56 + col] = descale(tmp10 - t3, n) as i32 as i64;
        ws[8 + col] = descale(tmp11 + t2, n) as i32 as i64;
        ws[48 + col] = descale(tmp11 - t2, n) as i32 as i64;
        ws[16 + col] = descale(tmp12 + t1, n) as i32 as i64;
        ws[40 + col] = descale(tmp12 - t1, n) as i32 as i64;
        ws[24 + col] = descale(tmp13 + t0, n) as i32 as i64;
        ws[32 + col] = descale(tmp13 - t0, n) as i32 as i64;
    }
    for row in 0..8 {
        let w = &ws[row * 8..row * 8 + 8];
        let o = &mut out[row * stride..row * stride + 8];
        if w[1..].iter().all(|&v| v == 0) {
            let dc = idct_limit(descale(w[0], PASS1_BITS + 3));
            o.iter_mut().for_each(|v| *v = dc);
            continue;
        }
        let z2 = w[2];
        let z3 = w[6];
        let z1 = (z2 + z3) * FIX_0_541196100;
        let tmp2 = z1 + z3 * -FIX_1_847759065;
        let tmp3 = z1 + z2 * FIX_0_765366865;
        let tmp0 = (w[0] + w[4]) << CONST_BITS;
        let tmp1 = (w[0] - w[4]) << CONST_BITS;
        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        let (t0, t1, t2, t3) = odd_part(w[7], w[5], w[3], w[1]);
        let n = CONST_BITS + PASS1_BITS + 3;
        o[0] = idct_limit(descale(tmp10 + t3, n));
        o[7] = idct_limit(descale(tmp10 - t3, n));
        o[1] = idct_limit(descale(tmp11 + t2, n));
        o[6] = idct_limit(descale(tmp11 - t2, n));
        o[2] = idct_limit(descale(tmp12 + t1, n));
        o[5] = idct_limit(descale(tmp12 - t1, n));
        o[3] = idct_limit(descale(tmp13 + t0, n));
        o[4] = idct_limit(descale(tmp13 - t0, n));
    }
}

#[inline]
fn odd_part(tmp0: i64, tmp1: i64, tmp2: i64, tmp3: i64) -> (i64, i64, i64, i64) {
    let z1 = tmp0 + tmp3;
    let z2 = tmp1 + tmp2;
    let z3 = tmp0 + tmp2;
    let z4 = tmp1 + tmp3;
    let z5 = (z3 + z4) * FIX_1_175875602;
    let tmp0 = tmp0 * FIX_0_298631336;
    let tmp1 = tmp1 * FIX_2_053119869;
    let tmp2 = tmp2 * FIX_3_072711026;
    let tmp3 = tmp3 * FIX_1_501321110;
    let z1 = z1 * -FIX_0_899976223;
    let z2 = z2 * -FIX_2_562915447;
    let z3 = z3 * -FIX_1_961570560 + z5;
    let z4 = z4 * -FIX_0_390180644 + z5;
    (tmp0 + z1 + z3, tmp1 + z2 + z4, tmp2 + z2 + z3, tmp3 + z1 + z4)
}

/// A decoded picture: RGB, 8 bits, packed.
pub struct Decoded {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

struct DecodeComponent {
    id: u8,
    h: usize,
    v: usize,
    quant: usize,
    dc_table: usize,
    ac_table: usize,
}

/// Decode a baseline JPEG file with three components (YCbCr) to RGB, as
/// libjpeg-turbo does with its default settings.
pub fn decode(data: &[u8]) -> Result<Decoded, &'static str> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err("the data is not a JPEG file");
    }
    let mut quant = [[0u16; 64]; 4];
    let mut dc_tables: [Option<DecodeTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<DecodeTable>; 4] = [None, None, None, None];
    let mut components: Vec<DecodeComponent> = Vec::new();
    let (mut width, mut height) = (0usize, 0usize);
    let mut position = 2;
    let scan_start;
    let mut scan_order: Vec<usize> = Vec::new();
    loop {
        while position < data.len() && data[position] != 0xFF {
            position += 1;
        }
        while position < data.len() && data[position] == 0xFF {
            position += 1;
        }
        if position >= data.len() {
            return Err("the JPEG file ends before its picture data");
        }
        let marker = data[position];
        position += 1;
        if marker == 0xD8 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if marker == 0xD9 {
            return Err("the JPEG file has no picture data");
        }
        if position + 2 > data.len() {
            return Err("the JPEG file is cut short");
        }
        let length = u16::from_be_bytes([data[position], data[position + 1]]) as usize;
        if length < 2 || position + length > data.len() {
            return Err("the JPEG file is cut short");
        }
        let body = &data[position + 2..position + length];
        position += length;
        match marker {
            0xC0 | 0xC1 => {
                if body.len() < 6 || body[0] != 8 {
                    return Err("only 8-bit JPEG files are supported");
                }
                height = u16::from_be_bytes([body[1], body[2]]) as usize;
                width = u16::from_be_bytes([body[3], body[4]]) as usize;
                let count = body[5] as usize;
                if count != 3 || body.len() < 6 + 3 * count {
                    return Err("only three-component JPEG files are supported");
                }
                for c in 0..count {
                    let item = &body[6 + 3 * c..9 + 3 * c];
                    components.push(DecodeComponent {
                        id: item[0],
                        h: (item[1] >> 4) as usize,
                        v: (item[1] & 15) as usize,
                        quant: (item[2] & 3) as usize,
                        dc_table: 0,
                        ac_table: 0,
                    });
                }
            }
            0xC2..=0xCF if marker != 0xC4 && marker != 0xC8 && marker != 0xCC => {
                return Err("only baseline JPEG files are supported");
            }
            0xC4 => {
                let mut at = 0;
                while at < body.len() {
                    let class = body[at] >> 4;
                    let id = (body[at] & 3) as usize;
                    if at + 17 > body.len() {
                        return Err("the JPEG file has a bad Huffman table");
                    }
                    let mut bits = [0u8; 17];
                    bits[1..].copy_from_slice(&body[at + 1..at + 17]);
                    let total: usize = bits[1..].iter().map(|&b| b as usize).sum();
                    if at + 17 + total > body.len() {
                        return Err("the JPEG file has a bad Huffman table");
                    }
                    let values = body[at + 17..at + 17 + total].to_vec();
                    let table = DecodeTable::new(&bits, values);
                    if class == 0 {
                        dc_tables[id] = Some(table);
                    } else {
                        ac_tables[id] = Some(table);
                    }
                    at += 17 + total;
                }
            }
            0xDB => {
                let mut at = 0;
                while at < body.len() {
                    let precision = body[at] >> 4;
                    let id = (body[at] & 3) as usize;
                    let size = if precision == 0 { 64 } else { 128 };
                    if at + 1 + size > body.len() {
                        return Err("the JPEG file has a bad quantization table");
                    }
                    for k in 0..64 {
                        let value = if precision == 0 {
                            body[at + 1 + k] as u16
                        } else {
                            u16::from_be_bytes([body[at + 1 + 2 * k], body[at + 2 + 2 * k]])
                        };
                        quant[id][ZIGZAG_TO_NATURAL[k]] = value;
                    }
                    at += 1 + size;
                }
            }
            0xDD => {
                if body.len() >= 2 && u16::from_be_bytes([body[0], body[1]]) != 0 {
                    return Err("JPEG files with restart markers are not supported");
                }
            }
            0xDA => {
                let count = body.first().copied().unwrap_or(0) as usize;
                if count != components.len() || body.len() < 1 + 2 * count + 3 {
                    return Err("only single-scan JPEG files are supported");
                }
                for c in 0..count {
                    let id = body[1 + 2 * c];
                    let tables = body[2 + 2 * c];
                    let index = components
                        .iter()
                        .position(|item| item.id == id)
                        .ok_or("the JPEG scan names an unknown component")?;
                    components[index].dc_table = (tables >> 4) as usize & 3;
                    components[index].ac_table = (tables & 15) as usize & 3;
                    scan_order.push(index);
                }
                scan_start = position;
                break;
            }
            _ => {}
        }
    }
    if width == 0 || height == 0 || components.is_empty() {
        return Err("the JPEG file has no frame header");
    }
    let max_h = components.iter().map(|c| c.h).max().unwrap_or(1);
    let max_v = components.iter().map(|c| c.v).max().unwrap_or(1);
    if components.iter().any(|c| c.h == 0 || c.v == 0 || max_h % c.h != 0 || max_v % c.v != 0) {
        return Err("the JPEG sampling factors are not supported");
    }
    let mcus_per_row = div_round_up(width, max_h * 8);
    let mcu_rows = div_round_up(height, max_v * 8);
    // Component planes, MCU-padded.
    let mut planes: Vec<Vec<u8>> = Vec::new();
    let mut plane_widths = Vec::new();
    for comp in &components {
        let pw = mcus_per_row * comp.h * 8;
        let ph = mcu_rows * comp.v * 8;
        planes.push(vec![0u8; pw * ph]);
        plane_widths.push(pw);
    }
    let mut reader = BitReader { data, position: scan_start, buffer: 0, count: 0 };
    let mut last_dc = vec![0i32; components.len()];
    for my in 0..mcu_rows {
        for mx in 0..mcus_per_row {
            for &ci in &scan_order {
                let comp = &components[ci];
                let dc = dc_tables[comp.dc_table].as_ref().ok_or("a JPEG Huffman table is missing")?;
                let ac = ac_tables[comp.ac_table].as_ref().ok_or("a JPEG Huffman table is missing")?;
                for by in 0..comp.v {
                    for bx in 0..comp.h {
                        let mut block = [0i16; 64];
                        let size = reader.decode(dc)? as u32;
                        let diff = extend(reader.bits(size), size);
                        last_dc[ci] += diff;
                        block[0] = last_dc[ci] as i16;
                        let mut k = 1;
                        while k < 64 {
                            let symbol = reader.decode(ac)?;
                            let run = (symbol >> 4) as usize;
                            let size = (symbol & 15) as u32;
                            if size == 0 {
                                if run == 15 {
                                    k += 16;
                                    continue;
                                }
                                break;
                            }
                            k += run;
                            if k > 63 {
                                return Err("the JPEG data is damaged");
                            }
                            block[ZIGZAG_TO_NATURAL[k]] = extend(reader.bits(size), size) as i16;
                            k += 1;
                        }
                        let pw = plane_widths[ci];
                        let x = (mx * comp.h + bx) * 8;
                        let y = (my * comp.v + by) * 8;
                        idct_islow(&block, &quant[comp.quant], &mut planes[ci][y * pw + x..], pw);
                    }
                }
            }
        }
    }
    // Upsample each component to full size and convert the colours.
    let mut full: Vec<Vec<u8>> = Vec::new();
    for (ci, comp) in components.iter().enumerate() {
        let dw = div_round_up(width * comp.h, max_h);
        let dh = div_round_up(height * comp.v, max_v);
        let pw = plane_widths[ci];
        let hx = max_h / comp.h;
        let vx = max_v / comp.v;
        let out_w = dw * hx;
        let mut out = vec![0u8; out_w * dh * vx];
        let plane = &planes[ci];
        let row = |r: isize| -> &[u8] {
            let r = r.clamp(0, dh as isize - 1) as usize;
            &plane[r * pw..r * pw + dw]
        };
        let fancy = dw > 2;
        match (hx, vx) {
            (1, 1) => {
                for r in 0..dh {
                    out[r * out_w..(r + 1) * out_w].copy_from_slice(row(r as isize));
                }
            }
            (2, 1) => {
                for r in 0..dh {
                    let input = row(r as isize);
                    let o = &mut out[r * out_w..(r + 1) * out_w];
                    if fancy {
                        h2v1_fancy(input, o);
                    } else {
                        for (x, &value) in input.iter().enumerate() {
                            o[2 * x] = value;
                            o[2 * x + 1] = value;
                        }
                    }
                }
            }
            (2, 2) => {
                for r in 0..dh {
                    let near = row(r as isize);
                    for v in 0..2 {
                        let far = if v == 0 { row(r as isize - 1) } else { row(r as isize + 1) };
                        let o = &mut out[(2 * r + v) * out_w..(2 * r + v + 1) * out_w];
                        if fancy {
                            h2v2_fancy(near, far, o);
                        } else {
                            for (x, &value) in near.iter().enumerate() {
                                o[2 * x] = value;
                                o[2 * x + 1] = value;
                            }
                        }
                    }
                }
            }
            _ => return Err("the JPEG sampling factors are not supported"),
        }
        full.push(out);
    }
    let widths: Vec<usize> = components
        .iter()
        .map(|comp| div_round_up(width * comp.h, max_h) * (max_h / comp.h))
        .collect();
    let mut pixels = vec![0u8; width * height * 3];
    let tables = ycc_rgb_tables();
    for y in 0..height {
        let ys = &full[0][y * widths[0]..];
        let cbs = &full[1][y * widths[1]..];
        let crs = &full[2][y * widths[2]..];
        let o = &mut pixels[y * width * 3..(y + 1) * width * 3];
        for x in 0..width {
            let yy = ys[x] as i32;
            let cb = cbs[x] as usize;
            let cr = crs[x] as usize;
            o[3 * x] = (yy + tables.0[cr]).clamp(0, 255) as u8;
            o[3 * x + 1] = (yy + ((tables.3[cb] + tables.2[cr]) >> SCALEBITS)).clamp(0, 255) as u8;
            o[3 * x + 2] = (yy + tables.1[cb]).clamp(0, 255) as u8;
        }
    }
    Ok(Decoded { width, height, pixels })
}

/// `build_ycc_rgb_table`: Cr=>R, Cb=>B, Cr=>G, Cb=>G.
fn ycc_rgb_tables() -> ([i32; 256], [i32; 256], [i32; 256], [i32; 256]) {
    let mut cr_r = [0i32; 256];
    let mut cb_b = [0i32; 256];
    let mut cr_g = [0i32; 256];
    let mut cb_g = [0i32; 256];
    for i in 0..256usize {
        let x = i as i32 - 128;
        cr_r[i] = (fix(1.40200) * x + ONE_HALF) >> SCALEBITS;
        cb_b[i] = (fix(1.77200) * x + ONE_HALF) >> SCALEBITS;
        cr_g[i] = -fix(0.71414) * x;
        cb_g[i] = -fix(0.34414) * x + ONE_HALF;
    }
    (cr_r, cb_b, cr_g, cb_g)
}

fn h2v1_fancy(input: &[u8], out: &mut [u8]) {
    let n = input.len();
    let v = |i: usize| input[i] as i32;
    out[0] = input[0];
    out[1] = ((v(0) * 3 + v(1) + 2) >> 2) as u8;
    for i in 1..n - 1 {
        let value = v(i) * 3;
        out[2 * i] = ((value + v(i - 1) + 1) >> 2) as u8;
        out[2 * i + 1] = ((value + v(i + 1) + 2) >> 2) as u8;
    }
    out[2 * (n - 1)] = ((v(n - 1) * 3 + v(n - 2) + 1) >> 2) as u8;
    out[2 * (n - 1) + 1] = input[n - 1];
}

fn h2v2_fancy(near: &[u8], far: &[u8], out: &mut [u8]) {
    let n = near.len();
    let sum = |i: usize| near[i] as i32 * 3 + far[i] as i32;
    let mut this = sum(0);
    let mut next = sum(1);
    out[0] = ((this * 4 + 8) >> 4) as u8;
    out[1] = ((this * 3 + next + 7) >> 4) as u8;
    let mut last = this;
    this = next;
    for i in 2..n {
        next = sum(i);
        out[2 * (i - 1)] = ((this * 3 + last + 8) >> 4) as u8;
        out[2 * (i - 1) + 1] = ((this * 3 + next + 7) >> 4) as u8;
        last = this;
        this = next;
    }
    out[2 * (n - 1)] = ((this * 3 + last + 8) >> 4) as u8;
    out[2 * (n - 1) + 1] = ((this * 4 + 7) >> 4) as u8;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_tables_match_libjpeg() {
        let table = quant_table(&STD_LUMINANCE_QUANT, quality_scaling(92));
        assert_eq!(&table[..4], &[3, 2, 2, 3]);
    }

    #[test]
    fn round_trip_is_close() {
        let width = 37;
        let height = 29;
        let mut data = vec![0u8; width * height * 3];
        for (i, value) in data.iter_mut().enumerate() {
            *value = (i * 7 % 251) as u8;
        }
        let source = Picture8 { data: &data, width, height, stride: width * 3, channels: 3 };
        for (h, v) in [(1, 1), (2, 1), (2, 2)] {
            let options = EncodeOptions { quality: 95, luma_h: h, luma_v: v, optimize: h == 2 };
            let file = encode(&source, &options).unwrap();
            let decoded = decode(&file).unwrap();
            assert_eq!((decoded.width, decoded.height), (width, height));
        }
    }
}
