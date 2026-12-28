//! The server's LCH and HSL output edits (port step 3, 2026-11-11).
//!
//! The reference is `nkcolor_webui/output_edit/lch.py` (`apply_lch_edits`,
//! `apply_hue_curve`) and `hsl.py` (`hsl_mix`). Every operation runs in the
//! reference's type and order, so the bytes are the same:
//!
//! - float32 steps round after each operation, as NumPy does;
//! - `np.sin` and `np.cos` on float32 use NumPy's own vector algorithm, not
//!   the C library, so `numpy_sincos_f32` copies it
//!   (`loops_trigonometric.dispatch`, the same in NumPy 1.24 and 2.2; it
//!   uses fused multiply-adds);
//! - every other function (float32 `atan2`, float64 `sin`, `cos`, `atan2`,
//!   `pow`, `cbrt`, `hypot`) is the C library's, as in NumPy.

use rayon::prelude::*;
use std::slice;

use crate::edit::{curve_slopes, evaluate_curve};
use crate::parallel;

const OK: i32 = 0;
const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;

const FS16: f32 = 65535.0;
// np.float32 of the Python floats
const LUMA_RED: f32 = 0.2126_f64 as f32;
const LUMA_GREEN: f32 = 0.7152_f64 as f32;
const LUMA_BLUE: f32 = 0.0722_f64 as f32;
const HSL_COUNT: usize = 8;
const CHROMA_FADE: f64 = 0.12;
const PI: f64 = std::f64::consts::PI;
const TAU: f64 = 2.0 * PI;

// ---------------------------------------------------------------------------
// NumPy's float32 sine and cosine

const TWO_OVER_PI: f32 = f32::from_bits(0x3f22_f983); // 0x1.45f306p-1
const PIO2_HIGH: f32 = f32::from_bits(0xbfc9_0fd8); // -0x1.921fb0p+00
const PIO2_MEDIUM: f32 = f32::from_bits(0xb4a8_885a); // -0x1.5110b4p-22
const PIO2_LOW: f32 = f32::from_bits(0xa7c2_34c4); // -0x1.846988p-48
const RINT_MAGIC: f32 = f32::from_bits(0x4b40_0000); // 0x1.800000p+23
const COS_8: f32 = f32::from_bits(0x37cc_730b); // 0x1.98e616p-16
const COS_6: f32 = f32::from_bits(0xbab6_036e); // -0x1.6c06dcp-10
const COS_4: f32 = f32::from_bits(0x3d2a_aa9e); // 0x1.55553cp-05
const SIN_9: f32 = f32::from_bits(0x363e_9dde); // 0x1.7d3bbcp-19
const SIN_7: f32 = f32::from_bits(0xb950_35dd); // -0x1.a06bbap-13
const SIN_5: f32 = f32::from_bits(0x3c08_88cd); // 0x1.11119ap-07
const SIN_3: f32 = f32::from_bits(0xbe2a_aaab); // -0x1.555556p-03
const SIN_LIMIT: f32 = f32::from_bits(0x47e5_5dff); // 117435.992f
const COS_LIMIT: f32 = f32::from_bits(0x478b_9a08); // 71476.0625f

/// `np.sin` (`cosine` false) or `np.cos` (`cosine` true) of a float32.
#[inline]
pub(crate) fn numpy_sincos_f32(x: f32, cosine: bool) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let limit = if cosine { COS_LIMIT } else { SIN_LIMIT };
    if x.abs() > limit {
        // NumPy calls the C library for large values.
        return if cosine { x.cos() } else { x.sin() };
    }
    let quadrant = x.mul_add(TWO_OVER_PI, RINT_MAGIC) - RINT_MAGIC;
    let mut reduced = quadrant.mul_add(PIO2_HIGH, x);
    reduced = quadrant.mul_add(PIO2_MEDIUM, reduced);
    reduced = quadrant.mul_add(PIO2_LOW, reduced);
    let square = reduced * reduced;
    let mut cos = COS_8.mul_add(square, COS_6);
    cos = cos.mul_add(square, COS_4);
    cos = cos.mul_add(square, -0.5);
    cos = cos.mul_add(square, 1.0);
    let mut sin = SIN_9.mul_add(square, SIN_7);
    sin = sin.mul_add(square, SIN_5);
    sin = sin.mul_add(square, SIN_3);
    sin = sin.mul_add(square, 0.0);
    sin = sin.mul_add(reduced, reduced);
    let mut index = quadrant as i32;
    if cosine {
        index += 1;
    }
    let value = if index & 1 == 0 { sin } else { cos };
    if index & 2 == 2 { 0.0 - value } else { value }
}

// ---------------------------------------------------------------------------
// NumPy element rules

/// The C library's `pow`, as NumPy calls it. The compiler may replace
/// `pow` with a constant argument (`pow(2, x)` by `exp2(x)`, `pow(x, 3)` by
/// products), which can change the last digit; `black_box` stops that.
#[inline]
pub(crate) fn libm_pow(x: f64, y: f64) -> f64 {
    std::hint::black_box(x).powf(std::hint::black_box(y))
}

/// `np.clip(value, low, high)` for numbers without NaN.
#[inline]
fn clip32(value: f32, low: f32, high: f32) -> f32 {
    let raised = if value > low { value } else { low };
    if raised < high { raised } else { high }
}

#[inline]
fn clip64(value: f64, low: f64, high: f64) -> f64 {
    let raised = if value > low { value } else { low };
    if raised < high { raised } else { high }
}

/// `np.mod(a, b)` for float64: the C `fmod`, moved to the sign of `b`.
#[inline]
fn numpy_mod(a: f64, b: f64) -> f64 {
    let remainder = a % b;
    if remainder != 0.0 {
        if (b < 0.0) != (remainder < 0.0) { remainder + b } else { remainder }
    } else {
        0.0_f64.copysign(b)
    }
}

// ---------------------------------------------------------------------------
// HSL

pub(crate) struct Hsl {
    values: [[f64; 3]; HSL_COUNT],
    centers: [f64; HSL_COUNT],
    gaps: [f64; HSL_COUNT],
    shifts: [f64; HSL_COUNT],
}

impl Hsl {
    fn new(values: &[f64], centers: &[f64], gaps: &[f64]) -> Self {
        let mut hsl = Hsl {
            values: [[0.0; 3]; HSL_COUNT],
            centers: [0.0; HSL_COUNT],
            gaps: [0.0; HSL_COUNT],
            shifts: [0.0; HSL_COUNT],
        };
        for index in 0..HSL_COUNT {
            hsl.values[index] = [values[index * 3], values[index * 3 + 1], values[index * 3 + 2]];
            hsl.centers[index] = centers[index];
            hsl.gaps[index] = gaps[index];
        }
        for index in 0..HSL_COUNT {
            let hue = hsl.values[index][0];
            let gap = if hue >= 0.0 { hsl.gaps[index] } else { hsl.gaps[(index + HSL_COUNT - 1) % HSL_COUNT] };
            hsl.shifts[index] = hue * gap * 0.5;
        }
        hsl
    }

    /// `hsl.hsl_mix` for one pixel.
    #[inline]
    fn mix(&self, luma: f32, chroma: f32, angle: f32) -> (f32, f32, f32) {
        let position = numpy_mod(-f64::from(angle), TAU);
        // np.searchsorted(CENTERS, position, side="right") - 1
        let found = self.centers.partition_point(|&center| center <= position);
        let low = if found == 0 { HSL_COUNT - 1 } else { found - 1 };
        let high = (low + 1) % HSL_COUNT;
        let ratio = numpy_mod(position - self.centers[low], TAU) / self.gaps[low];
        let t = if 1.0 <= ratio { 1.0 } else { ratio };
        let weight_high = (1.0 - (PI * t).cos()) / 2.0;
        let weight_low = 1.0 - weight_high;
        let x = clip64(f64::from(chroma) / CHROMA_FADE, 0.0, 1.0);
        let fade = x * x * (3.0 - 2.0 * x);
        let hue = (weight_low * self.shifts[low] + weight_high * self.shifts[high]) * fade;
        let saturation = weight_low * self.values[low][1] + weight_high * self.values[high][1];
        let luminance =
            (weight_low * self.values[low][2] + weight_high * self.values[high][2]) * fade;
        let scale = 1.0 + saturation;
        let scale = if 0.0 >= scale { 0.0 } else { scale };
        (
            clip64(f64::from(luma) * libm_pow(2.0, luminance), 0.0, 1.0) as f32,
            (f64::from(chroma) * scale) as f32,
            (f64::from(angle) - hue) as f32,
        )
    }
}

// ---------------------------------------------------------------------------
// Hue curve (Lab hue through Nikon's hue table)

const RGB_TO_XYZ: [[f64; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];
const XYZ_TO_RGB: [[f64; 3]; 3] = [
    [3.2404548360214087, -1.5371388501025751, -0.4985315468684809],
    [-0.9692663898756538, 1.876010928842491, 0.04155608234667354],
    [0.05564341960421366, -0.20402585426769815, 1.0572251624579287],
];
const WHITE: [f64; 3] = [0.95047, 1.0000001, 1.08883];
/// `(6 / 29) ** 3`, `3 * (6 / 29) ** 2`, `4 / 29`, `6 / 29`, `1 / 2.4`.
const LAB_EPSILON: f64 = 0.008856451679035631;
const LAB_SLOPE: f64 = 0.12841854934601665;
const LAB_OFFSET: f64 = 0.13793103448275862;
const LAB_DELTA: f64 = 0.20689655172413793;
const INVERSE_GAMMA: f64 = 0.4166666666666667;

#[inline]
fn matrix(values: [f64; 3], rows: &[[f64; 3]; 3]) -> [f64; 3] {
    let row = |r: &[f64; 3]| values[0] * r[0] + values[1] * r[1] + values[2] * r[2];
    [row(&rows[0]), row(&rows[1]), row(&rows[2])]
}

#[inline]
fn decode(v: f64) -> f64 {
    if v <= 0.04045 { v / 12.92 } else { libm_pow((v + 0.055) / 1.055, 2.4) }
}

#[inline]
fn encode(v: f64) -> f64 {
    let v = clip64(v, 0.0, 1.0);
    if v <= 0.0031308 { v * 12.92 } else { 1.055 * libm_pow(v, INVERSE_GAMMA) - 0.055 }
}

#[inline]
fn lab_f(t: f64) -> f64 {
    if t > LAB_EPSILON { t.cbrt() } else { t / LAB_SLOPE + LAB_OFFSET }
}

#[inline]
fn lab_f_inverse(t: f64) -> f64 {
    if t > LAB_DELTA { libm_pow(t, 3.0) } else { LAB_SLOPE * (t - LAB_OFFSET) }
}

/// `lch.apply_hue_curve` for one pixel (float32 in, float32 out).
#[inline]
fn hue_curve(rgb: [f32; 3], table: &[u16]) -> [f32; 3] {
    let linear = [decode(f64::from(rgb[0])), decode(f64::from(rgb[1])), decode(f64::from(rgb[2]))];
    let xyz = matrix(linear, &RGB_TO_XYZ);
    let fx = lab_f(xyz[0] / WHITE[0]);
    let fy = lab_f(xyz[1] / WHITE[1]);
    let fz = lab_f(xyz[2] / WHITE[2]);
    let a = 500.0 * (fx - fy);
    let b = 200.0 * (fy - fz);
    let chroma = a.hypot(b);
    let turns = numpy_mod(b.atan2(a) / TAU, 1.0);
    let code = ((turns * 65536.0 + 0.5).floor() as i64 & 0xFFFF) as usize;
    let angle = f64::from(table[code]) / 65536.0 * 2.0 * PI;
    let a = chroma * angle.cos();
    let b = chroma * angle.sin();
    let fx = fy + a / 500.0;
    let fz = fy - b / 200.0;
    let xyz = [
        lab_f_inverse(fx) * WHITE[0],
        lab_f_inverse(fy) * WHITE[1],
        lab_f_inverse(fz) * WHITE[2],
    ];
    let rgb = matrix(xyz, &XYZ_TO_RGB);
    [encode(rgb[0]) as f32, encode(rgb[1]) as f32, encode(rgb[2]) as f32]
}

// ---------------------------------------------------------------------------
// The whole edit

struct Curve {
    points: Vec<[f32; 2]>,
    slopes: Vec<f32>,
}

impl Curve {
    fn new(raw: &[f32]) -> Self {
        let points: Vec<[f32; 2]> = raw.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
        let slopes = curve_slopes(&points);
        Curve { points, slopes }
    }

    #[inline]
    fn at(&self, value: f32) -> f32 {
        evaluate_curve(value, &self.points, &self.slopes)
    }
}

struct Edit<'a> {
    luminance_offset: f32,
    saturation_scale: f32,
    vibrance: f32,
    hue_turn: f32,
    hsl: Option<Hsl>,
    lightness: Curve,
    chroma: Curve,
    hue_table: Option<&'a [u16]>,
}

impl Edit<'_> {
    /// `lch.apply_lch_edits` for one pixel.
    #[inline]
    fn pixel(&self, input: &[u16], output: &mut [u16]) {
        let red = f32::from(input[0]) / FS16;
        let green = f32::from(input[1]) / FS16;
        let blue = f32::from(input[2]) / FS16;
        let mut lightness = red * LUMA_RED + green * LUMA_GREEN + blue * LUMA_BLUE;
        let first = red - lightness;
        let second = blue - lightness;
        let mut chroma = (first * first + second * second).sqrt();
        let mut angle = second.atan2(first);
        lightness = clip32(lightness + self.luminance_offset, 0.0, 1.0);
        let vibrance = 1.0 + self.vibrance * (1.0 - clip32(chroma * 2.0, 0.0, 1.0));
        let vibrance = if 0.0 >= vibrance { 0.0 } else { vibrance };
        chroma *= self.saturation_scale;
        chroma *= vibrance;
        angle += self.hue_turn;
        if let Some(hsl) = &self.hsl {
            (lightness, chroma, angle) = hsl.mix(lightness, chroma, angle);
        }
        lightness = self.lightness.at(lightness);
        let scale = std::f64::consts::SQRT_2 as f32;
        chroma = self.chroma.at(clip32(chroma / scale, 0.0, 1.0)) * scale;
        let red = lightness + chroma * numpy_sincos_f32(angle, true);
        let blue = lightness + chroma * numpy_sincos_f32(angle, false);
        let green = (lightness - LUMA_RED * red - LUMA_BLUE * blue) / LUMA_GREEN;
        let mut edited = [clip32(red, 0.0, 1.0), clip32(green, 0.0, 1.0), clip32(blue, 0.0, 1.0)];
        if let Some(table) = self.hue_table {
            edited = hue_curve(edited, table);
        }
        for (value, result) in edited.iter().zip(output.iter_mut()) {
            *result = (clip32(*value, 0.0, 1.0) * FS16).round_ties_even() as u16;
        }
    }
}

/// Apply the LCH and HSL output edits to an RGB16 image.
///
/// `settings` holds luminance, saturation, vibrance and hue (-1 to 1, the
/// Python floats). `hsl` is null, or 24 values (8 colours by hue,
/// saturation, luminance) with the 8 `centers` and 8 `gaps` of `hsl.py`.
/// The two curves are normalised (x, y) pairs. `hue_table` is null, or
/// the 65,536-entry table of `curves.hue_curve_table`.
///
/// # Safety
///
/// Each pointer must address the number of values described above;
/// `source` and `output` `pixels * 3` words.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nkcolor_lch_rgb16(
    source: *const u16,
    output: *mut u16,
    pixels: usize,
    settings: *const f64,
    hsl: *const f64,
    centers: *const f64,
    gaps: *const f64,
    lightness_points: *const f32,
    lightness_count: usize,
    chroma_points: *const f32,
    chroma_count: usize,
    hue_table: *const u16,
) -> i32 {
    if source.is_null()
        || output.is_null()
        || settings.is_null()
        || lightness_points.is_null()
        || chroma_points.is_null()
        || (!hsl.is_null() && (centers.is_null() || gaps.is_null()))
    {
        return INVALID_POINTER;
    }
    if lightness_count < 2 || chroma_count < 2 {
        return INVALID_ARGUMENT;
    }
    let Some(words) = pixels.checked_mul(3) else {
        return INVALID_ARGUMENT;
    };
    let source = unsafe { slice::from_raw_parts(source, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let settings = unsafe { slice::from_raw_parts(settings, 4) };
    let (luminance, saturation, vibrance, hue) = (settings[0], settings[1], settings[2], settings[3]);
    let saturation_scale = if 1.0 + saturation > 0.0 { 1.0 + saturation } else { 0.0 };
    let hsl = if hsl.is_null() {
        None
    } else {
        let (values, centers, gaps) = unsafe {
            (
                slice::from_raw_parts(hsl, HSL_COUNT * 3),
                slice::from_raw_parts(centers, HSL_COUNT),
                slice::from_raw_parts(gaps, HSL_COUNT),
            )
        };
        if centers.windows(2).any(|pair| pair[0] > pair[1]) {
            return INVALID_ARGUMENT;
        }
        Some(Hsl::new(values, centers, gaps))
    };
    let edit = Edit {
        luminance_offset: (0.25 * luminance) as f32,
        saturation_scale: saturation_scale as f32,
        vibrance: vibrance as f32,
        hue_turn: (PI * hue) as f32,
        hsl,
        lightness: Curve::new(unsafe { slice::from_raw_parts(lightness_points, lightness_count * 2) }),
        chroma: Curve::new(unsafe { slice::from_raw_parts(chroma_points, chroma_count * 2) }),
        hue_table: if hue_table.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(hue_table, 65_536) })
        },
    };
    let apply = |(input, result): (&[u16], &mut [u16])| edit.pixel(input, result);
    if parallel::should_parallel(pixels) {
        parallel::run(|| source.par_chunks_exact(3).zip(output.par_chunks_exact_mut(3)).for_each(apply));
    } else {
        source.chunks_exact(3).zip(output.chunks_exact_mut(3)).for_each(apply);
    }
    OK
}

/// `np.sin` or `np.cos` of float32 values with NumPy's algorithm. For the
/// parity tests.
///
/// # Safety
///
/// `values` and `output` must address `length` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_numpy_sincos_f32(
    values: *const f32,
    output: *mut f32,
    length: usize,
    cosine: u8,
) -> i32 {
    if values.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    let values = unsafe { slice::from_raw_parts(values, length) };
    let output = unsafe { slice::from_raw_parts_mut(output, length) };
    let apply = |(value, result): (&f32, &mut f32)| *result = numpy_sincos_f32(*value, cosine != 0);
    if parallel::should_parallel(length) {
        parallel::run(|| values.par_iter().zip(output.par_iter_mut()).for_each(apply));
    } else {
        values.iter().zip(output.iter_mut()).for_each(apply);
    }
    OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_sine_and_cosine_are_close_to_the_library() {
        for step in -2000..2000 {
            let x = step as f32 * 0.00731;
            assert!((numpy_sincos_f32(x, false) - x.sin()).abs() < 1e-6);
            assert!((numpy_sincos_f32(x, true) - x.cos()).abs() < 1e-6);
        }
    }

    #[test]
    fn numpy_mod_takes_the_sign_of_the_divisor() {
        assert_eq!(numpy_mod(-0.25, 1.0), 0.75);
        assert_eq!(numpy_mod(1.25, 1.0), 0.25);
        assert_eq!(numpy_mod(-1.0, 1.0).to_bits(), 0.0_f64.to_bits());
    }
}
