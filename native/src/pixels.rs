//! Full-size pixel steps (port step 3, 2026-11-11): fine rotation and
//! highlight recovery.
//!
//! Each function gives the same bytes as its Python reference:
//! `nkcolor_webui.app._rotate_bilinear` for the rotation and
//! `nkcolor.nikon.custom_recovery` for highlight recovery. The tests in
//! `nkcolor/tests/test_native_pixel_steps.py` and
//! `nkcolor-webui/tests/test_native_rotation.py` compare every byte.

use rayon::prelude::*;
use std::slice;

use crate::parallel;

const OK: i32 = 0;
const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;
const CODE_OUT_OF_RANGE: i32 = 3;
const FS16: f64 = 65535.0;

trait Sample: Copy + Send + Sync {
    fn to_f64(self) -> f64;
    fn from_rounded(value: f64) -> Self;
}

impl Sample for u8 {
    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline]
    fn from_rounded(value: f64) -> Self {
        value as u8
    }
}

impl Sample for u16 {
    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline]
    fn from_rounded(value: f64) -> Self {
        value as u16
    }
}

struct Source<T> {
    base: *const T,
    height: usize,
    width: usize,
    channels: usize,
    row_stride: isize,
    pixel_stride: isize,
    channel_stride: isize,
}

unsafe impl<T> Sync for Source<T> {}

impl<T: Sample> Source<T> {
    #[inline]
    fn at(&self, y: usize, x: usize, c: usize) -> f64 {
        let offset = y as isize * self.row_stride
            + x as isize * self.pixel_stride
            + c as isize * self.channel_stride;
        unsafe { *self.base.offset(offset) }.to_f64()
    }
}

/// One output row of the bilinear rotation, in the reference's float64
/// order: weights `(1 - fx) * (1 - fy)`, `fx * (1 - fy)`, `(1 - fx) * fy`,
/// `fx * fy`, then the four products added left to right and rounded half
/// to even. Pixels whose four neighbours are not all inside stay 0.
fn rotate_row<T: Sample>(
    source: &Source<T>,
    row: &mut [T],
    y: usize,
    output_height: usize,
    cosine: f64,
    sine: f64,
    zero: T,
) {
    let channels = source.channels;
    let output_width = row.len() / channels;
    let source_cx = (source.width as f64 - 1.0) / 2.0;
    let source_cy = (source.height as f64 - 1.0) / 2.0;
    let output_cx = (output_width as f64 - 1.0) / 2.0;
    let output_cy = (output_height as f64 - 1.0) / 2.0;
    let dy = y as f64 - output_cy;
    let width = source.width as i64;
    let height = source.height as i64;
    for (x, pixel) in row.chunks_exact_mut(channels).enumerate() {
        let dx = x as f64 - output_cx;
        let source_x = cosine * dx + sine * dy + source_cx;
        let source_y = -sine * dx + cosine * dy + source_cy;
        let x0 = source_x.floor() as i32 as i64;
        let y0 = source_y.floor() as i32 as i64;
        if x0 < 0 || y0 < 0 || x0 + 1 >= width || y0 + 1 >= height {
            pixel.fill(zero);
            continue;
        }
        let fx = source_x - x0 as f64;
        let fy = source_y - y0 as f64;
        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        let (x0, y0) = (x0 as usize, y0 as usize);
        for (c, value) in pixel.iter_mut().enumerate() {
            let mixed = source.at(y0, x0, c) * w00
                + source.at(y0, x0 + 1, c) * w10
                + source.at(y0 + 1, x0, c) * w01
                + source.at(y0 + 1, x0 + 1, c) * w11;
            *value = T::from_rounded(mixed.round_ties_even());
        }
    }
}

unsafe fn rotate<T: Sample>(
    source: Source<T>,
    output: *mut T,
    output_height: usize,
    output_width: usize,
    cosine: f64,
    sine: f64,
    zero: T,
) -> i32 {
    let Some(words) = output_height
        .checked_mul(output_width)
        .and_then(|value| value.checked_mul(source.channels))
    else {
        return INVALID_ARGUMENT;
    };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let row_words = output_width * source.channels;
    if row_words == 0 {
        return OK;
    }
    let apply = |(y, row): (usize, &mut [T])| {
        rotate_row(&source, row, y, output_height, cosine, sine, zero);
    };
    if parallel::should_parallel(output_height * output_width) {
        parallel::run(|| output.par_chunks_mut(row_words).enumerate().for_each(apply));
    } else {
        output.chunks_mut(row_words).enumerate().for_each(apply);
    }
    OK
}

/// Rotate an image about its centre by bilinear sampling (the fine rotation
/// of `app.apply_geometry`).
///
/// `source` points at the first sample of an H by W by C image of
/// `sample_bytes`-byte samples (1: uint8, 2: uint16). The strides count
/// samples and may be negative (NumPy views after `rot90` and flips).
/// `output` receives a C-contiguous `output_height` by `output_width` by C
/// image. `cosine` and `sine` come from the caller, so the angle needs no
/// trigonometry here.
///
/// # Safety
///
/// Every sample that the strides reach must be readable, and `output` must
/// address `output_height * output_width * channels` samples.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nkcolor_rotate_bilinear(
    source: *const u8,
    sample_bytes: usize,
    height: usize,
    width: usize,
    channels: usize,
    row_stride: isize,
    pixel_stride: isize,
    channel_stride: isize,
    output: *mut u8,
    output_height: usize,
    output_width: usize,
    cosine: f64,
    sine: f64,
) -> i32 {
    if source.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    if channels == 0 || height == 0 || width == 0 || !cosine.is_finite() || !sine.is_finite() {
        return INVALID_ARGUMENT;
    }
    match sample_bytes {
        1 => unsafe {
            rotate(
                Source {
                    base: source,
                    height,
                    width,
                    channels,
                    row_stride,
                    pixel_stride,
                    channel_stride,
                },
                output,
                output_height,
                output_width,
                cosine,
                sine,
                0_u8,
            )
        },
        2 => unsafe {
            rotate(
                Source {
                    base: source as *const u16,
                    height,
                    width,
                    channels,
                    row_stride,
                    pixel_stride,
                    channel_stride,
                },
                output as *mut u16,
                output_height,
                output_width,
                cosine,
                sine,
                0_u16,
            )
        },
        _ => INVALID_ARGUMENT,
    }
}

// ---------------------------------------------------------------------------
// Highlight recovery (Column 5: chroma-preserving fixed+gamma + conservative
// ratio-preserving peak-adaptive smooth C1 shoulder)

pub(crate) const HIGHLIGHT_KNEE_MIN: f64 = 0.80;
pub(crate) const HIGHLIGHT_KNEE_ALPHA: f64 = 1.5;
pub(crate) const MAX_HIGHLIGHT_HEADROOM: f64 = 16.0;
const OUTPUT_LUT_LEN: usize = 65_536;
const OUTPUT_LUT_SLOPE_STEP: usize = 256;

#[inline]
pub(crate) fn output_lut_top_slope(output_lut: &[u16]) -> f64 {
    let top = output_lut[OUTPUT_LUT_LEN - 1] as f64;
    let prev = output_lut[OUTPUT_LUT_LEN - 1 - OUTPUT_LUT_SLOPE_STEP] as f64;
    let slope = (top - prev) / (OUTPUT_LUT_SLOPE_STEP as f64);
    if slope > 0.0 { slope } else { 0.0 }
}

/// Conservative adaptive knee in display space: `1.0` when `peak <= 1.0`
/// (exact identity), ramping gently down toward `HIGHLIGHT_KNEE_MIN` (0.80)
/// as `peak - 1.0` grows so midtones (`<= 0.80`) are never touched.
#[inline]
pub(crate) fn adaptive_knee(peak: f64) -> f64 {
    if peak <= 1.0 {
        return 1.0;
    }
    let span = 1.0 - HIGHLIGHT_KNEE_MIN;
    HIGHLIGHT_KNEE_MIN + span / (1.0 + (HIGHLIGHT_KNEE_ALPHA / span) * (peak - 1.0))
}

/// Smooth C1-at-both-ends shoulder on `[knee, peak] -> [knee, 1.0]`:
/// `f(knee) = knee`, `f'(knee) = 1`, `f(peak) = 1`, `f'(peak) = 0`.
#[inline]
pub(crate) fn ratio_c1_shoulder(value: f64, knee: f64, peak: f64) -> f64 {
    if value <= knee {
        return if value > 0.0 { value } else { 0.0 };
    }
    if value >= peak || peak <= 1.0 || knee >= 1.0 {
        return 1.0;
    }
    let span_in = peak - knee;
    let span_out = 1.0 - knee;
    let r = span_in / span_out;
    let u = (value - knee) / span_in;
    knee + span_out * (1.0 - (1.0 - u).powf(r))
}

/// Render corrected scan codes into chroma-preserving in-gamut RGB16 plus a
/// per-pixel display-space highlight scale (`>= 1.0`). Below `m <= 1.0`,
/// output is bit-for-bit exact Nikon (`rendered`) with `scale = 1.0`. Above
/// `m > 1.0`, `output_lut` runs on normalized `u / m` (preserving Nikon's
/// highlight color) and `scale = 1.0 + (min(m, 16.0) - 1.0) * s_top`.
///
/// # Safety
///
/// `codes` and `output` must address `pixels * 3` words; `scale_out` must
/// address `pixels` floats; `tables` and `rendered` must address `3 * entries`
/// values; `output_lut` must address `65_536` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_highlight_unclipped_rgb16(
    codes: *const u16,
    output: *mut u16,
    scale_out: *mut f32,
    pixels: usize,
    tables: *const f64,
    rendered: *const u16,
    entries: usize,
    output_lut: *const u16,
) -> i32 {
    if codes.is_null()
        || output.is_null()
        || scale_out.is_null()
        || tables.is_null()
        || rendered.is_null()
        || output_lut.is_null()
    {
        return INVALID_POINTER;
    }
    let (Some(words), Some(table_words)) = (pixels.checked_mul(3), entries.checked_mul(3)) else {
        return INVALID_ARGUMENT;
    };
    if entries == 0 {
        return INVALID_ARGUMENT;
    }
    let codes = unsafe { slice::from_raw_parts(codes, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let scale_out = unsafe { slice::from_raw_parts_mut(scale_out, pixels) };
    let tables = unsafe { slice::from_raw_parts(tables, table_words) };
    let rendered = unsafe { slice::from_raw_parts(rendered, table_words) };
    let output_lut = unsafe { slice::from_raw_parts(output_lut, OUTPUT_LUT_LEN) };
    let s_top = output_lut_top_slope(output_lut);

    let apply = |((input, result), scale_slot): ((&[u16], &mut [u16]), &mut f32)| -> Result<(), ()> {
        let c0 = input[0] as usize;
        let c1 = input[1] as usize;
        let c2 = input[2] as usize;
        if c0 >= entries || c1 >= entries || c2 >= entries {
            return Err(());
        }
        let u0 = tables[c0];
        let u1 = tables[entries + c1];
        let u2 = tables[2 * entries + c2];
        let first = if u1 > u0 { u1 } else { u0 };
        let m = if u2 > first { u2 } else { first };
        if m <= 1.0 {
            result[0] = rendered[c0];
            result[1] = rendered[entries + c1];
            result[2] = rendered[2 * entries + c2];
            *scale_slot = 1.0;
            return Ok(());
        }
        let inv_m = 1.0 / m;
        let channels = [u0, u1, u2];
        for channel in 0..3 {
            let norm = channels[channel] * inv_m;
            let low = if norm > 0.0 { norm } else { 0.0 };
            let clamped = if low < 1.0 { low } else { 1.0 };
            let index = (clamped * FS16).round_ties_even() as usize;
            result[channel] = output_lut[index];
        }
        let m_cap = if m < MAX_HIGHLIGHT_HEADROOM { m } else { MAX_HIGHLIGHT_HEADROOM };
        *scale_slot = (1.0 + (m_cap - 1.0) * s_top) as f32;
        Ok(())
    };
    let status = if parallel::should_parallel(pixels) {
        parallel::run(|| {
            codes
                .par_chunks_exact(3)
                .zip(output.par_chunks_exact_mut(3))
                .zip(scale_out.par_iter_mut())
                .try_for_each(apply)
        })
    } else {
        codes
            .chunks_exact(3)
            .zip(output.chunks_exact_mut(3))
            .zip(scale_out.iter_mut())
            .try_for_each(apply)
    };
    if status.is_err() { CODE_OUT_OF_RANGE } else { OK }
}

/// Standalone highlight recovery (`custom_recovery.recover`): chroma-preserving
/// `output_lut(u / m) * (1 + (m - 1) * s_top)` followed by one conservative
/// ratio-preserving peak-adaptive smooth C1 shoulder (`k_min = 0.80`).
///
/// # Safety
///
/// `codes` and `output` must address `pixels * 3` words; `tables` and
/// `rendered` must address `3 * entries` values; `output_lut` must address
/// `65_536` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_highlight_render_rgb16(
    codes: *const u16,
    output: *mut u16,
    pixels: usize,
    tables: *const f64,
    rendered: *const u16,
    entries: usize,
    headroom: f64,
    output_lut: *const u16,
) -> i32 {
    if codes.is_null() || output.is_null() || tables.is_null() || rendered.is_null() || output_lut.is_null() {
        return INVALID_POINTER;
    }
    let (Some(words), Some(table_words)) = (pixels.checked_mul(3), entries.checked_mul(3)) else {
        return INVALID_ARGUMENT;
    };
    if entries == 0 {
        return INVALID_ARGUMENT;
    }
    let codes = unsafe { slice::from_raw_parts(codes, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let tables = unsafe { slice::from_raw_parts(tables, table_words) };
    let rendered = unsafe { slice::from_raw_parts(rendered, table_words) };
    let output_lut = unsafe { slice::from_raw_parts(output_lut, OUTPUT_LUT_LEN) };
    let s_top = output_lut_top_slope(output_lut);
    let h_cap = if headroom < MAX_HIGHLIGHT_HEADROOM { headroom } else { MAX_HIGHLIGHT_HEADROOM };
    let disp_peak = if h_cap > 1.0 && s_top > 0.0 {
        1.0 + (h_cap - 1.0) * s_top
    } else {
        1.0
    };
    let knee = adaptive_knee(disp_peak);
    let active = disp_peak > 1.0 + 1e-9 && knee < 1.0 - 1e-9;

    let apply = |(input, result): (&[u16], &mut [u16])| -> Result<(), ()> {
        let c0 = input[0] as usize;
        let c1 = input[1] as usize;
        let c2 = input[2] as usize;
        if c0 >= entries || c1 >= entries || c2 >= entries {
            return Err(());
        }
        if !active {
            result[0] = rendered[c0];
            result[1] = rendered[entries + c1];
            result[2] = rendered[2 * entries + c2];
            return Ok(());
        }
        let u0 = tables[c0];
        let u1 = tables[entries + c1];
        let u2 = tables[2 * entries + c2];
        let first = if u1 > u0 { u1 } else { u0 };
        let m_lin = if u2 > first { u2 } else { first };
        let (d0, d1, d2) = if m_lin <= 1.0 {
            let r0 = rendered[c0];
            let r1 = rendered[entries + c1];
            let r2 = rendered[2 * entries + c2];
            let max_r = r0.max(r1).max(r2);
            if (max_r as f64) / FS16 <= knee {
                result[0] = r0;
                result[1] = r1;
                result[2] = r2;
                return Ok(());
            }
            (r0 as f64 / FS16, r1 as f64 / FS16, r2 as f64 / FS16)
        } else {
            let inv_m = 1.0 / m_lin;
            let m_cap = if m_lin < MAX_HIGHLIGHT_HEADROOM { m_lin } else { MAX_HIGHLIGHT_HEADROOM };
            let scale = 1.0 + (m_cap - 1.0) * s_top;
            let mut d = [0.0_f64; 3];
            let channels = [u0, u1, u2];
            for ch in 0..3 {
                let norm = channels[ch] * inv_m;
                let clamped = norm.clamp(0.0, 1.0);
                let idx = (clamped * FS16).round_ties_even() as usize;
                d[ch] = (output_lut[idx] as f64 / FS16) * scale;
            }
            (d[0], d[1], d[2])
        };
        let m_disp = d0.max(d1).max(d2);
        let factor = if m_disp > knee {
            ratio_c1_shoulder(m_disp, knee, disp_peak) / m_disp
        } else {
            1.0
        };
        let vals = [d0 * factor, d1 * factor, d2 * factor];
        for ch in 0..3 {
            let clamped = vals[ch].clamp(0.0, 1.0);
            result[ch] = (clamped * FS16).round_ties_even() as u16;
        }
        Ok(())
    };
    let status = if parallel::should_parallel(pixels) {
        parallel::run(|| codes.par_chunks_exact(3).zip(output.par_chunks_exact_mut(3)).try_for_each(apply))
    } else {
        codes.chunks_exact(3).zip(output.chunks_exact_mut(3)).try_for_each(apply)
    };
    if status.is_err() { CODE_OUT_OF_RANGE } else { OK }
}

const BLOCK: usize = 4;

/// `custom_recovery.stable_highlight_samples(np.max(values, axis=2))` for
/// the normalized linear pre-output tables of an H by W block of corrected
/// codes (4x4 block average).
///
/// Writes the samples to `output` (room for `height * width` values) and
/// their count to `count`.
///
/// # Safety
///
/// `codes` must address `height * width * 3` words, `tables` `3 * entries`
/// values, `output` `height * width` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_highlight_samples_rgb16(
    codes: *const u16,
    height: usize,
    width: usize,
    tables: *const f64,
    entries: usize,
    output: *mut f64,
    count: *mut usize,
) -> i32 {
    if codes.is_null() || tables.is_null() || output.is_null() || count.is_null() {
        return INVALID_POINTER;
    }
    let Some(pixels) = height.checked_mul(width) else {
        return INVALID_ARGUMENT;
    };
    let (Some(words), Some(table_words)) = (pixels.checked_mul(3), entries.checked_mul(3)) else {
        return INVALID_ARGUMENT;
    };
    if entries == 0 {
        return INVALID_ARGUMENT;
    }
    let codes = unsafe { slice::from_raw_parts(codes, words) };
    let tables = unsafe { slice::from_raw_parts(tables, table_words) };
    let output = unsafe { slice::from_raw_parts_mut(output, pixels) };
    if codes.iter().any(|&code| code as usize >= entries) {
        return CODE_OUT_OF_RANGE;
    }
    let brightest = |index: usize| -> f64 {
        let pixel = &codes[index * 3..index * 3 + 3];
        let red = tables[pixel[0] as usize];
        let green = tables[entries + pixel[1] as usize];
        let blue = tables[entries * 2 + pixel[2] as usize];
        // np.max over the channel axis: the first of equal values
        let first = if green > red { green } else { red };
        if blue > first { blue } else { first }
    };
    if height.min(width) < BLOCK {
        for (index, value) in output.iter_mut().enumerate() {
            *value = brightest(index);
        }
        unsafe { *count = pixels };
        return OK;
    }
    let block_rows = height / BLOCK;
    let block_columns = width / BLOCK;
    let samples = &mut output[..block_rows * block_columns];
    let block_count = (BLOCK * BLOCK) as f64;
    let apply = |(block_row, row): (usize, &mut [f64])| {
        for (block_column, sample) in row.iter_mut().enumerate() {
            let mut row_sums = [0.0_f64; BLOCK];
            for (dy, row_sum) in row_sums.iter_mut().enumerate() {
                let row_offset = (block_row * BLOCK + dy) * width + block_column * BLOCK;
                let b0 = brightest(row_offset);
                let b1 = brightest(row_offset + 1);
                let b2 = brightest(row_offset + 2);
                let b3 = brightest(row_offset + 3);
                *row_sum = (b0 + b1) + (b2 + b3);
            }
            let total = (row_sums[0] + row_sums[1]) + (row_sums[2] + row_sums[3]);
            *sample = total / block_count;
        }
    };
    if parallel::should_parallel(pixels) {
        parallel::run(|| samples.par_chunks_mut(block_columns).enumerate().for_each(apply));
    } else {
        samples.chunks_mut(block_columns).enumerate().for_each(apply);
    }
    unsafe { *count = block_rows * block_columns };
    OK
}

/// `np.percentile(values, q)` with NumPy's default linear method, for
/// float64 values without NaN. The values are sorted in place.
///
/// # Safety
///
/// `values` must address `length` values; `result` one value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_percentile_f64(
    values: *mut f64,
    length: usize,
    q: f64,
    result: *mut f64,
) -> i32 {
    if values.is_null() || result.is_null() {
        return INVALID_POINTER;
    }
    if !(0.0..=100.0).contains(&q) {
        return INVALID_ARGUMENT;
    }
    let values = unsafe { slice::from_raw_parts_mut(values, length) };
    unsafe { *result = percentile(values, q) };
    OK
}

pub(crate) fn percentile(values: &mut [f64], q: f64) -> f64 {
    let n = values.len();
    if n == 0 {
        return f64::NAN;
    }
    if parallel::should_parallel(n) {
        parallel::run(|| values.par_sort_unstable_by(f64::total_cmp));
    } else {
        values.sort_unstable_by(f64::total_cmp);
    }
    let quantile = q / 100.0;
    let virtual_index = (n - 1) as f64 * quantile;
    let (previous, next) = if virtual_index >= (n - 1) as f64 {
        (n - 1, n - 1)
    } else {
        let below = virtual_index.floor();
        (below as usize, below as usize + 1)
    };
    let previous_index = if virtual_index >= (n - 1) as f64 { -1.0 } else { virtual_index.floor() };
    let gamma = virtual_index - previous_index;
    let a = values[previous];
    let b = values[next];
    let difference = b - a;
    if gamma >= 0.5 {
        b - difference * (1.0 - gamma)
    } else {
        a + difference * gamma
    }
}

/// `NikonRenderer.extended_tables`: continue each table above white with
/// the fixed curve's top slope and a 1/2.2 gamma.
///
/// `unclipped` and `rendered` hold `3 * entries` values; `output` receives
/// the extended float64 tables.
///
/// # Safety
///
/// Every pointer must address `3 * entries` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_highlight_extend_tables(
    unclipped: *const f64,
    rendered: *const u16,
    entries: usize,
    fixed_top: f64,
    top_slope: f64,
    output: *mut f64,
) -> i32 {
    if unclipped.is_null() || rendered.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    let Some(words) = entries.checked_mul(3) else {
        return INVALID_ARGUMENT;
    };
    let unclipped = unsafe { slice::from_raw_parts(unclipped, words) };
    let rendered = unsafe { slice::from_raw_parts(rendered, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    for ((value, &over), &table) in output.iter_mut().zip(unclipped).zip(rendered) {
        *value = if over > FS16 {
            let fixed_extended = fixed_top + (over - FS16) * top_slope;
            let positive = if fixed_extended > 0.0 { fixed_extended } else { 0.0 };
            FS16 * crate::lch::libm_pow(positive / FS16, 1.0 / 2.2)
        } else {
            f64::from(table)
        };
    }
    OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_matches_numpy_linear() {
        let mut values = vec![4.0, 1.0, 3.0, 2.0];
        assert_eq!(percentile(&mut values.clone(), 50.0), 2.5);
        assert_eq!(percentile(&mut values, 100.0), 4.0);
    }

    #[test]
    fn adaptive_c1_shoulder_is_conservative_and_reaches_white() {
        assert_eq!(adaptive_knee(1.0), 1.0);
        let k_105 = adaptive_knee(1.05);
        assert!(k_105 > 0.93 && k_105 < 0.96);
        let k_big = adaptive_knee(10.0);
        assert!((HIGHLIGHT_KNEE_MIN..0.81).contains(&k_big));
        assert_eq!(ratio_c1_shoulder(0.5, k_105, 1.05), 0.5);
        assert_eq!(ratio_c1_shoulder(-0.2, k_105, 1.05), 0.0);
        let at_1 = ratio_c1_shoulder(1.0, k_105, 1.05);
        assert!(at_1 > k_105 && at_1 < 1.0);
        assert_eq!(ratio_c1_shoulder(1.05, k_105, 1.05), 1.0);
        assert_eq!(ratio_c1_shoulder(2.0, k_105, 1.05), 1.0);
    }
}
