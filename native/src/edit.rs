use rayon::prelude::*;
use std::slice;

use crate::parallel;

const OK: i32 = 0;
const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;
const CODE_OUT_OF_RANGE: i32 = 3;

#[inline]
fn checked_rgb_len(pixels: usize) -> Option<usize> {
    pixels.checked_mul(3)
}

#[inline]
fn round_ratio_ties_even(sum: u64, count: u64) -> u16 {
    let quotient = sum / count;
    let remainder = sum % count;
    let twice = remainder * 2;
    let rounded = if twice > count || (twice == count && quotient & 1 == 1) {
        quotient + 1
    } else {
        quotient
    };
    rounded as u16
}

pub(crate) fn curve_slopes(points: &[[f32; 2]]) -> Vec<f32> {
    if points.len() == 2 {
        let slope = (points[1][1] - points[0][1]) / (points[1][0] - points[0][0]);
        return vec![slope, slope];
    }
    let mut h = Vec::with_capacity(points.len() - 1);
    let mut delta = Vec::with_capacity(points.len() - 1);
    for pair in points.windows(2) {
        let width = pair[1][0] - pair[0][0];
        h.push(width);
        delta.push((pair[1][1] - pair[0][1]) / width);
    }
    let mut result = vec![0.0_f32; points.len()];
    for index in 1..points.len() - 1 {
        if delta[index - 1] * delta[index] > 0.0 {
            // NumPy promotes these operations because the Python reference
            // uses scalar float literals. Preserve that order and round once
            // when the value is stored in the float32 slope array.
            let left = 2.0_f64 * f64::from(h[index]) + f64::from(h[index - 1]);
            let right = f64::from(h[index]) + 2.0_f64 * f64::from(h[index - 1]);
            result[index] = ((left + right)
                / (left / f64::from(delta[index - 1]) + right / f64::from(delta[index])))
                as f32;
        }
    }
    let endpoint = |h0: f32, h1: f32, d0: f32, d1: f32| {
        let first = (2.0_f64 * f64::from(h0) + f64::from(h1)) * f64::from(d0);
        let second = h0 * d1;
        let denominator = h0 + h1;
        let value = (first - f64::from(second)) / f64::from(denominator);
        let result = if value.signum() != f64::from(d0).signum() {
            0.0
        } else if d0.signum() != d1.signum() && value.abs() > (3.0_f64 * f64::from(d0)).abs() {
            3.0_f64 * f64::from(d0)
        } else {
            value
        };
        result as f32
    };
    result[0] = endpoint(h[0], h[1], delta[0], delta[1]);
    let last = points.len() - 1;
    result[last] = endpoint(
        h[h.len() - 1],
        h[h.len() - 2],
        delta[delta.len() - 1],
        delta[delta.len() - 2],
    );
    result
}

#[inline]
pub(crate) fn evaluate_curve(value: f32, points: &[[f32; 2]], slopes: &[f32]) -> f32 {
    if value <= points[0][0] {
        return points[0][1];
    }
    if value >= points[points.len() - 1][0] {
        return points[points.len() - 1][1];
    }
    let upper = points.partition_point(|point| point[0] <= value);
    let segment = upper - 1;
    let x0 = points[segment][0];
    let width = points[segment + 1][0] - x0;
    let t = (value - x0) / width;
    let t2 = t * t;
    let t3 = t2 * t;
    let first = (2.0 * t3 - 3.0 * t2 + 1.0) * points[segment][1];
    let second = (t3 - 2.0 * t2 + t) * width * slopes[segment];
    let third = (-2.0 * t3 + 3.0 * t2) * points[segment + 1][1];
    let fourth = (t3 - t2) * width * slopes[segment + 1];
    let first_pair = first + second;
    let first_three = first_pair + third;
    first_three + fourth
}

/// Apply one monotone editor curve to floating-point values.
///
/// # Safety
///
/// `values` and `output` must each address `length` values. `points` must
/// address `point_count * 2` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_curve_f32(
    values: *const f32,
    output: *mut f32,
    length: usize,
    points: *const f32,
    point_count: usize,
) -> i32 {
    if values.is_null() || output.is_null() || points.is_null() {
        return INVALID_POINTER;
    }
    if point_count < 2 {
        return INVALID_ARGUMENT;
    }
    let values = unsafe { slice::from_raw_parts(values, length) };
    let output = unsafe { slice::from_raw_parts_mut(output, length) };
    let raw_points = unsafe { slice::from_raw_parts(points, point_count * 2) };
    let points: Vec<[f32; 2]> = raw_points
        .chunks_exact(2)
        .map(|point| [point[0], point[1]])
        .collect();
    let slopes = curve_slopes(&points);
    let apply = |(value, result): (&f32, &mut f32)| {
        *result = evaluate_curve(*value, &points, &slopes);
    };
    if parallel::should_parallel(length) {
        parallel::run(|| values.par_iter().zip(output.par_iter_mut()).for_each(apply));
    } else {
        values.iter().zip(output.iter_mut()).for_each(apply);
    }
    OK
}

/// Reduce an RGB16 image by the same integer block average used by Python.
///
/// # Safety
///
/// `source` must address `width * height * 3` words. `output` must address the
/// complete reduced RGB image.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_block_average_rgb16(
    source: *const u16,
    output: *mut u16,
    width: usize,
    height: usize,
    step: usize,
) -> i32 {
    if source.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    if width == 0 || height == 0 || step == 0 || step > width || step > height {
        return INVALID_ARGUMENT;
    }
    let Some(source_pixels) = width.checked_mul(height) else {
        return INVALID_ARGUMENT;
    };
    let Some(source_len) = checked_rgb_len(source_pixels) else {
        return INVALID_ARGUMENT;
    };
    let output_width = width / step;
    let output_height = height / step;
    let Some(output_pixels) = output_width.checked_mul(output_height) else {
        return INVALID_ARGUMENT;
    };
    let Some(output_len) = checked_rgb_len(output_pixels) else {
        return INVALID_ARGUMENT;
    };
    let source = unsafe { slice::from_raw_parts(source, source_len) };
    let output = unsafe { slice::from_raw_parts_mut(output, output_len) };
    let count = (step * step) as u64;

    let render_row = |output_y: usize, row: &mut [u16]| {
        for output_x in 0..output_width {
            let mut sums = [0_u64; 3];
            let source_y = output_y * step;
            let source_x = output_x * step;
            for y in source_y..source_y + step {
                let row = (y * width + source_x) * 3;
                for x in 0..step {
                    let index = row + x * 3;
                    sums[0] += source[index] as u64;
                    sums[1] += source[index + 1] as u64;
                    sums[2] += source[index + 2] as u64;
                }
            }
            let index = output_x * 3;
            row[index] = round_ratio_ties_even(sums[0], count);
            row[index + 1] = round_ratio_ties_even(sums[1], count);
            row[index + 2] = round_ratio_ties_even(sums[2], count);
        }
    };
    if parallel::should_parallel(source_pixels) {
        parallel::run(|| {
            output
                .par_chunks_exact_mut(output_width * 3)
                .enumerate()
                .for_each(|(output_y, row)| render_row(output_y, row));
        });
    } else {
        for (output_y, row) in output.chunks_exact_mut(output_width * 3).enumerate() {
            render_row(output_y, row);
        }
    }
    OK
}

/// Apply three independent RGB16 lookup tables to interleaved pixels.
///
/// # Safety
///
/// The image pointers must each address `pixels * 3` words. `tables` must
/// address `table_entries * 3` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_rgb16_lut(
    source: *const u16,
    output: *mut u16,
    pixels: usize,
    tables: *const u16,
    table_entries: usize,
) -> i32 {
    if source.is_null() || output.is_null() || tables.is_null() {
        return INVALID_POINTER;
    }
    if table_entries == 0 || table_entries > 65_536 {
        return INVALID_ARGUMENT;
    }
    let Some(words) = checked_rgb_len(pixels) else {
        return INVALID_ARGUMENT;
    };
    let Some(table_words) = table_entries.checked_mul(3) else {
        return INVALID_ARGUMENT;
    };
    let source = unsafe { slice::from_raw_parts(source, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let tables = unsafe { slice::from_raw_parts(tables, table_words) };

    let apply = |(input, result): (&[u16], &mut [u16])| -> Result<(), ()> {
        let red = input[0] as usize;
        let green = input[1] as usize;
        let blue = input[2] as usize;
        if red >= table_entries || green >= table_entries || blue >= table_entries {
            return Err(());
        }
        result[0] = tables[red];
        result[1] = tables[table_entries + green];
        result[2] = tables[table_entries * 2 + blue];
        Ok(())
    };
    let result = if parallel::should_parallel(pixels) {
        parallel::run(|| {
            source
                .par_chunks_exact(3)
                .zip(output.par_chunks_exact_mut(3))
                .try_for_each(apply)
        })
    } else {
        source
            .chunks_exact(3)
            .zip(output.chunks_exact_mut(3))
            .try_for_each(apply)
    };
    if result.is_err() {
        CODE_OUT_OF_RANGE
    } else {
        OK
    }
}

/// Apply output lookup tables and optional tone-based RGB offsets.
///
/// # Safety
///
/// The image pointers must each address `pixels * 3` words. `tables` must
/// address `3 * 65_536` words. A non-null `grade_offsets` must have that size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_output_edit_rgb16(
    source: *const u16,
    output: *mut u16,
    pixels: usize,
    tables: *const u16,
    grade_offsets: *const i32,
) -> i32 {
    if source.is_null() || output.is_null() || tables.is_null() {
        return INVALID_POINTER;
    }
    let Some(words) = checked_rgb_len(pixels) else {
        return INVALID_ARGUMENT;
    };
    let source = unsafe { slice::from_raw_parts(source, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let tables = unsafe { slice::from_raw_parts(tables, 3 * 65_536) };
    let grades = if grade_offsets.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(grade_offsets, 3 * 65_536) })
    };

    let apply = |(input, result): (&[u16], &mut [u16])| {
        let mut values = [
            tables[input[0] as usize],
            tables[65_536 + input[1] as usize],
            tables[131_072 + input[2] as usize],
        ];
        if let Some(offsets) = grades {
            let luma = ((values[0] as u32 * 13_933
                + values[1] as u32 * 46_871
                + values[2] as u32 * 4_732
                + 32_768)
                >> 16) as usize;
            for channel in 0..3 {
                values[channel] =
                    (values[channel] as i32 + offsets[luma * 3 + channel]).clamp(0, 65_535) as u16;
            }
        }
        result.copy_from_slice(&values);
    };
    if parallel::should_parallel(pixels) {
        parallel::run(|| {
            source
                .par_chunks_exact(3)
                .zip(output.par_chunks_exact_mut(3))
                .for_each(apply);
        });
    } else {
        source
            .chunks_exact(3)
            .zip(output.chunks_exact_mut(3))
            .for_each(apply);
    }
    OK
}

/// Convert RGB16 display pixels to RGB8 with Nikon editor rounding.
///
/// # Safety
///
/// `source` and `output` must each address at least `words` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_rgb16_to_rgb8(
    source: *const u16,
    output: *mut u8,
    words: usize,
) -> i32 {
    if source.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    let source = unsafe { slice::from_raw_parts(source, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let convert = |(input, result): (&u16, &mut u8)| {
        *result = ((*input as u32 + 128) / 257) as u8;
    };
    if parallel::should_parallel(words / 3) {
        parallel::run(|| {
            source
                .par_iter()
                .zip(output.par_iter_mut())
                .for_each(convert)
        });
    } else {
        source.iter().zip(output.iter_mut()).for_each(convert);
    }
    OK
}

/// Scale scanner RGB16 values into the selected native exposure codes.
///
/// # Safety
///
/// `source` and `output` must each address `pixels * 3` words. `ratios` must
/// address three floating-point values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_scale_scan_codes(
    source: *const u16,
    output: *mut u16,
    pixels: usize,
    source_scale: f32,
    ratios: *const f32,
    native_max: u16,
) -> i32 {
    if source.is_null() || output.is_null() || ratios.is_null() {
        return INVALID_POINTER;
    }
    if !source_scale.is_finite() || source_scale <= 0.0 || native_max == 0 {
        return INVALID_ARGUMENT;
    }
    let Some(words) = checked_rgb_len(pixels) else {
        return INVALID_ARGUMENT;
    };
    let source = unsafe { slice::from_raw_parts(source, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let ratios = unsafe { slice::from_raw_parts(ratios, 3) };
    if ratios
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return INVALID_ARGUMENT;
    }
    let apply = |(input, result): (&[u16], &mut [u16])| {
        for channel in 0..3 {
            let mut value = input[channel] as f32 * source_scale;
            value *= ratios[channel];
            result[channel] = value.floor().clamp(0.0, native_max as f32) as u16;
        }
    };
    if parallel::should_parallel(pixels) {
        parallel::run(|| {
            source
                .par_chunks_exact(3)
                .zip(output.par_chunks_exact_mut(3))
                .for_each(apply);
        });
    } else {
        source
            .chunks_exact(3)
            .zip(output.chunks_exact_mut(3))
            .for_each(apply);
    }
    OK
}

/// Combine Nikon's intermediate and fixed output tables.
///
/// # Safety
///
/// `preoutput` must address `3 * 65_536` words. `fixed` must address 65,536
/// words. `output` must address `3 * (1 << input_bits)` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_finish_builder_tables(
    preoutput: *const u16,
    fixed: *const u16,
    output: *mut u16,
    input_bits: u8,
    output_bits: u8,
) -> i32 {
    if preoutput.is_null() || fixed.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    if !(1..=16).contains(&input_bits) || !(1..=16).contains(&output_bits) {
        return INVALID_ARGUMENT;
    }
    let entries = 1_usize << input_bits;
    let preoutput = unsafe { slice::from_raw_parts(preoutput, 3 * 65_536) };
    let fixed = unsafe { slice::from_raw_parts(fixed, 65_536) };
    let output = unsafe { slice::from_raw_parts_mut(output, 3 * entries) };
    let input_shift = 16 - input_bits as usize;
    let output_shift = 16 - output_bits as usize;

    let finish_channel = |(channel, result): (usize, &mut [u16])| {
        for (code, value) in result.iter_mut().enumerate() {
            let intermediate = preoutput[channel * 65_536 + (code << input_shift)] as usize;
            *value = fixed[intermediate] >> output_shift;
        }
    };
    if parallel::should_parallel(entries * 3) {
        parallel::run(|| {
            output
                .par_chunks_exact_mut(entries)
                .enumerate()
                .for_each(finish_channel);
        });
    } else {
        output
            .chunks_exact_mut(entries)
            .enumerate()
            .for_each(finish_channel);
    }
    OK
}

const HDR_TABLE_LEN: usize = 65_536;
const HDR_TABLE_MAX: f64 = 4.0;
const HDR_BLOCK: usize = 4;
const FS16_F64: f64 = 65_535.0;

#[inline]
fn lookup_hdr_table(table: &[f32], top_slope: f32, value: f64) -> f64 {
    if value <= 0.0 {
        return (table[0] as f64).max(0.0);
    }
    if value >= HDR_TABLE_MAX {
        let base = table[HDR_TABLE_LEN - 1] as f64;
        let out = base + (value - HDR_TABLE_MAX) * (top_slope as f64);
        return if out > 0.0 { out } else { 0.0 };
    }
    let pos = (value / HDR_TABLE_MAX) * ((HDR_TABLE_LEN - 1) as f64);
    let idx = pos as usize;
    let frac = pos - (idx as f64);
    let a = table[idx] as f64;
    let b = table[idx + 1] as f64;
    let out = a + (b - a) * frac;
    if out > 0.0 { out } else { 0.0 }
}

#[inline]
fn eval_hdr_pixel(
    input: &[u16],
    scale: f64,
    tables: Option<&[f32]>,
    top_slopes: Option<&[f32]>,
    grades: Option<&[i32]>,
) -> [f64; 3] {
    let mut values = [
        (input[0] as f64 / FS16_F64) * scale,
        (input[1] as f64 / FS16_F64) * scale,
        (input[2] as f64 / FS16_F64) * scale,
    ];
    if let (Some(tbl), Some(slopes)) = (tables, top_slopes) {
        for ch in 0..3 {
            let offset = ch * HDR_TABLE_LEN;
            values[ch] = lookup_hdr_table(&tbl[offset..offset + HDR_TABLE_LEN], slopes[ch], values[ch]);
        }
    }
    if let Some(offsets) = grades {
        let luma_f = values[0] * 0.2126 + values[1] * 0.7152 + values[2] * 0.0722;
        let luma = (luma_f.clamp(0.0, 1.0) * FS16_F64).round_ties_even() as usize;
        for ch in 0..3 {
            let shifted = values[ch] + (offsets[luma * 3 + ch] as f64) / FS16_F64;
            values[ch] = if shifted > 0.0 { shifted } else { 0.0 };
        }
    }
    values
}

/// Measure 4x4 block-averaged post-output peak samples for single-shoulder HDR
/// highlight recovery.
///
/// # Safety
///
/// `source` must address `height * width * 3` words. `scale` if non-null must
/// address `height * width` floats. `tables` if non-null must address
/// `3 * 65_536` floats and `top_slopes` 3 floats. `grade_offsets` if non-null
/// must address `3 * 65_536` ints. `output` must address `height * width`
/// floats (`f64`) and `count` must be non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_output_edit_hdr_samples_f32(
    source: *const u16,
    scale: *const f32,
    height: usize,
    width: usize,
    tables: *const f32,
    top_slopes: *const f32,
    grade_offsets: *const i32,
    output: *mut f64,
    count: *mut usize,
) -> i32 {
    if source.is_null() || output.is_null() || count.is_null() {
        return INVALID_POINTER;
    }
    let Some(pixels) = height.checked_mul(width) else {
        return INVALID_ARGUMENT;
    };
    let Some(words) = checked_rgb_len(pixels) else {
        return INVALID_ARGUMENT;
    };
    if pixels == 0 {
        unsafe { *count = 0 };
        return OK;
    }
    let source = unsafe { slice::from_raw_parts(source, words) };
    let scales = if scale.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(scale, pixels) })
    };
    let tables_opt = if tables.is_null() || top_slopes.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(tables, 3 * HDR_TABLE_LEN) })
    };
    let slopes_opt = if tables.is_null() || top_slopes.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(top_slopes, 3) })
    };
    let grades = if grade_offsets.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(grade_offsets, 3 * HDR_TABLE_LEN) })
    };

    let pixel_max = |idx: usize| -> f64 {
        let s = match scales {
            Some(sc) => sc[idx] as f64,
            None => 1.0,
        };
        let v = eval_hdr_pixel(&source[idx * 3..idx * 3 + 3], s, tables_opt, slopes_opt, grades);
        v[0].max(v[1]).max(v[2])
    };

    if height >= HDR_BLOCK && width >= HDR_BLOCK {
        let rows = height / HDR_BLOCK;
        let cols = width / HDR_BLOCK;
        let out_len = rows * cols;
        let out = unsafe { slice::from_raw_parts_mut(output, out_len) };
        let compute_row = |(br, row_out): (usize, &mut [f64])| {
            let r0 = br * HDR_BLOCK;
            for (bc, slot) in row_out.iter_mut().enumerate() {
                let c0 = bc * HDR_BLOCK;
                let mut row_sums = [0.0_f64; HDR_BLOCK];
                for (dr, row_sum) in row_sums.iter_mut().enumerate() {
                    let base = (r0 + dr) * width + c0;
                    let p0 = pixel_max(base);
                    let p1 = pixel_max(base + 1);
                    let p2 = pixel_max(base + 2);
                    let p3 = pixel_max(base + 3);
                    *row_sum = (p0 + p1) + (p2 + p3);
                }
                *slot = ((row_sums[0] + row_sums[1]) + (row_sums[2] + row_sums[3])) / 16.0;
            }
        };
        if parallel::should_parallel(pixels) {
            parallel::run(|| out.par_chunks_exact_mut(cols).enumerate().for_each(compute_row));
        } else {
            out.chunks_exact_mut(cols).enumerate().for_each(compute_row);
        }
        unsafe { *count = out_len };
    } else {
        let out = unsafe { slice::from_raw_parts_mut(output, pixels) };
        for (idx, slot) in out.iter_mut().enumerate() {
            *slot = pixel_max(idx);
        }
        unsafe { *count = pixels };
    }
    OK
}

/// Apply unclipped output tone tables + grading + ONE ratio-preserving
/// concave C1 Mobius shoulder at `knee` (`0.50..0.95`, default `0.90`).
///
/// # Safety
///
/// `source` and `output` must address `pixels * 3` words. `scale` if non-null
/// must address `pixels` floats. `tables` if non-null must address `3 * 65_536`
/// floats and `top_slopes` 3 floats. `grade_offsets` if non-null must address
/// `3 * 65_536` ints.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_output_edit_hdr_rgb16(
    source: *const u16,
    scale: *const f32,
    output: *mut u16,
    pixels: usize,
    tables: *const f32,
    top_slopes: *const f32,
    grade_offsets: *const i32,
    peak: f64,
    knee: f64,
) -> i32 {
    if source.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    let Some(words) = checked_rgb_len(pixels) else {
        return INVALID_ARGUMENT;
    };
    let source = unsafe { slice::from_raw_parts(source, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let scales = if scale.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(scale, pixels) })
    };
    let tables_opt = if tables.is_null() || top_slopes.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(tables, 3 * HDR_TABLE_LEN) })
    };
    let slopes_opt = if tables.is_null() || top_slopes.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(top_slopes, 3) })
    };
    let grades = if grade_offsets.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(grade_offsets, 3 * HDR_TABLE_LEN) })
    };

    let resolved_knee = crate::pixels::clamp_highlight_knee(knee);
    let shoulder_on = peak > 1.0 + 1e-9 && resolved_knee < 1.0 - 1e-9;

    let apply = |(idx, result): (usize, &mut [u16])| {
        let s = match scales {
            Some(sc) => sc[idx] as f64,
            None => 1.0,
        };
        let mut v = eval_hdr_pixel(&source[idx * 3..idx * 3 + 3], s, tables_opt, slopes_opt, grades);
        if shoulder_on {
            let m = v[0].max(v[1]).max(v[2]);
            if m > resolved_knee {
                let factor = crate::pixels::mobius_shoulder(m, resolved_knee, peak) / m;
                v[0] *= factor;
                v[1] *= factor;
                v[2] *= factor;
            }
        }
        for ch in 0..3 {
            let clamped = v[ch].clamp(0.0, 1.0);
            result[ch] = (clamped * FS16_F64).round_ties_even() as u16;
        }
    };
    if parallel::should_parallel(pixels) {
        parallel::run(|| output.par_chunks_exact_mut(3).enumerate().for_each(apply));
    } else {
        output.chunks_exact_mut(3).enumerate().for_each(apply);
    }
    OK
}

#[unsafe(no_mangle)]
pub extern "C" fn nkcolor_core_version() -> u32 {
    // 2: the banding table gained width segments (2026-11-21).
    2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratio_rounds_half_to_even() {
        assert_eq!(round_ratio_ties_even(1, 2), 0);
        assert_eq!(round_ratio_ties_even(3, 2), 2);
        assert_eq!(round_ratio_ties_even(5, 2), 2);
        assert_eq!(round_ratio_ties_even(7, 2), 4);
    }

    #[test]
    fn editor_curve_holds_ends_and_interpolates() {
        let points = [[0.0_f32, 0.0_f32], [0.5, 0.25], [1.0, 1.0]];
        let slopes = curve_slopes(&points);
        assert_eq!(evaluate_curve(-1.0, &points, &slopes), 0.0);
        assert_eq!(evaluate_curve(2.0, &points, &slopes), 1.0);
        assert_eq!(evaluate_curve(0.5, &points, &slopes), 0.25);
    }

    #[test]
    fn editor_curve_slopes_match_numpy() {
        let points = [[0.0, 0.0], [0.2, 0.08], [0.55, 0.7], [1.0, 1.0]];
        let bits: Vec<u32> = curve_slopes(&points)
            .iter()
            .map(|value| value.to_bits())
            .collect();
        assert_eq!(bits, [0x0, 0x3f1e0076, 0x3f7cc5bc, 0x3d394baf]);
        assert_eq!(
            evaluate_curve(0.36050996, &points, &curve_slopes(&points)).to_bits(),
            0x3eaebb67
        );
    }

    #[test]
    fn block_average_discards_incomplete_edges() {
        let source: Vec<u16> = (0..5 * 3 * 3).map(|value| value as u16).collect();
        let mut output = vec![0_u16; 6];
        let status =
            unsafe { nkcolor_block_average_rgb16(source.as_ptr(), output.as_mut_ptr(), 5, 3, 2) };
        assert_eq!(status, OK);
        assert_eq!(output, vec![9, 10, 11, 15, 16, 17]);
    }

    #[test]
    fn rgb_lut_keeps_channels_separate() {
        let source = [0_u16, 1, 2, 3, 2, 1];
        let tables = [10_u16, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33];
        let mut output = [0_u16; 6];
        let status = unsafe {
            nkcolor_rgb16_lut(source.as_ptr(), output.as_mut_ptr(), 2, tables.as_ptr(), 4)
        };
        assert_eq!(status, OK);
        assert_eq!(output, [10, 21, 32, 13, 22, 31]);
    }

    #[test]
    fn output_grading_uses_luma_and_clamps() {
        let source = [10_000_u16, 20_000, 30_000];
        let mut tables = vec![0_u16; 3 * 65_536];
        for channel in 0..3 {
            for code in 0..65_536 {
                tables[channel * 65_536 + code] = code as u16;
            }
        }
        let luma = ((10_000_u32 * 13_933 + 20_000_u32 * 46_871 + 30_000_u32 * 4_732 + 32_768) >> 16)
            as usize;
        let mut grades = vec![0_i32; 3 * 65_536];
        grades[luma * 3] = -20_000;
        grades[luma * 3 + 1] = 7;
        grades[luma * 3 + 2] = 50_000;
        let mut output = [0_u16; 3];
        let status = unsafe {
            nkcolor_output_edit_rgb16(
                source.as_ptr(),
                output.as_mut_ptr(),
                1,
                tables.as_ptr(),
                grades.as_ptr(),
            )
        };
        assert_eq!(status, OK);
        assert_eq!(output, [0, 20_007, 65_535]);
    }

    #[test]
    fn rgb16_to_rgb8_rounds_expected_boundaries() {
        let source = [0_u16, 128, 129, 65_407, 65_535];
        let mut output = [0_u8; 5];
        let status =
            unsafe { nkcolor_rgb16_to_rgb8(source.as_ptr(), output.as_mut_ptr(), source.len()) };
        assert_eq!(status, OK);
        assert_eq!(output, [0, 0, 1, 255, 255]);
    }

    #[test]
    fn scan_scaling_keeps_channels_and_clamps() {
        let source = [10_000_u16, 20_000, 30_000, 65_535, 65_535, 65_535];
        let ratios = [1.0_f32, 0.5, 2.0];
        let mut output = [0_u16; 6];
        let status = unsafe {
            nkcolor_scale_scan_codes(
                source.as_ptr(),
                output.as_mut_ptr(),
                2,
                16_383.0 / 65_535.0,
                ratios.as_ptr(),
                16_383,
            )
        };
        assert_eq!(status, OK);
        assert_eq!(output, [2_499, 2_499, 14_999, 16_383, 8_191, 16_383]);
    }

    #[test]
    fn builder_finish_samples_and_scales() {
        let mut preoutput = vec![0_u16; 3 * 65_536];
        for channel in 0..3 {
            for code in 0..65_536 {
                preoutput[channel * 65_536 + code] = code as u16;
            }
        }
        let fixed: Vec<u16> = (0..65_536).map(|value| (65_535 - value) as u16).collect();
        let mut output = vec![0_u16; 3 * 4];
        let status = unsafe {
            nkcolor_finish_builder_tables(
                preoutput.as_ptr(),
                fixed.as_ptr(),
                output.as_mut_ptr(),
                2,
                2,
            )
        };
        assert_eq!(status, OK);
        assert_eq!(&output[..4], &[3, 2, 1, 0]);
        assert_eq!(&output[4..8], &[3, 2, 1, 0]);
        assert_eq!(&output[8..], &[3, 2, 1, 0]);
    }
}
