//! C entry points for the roll analysis, the per-frame banding measurement
//! and the per-pixel steps before Nikon's tables (2026-11-03). `nkcolor.native_core` checks every array before it calls
//! these; the checks here only guard against a null pointer or a size that
//! cannot be right.

use std::slice;

use crate::banding;
use crate::precalibration::{self, Correction, Pixels, Rolloff};
use crate::roll;

const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;
const GREY_NO_PIXELS: i32 = 3;
const GREY_NO_RANGE: i32 = 4;
const GREY_TOO_FEW: i32 = 5;
const NO_SLOPES: i32 = 6;

/// Split one buffer of rows into frames by their row counts.
unsafe fn frames<'a>(values: *const f64, counts: &[usize], width: usize) -> Vec<&'a [f64]> {
    let mut out = Vec::with_capacity(counts.len());
    let mut start = 0usize;
    for count in counts {
        out.push(unsafe { slice::from_raw_parts(values.add(start), count * width) });
        start += count * width;
    }
    out
}

/// Measure the 36-line banding pattern of a stored scan.
///
/// # Safety
///
/// `pixels` addresses `height` rows of `row_stride` samples, each pixel
/// `pixel_stride` samples with red, green and blue first. `table` holds
/// 3 * bands * segments * 36 * 18 values and `counts` 3 * bands * segments
/// * 18, both zeroed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_banding_measure(
    pixels: *const u16,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    bands: usize,
    segments: usize,
    table: *mut f64,
    counts: *mut i64,
) -> i32 {
    if pixels.is_null() || table.is_null() || counts.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width <= 2 * banding::PERIOD || bands == 0 || segments == 0 || pixel_stride < 3 {
        return INVALID_ARGUMENT;
    }
    let scan = banding::Scan { pixels, height, width, row_stride, pixel_stride };
    let cells = bands * segments;
    let table = unsafe { slice::from_raw_parts_mut(table, 3 * cells * banding::PERIOD * banding::LEVELS) };
    let counts = unsafe { slice::from_raw_parts_mut(counts, 3 * cells * banding::LEVELS) };
    banding::measure(scan, bands, segments, table, counts);
    0
}

/// Correct the first three channels of a stored scan into `output`.
///
/// # Safety
///
/// As `nkcolor_banding_measure`; `output` addresses an image of the same
/// size with its own strides, and may be `pixels`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_banding_apply(
    pixels: *const u16,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    output: *mut u16,
    output_row_stride: usize,
    output_pixel_stride: usize,
    bands: usize,
    segments: usize,
    table: *const f64,
) -> i32 {
    if pixels.is_null() || output.is_null() || table.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width <= 2 * banding::PERIOD || bands == 0 || segments == 0 || pixel_stride < 3
        || output_pixel_stride < 3
    {
        return INVALID_ARGUMENT;
    }
    let scan = banding::Scan { pixels, height, width, row_stride, pixel_stride };
    let output = banding::Output {
        pixels: output,
        row_stride: output_row_stride,
        pixel_stride: output_pixel_stride,
    };
    let table = unsafe { slice::from_raw_parts(table, 3 * bands * segments * banding::PERIOD * banding::LEVELS) };
    banding::apply(scan, output, bands, segments, table);
    0
}

/// Each frame's red and blue shift, which frames are tungsten, and the cut.
///
/// # Safety
///
/// `densities` holds every frame's rows of 3 values one after another;
/// `counts` holds `frames` row counts; `shifts` addresses frames * 2 values
/// and `tungsten` frames values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_roll_light(
    densities: *const f64,
    counts: *const usize,
    frame_count: usize,
    shifts: *mut f64,
    tungsten: *mut u8,
    cut: *mut f64,
) -> i32 {
    if densities.is_null() || counts.is_null() || shifts.is_null() || tungsten.is_null() || cut.is_null() {
        return INVALID_POINTER;
    }
    let counts = unsafe { slice::from_raw_parts(counts, frame_count) };
    if frame_count == 0 || counts.contains(&0) {
        return INVALID_ARGUMENT;
    }
    let frames = unsafe { frames(densities, counts, 3) };
    let found = roll::channel_shifts(&frames);
    let warmth: Vec<f64> = found.iter().map(|s| s[0] - s[1]).collect();
    let (split, value) = roll::split_light(&warmth);
    let shifts = unsafe { slice::from_raw_parts_mut(shifts, frame_count * 2) };
    let tungsten = unsafe { slice::from_raw_parts_mut(tungsten, frame_count) };
    for index in 0..frame_count {
        shifts[index * 2] = found[index][0];
        shifts[index * 2 + 1] = found[index][1];
        tungsten[index] = u8::from(split[index]);
    }
    unsafe { *cut = value };
    0
}

/// How grey each rendered 16-bit pixel is.
///
/// # Safety
///
/// `rendered` addresses rows * 3 values and `weights` rows values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_roll_neutral_weights(rendered: *const u16, rows: usize, weights: *mut f64) -> i32 {
    if rendered.is_null() || weights.is_null() {
        return INVALID_POINTER;
    }
    let rendered = unsafe { slice::from_raw_parts(rendered, rows * 3) };
    let weights = unsafe { slice::from_raw_parts_mut(weights, rows) };
    roll::neutral_weights(rendered, weights);
    0
}

/// The roll's grey scale points.
///
/// # Safety
///
/// `densities` and `weights` hold every frame's rows (3 values) and weights
/// one after another; `counts` holds `frames` row counts. `points` addresses
/// 4 * 32 values (green, red, blue, share); `found` receives the number of
/// points and `used` the number of frames used.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_roll_grey_scale(
    densities: *const f64,
    weights: *const f64,
    counts: *const usize,
    frame_count: usize,
    points: *mut f64,
    found: *mut usize,
    used: *mut usize,
) -> i32 {
    if densities.is_null() || weights.is_null() || counts.is_null() || points.is_null() || found.is_null() || used.is_null() {
        return INVALID_POINTER;
    }
    let counts = unsafe { slice::from_raw_parts(counts, frame_count) };
    let rows = unsafe { frames(densities, counts, 3) };
    let weight_rows = unsafe { frames(weights, counts, 1) };
    match roll::grey_scale(&rows, &weight_rows) {
        Err(roll::GreyError::NoPixels) => GREY_NO_PIXELS,
        Err(roll::GreyError::NoRange) => GREY_NO_RANGE,
        Err(roll::GreyError::TooFew) => GREY_TOO_FEW,
        Ok(result) => {
            let points = unsafe { slice::from_raw_parts_mut(points, 4 * 32) };
            let n = result.green.len();
            for index in 0..n {
                points[index] = result.green[index];
                points[32 + index] = result.red[index];
                points[64 + index] = result.blue[index];
                points[96 + index] = result.share[index];
            }
            unsafe {
                *found = n;
                *used = result.frames;
            }
            0
        }
    }
}

/// A roll's ECN-2 slope factors from its grey scale (2026-11-12).
///
/// # Safety
///
/// `points` holds 4 * `count` values (green, red, blue, share); `master`
/// holds `curve_points` values and `templates` 3 * `curve_points`; `factors`
/// addresses 3 values. Returns `NO_SLOPES` when the grey scale gives none.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_roll_slope_factors(
    points: *const f64,
    count: usize,
    master: *const f64,
    templates: *const f64,
    curve_points: usize,
    factors: *mut f64,
) -> i32 {
    if points.is_null() || master.is_null() || templates.is_null() || factors.is_null() {
        return INVALID_POINTER;
    }
    if curve_points < 12 {
        return INVALID_ARGUMENT;
    }
    let points = unsafe { slice::from_raw_parts(points, 4 * count) };
    let master = unsafe { slice::from_raw_parts(master, curve_points) };
    let templates = unsafe { slice::from_raw_parts(templates, 3 * curve_points) };
    let (green, rest) = points.split_at(count);
    let (red, rest) = rest.split_at(count);
    let (blue, share) = rest.split_at(count);
    match roll::slope_factors(green, red, blue, share, master, templates) {
        None => NO_SLOPES,
        Some(found) => {
            unsafe { slice::from_raw_parts_mut(factors, 3).copy_from_slice(&found) };
            0
        }
    }
}

/// Put a scan at Nikon Scan's exposures: each channel times its factor.
///
/// # Safety
///
/// `pixels` addresses `height` rows of `row_stride` samples with red, green
/// and blue first in each pixel of `pixel_stride` samples; `factors` holds 3
/// values; `output` addresses height * width * 3 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_scale_exposures_rgb16(
    pixels: *const u16,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    factors: *const f64,
    output: *mut u16,
) -> i32 {
    if pixels.is_null() || factors.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width == 0 || pixel_stride < 3 {
        return INVALID_ARGUMENT;
    }
    let factors = unsafe { slice::from_raw_parts(factors, 3) };
    let output = unsafe { slice::from_raw_parts_mut(output, height * width * 3) };
    let source = Pixels { data: pixels, width, row_stride, pixel_stride };
    precalibration::scale_exposures(source, [factors[0], factors[1], factors[2]], output);
    0
}

/// The pre-calibration controls from their C arrays. `bounds` may be null;
/// `curve_counts` holds each channel's point count, 0 for no curve.
unsafe fn correction(
    bits: u32,
    reference: *const f32,
    span: *const f32,
    bounds: *const f32,
    matrix: *const f32,
    curve_points: *const f32,
    curve_counts: *const usize,
    rolloff: *const f64,
    rolloff_length: usize,
) -> Option<Correction> {
    if reference.is_null() || span.is_null() || matrix.is_null() || curve_counts.is_null() || !(1..=16).contains(&bits) {
        return None;
    }
    let reference = unsafe { slice::from_raw_parts(reference, 3) };
    let span = unsafe { slice::from_raw_parts(span, 3) };
    let matrix = unsafe { slice::from_raw_parts(matrix, 9) };
    let counts = unsafe { slice::from_raw_parts(curve_counts, 3) };
    let bounds = if bounds.is_null() {
        None
    } else {
        let b = unsafe { slice::from_raw_parts(bounds, 6) };
        Some([[b[0], b[1]], [b[2], b[3]], [b[4], b[5]]])
    };
    let rolloff = if rolloff.is_null() {
        None
    } else {
        let packed = unsafe { slice::from_raw_parts(rolloff, rolloff_length) };
        Some(Rolloff::from_packed(packed)?)
    };
    let mut start = 0usize;
    let mut curves: [Option<Vec<[f32; 2]>>; 3] = [None, None, None];
    for channel in 0..3 {
        let count = counts[channel];
        if count == 0 {
            continue;
        }
        if count < 2 || curve_points.is_null() {
            return None;
        }
        let values = unsafe { slice::from_raw_parts(curve_points.add(start * 2), count * 2) };
        curves[channel] = Some(values.chunks_exact(2).map(|p| [p[0], p[1]]).collect());
        start += count;
    }
    Some(Correction::new(
        bits,
        [reference[0], reference[1], reference[2]],
        [span[0], span[1], span[2]],
        bounds,
        [
            [matrix[0], matrix[1], matrix[2]],
            [matrix[3], matrix[4], matrix[5]],
            [matrix[6], matrix[7], matrix[8]],
        ],
        curves,
        rolloff,
    ))
}

/// `correct_linear` over contiguous float32 RGB values.
///
/// # Safety
///
/// `values` and `output` address pixels * 3 values; see `correction` for the
/// controls (reference, span: 3; bounds: 6 or null; matrix: 9).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_correct_linear_f32(
    values: *const f32,
    output: *mut f32,
    pixels: usize,
    bits: u32,
    reference: *const f32,
    span: *const f32,
    bounds: *const f32,
    matrix: *const f32,
    curve_points: *const f32,
    curve_counts: *const usize,
    rolloff: *const f64,
    rolloff_length: usize,
) -> i32 {
    if values.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    let Some(correction) = (unsafe { correction(bits, reference, span, bounds, matrix, curve_points, curve_counts, rolloff, rolloff_length) }) else {
        return INVALID_ARGUMENT;
    };
    let values = unsafe { slice::from_raw_parts(values, pixels * 3) };
    let output = unsafe { slice::from_raw_parts_mut(output, pixels * 3) };
    precalibration::correct_linear(&correction, values, output);
    0
}

/// `corrected_codes` with pre-calibration controls, contiguous RGB codes.
///
/// # Safety
///
/// `source` and `output` address pixels * 3 values; `exposure_ratio` holds 3.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_corrected_codes_rgb16(
    source: *const u16,
    output: *mut u16,
    pixels: usize,
    source_scale: f32,
    exposure_ratio: *const f32,
    native_max: u32,
    bits: u32,
    reference: *const f32,
    span: *const f32,
    bounds: *const f32,
    matrix: *const f32,
    curve_points: *const f32,
    curve_counts: *const usize,
    rolloff: *const f64,
    rolloff_length: usize,
) -> i32 {
    if source.is_null() || output.is_null() || exposure_ratio.is_null() {
        return INVALID_POINTER;
    }
    let Some(correction) = (unsafe { correction(bits, reference, span, bounds, matrix, curve_points, curve_counts, rolloff, rolloff_length) }) else {
        return INVALID_ARGUMENT;
    };
    let ratio = unsafe { slice::from_raw_parts(exposure_ratio, 3) };
    let source = unsafe { slice::from_raw_parts(source, pixels * 3) };
    let output = unsafe { slice::from_raw_parts_mut(output, pixels * 3) };
    precalibration::corrected_codes(&correction, source, output, source_scale, [ratio[0], ratio[1], ratio[2]], native_max);
    0
}

/// The 0.1 and 99.9 density percentiles of a meter image (see
/// `precalibration::meter_percentiles`).
///
/// # Safety
///
/// `linear` addresses height * width * 3 values; `rect` holds row0, column0,
/// row1, column1 (inclusive); `low` and `high` address 3 values each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_meter_percentiles_f32(
    linear: *const f32,
    height: usize,
    width: usize,
    rect: *const usize,
    float64: u8,
    low: *mut f64,
    high: *mut f64,
) -> i32 {
    if linear.is_null() || rect.is_null() || low.is_null() || high.is_null() {
        return INVALID_POINTER;
    }
    let r = unsafe { slice::from_raw_parts(rect, 4) };
    if r[0] > r[2] || r[1] > r[3] || r[2] >= height || r[3] >= width {
        return INVALID_ARGUMENT;
    }
    let linear = unsafe { slice::from_raw_parts(linear, height * width * 3) };
    let (found_low, found_high) =
        precalibration::meter_percentiles(linear, width, [r[0], r[1], r[2], r[3]], float64 != 0);
    unsafe {
        slice::from_raw_parts_mut(low, 3).copy_from_slice(&found_low);
        slice::from_raw_parts_mut(high, 3).copy_from_slice(&found_high);
    }
    0
}

/// How many pixels hold each 16-bit code, per channel, for the editor
/// histogram (`NikonEditSession.histograms`, 2026-11-12). `counts` holds
/// 3 * 65536 values: red codes 0-65535, then green, then blue. The density
/// of a pixel depends only on its code, so the caller bins 65536 densities
/// with these counts as weights and gets the counts of a histogram of every
/// pixel.
///
/// # Safety
///
/// `pixels` addresses `height` rows of `row_stride` samples, each pixel
/// `pixel_stride` samples apart with 3 channels; `counts` addresses 3 * 65536
/// values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_code_counts_rgb16(
    pixels: *const u16,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    counts: *mut u64,
) -> i32 {
    if pixels.is_null() || counts.is_null() {
        return INVALID_POINTER;
    }
    if pixel_stride < 3 || (height > 0 && row_stride < width * pixel_stride) {
        return INVALID_ARGUMENT;
    }
    let counts = unsafe { slice::from_raw_parts_mut(counts, 3 * 65536) };
    counts.fill(0);
    for row in 0..height {
        let line = unsafe { slice::from_raw_parts(pixels.add(row * row_stride), width * pixel_stride) };
        for pixel in line.chunks_exact(pixel_stride) {
            counts[pixel[0] as usize] += 1;
            counts[65536 + pixel[1] as usize] += 1;
            counts[2 * 65536 + pixel[2] as usize] += 1;
        }
    }
    0
}
