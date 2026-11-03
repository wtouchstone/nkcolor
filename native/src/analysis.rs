//! C entry points for the roll analysis and the per-frame banding measurement
//! (2026-11-03). `nkcolor.native_core` checks every array before it calls
//! these; the checks here only guard against a null pointer or a size that
//! cannot be right.

use std::slice;

use crate::banding;
use crate::roll;

const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;
const GREY_NO_PIXELS: i32 = 3;
const GREY_NO_RANGE: i32 = 4;
const GREY_TOO_FEW: i32 = 5;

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
/// 3 * bands * 36 * 18 values and `counts` 3 * bands * 18, both zeroed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_banding_measure(
    pixels: *const u16,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    bands: usize,
    table: *mut f64,
    counts: *mut i64,
) -> i32 {
    if pixels.is_null() || table.is_null() || counts.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width <= 2 * banding::PERIOD || bands == 0 || pixel_stride < 3 {
        return INVALID_ARGUMENT;
    }
    let scan = banding::Scan { pixels, height, width, row_stride, pixel_stride };
    let table = unsafe { slice::from_raw_parts_mut(table, 3 * bands * banding::PERIOD * banding::LEVELS) };
    let counts = unsafe { slice::from_raw_parts_mut(counts, 3 * bands * banding::LEVELS) };
    banding::measure(scan, bands, table, counts);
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
    table: *const f64,
) -> i32 {
    if pixels.is_null() || output.is_null() || table.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width <= 2 * banding::PERIOD || bands == 0 || pixel_stride < 3 || output_pixel_stride < 3 {
        return INVALID_ARGUMENT;
    }
    let scan = banding::Scan { pixels, height, width, row_stride, pixel_stride };
    let output = banding::Output {
        pixels: output,
        row_stride: output_row_stride,
        pixel_stride: output_pixel_stride,
    };
    let table = unsafe { slice::from_raw_parts(table, 3 * bands * banding::PERIOD * banding::LEVELS) };
    banding::apply(scan, output, bands, table);
    0
}

/// Whole-block means of a contiguous RGB picture for chart detection.
///
/// # Safety
///
/// `picture` addresses height * width * 3 values; `output` addresses
/// (height / block) * (width / block) * 3.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_roll_chart_image(
    picture: *const u16,
    height: usize,
    width: usize,
    block: usize,
    output: *mut u16,
) -> i32 {
    if picture.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    if block == 0 || height < block || width < block {
        return INVALID_ARGUMENT;
    }
    let picture = unsafe { slice::from_raw_parts(picture, height * width * 3) };
    let output = unsafe { slice::from_raw_parts_mut(output, (height / block) * (width / block) * 3) };
    roll::chart_image(picture, height, width, block, output);
    0
}

/// Look for a 24-patch color checker in a chart image.
///
/// # Safety
///
/// `image` addresses height * width * 3 values; `result` addresses
/// `nkcolor_roll_chart_values()` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_roll_chart_detect(
    image: *const u16,
    height: usize,
    width: usize,
    result: *mut f64,
) -> i32 {
    if image.is_null() || result.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width == 0 {
        return INVALID_ARGUMENT;
    }
    let image = unsafe { slice::from_raw_parts(image, height * width * 3) };
    let result = unsafe { slice::from_raw_parts_mut(result, roll::DETECTION_VALUES) };
    roll::detect(image, height, width, result);
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nkcolor_roll_chart_values() -> usize {
    roll::DETECTION_VALUES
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
