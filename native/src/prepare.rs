//! Capture preparation and roll analysis pixel steps (port step 5,
//! 2026-11-13).
//!
//! Each function gives the same values as its Python reference, bit for bit:
//!
//! - `density_bounds`: `nkcolor.density_bounds.measured_density_bounds` and
//!   `shared_relative_density_bounds`;
//! - `display_negative`: `nkcolor_webui.image_primitives.display_negative`;
//! - `film_base`: `nkcolor.nikon.roll_negative.find_film_base`;
//! - `roll_densities` and `neutral_mask`: the pixel steps of
//!   `nkcolor_webui.services.roll_analysis_service` and
//!   `nkcolor.roll_grey.nikon_neutral_mask`.
//!
//! NumPy's percentile of integer pixels is an order statistic and a linear
//! step between two of them. These functions count the codes of each channel
//! and read the order statistics from the counts, so they do not sort.
//! The tests in `nkcolor/tests/test_native_prepare.py` compare every value
//! with the Python references.

use std::slice;

const OK: i32 = 0;
const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;

/// Sample types of the pictures these steps read.
pub const DTYPE_U8: u32 = 1;
pub const DTYPE_U16: u32 = 2;
pub const DTYPE_F32: u32 = 3;

/// A strided view of an H by W picture with at least three channels.
#[derive(Clone, Copy)]
pub struct View<'a, T> {
    data: &'a [T],
    pub height: usize,
    pub width: usize,
    row_stride: usize,
    pixel_stride: usize,
}

impl<'a, T: Copy> View<'a, T> {
    /// # Safety
    ///
    /// `pointer` must address every sample of the view.
    pub unsafe fn new(
        pointer: *const T,
        height: usize,
        width: usize,
        row_stride: usize,
        pixel_stride: usize,
        channels: usize,
    ) -> Option<Self> {
        if pointer.is_null() {
            return None;
        }
        if height == 0 || width == 0 {
            return Some(Self { data: &[], height, width, row_stride, pixel_stride });
        }
        if pixel_stride < channels && width > 1 {
            return None;
        }
        let length = (height - 1)
            .checked_mul(row_stride)?
            .checked_add((width - 1).checked_mul(pixel_stride)?)?
            .checked_add(channels)?;
        let data = unsafe { slice::from_raw_parts(pointer, length) };
        Some(Self { data, height, width, row_stride, pixel_stride })
    }

    #[inline]
    pub fn at(&self, row: usize, column: usize, channel: usize) -> T {
        self.data[row * self.row_stride + column * self.pixel_stride + channel]
    }

    pub fn pixels(&self) -> usize {
        self.height * self.width
    }
}

// ---------------------------------------------------------------------------
// NumPy's percentile from code counts

/// The `index`-th smallest value of a channel, from its code counts.
fn order_statistic(counts: &[u64], index: u64) -> usize {
    let mut seen = 0u64;
    for (code, &count) in counts.iter().enumerate() {
        seen += count;
        if seen > index {
            return code;
        }
    }
    counts.len() - 1
}

/// NumPy's `_lerp`, which counts from the nearer end.
#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let difference = b - a;
    if t >= 0.5 { b - difference * (1.0 - t) } else { a + difference * t }
}

/// `np.percentile` (linear) of integer samples with `total` values, from
/// their code counts. `quantile` is NumPy's `q / 100` in float64. The two
/// order statistics are integers, so their difference is exact.
fn percentile_from_counts(counts: &[u64], total: u64, quantile: f64) -> f64 {
    let last = (total - 1) as f64;
    let virtual_index = last * quantile;
    if virtual_index >= last {
        return order_statistic(counts, total - 1) as f64;
    }
    let below = virtual_index.floor();
    let previous = below as u64;
    let gamma = virtual_index - below;
    let a = order_statistic(counts, previous) as f64;
    let b = order_statistic(counts, previous + 1) as f64;
    lerp(a, b, gamma)
}

/// Code counts of the first three channels: `levels` values per channel.
fn channel_counts<T: Copy + Into<u32>>(view: &View<T>, levels: usize) -> Vec<u64> {
    let mut counts = vec![0u64; 3 * levels];
    for row in 0..view.height {
        for column in 0..view.width {
            for channel in 0..3 {
                let code = view.at(row, column, channel).into() as usize;
                counts[channel * levels + code] += 1;
            }
        }
    }
    counts
}

// ---------------------------------------------------------------------------
// Density bounds

const DENSITY_LOW_PERCENTILE: f64 = 0.1;
const DENSITY_HIGH_PERCENTILE: f64 = 99.9;

/// `measured_density_bounds`: per channel, the density of the 99.9 and 0.1
/// percentile codes, as float32 (low, high) pairs.
fn measured_density_bounds(
    counts: &[u64],
    levels: usize,
    total: u64,
    source_max: f64,
    exposures: Option<[f64; 3]>,
) -> [[f32; 2]; 3] {
    let mut bounds = [[0.0f32; 2]; 3];
    for channel in 0..3 {
        let channel_counts = &counts[channel * levels..(channel + 1) * levels];
        let low_code = percentile_from_counts(channel_counts, total, DENSITY_LOW_PERCENTILE / 100.0);
        let high_code =
            percentile_from_counts(channel_counts, total, DENSITY_HIGH_PERCENTILE / 100.0);
        let low_code = low_code.max(1.0);
        let high_code = high_code.max(1.0);
        let exposure_density = match exposures {
            Some(values) => values[channel].max(1.0).log10(),
            None => 0.0,
        };
        let low = -(high_code / source_max).log10() + exposure_density;
        let high = -(low_code / source_max).log10() + exposure_density;
        let high = numpy_maximum(high, low + 1e-6);
        bounds[channel] = [low as f32, high as f32];
    }
    bounds
}

/// `np.maximum` of two float64 values (NaN propagates).
#[inline]
fn numpy_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || a >= b { a } else { b }
}

/// `np.minimum` of two float64 values (NaN propagates).
#[inline]
fn numpy_minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || a <= b { a } else { b }
}

/// Python's `max(a, b)`: the first value unless the second is larger.
#[inline]
fn python_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Density bounds of an H by W by C (C >= 3) picture of 8-bit or 16-bit
/// codes.
///
/// `absolute` receives `measured_density_bounds` (3 by 2 float32). When
/// `shared` is not null, it also receives `shared_relative_density_bounds`
/// (3 by 2 float32) and `reference_out` its float32 reference. `reference`
/// (3 float64 values, may be null) is that function's reference argument;
/// `exposures` (3 float64 values, may be null) the first function's.
///
/// # Safety
///
/// `pixels` must address the view; every other pointer its stated values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_density_bounds(
    pixels: *const u8,
    dtype: u32,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    source_max: f64,
    exposures: *const f64,
    reference: *const f64,
    absolute: *mut f32,
    shared: *mut f32,
    reference_out: *mut f32,
) -> i32 {
    if pixels.is_null() || absolute.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width == 0 || !source_max.is_finite() || source_max <= 0.0 {
        return INVALID_ARGUMENT;
    }
    let (counts, levels) = match dtype {
        DTYPE_U8 => {
            let Some(view) = (unsafe { View::new(pixels, height, width, row_stride, pixel_stride, 3) })
            else {
                return INVALID_ARGUMENT;
            };
            (channel_counts(&view, 256), 256)
        }
        DTYPE_U16 => {
            let Some(view) = (unsafe {
                View::new(pixels as *const u16, height, width, row_stride, pixel_stride, 3)
            }) else {
                return INVALID_ARGUMENT;
            };
            (channel_counts(&view, 65536), 65536)
        }
        _ => return INVALID_ARGUMENT,
    };
    let exposures = (!exposures.is_null()).then(|| {
        let values = unsafe { slice::from_raw_parts(exposures, 3) };
        [values[0], values[1], values[2]]
    });
    let total = (height * width) as u64;
    let bounds = measured_density_bounds(&counts, levels, total, source_max, exposures);
    let absolute = unsafe { slice::from_raw_parts_mut(absolute, 6) };
    for channel in 0..3 {
        absolute[2 * channel] = bounds[channel][0];
        absolute[2 * channel + 1] = bounds[channel][1];
    }
    if shared.is_null() {
        return OK;
    }
    if reference_out.is_null() {
        return INVALID_POINTER;
    }
    let reference_values: [f64; 3] = if reference.is_null() {
        [bounds[0][0] as f64, bounds[1][0] as f64, bounds[2][0] as f64]
    } else {
        let values = unsafe { slice::from_raw_parts(reference, 3) };
        if !values.iter().all(|value| value.is_finite()) {
            return INVALID_ARGUMENT;
        }
        [values[0], values[1], values[2]]
    };
    // np.min and np.max of the three relative values, in channel order.
    let mut low = bounds[0][0] as f64 - reference_values[0];
    let mut high = bounds[0][1] as f64 - reference_values[0];
    for channel in 1..3 {
        low = numpy_minimum(low, bounds[channel][0] as f64 - reference_values[channel]);
        high = numpy_maximum(high, bounds[channel][1] as f64 - reference_values[channel]);
    }
    let high = python_max(high, low + 1e-6);
    let shared = unsafe { slice::from_raw_parts_mut(shared, 6) };
    let reference_out = unsafe { slice::from_raw_parts_mut(reference_out, 3) };
    for channel in 0..3 {
        shared[2 * channel] = low as f32;
        shared[2 * channel + 1] = high as f32;
        reference_out[channel] = reference_values[channel] as f32;
    }
    OK
}

// ---------------------------------------------------------------------------
// Negative display stretch

/// One channel's float32 samples, for the stretch percentiles.
enum Measured {
    Counts(Vec<u64>, usize),
    Floats([Vec<f32>; 3]),
}

/// `np.percentile(values, (0.5, 99.5))` of float32 samples: NumPy turns the
/// pair of percentiles into float64 quantiles, so the step between the two
/// order statistics is float64. The difference of the two float32 values is
/// float32, as NumPy's `subtract(b, a)`.
fn stretch_percentile_counts(counts: &[u64], total: u64, quantile: f64) -> f64 {
    let last = (total - 1) as f64;
    let virtual_index = last * quantile;
    if virtual_index >= last {
        return order_statistic(counts, total - 1) as f32 as f64;
    }
    let below = virtual_index.floor();
    let previous = below as u64;
    let gamma = virtual_index - below;
    let a = order_statistic(counts, previous) as f32;
    let b = order_statistic(counts, previous + 1) as f32;
    lerp32(a, b, gamma)
}

#[inline]
fn lerp32(a: f32, b: f32, t: f64) -> f64 {
    let difference = (b - a) as f64;
    if t >= 0.5 { b as f64 - difference * (1.0 - t) } else { a as f64 + difference * t }
}

fn stretch_percentile_floats(values: &mut [f32], quantile: f64) -> f64 {
    let total = values.len();
    let last = (total - 1) as f64;
    let virtual_index = last * quantile;
    if virtual_index >= last {
        return values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    }
    let below = virtual_index.floor();
    let previous = below as usize;
    let gamma = virtual_index - below;
    let (_, a, rest) = values.select_nth_unstable_by(previous, f32::total_cmp);
    let a = *a;
    let b = rest.iter().copied().fold(f32::INFINITY, f32::min);
    lerp32(a, b, gamma)
}

unsafe fn measured_samples(
    pointer: *const u8,
    dtype: u32,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
) -> Option<Measured> {
    match dtype {
        DTYPE_U8 => {
            let view = unsafe { View::new(pointer, height, width, row_stride, pixel_stride, 3) }?;
            Some(Measured::Counts(channel_counts(&view, 256), 256))
        }
        DTYPE_U16 => {
            let view = unsafe {
                View::new(pointer as *const u16, height, width, row_stride, pixel_stride, 3)
            }?;
            Some(Measured::Counts(channel_counts(&view, 65536), 65536))
        }
        DTYPE_F32 => {
            let view = unsafe {
                View::new(pointer as *const f32, height, width, row_stride, pixel_stride, 3)
            }?;
            let mut values: [Vec<f32>; 3] = Default::default();
            for (channel, target) in values.iter_mut().enumerate() {
                target.reserve(view.pixels());
                for row in 0..height {
                    for column in 0..width {
                        target.push(view.at(row, column, channel));
                    }
                }
            }
            Some(Measured::Floats(values))
        }
        _ => None,
    }
}

/// `display_negative`: invert a raw negative for display, as 8-bit RGB.
///
/// The stretch limits are the 0.5 and 99.5 percentiles of each channel of
/// the measured pixels (`reference`, or the source when `reference` is
/// null). The NumPy 2.2 reference, which ships, divides in float64: the
/// source is float32 and the limits are NumPy float64 scalars, which NumPy 2
/// does not cast down. NumPy 1.24 divided in float32; the reference now
/// converts to float64 by name, so both give the NumPy 2.2 result.
///
/// # Safety
///
/// Each pointer must address its view; `output` `height * width * 3` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_display_negative(
    source: *const u8,
    dtype: u32,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    reference: *const u8,
    reference_dtype: u32,
    reference_height: usize,
    reference_width: usize,
    reference_row_stride: usize,
    reference_pixel_stride: usize,
    display_gamma: f64,
    output: *mut u8,
) -> i32 {
    if source.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    let measured = if reference.is_null() || reference_height * reference_width == 0 {
        unsafe { measured_samples(source, dtype, height, width, row_stride, pixel_stride) }
    } else {
        unsafe {
            measured_samples(
                reference,
                reference_dtype,
                reference_height,
                reference_width,
                reference_row_stride,
                reference_pixel_stride,
            )
        }
    };
    let Some(measured) = measured else {
        return INVALID_ARGUMENT;
    };
    let mut limits = [(0.0f64, 0.0f64); 3];
    match measured {
        Measured::Counts(counts, levels) => {
            let total: u64 = counts[..levels].iter().sum();
            if total == 0 {
                return INVALID_ARGUMENT;
            }
            for (channel, limit) in limits.iter_mut().enumerate() {
                let channel_counts = &counts[channel * levels..(channel + 1) * levels];
                *limit = (
                    stretch_percentile_counts(channel_counts, total, 0.5 / 100.0),
                    stretch_percentile_counts(channel_counts, total, 99.5 / 100.0),
                );
            }
        }
        Measured::Floats(mut values) => {
            if values[0].is_empty() {
                return INVALID_ARGUMENT;
            }
            for (channel, limit) in limits.iter_mut().enumerate() {
                let low = stretch_percentile_floats(&mut values[channel], 0.5 / 100.0);
                let high = stretch_percentile_floats(&mut values[channel], 99.5 / 100.0);
                *limit = (low, high);
            }
        }
    }
    let scale: [f64; 3] = std::array::from_fn(|channel| {
        let (low, high) = limits[channel];
        python_max(high - low, 1.0)
    });
    let gamma32 = (1.0f64 / 2.2) as f32;
    let display32 = display_gamma as f32;
    let apply_display = display_gamma != 1.0;
    let encode = |value: f32, channel: usize| -> u8 {
        let (low, _high) = limits[channel];
        let stretched = (value as f64 - low) / scale[channel];
        let clipped = stretched.max(0.0).min(1.0);
        let inverted = (1.0 - clipped) as f32;
        let mut encoded = inverted.powf(gamma32);
        if apply_display {
            encoded = encoded.powf(display32);
        }
        let clipped = encoded.max(0.0).min(1.0);
        (clipped * 255.0f32).round_ties_even() as u8
    };
    if height == 0 || width == 0 {
        return OK;
    }
    let output = unsafe { slice::from_raw_parts_mut(output, height * width * 3) };
    macro_rules! fill {
        ($view:expr) => {{
            let view = $view;
            for row in 0..height {
                for column in 0..width {
                    let base = (row * width + column) * 3;
                    for channel in 0..3 {
                        output[base + channel] = encode(view.at(row, column, channel) as f32, channel);
                    }
                }
            }
        }};
    }
    match dtype {
        DTYPE_U8 => {
            let Some(view) = (unsafe { View::new(source, height, width, row_stride, pixel_stride, 3) })
            else {
                return INVALID_ARGUMENT;
            };
            fill!(view)
        }
        DTYPE_U16 => {
            let Some(view) = (unsafe {
                View::new(source as *const u16, height, width, row_stride, pixel_stride, 3)
            }) else {
                return INVALID_ARGUMENT;
            };
            fill!(view)
        }
        DTYPE_F32 => {
            let Some(view) = (unsafe {
                View::new(source as *const f32, height, width, row_stride, pixel_stride, 3)
            }) else {
                return INVALID_ARGUMENT;
            };
            fill!(view)
        }
        _ => return INVALID_ARGUMENT,
    }
    OK
}

// ---------------------------------------------------------------------------
// Film base

const SATURATED_LIMIT: f64 = 0.99;
const CLIP_RAIL: f64 = 0.985;
const CLIP_FRACTION_LIMIT: f64 = 0.02;
const BASE_PERCENTILE: f64 = 99.5;

/// Film base reading results: `status` 0 is "ok".
pub const FILM_BASE_OK: i32 = 0;
pub const FILM_BASE_TOO_SMALL: i32 = 1;
pub const FILM_BASE_ON_RAIL: i32 = 2;
#[allow(dead_code)]
pub const FILM_BASE_WALL: i32 = 3;
#[allow(dead_code)]
pub const FILM_BASE_SPREAD: i32 = 4;

pub struct FilmBase {
    pub value: [f64; 3],
    pub clipped: [f64; 3],
    pub on_wall: f64,
    pub spread: f64,
    pub status: i32,
}

fn histogram_percentile_u16(hist: &[u64; 65536], total: u64, percentile: f64, divisor: f64) -> f64 {
    let position = (percentile / 100.0) * (total - 1) as f64;
    let low_index = position.floor() as u64;
    let high_index = position.ceil() as u64;
    let fraction = position - low_index as f64;
    let mut cumulative = 0u64;
    let mut low_code = 0usize;
    let mut high_code = 0usize;
    let mut found_low = false;
    for (code, &count) in hist.iter().enumerate() {
        if count == 0 {
            continue;
        }
        cumulative += count;
        if !found_low && cumulative > low_index {
            low_code = code;
            found_low = true;
        }
        if cumulative > high_index {
            high_code = code;
            break;
        }
    }
    let a = low_code as f64 / divisor;
    let b = high_code as f64 / divisor;
    let difference = b - a;
    if difference >= 0.0 {
        a + difference * fraction
    } else {
        a + difference * fraction
    }
}

/// Direct per-channel `find_film_base` of a 16-bit image read as `code / divisor`.
///
/// Single sequential pass into three 65,536-bin histograms: drops saturated
/// pixels (`>= 0.99`) and computes the exact 99.5th percentile per channel,
/// matching `np.percentile(unsat, 99.5)` bit for bit.
pub fn find_film_base(view: &View<u16>, divisor: f64) -> FilmBase {
    let (h, w) = (view.height, view.width);
    let total = (h as u64) * (w as u64);
    if total == 0 {
        return FilmBase {
            value: [1.0; 3],
            clipped: [1.0; 3],
            on_wall: 0.0,
            spread: 0.0,
            status: FILM_BASE_TOO_SMALL,
        };
    }
    let mut hists = vec![[0u64; 65536]; 3];
    let mut unsat_counts = [0u64; 3];
    for row in 0..h {
        for column in 0..w {
            for channel in 0..3 {
                let code = view.at(row, column, channel);
                if (code as f64 / divisor) < SATURATED_LIMIT {
                    hists[channel][code as usize] += 1;
                    unsat_counts[channel] += 1;
                }
            }
        }
    }
    let mut base = [0.0f64; 3];
    let mut clipped = [0.0f64; 3];
    let mut any_clipped = false;
    for channel in 0..3 {
        let unsat = unsat_counts[channel];
        let sat_frac = (total - unsat) as f64 / total as f64;
        if unsat == 0 {
            base[channel] = 1.0;
            clipped[channel] = 1.0;
            any_clipped = true;
        } else {
            let value = histogram_percentile_u16(&hists[channel], unsat, BASE_PERCENTILE, divisor);
            base[channel] = value;
            if value >= CLIP_RAIL || sat_frac > CLIP_FRACTION_LIMIT {
                clipped[channel] = 1.0;
                any_clipped = true;
            }
        }
    }
    let status = if any_clipped { FILM_BASE_ON_RAIL } else { FILM_BASE_OK };
    FilmBase { value: base, clipped, on_wall: 0.0, spread: 0.0, status }
}

/// `find_film_base` of an H by W by C (C >= 3) 16-bit scan read as
/// `code / divisor`. `results` receives the base (3 values), the clipped
/// shares (3), the share on the rail and the largest spread; `status` the
/// reading's state (`FILM_BASE_*`).
///
/// # Safety
///
/// `pixels` must address the view; `results` 8 values; `status` one value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_film_base_rgb16(
    pixels: *const u16,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    divisor: f64,
    results: *mut f64,
    status: *mut i32,
) -> i32 {
    if pixels.is_null() || results.is_null() || status.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width == 0 || !(divisor > 0.0) {
        return INVALID_ARGUMENT;
    }
    let Some(view) = (unsafe { View::new(pixels, height, width, row_stride, pixel_stride, 3) }) else {
        return INVALID_ARGUMENT;
    };
    let reading = find_film_base(&view, divisor);
    let results = unsafe { slice::from_raw_parts_mut(results, 8) };
    results[..3].copy_from_slice(&reading.value);
    results[3..6].copy_from_slice(&reading.clipped);
    results[6] = reading.on_wall;
    results[7] = reading.spread;
    unsafe { *status = reading.status };
    OK
}

// ---------------------------------------------------------------------------
// Film Dmax (maximum macroscopic negative density inside picture area)

pub struct FilmDmax {
    pub value: [f64; 3],
    pub status: i32,
}

fn morph_close_u16(src: &[u16], h: usize, w: usize, rad: usize) -> Vec<u16> {
    let n = h * w;
    let mut tmp = vec![0u16; n];
    let mut dil = vec![0u16; n];
    let mut out = vec![0u16; n];

    // Separable dilate (max).
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let dst = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w {
            let a = x.saturating_sub(rad);
            let b = (x + rad).min(w - 1);
            let mut m = 0u16;
            for &v in &row[a..=b] {
                if v > m {
                    m = v;
                }
            }
            dst[x] = m;
        }
    }
    for y in 0..h {
        let a = y.saturating_sub(rad);
        let b = (y + rad).min(h - 1);
        for x in 0..w {
            let mut m = 0u16;
            for k in a..=b {
                let v = tmp[k * w + x];
                if v > m {
                    m = v;
                }
            }
            dil[y * w + x] = m;
        }
    }

    // Separable erode (min).
    for y in 0..h {
        let row = &dil[y * w..(y + 1) * w];
        let dst = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w {
            let a = x.saturating_sub(rad);
            let b = (x + rad).min(w - 1);
            let mut m = u16::MAX;
            for &v in &row[a..=b] {
                if v < m {
                    m = v;
                }
            }
            dst[x] = m;
        }
    }
    for y in 0..h {
        let a = y.saturating_sub(rad);
        let b = (y + rad).min(h - 1);
        for x in 0..w {
            let mut m = u16::MAX;
            for k in a..=b {
                let v = tmp[k * w + x];
                if v < m {
                    m = v;
                }
            }
            out[y * w + x] = m;
        }
    }

    out
}

/// Measure per-channel Dmax linear transmittance of a 16-bit negative scan.
///
/// Restricts to the picture interior (`10%..90%` rows, `8%..92%` cols), runs
/// morphological closing (equivalent to density opening) to erase opaque dust
/// and hairs, and takes the 0.1th percentile of nonzero closed codes (the
/// 99.9th percentile in optical density).
pub fn find_film_dmax(view: &View<u16>, divisor: f64) -> FilmDmax {
    let (h, w) = (view.height, view.width);
    let r0 = (0.10 * h as f64).floor() as usize;
    let r1 = (0.90 * h as f64).ceil() as usize;
    let c0 = (0.08 * w as f64).floor() as usize;
    let c1 = (0.92 * w as f64).ceil() as usize;
    if r1 <= r0 || c1 <= c0 || (r1 - r0) < 9 || (c1 - c0) < 9 {
        return FilmDmax {
            value: [1.0; 3],
            status: FILM_BASE_TOO_SMALL,
        };
    }
    let ph = r1 - r0;
    let pw = c1 - c0;
    let rad = if ph.max(pw) < 600 { 1 } else { 2 };
    let mut plane = vec![0u16; ph * pw];
    let mut value = [0.0f64; 3];
    for channel in 0..3 {
        for ly in 0..ph {
            let dst = &mut plane[ly * pw..(ly + 1) * pw];
            for lx in 0..pw {
                dst[lx] = view.at(r0 + ly, c0 + lx, channel);
            }
        }
        let closed = morph_close_u16(&plane, ph, pw, rad);
        let mut hist = vec![0u64; 65536];
        let mut nonzero = 0u64;
        for &code in &closed {
            if code >= 1 {
                hist[code as usize] += 1;
                nonzero += 1;
            }
        }
        if nonzero == 0 {
            value[channel] = 1.0 / divisor;
        } else {
            let hist_arr: &[u64; 65536] = hist.as_slice().try_into().unwrap();
            value[channel] = histogram_percentile_u16(hist_arr, nonzero, 0.1, divisor);
        }
    }
    FilmDmax {
        value,
        status: FILM_BASE_OK,
    }
}

/// `find_film_dmax` of an H by W by C (C >= 3) 16-bit scan read as
/// `code / divisor`. `results` receives 3 linear transmittance values; `status`
/// receives `FILM_BASE_*`.
///
/// # Safety
///
/// `pixels` must address the view; `results` 3 values; `status` one value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_film_dmax_rgb16(
    pixels: *const u16,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    divisor: f64,
    results: *mut f64,
    status: *mut i32,
) -> i32 {
    if pixels.is_null() || results.is_null() || status.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width == 0 || !(divisor > 0.0) {
        return INVALID_ARGUMENT;
    }
    let Some(view) = (unsafe { View::new(pixels, height, width, row_stride, pixel_stride, 3) }) else {
        return INVALID_ARGUMENT;
    };
    let reading = find_film_dmax(&view, divisor);
    let results = unsafe { slice::from_raw_parts_mut(results, 3) };
    results.copy_from_slice(&reading.value);
    unsafe { *status = reading.status };
    OK
}

// ---------------------------------------------------------------------------
// Roll analysis pixel rows

const FS16: f64 = 65535.0;
/// `roll_grey.LOW_CODE` and `HIGH_CODE`.
const LOW_CODE: f64 = 0.002 * FS16;
const HIGH_CODE: f64 = 0.98 * FS16;

/// `roll_analysis_service.readable` and the densities of the readable rows.
///
/// `rows` holds `count` RGB rows of 16-bit codes, `row_stride` samples
/// apart. `keep` receives one byte per row (1 when readable). `density`
/// receives the readable rows, in order: `-log10(code / 65535) - subtract`,
/// or `(-log10(code / 65535) + log10(exposure)) - subtract` when
/// `exposures` is not null (`population_path`). `kept` receives the number
/// of readable rows. `density` may be null to get only the mask.
///
/// # Safety
///
/// `rows` must address the rows; `keep` `count` bytes; `density` `3 *
/// count` values; `subtract` and `exposures` 3 values each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_roll_densities(
    rows: *const u16,
    count: usize,
    row_stride: usize,
    exposures: *const f64,
    subtract: *const f64,
    keep: *mut u8,
    density: *mut f64,
    kept: *mut usize,
) -> i32 {
    if rows.is_null() || keep.is_null() || kept.is_null() {
        return INVALID_POINTER;
    }
    if count > 0 && row_stride < 3 {
        return INVALID_ARGUMENT;
    }
    let Some(view) = (unsafe { View::new(rows, count, 1, row_stride, 3, 3) }) else {
        return INVALID_ARGUMENT;
    };
    let keep = unsafe { slice::from_raw_parts_mut(keep, count) };
    let mut readable = 0usize;
    for (index, flag) in keep.iter_mut().enumerate() {
        let ok = (0..3).all(|channel| {
            let value = view.at(index, 0, channel) as f64;
            value > LOW_CODE && value < HIGH_CODE
        });
        *flag = ok as u8;
        readable += ok as usize;
    }
    unsafe { *kept = readable };
    if density.is_null() {
        return OK;
    }
    if subtract.is_null() {
        return INVALID_POINTER;
    }
    let subtract = unsafe { slice::from_raw_parts(subtract, 3) };
    let offset: Option<[f64; 3]> = (!exposures.is_null()).then(|| {
        let values = unsafe { slice::from_raw_parts(exposures, 3) };
        std::array::from_fn(|channel| values[channel].log10())
    });
    let density = unsafe { slice::from_raw_parts_mut(density, 3 * readable) };
    let mut out = 0usize;
    for (index, &flag) in keep.iter().enumerate() {
        if flag == 0 {
            continue;
        }
        for channel in 0..3 {
            let value = -(view.at(index, 0, channel) as f64 / FS16).log10();
            let value = match offset {
                Some(add) => value + add[channel],
                None => value,
            };
            density[3 * out + channel] = value - subtract[channel];
        }
        out += 1;
    }
    OK
}

/// `roll_grey.nikon_neutral_mask`: Nikon Scan's neutral gate, one pass.
///
/// `rows` holds `count` RGB rows of 16-bit codes, `row_stride` samples
/// apart, in raster order. `settings` holds the three exposures, the three
/// characteristic densities, the ratio limits (low, high) and the reject
/// limit (9 values). `masks` receives three bytes per row: the gate of each
/// channel pair (red-green, red-blue, green-blue), as `_balanced_mask`.
///
/// # Safety
///
/// `rows` must address the rows; `settings` 9 values; `masks` `3 * count`
/// bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_neutral_mask(
    rows: *const u16,
    count: usize,
    row_stride: usize,
    settings: *const f64,
    require_both: u8,
    masks: *mut u8,
) -> i32 {
    if rows.is_null() || settings.is_null() || masks.is_null() {
        return INVALID_POINTER;
    }
    if count > 0 && row_stride < 3 {
        return INVALID_ARGUMENT;
    }
    let Some(view) = (unsafe { View::new(rows, count, 1, row_stride, 3, 3) }) else {
        return INVALID_ARGUMENT;
    };
    let settings = unsafe { slice::from_raw_parts(settings, 9) };
    let exposure = [settings[0], settings[1], settings[2]];
    let density = [settings[3], settings[4], settings[5]];
    let (ratio_low, ratio_high, reject_limit) = (settings[6], settings[7], settings[8]);
    let balance = [
        10.0f64.powf(density[1] - density[0]),
        10.0f64.powf(density[2] - density[0]),
        10.0f64.powf(density[2] - density[1]),
    ];
    let limit = reject_limit * count as f64;
    let masks = unsafe { slice::from_raw_parts_mut(masks, 3 * count) };
    let mut bad = [0i64; 3];
    for index in 0..count {
        let values: [f64; 3] =
            std::array::from_fn(|channel| view.at(index, 0, channel) as f64 * exposure[channel]);
        let ratios = [
            values[0] / (balance[0] * values[1]),
            values[0] / (balance[1] * values[2]),
            values[1] / (balance[2] * values[2]),
        ];
        let valid: [bool; 3] =
            std::array::from_fn(|pair| ratios[pair] > ratio_low && ratios[pair] < ratio_high);
        for (pair, (first, second)) in [(0usize, 1usize), (0, 2), (1, 2)].into_iter().enumerate() {
            let good = if require_both != 0 {
                valid[first] && valid[second]
            } else {
                valid[first] || valid[second]
            };
            bad[pair] += (!good) as i64;
            masks[3 * index + pair] = (good || bad[pair] as f64 > limit) as u8;
        }
    }
    OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npy;

    #[test]
    fn percentile_from_counts_matches_the_sorted_values() {
        let values: Vec<u16> = vec![5, 1, 9, 9, 3, 7, 1, 2];
        let mut counts = vec![0u64; 16];
        for &value in &values {
            counts[value as usize] += 1;
        }
        let mut sorted: Vec<f64> = values.iter().map(|&v| v as f64).collect();
        for q in [0.0, 0.1, 25.0, 50.0, 99.9, 100.0] {
            let expected = npy::percentile(&mut sorted.clone(), q);
            let actual = percentile_from_counts(&counts, values.len() as u64, q / 100.0);
            assert_eq!(actual, expected, "q = {q}");
        }
        sorted.clear();
    }

    #[test]
    fn find_film_dmax_ignores_black_border_and_opaque_dust() {
        let h = 100usize;
        let w = 100usize;
        let mut pixels = vec![12_000u16; h * w * 3];
        // Black holder border outside the interior crop.
        for y in 0..h {
            for x in 0..w {
                if y < 8 || y >= 92 || x < 6 || x >= 94 {
                    let p = (y * w + x) * 3;
                    pixels[p] = 10;
                    pixels[p + 1] = 10;
                    pixels[p + 2] = 10;
                }
            }
        }
        // Small opaque dust specks (1-2 px) inside the picture interior.
        for &(dy, dx) in &[(40, 40), (55, 60), (70, 30)] {
            for y in dy..=dy + 1 {
                for x in dx..=dx + 1 {
                    let p = (y * w + x) * 3;
                    pixels[p] = 50;
                    pixels[p + 1] = 50;
                    pixels[p + 2] = 50;
                }
            }
        }
        let view = unsafe { View::new(pixels.as_ptr(), h, w, w * 3, 3, 3) }.unwrap();
        let reading = find_film_dmax(&view, 65535.0);
        assert_eq!(reading.status, FILM_BASE_OK);
        for c in 0..3 {
            let expected = 12_000.0 / 65535.0;
            assert!(
                (reading.value[c] - expected).abs() < 1e-6,
                "ch {c}: got {}, expected {expected}",
                reading.value[c]
            );
        }
    }
}
