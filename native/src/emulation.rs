use rayon::prelude::*;
use std::slice;

use crate::parallel;

const OK: i32 = 0;
const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;

const CODES: usize = 65_536;

fn density_histograms(source: &[u16], width: usize, rect: [usize; 4]) -> Vec<u32> {
    let [row0, column0, row1, column1] = rect;
    let row_words = width * 3;
    let selected_width = column1 - column0;
    let selected_pixels = selected_width * (row1 - row0);
    let count_row = |mut histogram: Vec<u32>, row: &[u16]| {
        let start = column0 * 3;
        for pixel in row[start..start + selected_width * 3].chunks_exact(3) {
            for channel in 0..3 {
                histogram[channel * CODES + pixel[channel] as usize] += 1;
            }
        }
        histogram
    };
    if parallel::should_parallel(selected_pixels) {
        parallel::run(|| {
            source
                .par_chunks_exact(row_words)
                .skip(row0)
                .take(row1 - row0)
                .fold(|| vec![0_u32; 3 * CODES], count_row)
                .reduce(
                    || vec![0_u32; 3 * CODES],
                    |mut combined, partial| {
                        combined
                            .iter_mut()
                            .zip(partial)
                            .for_each(|(total, count)| *total += count);
                        combined
                    },
                )
        })
    } else {
        source
            .chunks_exact(row_words)
            .skip(row0)
            .take(row1 - row0)
            .fold(vec![0_u32; 3 * CODES], count_row)
    }
}

fn density_percentile(
    histogram: &[u32],
    total: usize,
    channel: usize,
    percentile: f64,
    density_lut: &[f32],
    subtract: f64,
) -> f64 {
    let rank = (total.saturating_sub(1)) as f64 * percentile / 100.0;
    let lower_rank = rank.floor() as usize;
    let upper_rank = rank.ceil() as usize;
    let fraction = rank - lower_rank as f64;
    let mut seen = 0_usize;
    let mut lower = 0.0_f64;
    let mut upper = 0.0_f64;
    let mut found_lower = false;
    let channel_histogram = &histogram[channel * CODES..(channel + 1) * CODES];
    for code in (0..CODES).rev() {
        let next = seen + channel_histogram[code] as usize;
        if !found_lower && lower_rank < next {
            lower = density_lut[code] as f64 - subtract;
            found_lower = true;
        }
        if upper_rank < next {
            upper = density_lut[code] as f64 - subtract;
            break;
        }
        seen = next;
    }
    lower + (upper - lower) * fraction
}

#[inline]
fn interpolate(x: &[f64], y: &[f64], query: f64) -> f64 {
    let index = x.partition_point(|value| *value <= query);
    if index == 0 {
        return y[0];
    }
    if index >= x.len() {
        return y[y.len() - 1];
    }
    let x0 = x[index - 1];
    let x1 = x[index];
    let y0 = y[index - 1];
    y0 + (query - x0) * ((y[index] - y0) / (x1 - x0))
}

#[inline]
fn output_code(value: f64) -> u16 {
    (value.clamp(0.0, 1.0) * 65_535.0).round_ties_even() as u16
}

/// Apply the three placed emulation curves and return RGB16 pixels.
///
/// # Safety
///
/// `density` and `output` must address `pixels * 3` values. `low` and `high`
/// must address three values. `curve_x` and `curve_y` must each address
/// `3 * knots` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_emulation_curve_rgb16(
    density: *const f64,
    output: *mut u16,
    pixels: usize,
    low: *const f64,
    high: *const f64,
    curve_x: *const f64,
    curve_y: *const f64,
    knots: usize,
) -> i32 {
    if density.is_null()
        || output.is_null()
        || low.is_null()
        || high.is_null()
        || curve_x.is_null()
        || curve_y.is_null()
    {
        return INVALID_POINTER;
    }
    if knots < 2 {
        return INVALID_ARGUMENT;
    }
    let Some(words) = pixels.checked_mul(3) else {
        return INVALID_ARGUMENT;
    };
    let Some(curve_words) = knots.checked_mul(3) else {
        return INVALID_ARGUMENT;
    };
    let density = unsafe { slice::from_raw_parts(density, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let low = unsafe { slice::from_raw_parts(low, 3) };
    let high = unsafe { slice::from_raw_parts(high, 3) };
    let curve_x = unsafe { slice::from_raw_parts(curve_x, curve_words) };
    let curve_y = unsafe { slice::from_raw_parts(curve_y, curve_words) };
    if low.iter().chain(high).any(|value| !value.is_finite()) {
        return INVALID_ARGUMENT;
    }

    let apply = |(input, result): (&[f64], &mut [u16])| {
        for channel in 0..3 {
            let span = (high[channel] - low[channel]).max(1e-6);
            let normalized = (input[channel] - low[channel]) / span;
            let start = channel * knots;
            result[channel] = output_code(interpolate(
                &curve_x[start..start + knots],
                &curve_y[start..start + knots],
                normalized,
            ));
        }
    };
    if parallel::should_parallel(pixels) {
        parallel::run(|| {
            density
                .par_chunks_exact(3)
                .zip(output.par_chunks_exact_mut(3))
                .for_each(apply);
        });
    } else {
        density
            .chunks_exact(3)
            .zip(output.chunks_exact_mut(3))
            .for_each(apply);
    }
    OK
}

/// Run the normal pixels-only inversion with identity pre-calibration.
///
/// # Safety
///
/// `source` and `output` must address `width * height * 3` values.
/// `density_lut` must address 65,536 values. `curve_x` and `curve_y` must each
/// address `3 * knots` values. `analysis_rect` must address four values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_emulation_default_rgb16(
    source: *const u16,
    output: *mut u16,
    width: usize,
    height: usize,
    density_lut: *const f32,
    curve_x: *const f64,
    curve_y: *const f64,
    knots: usize,
    analysis_rect: *const usize,
    reference_percentile: f64,
    low_percentile: f64,
    high_percentile: f64,
    low_blend: f64,
    low_base: f64,
) -> i32 {
    if source.is_null()
        || output.is_null()
        || density_lut.is_null()
        || curve_x.is_null()
        || curve_y.is_null()
        || analysis_rect.is_null()
    {
        return INVALID_POINTER;
    }
    if width == 0 || height == 0 || knots < 2 {
        return INVALID_ARGUMENT;
    }
    let rect = unsafe { slice::from_raw_parts(analysis_rect, 4) };
    if rect[0] >= rect[2] || rect[1] >= rect[3] || rect[2] > height || rect[3] > width {
        return INVALID_ARGUMENT;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return INVALID_ARGUMENT;
    };
    let Some(words) = pixels.checked_mul(3) else {
        return INVALID_ARGUMENT;
    };
    let Some(curve_words) = knots.checked_mul(3) else {
        return INVALID_ARGUMENT;
    };
    let source = unsafe { slice::from_raw_parts(source, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let density_lut = unsafe { slice::from_raw_parts(density_lut, 65_536) };
    let curve_x = unsafe { slice::from_raw_parts(curve_x, curve_words) };
    let curve_y = unsafe { slice::from_raw_parts(curve_y, curve_words) };
    let full_rect = [0, 0, height, width];
    let analysis_rect = [rect[0], rect[1], rect[2], rect[3]];
    let full_histograms = density_histograms(source, width, full_rect);
    let analysis_histograms = density_histograms(source, width, analysis_rect);
    let full_pixels = width * height;
    let analysis_pixels =
        (analysis_rect[2] - analysis_rect[0]) * (analysis_rect[3] - analysis_rect[1]);
    let mut reference = [0.0_f64; 3];
    let mut low = [0.0_f64; 3];
    let mut high = [0.0_f64; 3];
    for channel in 0..3 {
        reference[channel] = density_percentile(
            &full_histograms,
            full_pixels,
            channel,
            reference_percentile,
            density_lut,
            0.0,
        );
        let measured_low = density_percentile(
            &full_histograms,
            full_pixels,
            channel,
            low_percentile,
            density_lut,
            reference[channel],
        );
        low[channel] = (1.0 - low_blend) * measured_low + low_blend * low_base;
        high[channel] = density_percentile(
            &analysis_histograms,
            analysis_pixels,
            channel,
            high_percentile,
            density_lut,
            reference[channel],
        );
    }

    let apply = |(input, result): (&[u16], &mut [u16])| {
        for channel in 0..3 {
            let density = density_lut[input[channel] as usize] as f64 - reference[channel];
            let span = (high[channel] - low[channel]).max(1e-6);
            let normalized = (density - low[channel]) / span;
            let start = channel * knots;
            result[channel] = output_code(interpolate(
                &curve_x[start..start + knots],
                &curve_y[start..start + knots],
                normalized,
            ));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_clamps_and_interpolates() {
        let x = [0.0, 0.5, 1.0];
        let y = [1.0, 0.25, 0.0];
        assert_eq!(interpolate(&x, &y, -1.0), 1.0);
        assert_eq!(interpolate(&x, &y, 0.25), 0.625);
        assert_eq!(interpolate(&x, &y, 2.0), 0.0);
    }

    #[test]
    fn output_rounds_half_to_even() {
        assert_eq!(output_code(0.5 / 65_535.0), 0);
        assert_eq!(output_code(1.5 / 65_535.0), 2);
    }
}
