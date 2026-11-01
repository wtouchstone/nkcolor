use rayon::prelude::*;
use std::slice;

use crate::parallel;

const HISTOGRAM_FRACTION: f64 = 0.0042;
const RATIO_LOW: f64 = 1.0 / 3.0;
const RATIO_HIGH: f64 = 3.0;
const REJECT_LIMIT: f64 = 0.9;
const OK: i32 = 0;
const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;

#[inline]
fn interpolate_characteristic(x: &[f64], y: &[f64], query: f64) -> f64 {
    let index = x.partition_point(|value| *value <= query);
    if index == 0 {
        return y[0];
    }
    if index >= 32 {
        return y[31];
    }
    let x0 = x[index - 1];
    let x1 = x[index];
    let y0 = y[index - 1];
    let y1 = y[index];
    if x1 == x0 {
        y0
    } else {
        y0 + (query - x0) * (y1 - y0) / (x1 - x0)
    }
}

fn histogram_range<I>(codes: I, total: usize) -> (f64, f64)
where
    I: IntoIterator<Item = u16>,
{
    let mut histogram = vec![0_u16; 65_536];
    for code in codes {
        histogram[code as usize] = histogram[code as usize].wrapping_add(1);
    }
    let threshold = (total as f64 * HISTOGRAM_FRACTION) as u64;
    let mut cumulative = 0_u64;
    let mut low = 65_536_usize;
    let mut high = 0_usize;
    for (code, count) in histogram.into_iter().enumerate() {
        cumulative += count as u64;
        if low == 65_536 && cumulative >= threshold {
            low = code;
        }
        if count != 0 {
            high = code;
        }
    }
    (low.min(65_535) as f64, high as f64)
}

fn analyze(
    source: &[u16],
    width: usize,
    rect: [usize; 4],
    exposure: [f64; 3],
    densities: [f64; 3],
    variant: u8,
) -> [f64; 12] {
    let [row0, column0, row1, column1] = rect;
    let selected_width = column1 - column0 + 1;
    let selected_height = row1 - row0 + 1;
    let total = selected_width * selected_height;
    let mut pixels = Vec::with_capacity(total);
    for row in row0..=row1 {
        let start = (row * width + column0) * 3;
        for pixel in source[start..start + selected_width * 3].chunks_exact(3) {
            pixels.push([pixel[0], pixel[1], pixel[2]]);
        }
    }

    let mut result = [0.0_f64; 12];
    for channel in 0..3 {
        let (low, high) = histogram_range(pixels.iter().map(|pixel| pixel[channel]), total);
        result[channel] = low;
        result[3 + channel] = high;
    }

    let (ratio_low, ratio_high, require_both, full_rectangle_threshold) = match variant {
        1 => (0.125, 8.0, true, true),
        _ => (RATIO_LOW, RATIO_HIGH, false, false),
    };
    let characteristic_balance = [
        10.0_f64.powf(densities[1] - densities[0]),
        10.0_f64.powf(densities[2] - densities[0]),
        10.0_f64.powf(densities[2] - densities[1]),
    ];
    let pairs = [(0_usize, 1_usize), (0, 2), (1, 2)];
    let valid: Vec<[bool; 3]> = pixels
        .iter()
        .map(|pixel| {
            let values = [
                pixel[0] as f64 * exposure[0],
                pixel[1] as f64 * exposure[1],
                pixel[2] as f64 * exposure[2],
            ];
            let ratios = [
                values[0] / (characteristic_balance[0] * values[1]),
                values[0] / (characteristic_balance[1] * values[2]),
                values[1] / (characteristic_balance[2] * values[2]),
            ];
            ratios.map(|ratio| ratio > ratio_low && ratio < ratio_high)
        })
        .collect();

    for (channel, (first, second)) in pairs.into_iter().enumerate() {
        let mut rejected = 0_usize;
        let accepted: Vec<u16> = pixels
            .iter()
            .zip(valid.iter())
            .filter_map(|(pixel, flags)| {
                let good = if require_both {
                    flags[first] && flags[second]
                } else {
                    flags[first] || flags[second]
                };
                if !good {
                    rejected += 1;
                }
                let keep = good || rejected as f64 > REJECT_LIMIT * total as f64;
                keep.then_some(pixel[channel])
            })
            .collect();
        let threshold_population = if full_rectangle_threshold {
            total
        } else {
            accepted.len()
        };
        let (low, high) = histogram_range(accepted.iter().copied(), threshold_population);
        result[6 + channel] = low;
        result[9 + channel] = high;
    }
    result
}

/// Analyze Nikon's inclusive meter rectangle and return its twelve code limits.
///
/// # Safety
///
/// `source` must address `width * height * 3` words. `rect` must address four
/// values. `exposure` and `densities` must address three values. `output` must
/// address twelve values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_analyze_prescan_rgb16(
    source: *const u16,
    width: usize,
    height: usize,
    rect: *const usize,
    exposure: *const f64,
    densities: *const f64,
    output: *mut f64,
) -> i32 {
    if source.is_null()
        || rect.is_null()
        || exposure.is_null()
        || densities.is_null()
        || output.is_null()
    {
        return INVALID_POINTER;
    }
    if width == 0 || height == 0 {
        return INVALID_ARGUMENT;
    }
    let rect = unsafe { slice::from_raw_parts(rect, 4) };
    if rect[0] > rect[2] || rect[1] > rect[3] || rect[2] >= height || rect[3] >= width {
        return INVALID_ARGUMENT;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return INVALID_ARGUMENT;
    };
    let Some(words) = pixels.checked_mul(3) else {
        return INVALID_ARGUMENT;
    };
    let source = unsafe { slice::from_raw_parts(source, words) };
    let exposure = unsafe { slice::from_raw_parts(exposure, 3) };
    let densities = unsafe { slice::from_raw_parts(densities, 3) };
    let output = unsafe { slice::from_raw_parts_mut(output, 12) };
    if exposure.iter().any(|value| !value.is_finite())
        || densities.iter().any(|value| !value.is_finite())
    {
        return INVALID_ARGUMENT;
    }
    output.copy_from_slice(&analyze(
        source,
        width,
        [rect[0], rect[1], rect[2], rect[3]],
        [exposure[0], exposure[1], exposure[2]],
        [densities[0], densities[1], densities[2]],
        0,
    ));
    OK
}

/// Analyze a Nikon meter rectangle with one measured scanner-family variant.
///
/// Variant zero is the LS-50/LS-5000 analyzer. Variant one is the LS-8000
/// analyzer. The pointer requirements match `nkcolor_analyze_prescan_rgb16`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_analyze_prescan_variant_rgb16(
    source: *const u16,
    width: usize,
    height: usize,
    rect: *const usize,
    exposure: *const f64,
    densities: *const f64,
    variant: u8,
    output: *mut f64,
) -> i32 {
    if variant > 1 {
        return INVALID_ARGUMENT;
    }
    if source.is_null()
        || rect.is_null()
        || exposure.is_null()
        || densities.is_null()
        || output.is_null()
    {
        return INVALID_POINTER;
    }
    if width == 0 || height == 0 {
        return INVALID_ARGUMENT;
    }
    let rect = unsafe { slice::from_raw_parts(rect, 4) };
    if rect[0] > rect[2] || rect[1] > rect[3] || rect[2] >= height || rect[3] >= width {
        return INVALID_ARGUMENT;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return INVALID_ARGUMENT;
    };
    let Some(words) = pixels.checked_mul(3) else {
        return INVALID_ARGUMENT;
    };
    let source = unsafe { slice::from_raw_parts(source, words) };
    let exposure = unsafe { slice::from_raw_parts(exposure, 3) };
    let densities = unsafe { slice::from_raw_parts(densities, 3) };
    let output = unsafe { slice::from_raw_parts_mut(output, 12) };
    if exposure.iter().any(|value| !value.is_finite())
        || densities.iter().any(|value| !value.is_finite())
    {
        return INVALID_ARGUMENT;
    }
    output.copy_from_slice(&analyze(
        source,
        width,
        [rect[0], rect[1], rect[2], rect[3]],
        [exposure[0], exposure[1], exposure[2]],
        [densities[0], densities[1], densities[2]],
        variant,
    ));
    OK
}

/// Build the three Nikon intermediate output tables.
///
/// # Safety
///
/// `scalars` must address `3 * 7` values. `control_x` and `control_y` must each
/// address `3 * 32` values. `output` must address `3 * 65_536` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_build_preoutput_tables(
    scalars: *const f64,
    control_x: *const f64,
    control_y: *const f64,
    output: *mut u16,
) -> i32 {
    if scalars.is_null() || control_x.is_null() || control_y.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    let scalars = unsafe { slice::from_raw_parts(scalars, 3 * 7) };
    let control_x = unsafe { slice::from_raw_parts(control_x, 3 * 32) };
    let control_y = unsafe { slice::from_raw_parts(control_y, 3 * 32) };
    let output = unsafe { slice::from_raw_parts_mut(output, 3 * 65_536) };
    if scalars.iter().any(|value| !value.is_finite())
        || control_x.iter().any(|value| !value.is_finite())
        || control_y.iter().any(|value| !value.is_finite())
    {
        return INVALID_ARGUMENT;
    }

    let build_channel = |(channel, table): (usize, &mut [u16])| {
        let values = &scalars[channel * 7..channel * 7 + 7];
        let top = values[0];
        let bottom = values[1];
        let contrast = values[2];
        let channel_end = values[3];
        let channel_mix = values[4];
        let density_at_top = values[5];
        let high_density = values[6];
        let slope = ((top - ((1.0 - channel_mix) * bottom + channel_end * channel_mix)) / contrast)
            .clamp(0.01, 4.0);
        let first =
            (65_535.0 * 10.0_f64.powf(-(density_at_top - high_density).abs())).trunc() as usize + 1;
        let first = first.min(65_536);
        let x = &control_x[channel * 32..channel * 32 + 32];
        let y = &control_y[channel * 32..channel * 32 + 32];
        table[..first].fill(65_535);
        for (code, result) in table.iter_mut().enumerate().skip(first) {
            let density = (65_535.0 / code as f64).log10() + high_density;
            let curve = interpolate_characteristic(x, y, density);
            let value = (65_535.0 * 10.0_f64.powf((top - curve) * (-1.0 / slope))).trunc();
            *result = value.clamp(0.0, 65_535.0) as u16;
        }
    };
    if parallel::threads() > 1 {
        parallel::run(|| {
            output
                .par_chunks_exact_mut(65_536)
                .enumerate()
                .for_each(build_channel);
        });
    } else {
        output
            .chunks_exact_mut(65_536)
            .enumerate()
            .for_each(build_channel);
    }
    OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_uses_the_low_fraction_and_last_occupied_code() {
        let mut values = vec![100_u16; 1_000];
        values[0] = 2;
        values[1] = 3;
        values[2] = 4;
        values[3] = 5;
        values[999] = 60_000;
        assert_eq!(histogram_range(values, 1_000), (5.0, 60_000.0));
    }

    #[test]
    fn analyzer_keeps_balanced_pixels() {
        let source = vec![1_000_u16, 1_000, 1_000, 2_000, 2_000, 2_000];
        let result = analyze(&source, 2, [0, 0, 0, 1], [1.0; 3], [0.0; 3], 0);
        assert_eq!(
            result,
            [
                0.0, 0.0, 0.0, 2_000.0, 2_000.0, 2_000.0, 0.0, 0.0, 0.0, 2_000.0, 2_000.0, 2_000.0
            ]
        );
    }

    #[test]
    fn characteristic_interpolation_holds_ends_and_duplicate_spans() {
        let mut x = [0.0_f64; 32];
        let mut y = [0.0_f64; 32];
        for index in 0..32 {
            x[index] = index as f64;
            y[index] = index as f64 * 2.0;
        }
        x[1] = 0.0;
        assert_eq!(interpolate_characteristic(&x, &y, -1.0), 0.0);
        assert_eq!(interpolate_characteristic(&x, &y, 0.0), 2.0);
        assert_eq!(interpolate_characteristic(&x, &y, 40.0), 62.0);
        assert_eq!(interpolate_characteristic(&x, &y, 2.5), 5.0);
    }
}
