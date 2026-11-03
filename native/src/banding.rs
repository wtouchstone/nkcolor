//! Multi-line banding measured from one scan's own pixels: the Rust port of
//! `nkcolor.banding_frame` (2026-11-03). Each step follows the Python
//! reference operation by operation, in the same precision, so the table and
//! the corrected pixels are the same as the reference with NumPy 2.

use crate::npy;
use crate::parallel;
use rayon::prelude::*;

pub const PERIOD: usize = 36;
pub const LEVELS: usize = 18;
const HALF: usize = PERIOD / 2;
const ROW_STEP: usize = 2;
const LEAST: i64 = 200;
const LOW: u16 = 150;
const HIGH: u16 = 64000;
const STRIPE_LIMIT: f32 = 0.3;
const SLOPE_LIMIT: f32 = 0.03;

/// A view of the first three channels of a stored scan, strides in samples.
#[derive(Clone, Copy)]
pub struct Scan {
    pub pixels: *const u16,
    pub height: usize,
    pub width: usize,
    pub row_stride: usize,
    pub pixel_stride: usize,
}

unsafe impl Send for Scan {}
unsafe impl Sync for Scan {}

impl Scan {
    #[inline]
    fn get(&self, row: usize, column: usize, channel: usize) -> u16 {
        unsafe {
            *self
                .pixels
                .add(row * self.row_stride + column * self.pixel_stride + channel)
        }
    }
}

#[derive(Clone, Copy)]
pub struct Output {
    pub pixels: *mut u16,
    pub row_stride: usize,
    pub pixel_stride: usize,
}

unsafe impl Send for Output {}
unsafe impl Sync for Output {}

impl Output {
    #[inline]
    fn set(&self, row: usize, column: usize, channel: usize, value: u16) {
        unsafe {
            *self
                .pixels
                .add(row * self.row_stride + column * self.pixel_stride + channel) = value;
        }
    }
}

/// The half-stop level edges, natural log of raw counts 128 to 65536.
fn edges() -> [f64; LEVELS + 1] {
    let first = 128.0f64.ln();
    let step = 2.0f64.ln() / 2.0;
    let mut values = [0.0; LEVELS + 1];
    for (index, value) in values.iter_mut().enumerate() {
        *value = first + step * index as f64;
    }
    values
}

/// `np.log(np.maximum(raw, 1))` in float32.
#[inline]
fn log_value(raw: u16) -> f32 {
    (raw.max(1) as f32).ln()
}

/// `_picture`: the mean over 36 scan lines of one row, mirrored at the ends,
/// from a float64 running sum, stored as float32.
fn picture(values: &[f32], out: &mut [f32], total: &mut Vec<f64>) {
    let width = values.len();
    let padded = width + PERIOD;
    total.clear();
    total.push(0.0);
    let mut running = 0.0f64;
    for index in 0..padded {
        // values[:, half:0:-1], values, values[:, -2:-half-2:-1]
        let value = if index < HALF {
            values[HALF - index]
        } else if index < HALF + width {
            values[index - HALF]
        } else {
            values[width - 2 - (index - HALF - width)]
        };
        running += value as f64;
        total.push(running);
    }
    for column in 0..width {
        let window = total[column + PERIOD] - total[column];
        out[column] = (window / PERIOD as f64) as f32;
    }
}

/// Measure one scan. `table`: colour, band, line, level (float64).
/// `counts`: colour, band, level.
pub fn measure(scan: Scan, bands: usize, table: &mut [f64], counts: &mut [i64]) {
    let edges = edges();
    let level_step = edges[1] - edges[0];
    let rows: Vec<usize> = (0..scan.height).step_by(ROW_STEP).collect();
    let keys = bands * LEVELS * PERIOD;
    for channel in 0..3 {
        // Packed samples per key: key + (stripe + 0.5), as the reference packs them.
        let per_row: Vec<Vec<(u32, f64)>> = parallel::run(|| {
            rows.par_iter()
                .map(|&row| {
                    let mut values = vec![0.0f32; scan.width];
                    let mut raw = vec![0u16; scan.width];
                    for column in 0..scan.width {
                        raw[column] = scan.get(row, column, channel);
                        values[column] = log_value(raw[column]);
                    }
                    let mut pic = vec![0.0f32; scan.width];
                    let mut total = Vec::with_capacity(scan.width + PERIOD + 1);
                    picture(&values, &mut pic, &mut total);
                    let band = ((row * bands) / scan.height).min(bands - 1);
                    let mut samples = Vec::new();
                    for column in HALF..scan.width.saturating_sub(HALF) {
                        let value = raw[column];
                        if value <= LOW || value >= HIGH {
                            continue;
                        }
                        let stripe = values[column] - pic[column];
                        if !(stripe.abs() < STRIPE_LIMIT) {
                            continue;
                        }
                        let slope = (pic[column + HALF] - pic[column - HALF]).abs();
                        if !(slope < SLOPE_LIMIT) {
                            continue;
                        }
                        let level = ((pic[column] as f64 - edges[0]) / level_step).floor();
                        if !(level >= 0.0 && level < LEVELS as f64) {
                            continue;
                        }
                        let key = (band * LEVELS + level as usize) * PERIOD + column % PERIOD;
                        let packed = key as f64 + (stripe as f64 + 0.5);
                        samples.push((key as u32, packed));
                    }
                    samples
                })
                .collect()
        });
        let mut buckets: Vec<Vec<f64>> = vec![Vec::new(); keys];
        for samples in per_row {
            for (key, packed) in samples {
                buckets[key as usize].push(packed);
            }
        }
        let mut medians = vec![f64::NAN; keys];
        let mut cell_counts = vec![0i64; keys];
        for (key, bucket) in buckets.iter_mut().enumerate() {
            let n = bucket.len();
            cell_counts[key] = n as i64;
            if n == 0 {
                continue;
            }
            let (_, high, _) = bucket.select_nth_unstable_by(n / 2, f64::total_cmp);
            let high = *high;
            let low = if n % 2 == 1 {
                high
            } else {
                bucket[..n / 2]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            medians[key] = 0.5 * (low + high) - key as f64 - 0.5;
        }
        // medians and counts: band, level, line.
        let at = |band: usize, level: usize, line: usize| (band * LEVELS + level) * PERIOD + line;
        let mut enough = vec![false; bands * LEVELS];
        for band in 0..bands {
            for level in 0..LEVELS {
                enough[band * LEVELS + level] =
                    (0..PERIOD).all(|line| cell_counts[at(band, level, line)] >= LEAST);
            }
        }
        // relative: band, line, level.
        let mut relative = vec![0.0f64; bands * PERIOD * LEVELS];
        for band in 0..bands {
            for level in 0..LEVELS {
                let index = band * LEVELS + level;
                if !enough[index] {
                    continue;
                }
                let lines: Vec<f64> = (0..PERIOD).map(|line| medians[at(band, level, line)]).collect();
                let mean = npy::mean(&lines);
                for line in 0..PERIOD {
                    relative[(band * PERIOD + line) * LEVELS + level] = lines[line] - mean;
                }
                let least = (0..PERIOD)
                    .map(|line| cell_counts[at(band, level, line)])
                    .min()
                    .unwrap_or(0);
                counts[(channel * bands + band) * LEVELS + level] = least;
            }
        }
        let measured: Vec<usize> = (0..bands)
            .filter(|band| (0..LEVELS).any(|level| enough[band * LEVELS + level]))
            .collect();
        let axis: Vec<f64> = (0..LEVELS).map(|level| level as f64).collect();
        for band in 0..bands {
            let source = if measured.contains(&band) {
                band
            } else if let Some(nearest) = measured
                .iter()
                .copied()
                .min_by_key(|other| (*other as isize - band as isize).abs())
            {
                nearest
            } else {
                continue;
            };
            let good: Vec<usize> = (0..LEVELS)
                .filter(|level| enough[source * LEVELS + level])
                .collect();
            let xp: Vec<f64> = good.iter().map(|level| *level as f64).collect();
            for line in 0..PERIOD {
                let fp: Vec<f64> = good
                    .iter()
                    .map(|level| relative[(source * PERIOD + line) * LEVELS + level])
                    .collect();
                for level in 0..LEVELS {
                    table[((channel * bands + band) * PERIOD + line) * LEVELS + level] =
                        npy::interp(axis[level], &xp, &fp);
                }
            }
        }
    }
}

/// `_weights`: the two neighbouring indexes and the weight of the second.
#[inline]
fn weights(coordinate: f64, size: usize) -> (usize, usize, f32) {
    let position = coordinate.clamp(0.0, (size - 1) as f64);
    let low = (position.floor() as usize).min(size - 1);
    let high = (low + 1).min(size - 1);
    (low, high, (position - low as f64) as f32)
}

/// Correct the first three channels of every row. Rows are independent, so
/// `output` may be the scan itself.
pub fn apply(scan: Scan, output: Output, bands: usize, table: &[f64]) {
    let edges = edges();
    let level_step = edges[1] - edges[0];
    let table32: Vec<f32> = table.iter().map(|value| *value as f32).collect();
    let height = scan.height;
    let work = |row: usize| {
        let coordinate = (row as f64 + 0.5) * bands as f64 / height as f64 - 0.5;
        let (b0, b1, bw) = weights(coordinate, bands);
        let band_weights = [(b0, 1.0f32 - bw), (b1, bw)];
        let mut values = vec![0.0f32; scan.width];
        let mut raw = vec![0u16; scan.width];
        let mut pic = vec![0.0f32; scan.width];
        let mut total = Vec::with_capacity(scan.width + PERIOD + 1);
        let mut corrected = vec![0u16; scan.width];
        for channel in 0..3 {
            for column in 0..scan.width {
                raw[column] = scan.get(row, column, channel);
                values[column] = log_value(raw[column]);
            }
            picture(&values, &mut pic, &mut total);
            let channel_table = &table32[channel * bands * PERIOD * LEVELS..];
            for column in 0..scan.width {
                let coordinate = (pic[column] as f64 - edges[0]) / level_step - 0.5;
                let (l0, l1, lw) = weights(coordinate, LEVELS);
                let level_weights = [(l0, 1.0f32 - lw), (l1, lw)];
                let line = column % PERIOD;
                let mut offset = 0.0f32;
                for (band, band_weight) in band_weights {
                    for (level, level_weight) in level_weights {
                        let value = channel_table[(band * PERIOD + line) * LEVELS + level];
                        offset += band_weight * level_weight * value;
                    }
                }
                let value = raw[column];
                corrected[column] = if value >= HIGH {
                    value
                } else {
                    let fixed = (values[column] - offset).exp().round_ties_even();
                    fixed.clamp(0.0, 65535.0) as u16
                };
            }
            for column in 0..scan.width {
                output.set(row, column, channel, corrected[column]);
            }
        }
    };
    parallel::run(|| (0..height).into_par_iter().for_each(work));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picture_cancels_a_36_line_pattern() {
        let values: Vec<f32> = (0..200).map(|i| 5.0 + if i % 36 < 12 { 0.01 } else { 0.0 }).collect();
        let mut out = vec![0.0f32; values.len()];
        picture(&values, &mut out, &mut Vec::new());
        for column in 40..160 {
            assert!((out[column] - out[40]).abs() < 1e-5);
        }
    }
}
