//! Roll analysis: the Rust port of `nkcolor.roll_light` and the search in
//! `nkcolor.roll_grey` (2026-11-03). Each step follows the Python reference
//! operation by operation (see `npy` for NumPy's own arithmetic order). One
//! place cannot match the reference to the last bit: the grey scale's
//! smoothing (NumPy hands that sum to the platform's BLAS). It feeds only
//! values that agree to about 1e-15. The chart detector was removed with
//! `nkcolor.roll_chart` (user direction, 2026-11-03).

use crate::npy;
use crate::parallel;
use rayon::prelude::*;

// ----------------------------------------------------------------- roll light

const LIGHT_GROUPS: usize = 20;
const LIGHT_PERCENTILES: (f64, f64) = (2.0, 98.0);
const LIGHT_MIN_SHARE: f64 = 0.001;
const MIN_SPLIT: f64 = 0.15;

/// `roll_light.channel_shifts`. `frames` holds each frame's density rows.
pub fn channel_shifts(frames: &[&[f64]]) -> Vec<[f64; 2]> {
    let mut green: Vec<f64> = frames
        .iter()
        .flat_map(|d| d.chunks_exact(3).map(|row| row[1]))
        .collect();
    let low = npy::percentile(&mut green, LIGHT_PERCENTILES.0);
    let high = npy::percentile(&mut green, LIGHT_PERCENTILES.1);
    let edges = npy::linspace(low, high, LIGHT_GROUPS + 1);
    let mut medians = vec![[f64::NAN; 2]; frames.len() * LIGHT_GROUPS];
    for (index, d) in frames.iter().enumerate() {
        let rows = d.len() / 3;
        let least = ((LIGHT_MIN_SHARE * rows as f64) as usize).max(1);
        let mut groups: Vec<(Vec<f64>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); LIGHT_GROUPS];
        for row in d.chunks_exact(3) {
            let group = npy::search_left(&edges, row[1]) as isize - 1;
            if group >= 0 && (group as usize) < LIGHT_GROUPS {
                groups[group as usize].0.push(row[0] - row[1]);
                groups[group as usize].1.push(row[2] - row[1]);
            }
        }
        for (g, (red, blue)) in groups.iter_mut().enumerate() {
            if red.len() >= least {
                medians[index * LIGHT_GROUPS + g] = [npy::median(red), npy::median(blue)];
            }
        }
    }
    // np.nanmedian over frames, per group and channel.
    let mut roll = vec![[f64::NAN; 2]; LIGHT_GROUPS];
    for g in 0..LIGHT_GROUPS {
        for k in 0..2 {
            let mut values: Vec<f64> = (0..frames.len())
                .map(|index| medians[index * LIGHT_GROUPS + g][k])
                .filter(|value| !value.is_nan())
                .collect();
            if !values.is_empty() {
                roll[g][k] = npy::median(&mut values);
            }
        }
    }
    let mut shifts = vec![[0.0; 2]; frames.len()];
    for index in 0..frames.len() {
        let mut red = Vec::new();
        let mut blue = Vec::new();
        for g in 0..LIGHT_GROUPS {
            let m = medians[index * LIGHT_GROUPS + g];
            let difference = [m[0] - roll[g][0], m[1] - roll[g][1]];
            if !difference[0].is_nan() && !difference[1].is_nan() {
                red.push(difference[0]);
                blue.push(difference[1]);
            }
        }
        if !red.is_empty() {
            shifts[index] = [npy::median(&mut red), npy::median(&mut blue)];
        }
    }
    shifts
}

/// `roll_light.detect`: which frames are tungsten, and the warmth cut.
pub fn split_light(warmth: &[f64]) -> (Vec<bool>, f64) {
    let mut order = warmth.to_vec();
    order.sort_by(f64::total_cmp);
    let mut best: Option<(f64, usize)> = None;
    for k in 1..order.len() {
        let (low, high) = order.split_at(k);
        let cost = npy::var(low) * low.len() as f64 + npy::var(high) * high.len() as f64;
        if best.is_none_or(|(top, _)| cost < top) {
            best = Some((cost, k));
        }
    }
    let mut tungsten = vec![false; warmth.len()];
    let mut cut = f64::INFINITY;
    if let Some((_, k)) = best {
        let (low, high) = order.split_at(k);
        if npy::mean(high) - npy::mean(low) >= MIN_SPLIT {
            cut = (low[low.len() - 1] + high[0]) / 2.0;
            for (index, value) in warmth.iter().enumerate() {
                tungsten[index] = *value > cut;
            }
        }
    }
    (tungsten, cut)
}

// ------------------------------------------------------------------ roll grey

/// Python's `round`: halves go to the even neighbour.
fn python_round(value: f64) -> i64 {
    value.round_ties_even() as i64
}

const FS16: f64 = 65535.0;
const RENDER_LOW: f64 = 0.03;
const RENDER_HIGH: f64 = 0.97;
const NEUTRAL_SIGMA: f64 = 0.2;
const GROUPS: usize = 32;
const GREEN_PERCENTILES: (f64, f64) = (0.5, 99.5);
const OFFSET_LIMIT: f64 = 1.2;
const OFFSET_STEP: f64 = 0.01;
const SMOOTH_CELLS: f64 = 2.0;
const REFINE_RADIUS: f64 = 0.04;
const MIN_GROUP_SHARE: f64 = 0.002;
const STEP_CELLS: isize = 3;

/// `roll_grey.neutral_weights` of rendered 16-bit rows.
pub fn neutral_weights(rendered: &[u16], out: &mut [f64]) {
    let denominator = 2.0 * (NEUTRAL_SIGMA * NEUTRAL_SIGMA);
    for (row, weight) in rendered.chunks_exact(3).zip(out.iter_mut()) {
        let rgb = [row[0] as f64 / FS16, row[1] as f64 / FS16, row[2] as f64 / FS16];
        let usable = rgb.iter().all(|v| *v > RENDER_LOW && *v < RENDER_HIGH);
        let safe = [rgb[0].max(1e-4), rgb[1].max(1e-4), rgb[2].max(1e-4)];
        let red = (safe[0] / safe[1]).log2();
        let blue = (safe[2] / safe[1]).log2();
        *weight = if usable {
            (-(red * red + blue * blue) / denominator).exp()
        } else {
            0.0
        };
    }
}

pub enum GreyError {
    NoPixels,
    NoRange,
    TooFew,
}

pub struct GreyPoints {
    pub green: Vec<f64>,
    pub red: Vec<f64>,
    pub blue: Vec<f64>,
    pub share: Vec<f64>,
    pub frames: usize,
}

fn smooth(histogram: &[f64], cells: usize, kernel: &[f64]) -> Vec<f64> {
    let radius = kernel.len() / 2;
    let convolve = |line: &[f64], out: &mut [f64]| {
        let n = line.len();
        for k in 0..n {
            let mut total = 0.0;
            for (j, weight) in kernel.iter().enumerate() {
                let index = k as isize + j as isize - radius as isize;
                if index >= 0 && (index as usize) < n {
                    total += line[index as usize] * weight;
                }
            }
            out[k] = total;
        }
    };
    let mut columns = vec![0.0; cells * cells];
    let mut line = vec![0.0; cells];
    let mut done = vec![0.0; cells];
    for x in 0..cells {
        for y in 0..cells {
            line[y] = histogram[y * cells + x];
        }
        convolve(&line, &mut done);
        for y in 0..cells {
            columns[y * cells + x] = done[y];
        }
    }
    let mut out = vec![0.0; cells * cells];
    for y in 0..cells {
        convolve(&columns[y * cells..(y + 1) * cells], &mut out[y * cells..(y + 1) * cells]);
    }
    out
}

/// `_best_path`: the cell of each score map on the path with the largest total.
fn best_path(scores: &[Vec<f64>], cells: usize) -> Vec<(usize, usize)> {
    let mut total = scores[0].clone();
    let mut moves: Vec<Vec<(isize, isize)>> = Vec::new();
    for score in &scores[1..] {
        // Each cell tries the moves in the reference's order; cells are
        // independent, so rows run in parallel.
        let rows: Vec<(Vec<f64>, Vec<(isize, isize)>)> = parallel::run(|| {
            (0..cells)
                .into_par_iter()
                .map(|i| {
                    let mut best = vec![f64::NEG_INFINITY; cells];
                    let mut choice = vec![(0isize, 0isize); cells];
                    for di in -STEP_CELLS..=STEP_CELLS {
                        let pi = i as isize + di;
                        for dj in -STEP_CELLS..=STEP_CELLS {
                            for j in 0..cells {
                                let pj = j as isize + dj;
                                let shifted = if pi < 0 || pj < 0 || pi >= cells as isize || pj >= cells as isize {
                                    f64::NEG_INFINITY
                                } else {
                                    total[pi as usize * cells + pj as usize]
                                };
                                if shifted > best[j] {
                                    best[j] = shifted;
                                    choice[j] = (di, dj);
                                }
                            }
                        }
                    }
                    (best, choice)
                })
                .collect()
        });
        let best: Vec<f64> = rows.iter().flat_map(|(b, _)| b.iter().copied()).collect();
        moves.push(rows.into_iter().flat_map(|(_, c)| c).collect());
        total = best.iter().zip(score).map(|(a, b)| a + b).collect();
    }
    let mut top = 0;
    for index in 1..total.len() {
        if total[index] > total[top] {
            top = index;
        }
    }
    let (mut i, mut j) = ((top / cells) as isize, (top % cells) as isize);
    let mut path = vec![(i as usize, j as usize)];
    for choice in moves.iter().rev() {
        let (di, dj) = choice[i as usize * cells + j as usize];
        i += di;
        j += dj;
        path.push((i as usize, j as usize));
    }
    path.reverse();
    path
}

/// `roll_grey.grey_scale` without the result object. `frames` holds each
/// frame's density rows, `weights` one weight per row.
pub fn grey_scale(frames: &[&[f64]], weights: &[&[f64]]) -> Result<GreyPoints, GreyError> {
    let kept: Vec<(&[f64], &[f64])> = frames
        .iter()
        .zip(weights)
        .filter(|(d, w)| !d.is_empty() && npy::sum(w) > 0.0)
        .map(|(d, w)| (*d, *w))
        .collect();
    if kept.is_empty() {
        return Err(GreyError::NoPixels);
    }
    let mut green_all: Vec<f64> = kept
        .iter()
        .flat_map(|(d, _)| d.chunks_exact(3).map(|row| row[1]))
        .collect();
    let low = npy::percentile(&mut green_all, GREEN_PERCENTILES.0);
    let high = npy::percentile(&mut green_all, GREEN_PERCENTILES.1);
    let low = low.max(0.0);
    if !(high > low) {
        return Err(GreyError::NoRange);
    }
    let edges = npy::linspace(low, high, GROUPS + 1);
    let cells = python_round(2.0 * OFFSET_LIMIT / OFFSET_STEP) as usize;
    let offset_edges = npy::linspace(-OFFSET_LIMIT, OFFSET_LIMIT, cells + 1);
    let centres: Vec<f64> = (0..cells)
        .map(|i| (offset_edges[i] + offset_edges[i + 1]) / 2.0)
        .collect();
    let plane = cells * cells;
    let mut histograms = vec![0.0f64; GROUPS * plane];
    let last_edge = offset_edges[cells];
    let bin = |value: f64| -> Option<usize> {
        // histogramdd: searchsorted right, the last edge joins the last bin.
        let mut index = npy::search_right(&offset_edges, value);
        if value == last_edge {
            index -= 1;
        }
        if index == 0 || index > cells {
            None
        } else {
            Some(index - 1)
        }
    };
    // Each frame's histogram is summed on its own, then added to the roll's,
    // as the reference does; only the cells a frame touches are visited
    // (adding a frame's empty cell adds 0).
    let mut frame = vec![0.0f64; GROUPS * plane];
    let mut cells_used: Vec<usize> = Vec::new();
    for (d, w) in &kept {
        let w_total = npy::sum(w);
        for (row, weight) in d.chunks_exact(3).zip(w.iter()) {
            let g = row[1];
            if !(g >= low && g <= high) {
                continue;
            }
            let group = (npy::search_right(&edges, g) as isize - 1).clamp(0, GROUPS as isize - 1) as usize;
            let (Some(a), Some(b)) = (bin(row[0] - row[1]), bin(row[2] - row[1])) else {
                continue;
            };
            let index = group * plane + a * cells + b;
            if frame[index] == 0.0 {
                cells_used.push(index);
            }
            frame[index] += weight / w_total;
        }
        for index in cells_used.drain(..) {
            histograms[index] += frame[index];
            frame[index] = 0.0;
        }
    }
    let total = {
        let value = npy::sum(&histograms);
        if value == 0.0 { 1.0 } else { value }
    };
    let masses: Vec<f64> = (0..GROUPS)
        .map(|group| npy::sum(&histograms[group * plane..(group + 1) * plane]))
        .collect();
    let groups: Vec<usize> = (0..GROUPS)
        .filter(|group| masses[*group] / total >= MIN_GROUP_SHARE)
        .collect();
    if groups.is_empty() {
        return Err(GreyError::TooFew);
    }
    let radius = (3.0 * SMOOTH_CELLS).ceil() as isize;
    let mut kernel: Vec<f64> = (-radius..=radius)
        .map(|x| (-0.5 * ((x as f64 / SMOOTH_CELLS) * (x as f64 / SMOOTH_CELLS))).exp())
        .collect();
    let kernel_total = npy::sum(&kernel);
    for value in kernel.iter_mut() {
        *value /= kernel_total;
    }
    let smoothed: Vec<Vec<f64>> = parallel::run(|| {
        groups
            .par_iter()
            .map(|group| smooth(&histograms[group * plane..(group + 1) * plane], cells, &kernel))
            .collect()
    });
    let scores: Vec<Vec<f64>> = smoothed
        .iter()
        .map(|values| {
            let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max).max(1e-12);
            values.iter().map(|value| value / top).collect()
        })
        .collect();
    let path = best_path(&scores, cells);
    let near = (REFINE_RADIUS / OFFSET_STEP).ceil() as usize;
    let mut points = GreyPoints {
        green: Vec::new(),
        red: Vec::new(),
        blue: Vec::new(),
        share: Vec::new(),
        frames: kept.len(),
    };
    for ((group, values), (i, j)) in groups.iter().zip(&smoothed).zip(&path) {
        let mass = masses[*group] / total;
        let (a0, a1) = (i.saturating_sub(near), (i + near + 1).min(cells));
        let (b0, b1) = (j.saturating_sub(near), (j + near + 1).min(cells));
        // window.sum(axis=1), window.sum(axis=0) and window.sum() as NumPy
        // reduces a strided window.
        let row_sums: Vec<f64> = (a0..a1).map(|a| npy::sum(&values[a * cells + b0..a * cells + b1])).collect();
        let mut column_sums = vec![0.0f64; b1 - b0];
        for a in a0..a1 {
            for b in b0..b1 {
                column_sums[b - b0] += values[a * cells + b];
            }
        }
        let mut window_total = 0.0f64;
        for row in &row_sums {
            window_total += row;
        }
        let red_terms: Vec<f64> = row_sums.iter().zip(&centres[a0..a1]).map(|(s, c)| s * c).collect();
        let blue_terms: Vec<f64> = column_sums.iter().zip(&centres[b0..b1]).map(|(s, c)| s * c).collect();
        let red_offset = npy::sum(&red_terms) / window_total;
        let blue_offset = npy::sum(&blue_terms) / window_total;
        let g = (edges[*group] + edges[*group + 1]) / 2.0;
        points.green.push(g);
        points.red.push(g + red_offset);
        points.blue.push(g + blue_offset);
        points.share.push(mass);
    }
    smooth_above_toe(&mut points);
    Ok(points)
}

/// Above this green density the grey scale is one smooth curve per channel.
const TOE_KNEE: f64 = 0.30;
/// Above the knee the search result blends into the curve over this range;
/// below the knee it stays as found.
const TOE_BLEND: f64 = 0.15;
/// The fewest grey scale points above the knee for the curve.
const TOE_FIT_POINTS: usize = 5;

fn det3(a: &[[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

/// Cramer's rule for a 3 by 3 system; None when it is singular.
fn solve3(m: &[[f64; 3]; 3], v: &[f64; 3]) -> Option<[f64; 3]> {
    let d = det3(m);
    if !(d.abs() > 1e-18) {
        return None;
    }
    let mut out = [0.0f64; 3];
    for (column, value) in out.iter_mut().enumerate() {
        let mut a = *m;
        for row in 0..3 {
            a[row][column] = v[row];
        }
        *value = det3(&a) / d;
    }
    Some(out)
}

/// Each channel's offset from green, from `TOE_KNEE` up, as one
/// share-weighted quadratic, blended in from the knee; below the knee the
/// search result stays (user direction, 2026-11-12: a grey search that one
/// coloured surface cannot bend). The reference is `nkcolor.roll_grey.smooth_above_toe`.
fn smooth_above_toe(points: &mut GreyPoints) {
    let keep: Vec<usize> = (0..points.green.len()).filter(|&i| points.green[i] >= TOE_KNEE).collect();
    if keep.len() < TOE_FIT_POINTS {
        return;
    }
    let green = points.green.clone();
    let share = points.share.clone();
    for values in [&mut points.red, &mut points.blue] {
        let offsets: Vec<f64> = (0..green.len()).map(|i| values[i] - green[i]).collect();
        let mut s = [0.0f64; 5];
        let mut t = [0.0f64; 3];
        for &i in &keep {
            let (g, w, o) = (green[i], share[i], offsets[i]);
            let mut power = 1.0f64;
            for k in 0..5 {
                s[k] += w * power;
                if k < 3 {
                    t[k] += w * power * o;
                }
                power *= g;
            }
        }
        let m = [[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]];
        let Some(c) = solve3(&m, &t) else { continue };
        for i in 0..green.len() {
            let g = green[i];
            let fit = c[0] + c[1] * g + c[2] * g * g;
            let blend = ((g - TOE_KNEE) / TOE_BLEND).clamp(0.0, 1.0);
            values[i] = g + (1.0 - blend) * offsets[i] + blend * fit;
        }
    }
}

/// The green range of the grey scale that the slope measurement fits.
const SLOPE_FIT_GREEN: (f64, f64) = (0.15, 1.2);
/// The fewest grey scale points in that range for a measurement.
const SLOPE_FIT_POINTS: usize = 4;
/// A measured factor outside this range is not used.
const SLOPE_FACTOR_LIMITS: (f64, f64) = (0.6, 2.0);

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    if n % 2 == 1 { values[n / 2] } else { (values[n / 2 - 1] + values[n / 2]) / 2.0 }
}

/// Red over green and blue over green slope of Nikon's fixed curves: each
/// channel's median step against the master exposure from point 10 up.
pub fn nikon_slope_ratios(master: &[f64], templates: &[f64]) -> (f64, f64) {
    let points = master.len();
    let mut slopes = [0.0f64; 3];
    for (channel, slope) in slopes.iter_mut().enumerate() {
        let t = &templates[channel * points..(channel + 1) * points];
        let mut steps: Vec<f64> = (10..points - 1)
            .map(|i| (t[i + 1] - t[i]) / (master[i + 1] - master[i]))
            .collect();
        *slope = median(&mut steps);
    }
    (slopes[0] / slopes[1], slopes[2] / slopes[1])
}

/// The slope of the weighted least-squares line, plain sums in point order.
fn weighted_slope(x: &[f64], y: &[f64], w: &[f64]) -> Option<f64> {
    let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..x.len() {
        sw += w[i];
        sx += w[i] * x[i];
        sy += w[i] * y[i];
        sxx += w[i] * x[i] * x[i];
        sxy += w[i] * x[i] * y[i];
    }
    let denominator = sw * sxx - sx * sx;
    if !(denominator > 0.0) {
        return None;
    }
    Some((sw * sxy - sx * sy) / denominator)
}

/// A roll's ECN-2 slope factors from its grey scale (density above the roll
/// film base on the raw negative), or None. The reference is
/// `nkcolor.nikon.process_correction.measured_factors_python`.
pub fn slope_factors(
    green: &[f64],
    red: &[f64],
    blue: &[f64],
    share: &[f64],
    master: &[f64],
    templates: &[f64],
) -> Option<[f64; 3]> {
    let keep: Vec<usize> = (0..green.len())
        .filter(|&i| SLOPE_FIT_GREEN.0 <= green[i] && green[i] <= SLOPE_FIT_GREEN.1)
        .collect();
    if keep.len() < SLOPE_FIT_POINTS {
        return None;
    }
    let x: Vec<f64> = keep.iter().map(|&i| green[i]).collect();
    let w: Vec<f64> = keep.iter().map(|&i| share[i]).collect();
    let r: Vec<f64> = keep.iter().map(|&i| red[i]).collect();
    let b: Vec<f64> = keep.iter().map(|&i| blue[i]).collect();
    let red_slope = weighted_slope(&x, &r, &w)?;
    let blue_slope = weighted_slope(&x, &b, &w)?;
    if !(red_slope > 0.0 && blue_slope > 0.0) {
        return None;
    }
    let (nikon_red, nikon_blue) = nikon_slope_ratios(master, templates);
    let factors = [nikon_red / red_slope, 1.0, nikon_blue / blue_slope];
    if factors.iter().all(|v| SLOPE_FACTOR_LIMITS.0 <= *v && *v <= SLOPE_FACTOR_LIMITS.1) {
        Some(factors)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_two_light_roll_splits() {
        let (tungsten, cut) = split_light(&[0.0, 0.01, 0.02, 0.3, 0.31]);
        assert_eq!(tungsten, vec![false, false, false, true, true]);
        assert!((cut - 0.16).abs() < 1e-12);
    }

    #[test]
    fn slope_factors_undo_the_film_ratio() {
        // Nikon's curves: red rises 0.8, blue 1.1 per unit of green
        let master: Vec<f64> = (0..32).map(|i| i as f64 * 0.1).collect();
        let mut templates = Vec::new();
        for ratio in [0.8, 1.0, 1.1] {
            templates.extend(master.iter().map(|m| m * ratio * 0.6));
        }
        // The film: red rises 1.0, blue 0.88 per unit of green
        let green: Vec<f64> = (1..20).map(|i| i as f64 * 0.07).collect();
        let red: Vec<f64> = green.iter().map(|g| 1.0 * g + 0.02).collect();
        let blue: Vec<f64> = green.iter().map(|g| 0.88 * g - 0.01).collect();
        let share = vec![0.05; green.len()];
        let factors = slope_factors(&green, &red, &blue, &share, &master, &templates).unwrap();
        assert!((factors[0] - 0.8).abs() < 1e-12);
        assert!((factors[2] - 1.1 / 0.88).abs() < 1e-12);
    }

    #[test]
    fn too_few_points_give_no_factors() {
        let master: Vec<f64> = (0..32).map(|i| i as f64 * 0.1).collect();
        let templates: Vec<f64> = (0..96).map(|i| (i % 32) as f64 * 0.06).collect();
        let green = vec![0.2, 0.3, 0.4];
        assert!(slope_factors(&green, &green, &green, &[1.0; 3], &master, &templates).is_none());
    }
}
