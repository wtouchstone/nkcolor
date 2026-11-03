//! Roll analysis: the Rust port of `nkcolor.roll_chart`, `nkcolor.roll_light`
//! and the search in `nkcolor.roll_grey` (2026-11-03). Each step follows the
//! Python reference operation by operation (see `npy` for NumPy's own
//! arithmetic order). Two places cannot match the reference to the last bit:
//! the grey scale's smoothing (NumPy hands that sum to the platform's BLAS)
//! and the 2 by 2 grid inverse and line fit of the chart detector (LAPACK).
//! Both feed only decisions or values that agree to about 1e-15.

use crate::npy;
use crate::parallel;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashSet};

// ---------------------------------------------------------------- chart image

/// `roll_chart.chart_image`: whole-block means of a picture, rounded half to
/// even. `out` holds (height / block) by (width / block) by 3 values.
pub fn chart_image(picture: &[u16], height: usize, width: usize, block: usize, out: &mut [u16]) {
    let out_height = height / block;
    let out_width = width / block;
    let count = (block * block) as f64;
    for y in 0..out_height {
        for x in 0..out_width {
            for channel in 0..3 {
                let mut total = 0.0f64;
                for dy in 0..block {
                    let row = (y * block + dy) * width;
                    for dx in 0..block {
                        total += picture[(row + x * block + dx) * 3 + channel] as f64;
                    }
                }
                out[(y * out_width + x) * 3 + channel] = npy::round_even(total / count) as u16;
            }
        }
    }
}

// -------------------------------------------------------------- chart detect

const UNIFORM_SPREAD: f64 = 0.03;
const MIN_PATCHES: usize = 18;
const MAX_GREY_LINE: f64 = 0.05;
const SAMPLE_RADIUS: f64 = 0.22;
const GRID_TOLERANCE: f64 = 0.22;

type Vec2 = [f64; 2];

/// Python's float `%`: the result takes the sign of the divisor.
fn python_mod(value: f64, divisor: f64) -> f64 {
    let mut result = value % divisor;
    if result != 0.0 {
        if (divisor < 0.0) != (result < 0.0) {
            result += divisor;
        }
    } else {
        result = 0.0f64.copysign(divisor);
    }
    result
}

/// Density of a chart image, one value per pixel and channel.
fn chart_density(image: &[u16], pixels: usize) -> Vec<f64> {
    (0..pixels * 3)
        .map(|index| -((image[index] as f64 / 65535.0).max(1e-4)).log10())
        .collect()
}

/// `_box_mean` with radius 1 of one channel plane set (height by width by 3).
fn box_mean(values: &[f64], height: usize, width: usize) -> Vec<f64> {
    const RADIUS: usize = 1;
    const SIZE: usize = 2 * RADIUS + 1;
    let ph = height + 2 * RADIUS + 1;
    let pw = width + 2 * RADIUS + 1;
    let mut total = vec![0.0f64; ph * pw * 3];
    for y in 0..ph {
        let sy = (y as isize - RADIUS as isize - 1).clamp(0, height as isize - 1) as usize;
        for x in 0..pw {
            let sx = (x as isize - RADIUS as isize - 1).clamp(0, width as isize - 1) as usize;
            for c in 0..3 {
                total[(y * pw + x) * 3 + c] = values[(sy * width + sx) * 3 + c];
            }
        }
    }
    // cumsum along rows (axis 0), then along columns (axis 1).
    for y in 1..ph {
        for x in 0..pw {
            for c in 0..3 {
                total[(y * pw + x) * 3 + c] += total[((y - 1) * pw + x) * 3 + c];
            }
        }
    }
    for y in 0..ph {
        for x in 1..pw {
            for c in 0..3 {
                total[(y * pw + x) * 3 + c] += total[(y * pw + x - 1) * 3 + c];
            }
        }
    }
    let at = |y: usize, x: usize, c: usize| total[(y * pw + x) * 3 + c];
    let mut out = vec![0.0f64; height * width * 3];
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                out[(y * width + x) * 3 + c] = (at(y + SIZE, x + SIZE, c)
                    - at(y, x + SIZE, c)
                    - at(y + SIZE, x, c)
                    + at(y, x, c))
                    / (SIZE * SIZE) as f64;
            }
        }
    }
    out
}

/// `_regions`: four-connected regions of a mask, in the reference's order.
fn regions(mask: &[bool], height: usize, width: usize) -> Vec<Vec<(usize, usize)>> {
    let mut seen = vec![false; mask.len()];
    let mut found = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if !mask[y * width + x] || seen[y * width + x] {
                continue;
            }
            seen[y * width + x] = true;
            let mut stack = vec![(y, x)];
            let mut members = Vec::new();
            while let Some((cy, cx)) = stack.pop() {
                members.push((cy, cx));
                let neighbours = [
                    (cy as isize + 1, cx as isize),
                    (cy as isize - 1, cx as isize),
                    (cy as isize, cx as isize + 1),
                    (cy as isize, cx as isize - 1),
                ];
                for (ny, nx) in neighbours {
                    if ny < 0 || nx < 0 || ny >= height as isize || nx >= width as isize {
                        continue;
                    }
                    let index = ny as usize * width + nx as usize;
                    if mask[index] && !seen[index] {
                        seen[index] = true;
                        stack.push((ny as usize, nx as usize));
                    }
                }
            }
            found.push(members);
        }
    }
    found
}

/// `_patch_regions`: centres (x, y) and areas of uniform, near-square regions.
fn patch_regions(density: &[f64], height: usize, width: usize) -> (Vec<Vec2>, Vec<f64>) {
    let mean = box_mean(density, height, width);
    let squares: Vec<f64> = density.iter().map(|v| v * v).collect();
    let mean_square = box_mean(&squares, height, width);
    let mask: Vec<bool> = (0..height * width)
        .map(|pixel| {
            let mut total = -0.0f64;
            for c in 0..3 {
                let m = mean[pixel * 3 + c];
                total += (mean_square[pixel * 3 + c] - m * m).max(0.0);
            }
            total.sqrt() < UNIFORM_SPREAD
        })
        .collect();
    let mut centres = Vec::new();
    let mut areas = Vec::new();
    for members in regions(&mask, height, width) {
        let area = members.len();
        if area < 6 {
            continue;
        }
        let (mut y0, mut y1, mut x0, mut x1) = (usize::MAX, 0, usize::MAX, 0);
        let (mut sy, mut sx) = (0.0f64, 0.0f64);
        for (y, x) in &members {
            y0 = y0.min(*y);
            y1 = y1.max(*y);
            x0 = x0.min(*x);
            x1 = x1.max(*x);
            sy += *y as f64;
            sx += *x as f64;
        }
        let h = (y1 - y0 + 1) as f64;
        let w = (x1 - x0 + 1) as f64;
        if h.min(w) / h.max(w) < 0.6 || area as f64 / (h * w) < 0.55 {
            continue;
        }
        centres.push([sx / area as f64 + 0.5, sy / area as f64 + 0.5]);
        areas.push(area as f64);
    }
    (centres, areas)
}

fn neighbour_pairs(centres: &[Vec2], areas: &[f64]) -> Vec<(f64, f64)> {
    let mut pairs = Vec::new();
    for index in 0..centres.len() {
        let side = areas[index].sqrt();
        for other in 0..centres.len() {
            let ox = centres[other][0] - centres[index][0];
            let oy = centres[other][1] - centres[index][1];
            let distance = ox.hypot(oy);
            let ratio = (areas[other] / areas[index]).max(areas[index] / areas[other]);
            if ratio < 2.0 && distance > 1.4 * side && distance < 3.2 * side {
                let angle = python_mod(oy.atan2(ox) * (180.0 / std::f64::consts::PI), 90.0);
                pairs.push((angle, distance));
            }
        }
    }
    pairs
}

fn python_round(value: f64) -> i64 {
    value.round_ties_even() as i64
}

/// `_grid`: the two grid steps and the spacing, or None.
fn grid(centres: &[Vec2], areas: &[f64]) -> Option<(Vec2, Vec2)> {
    let pairs = neighbour_pairs(centres, areas);
    if pairs.is_empty() {
        return None;
    }
    let key = |angle: f64, distance: f64| {
        (python_round(angle / 3.0).rem_euclid(30), python_round(distance / 0.5))
    };
    let mut votes: BTreeMap<(i64, i64), i64> = BTreeMap::new();
    for (angle, distance) in &pairs {
        *votes.entry(key(*angle, *distance)).or_insert(0) += 1;
    }
    let support = |k: (i64, i64)| -> i64 {
        let mut total = 0;
        for da in [-1i64, 0, 1] {
            for dd in [-1i64, 0, 1] {
                total += votes
                    .get(&((k.0 + da).rem_euclid(30), k.1 + dd))
                    .copied()
                    .unwrap_or(0);
            }
        }
        total
    };
    // max(sorted(votes), key=support): the first key with the most support.
    let mut best = None;
    for k in votes.keys() {
        let value = support(*k);
        if best.is_none_or(|(_, top)| value > top) {
            best = Some((*k, value));
        }
    }
    let (best, _) = best?;
    let reference = best.0 as f64 * 3.0;
    let mut angles = Vec::new();
    let mut distances = Vec::new();
    for (angle, distance) in &pairs {
        let bin = python_round(angle / 3.0).rem_euclid(30);
        let near_angle = (bin - best.0).rem_euclid(30).min((best.0 - bin).rem_euclid(30)) <= 1;
        if near_angle && (python_round(distance / 0.5) - best.1).abs() <= 1 {
            angles.push(reference + (python_mod(angle - reference + 45.0, 90.0) - 45.0));
            distances.push(*distance);
        }
    }
    let theta = npy::median(&mut angles) * (std::f64::consts::PI / 180.0);
    let pitch = npy::median(&mut distances);
    Some((
        [theta.cos() * pitch, theta.sin() * pitch],
        [-theta.sin() * pitch, theta.cos() * pitch],
    ))
}

/// The inverse of the matrix with columns `u` and `v`, as LAPACK's LU solve
/// computes it (partial pivoting, reciprocal scaling).
fn inverse(u: Vec2, v: Vec2) -> [[f64; 2]; 2] {
    // A = [[u0, v0], [u1, v1]]
    let mut a = [[u[0], v[0]], [u[1], v[1]]];
    let mut permutation = [0usize, 1];
    if a[1][0].abs() > a[0][0].abs() {
        a.swap(0, 1);
        permutation.swap(0, 1);
    }
    let l = a[1][0] * (1.0 / a[0][0]);
    let u11 = a[1][1] - l * a[0][1];
    let mut result = [[0.0; 2]; 2];
    for column in 0..2 {
        let mut b = [0.0; 2];
        for row in 0..2 {
            b[row] = if permutation[row] == column { 1.0 } else { 0.0 };
        }
        b[1] -= b[0] * l;
        let x1 = b[1] / u11;
        let x0 = (b[0] - x1 * a[0][1]) / a[0][0];
        result[0][column] = x0;
        result[1][column] = x1;
    }
    result
}

/// `_largest_group`: the seed region's centre and its largest connected set
/// of grid cells.
fn largest_group(
    centres: &[Vec2],
    areas: &[f64],
    step_u: Vec2,
    step_v: Vec2,
) -> (Vec2, HashSet<(i64, i64)>) {
    let basis = inverse(step_u, step_v);
    let mut best: Option<(usize, HashSet<(i64, i64)>)> = None;
    for seed in 0..centres.len() {
        let mut cells = HashSet::new();
        for (index, centre) in centres.iter().enumerate() {
            let ox = centre[0] - centres[seed][0];
            let oy = centre[1] - centres[seed][1];
            let cu = ox * basis[0][0] + oy * basis[0][1];
            let cv = ox * basis[1][0] + oy * basis[1][1];
            let (ru, rv) = (npy::round_even(cu), npy::round_even(cv));
            let similar = (areas[index] / areas[seed]).max(areas[seed] / areas[index]) < 2.5;
            if similar && (cu - ru).abs() < GRID_TOLERANCE && (cv - rv).abs() < GRID_TOLERANCE {
                cells.insert((ru as i64, rv as i64));
            }
        }
        let mut group = HashSet::from([(0i64, 0i64)]);
        let mut stack = vec![(0i64, 0i64)];
        while let Some((u, v)) = stack.pop() {
            for du in [-1i64, 0, 1] {
                for dv in [-1i64, 0, 1] {
                    let cell = (u + du, v + dv);
                    if cells.contains(&cell) && !group.contains(&cell) {
                        group.insert(cell);
                        stack.push(cell);
                    }
                }
            }
        }
        if best.as_ref().is_none_or(|(_, top)| group.len() > top.len()) {
            best = Some((seed, group));
        }
    }
    let (seed, group) = best.expect("at least one region");
    (centres[seed], group)
}

/// `_best_window`: (count, u0, v0, columns, rows).
fn best_window(group: &HashSet<(i64, i64)>) -> (usize, i64, i64, i64, i64) {
    let min_u = group.iter().map(|c| c.0).min().unwrap();
    let max_u = group.iter().map(|c| c.0).max().unwrap();
    let min_v = group.iter().map(|c| c.1).min().unwrap();
    let max_v = group.iter().map(|c| c.1).max().unwrap();
    let mut best: Option<(usize, i64, i64, i64, i64)> = None;
    for (columns, rows) in [(6i64, 4i64), (4, 6)] {
        for u0 in (min_u - columns + 1)..=max_u {
            for v0 in (min_v - rows + 1)..=max_v {
                let mut count = 0;
                for i in 0..columns {
                    for j in 0..rows {
                        count += usize::from(group.contains(&(u0 + i, v0 + j)));
                    }
                }
                if best.is_none_or(|b| count > b.0) {
                    best = Some((count, u0, v0, columns, rows));
                }
            }
        }
    }
    best.unwrap()
}

/// `_sample`: the median density within the sample square of one centre.
fn sample(density: &[f64], height: usize, width: usize, centre: Vec2, u: Vec2, v: Vec2) -> Option<[f64; 3]> {
    let reach = [SAMPLE_RADIUS * (u[0].abs() + v[0].abs()), SAMPLE_RADIUS * (u[1].abs() + v[1].abs())];
    let x0 = (centre[0] - reach[0]).floor() as i64;
    let y0 = (centre[1] - reach[1]).floor() as i64;
    let x1 = (centre[0] + reach[0]).ceil() as i64;
    let y1 = (centre[1] + reach[1]).ceil() as i64;
    if x0 < 0 || y0 < 0 || x1 > width as i64 || y1 > height as i64 {
        return None;
    }
    let basis = inverse(u, v);
    let mut chosen: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for y in y0..y1 {
        for x in x0..x1 {
            let ox = x as f64 + 0.5 - centre[0];
            let oy = y as f64 + 0.5 - centre[1];
            let gu = ox * basis[0][0] + oy * basis[0][1];
            let gv = ox * basis[1][0] + oy * basis[1][1];
            if gu.abs() <= SAMPLE_RADIUS && gv.abs() <= SAMPLE_RADIUS {
                for c in 0..3 {
                    chosen[c].push(density[(y as usize * width + x as usize) * 3 + c]);
                }
            }
        }
    }
    if chosen[0].is_empty() {
        return None;
    }
    let mut out = [0.0; 3];
    for c in 0..3 {
        out[c] = npy::median(&mut chosen[c]);
    }
    Some(out)
}

/// `_line_ratio`: spread off the best line over spread along it, from the
/// singular values of the centred points (eigenvalues of their 3 by 3 scatter).
fn line_ratio(points: &[[f64; 3]]) -> f64 {
    let n = points.len() as f64;
    let mut centre = [0.0; 3];
    for p in points {
        for c in 0..3 {
            centre[c] += p[c];
        }
    }
    for value in centre.iter_mut() {
        *value /= n;
    }
    let mut scatter = [[0.0f64; 3]; 3];
    for p in points {
        let d = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
        for i in 0..3 {
            for j in 0..3 {
                scatter[i][j] += d[i] * d[j];
            }
        }
    }
    let mut eigen = symmetric_eigenvalues(scatter);
    eigen.sort_by(|a, b| b.total_cmp(a));
    let largest = eigen[0].max(0.0).sqrt();
    let rest = (eigen[1].max(0.0) + eigen[2].max(0.0)).sqrt();
    rest / largest.max(1e-9)
}

/// Eigenvalues of a symmetric 3 by 3 matrix by Jacobi rotations.
fn symmetric_eigenvalues(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    for _ in 0..64 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off < 1e-30 {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let apk = a[p][k];
                let aqk = a[q][k];
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
        }
    }
    [a[0][0], a[1][1], a[2][2]]
}

/// The mean of three values, as NumPy adds them.
fn mean3(values: [f64; 3]) -> f64 {
    npy::mean(&values)
}

/// Detection result, flat: found, confidence, box (4), axes (4), six grey
/// patches then red, green, blue (each centre x, y and density r, g, b).
pub const DETECTION_VALUES: usize = 2 + 4 + 4 + 9 * 5;

pub fn detect(image: &[u16], height: usize, width: usize, out: &mut [f64]) {
    out.fill(0.0);
    let density = chart_density(image, height * width);
    let (centres, areas) = patch_regions(&density, height, width);
    if centres.len() < MIN_PATCHES {
        return;
    }
    let Some((step_u, step_v)) = grid(&centres, &areas) else {
        return;
    };
    let (origin, group) = largest_group(&centres, &areas, step_u, step_v);
    let (count, u0, v0, columns, rows) = best_window(&group);
    if count < MIN_PATCHES {
        return;
    }
    let centre = |i: f64, j: f64| -> Vec2 {
        let a = (u0 as f64 + i, v0 as f64 + j);
        [
            origin[0] + a.0 * step_u[0] + a.1 * step_v[0],
            origin[1] + a.0 * step_u[1] + a.1 * step_v[1],
        ]
    };
    let mut patches = std::collections::HashMap::new();
    for i in 0..columns {
        for j in 0..rows {
            let Some(value) = sample(&density, height, width, centre(i as f64, j as f64), step_u, step_v)
            else {
                return;
            };
            patches.insert((i, j), value);
        }
    }
    let (first, last): ((Vec<(i64, i64)>, (i64, i64)), (Vec<(i64, i64)>, (i64, i64))) = if columns == 6 {
        (
            ((0..6).map(|i| (i, 0)).collect(), (0, 1)),
            ((0..6).map(|i| (i, rows - 1)).collect(), (0, -1)),
        )
    } else {
        (
            ((0..6).map(|j| (0, j)).collect(), (1, 0)),
            ((0..6).map(|j| (columns - 1, j)).collect(), (-1, 0)),
        )
    };
    let ratio = |cells: &Vec<(i64, i64)>| line_ratio(&cells.iter().map(|c| patches[c]).collect::<Vec<_>>());
    let (first_ratio, last_ratio) = (ratio(&first.0), ratio(&last.0));
    // min(ratios, key=ratios.get): "first" wins a tie.
    let (line, (mut cells, (di, dj))) = if last_ratio < first_ratio {
        (last_ratio, last)
    } else {
        (first_ratio, first)
    };
    let mut greys: Vec<[f64; 3]> = cells.iter().map(|c| patches[c]).collect();
    if mean3(greys[0]) < mean3(greys[5]) {
        cells.reverse();
        greys.reverse();
    }
    let means: Vec<f64> = greys.iter().map(|g| mean3(*g)).collect();
    if line >= MAX_GREY_LINE || !means.windows(2).all(|pair| pair[1] - pair[0] < 0.0) {
        return;
    }
    // Grey axis in increasing mean (np.argsort; the means are distinct here).
    let mut order: Vec<usize> = (0..6).collect();
    order.sort_by(|a, b| means[*a].total_cmp(&means[*b]));
    let xp: Vec<f64> = order.iter().map(|i| means[*i]).collect();
    let mut primaries = [[0.0f64; 5]; 3];
    for (slot, cell) in cells.iter().take(3).enumerate() {
        // Cells hold blue, green, red at the white end; channel 2, 1, 0.
        let channel = 2 - slot;
        let target = (cell.0 + di, cell.1 + dj);
        let value = patches[&target];
        let m = mean3(value);
        let mut best = (f64::NEG_INFINITY, 0usize);
        for k in 0..3 {
            let fp: Vec<f64> = order.iter().map(|i| greys[*i][k]).collect();
            let difference = value[k] - npy::interp(m, &xp, &fp);
            if difference > best.0 {
                best = (difference, k);
            }
        }
        if best.1 != channel {
            return;
        }
        let at = centre(target.0 as f64, target.1 as f64);
        primaries[channel] = [at[0], at[1], value[0], value[1], value[2]];
    }
    let mut left = f64::INFINITY;
    let mut top = f64::INFINITY;
    let mut right = f64::NEG_INFINITY;
    let mut bottom = f64::NEG_INFINITY;
    for i in [-0.5, columns as f64 - 0.5] {
        for j in [-0.5, rows as f64 - 0.5] {
            let corner = centre(i, j);
            left = left.min(corner[0]);
            top = top.min(corner[1]);
            right = right.max(corner[0]);
            bottom = bottom.max(corner[1]);
        }
    }
    let (w, h) = (width as f64, height as f64);
    out[0] = 1.0;
    out[1] = count as f64 / 24.0;
    out[2] = (left / w).max(0.0);
    out[3] = (top / h).max(0.0);
    out[4] = (right / w).min(1.0);
    out[5] = (bottom / h).min(1.0);
    out[6] = step_u[0];
    out[7] = step_u[1];
    out[8] = step_v[0];
    out[9] = step_v[1];
    for (index, (cell, grey)) in cells.iter().zip(&greys).enumerate() {
        let at = centre(cell.0 as f64, cell.1 as f64);
        out[10 + index * 5..15 + index * 5].copy_from_slice(&[at[0], at[1], grey[0], grey[1], grey[2]]);
    }
    for (index, values) in primaries.iter().enumerate() {
        out[40 + index * 5..45 + index * 5].copy_from_slice(values);
    }
}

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
    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_mod_takes_the_divisor_sign() {
        assert_eq!(python_mod(-10.0, 90.0), 80.0);
        assert_eq!(python_mod(100.0, 90.0), 10.0);
    }

    #[test]
    fn the_inverse_undoes_the_matrix() {
        let inv = inverse([3.0, 1.0], [-1.0, 3.0]);
        let back = [3.0 * inv[0][0] + -1.0 * inv[1][0], 1.0 * inv[0][0] + 3.0 * inv[1][0]];
        assert!((back[0] - 1.0).abs() < 1e-12 && back[1].abs() < 1e-12);
    }

    #[test]
    fn a_two_light_roll_splits() {
        let (tungsten, cut) = split_light(&[0.0, 0.01, 0.02, 0.3, 0.31]);
        assert_eq!(tungsten, vec![false, false, false, true, true]);
        assert!((cut - 0.16).abs() < 1e-12);
    }
}
