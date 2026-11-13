//! Automatic crop (port step 5, 2026-11-13): `nkcolor_webui.autocrop.detect`.
//!
//! The Python reference detects the film edges on a picture reduced to at
//! most 1800 pixels on its long side, with NumPy in float32 and OpenCV. This
//! module repeats each step on the same reduced picture, so the detected
//! bounds, confidence and angle keep the same bits. `opencv.rs` holds the
//! OpenCV routines. The NumPy steps follow NumPy 2.2, which ships: NumPy 2.2
//! takes a scalar percentile of float32 values in float32, where NumPy 1.24
//! took it in float64. The reference now computes those two percentiles by
//! name (`_percentile32`), so both NumPy versions give the NumPy 2.2 result.

pub mod opencv;

use std::slice;

use crate::npy;
use crate::prepare::{View, DTYPE_U16, DTYPE_U8};
use opencv::{Arith, Point};

const OK: i32 = 0;
const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;

const THRESHOLD_COUNT: f64 = 7.0;
const MIN_FILM_COVERAGE: f64 = 0.25;
const EDGE_MASK_LEVEL: f64 = 0.03;
const EDGE_BASE_LEVEL: f64 = 0.95;
const EDGE_BRIDGE: i32 = 8;
const EDGE_TRIM_CAP: f64 = 0.03;
const EDGE_CORE: f64 = 0.70;
const EDGE_MIN_SUPPORT: f64 = 0.45;
const EDGE_REBATE_MARGIN: f64 = 0.10;
const EDGE_SHADE_MARGIN: f64 = 0.16;
const EDGE_REBATE_STEP: f64 = 0.18;
const EDGE_REBATE_REF: usize = 60;
const EDGE_DEEP_CAP: f64 = 0.10;
const EDGE_DEEP_BRIDGE: i32 = 12;
const EDGE_DEEP_STRAIGHT: f64 = 0.025;
const EDGE_DEEP_FULL: f64 = 0.92;
const EDGE_STEP_SHARE: f64 = 0.45;
const EDGE_STEP_FLOOR: f64 = 0.06;
const EDGE_DEEP_OUTER_SPREAD: f64 = 0.15;
const FILM_RATIOS: [(f64, f64); 11] = [
    (1.0, 1.0), (3.0, 2.0), (2.0, 3.0), (4.0, 3.0), (3.0, 4.0), (5.0, 4.0), (4.0, 5.0), (6.0, 7.0),
    (7.0, 6.0), (65.0, 24.0), (24.0, 65.0),
];

/// ROI: top, bottom, left, right (lower bounds excluded).
type Roi = (i64, i64, i64, i64);

// ---------------------------------------------------------------------------
// NumPy helpers

/// Python's `round` of a float: half to even.
#[inline]
fn py_round(value: f64) -> i64 {
    value.round_ties_even() as i64
}

/// Python's `max(a, b)`: the first value unless the second is larger.
#[inline]
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python's `min(a, b)`: the first value unless the second is smaller.
#[inline]
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `np.median` of float32 values (NaN when empty). The slice is reordered.
fn median32(values: &mut [f32]) -> f32 {
    let n = values.len();
    if n == 0 {
        return f32::NAN;
    }
    let half = n / 2;
    let (_, high, _) = values.select_nth_unstable_by(half, f32::total_cmp);
    let high = *high;
    if n % 2 == 1 {
        return high;
    }
    let low = values[..half].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (low + high) / 2.0
}

/// `np.percentile(values, q)` of float32 values with a scalar Python `q`,
/// as NumPy 2.2 computes it: in float32.
fn percentile32(values: &mut [f32], q: f64) -> f32 {
    let n = values.len();
    let quantile = q as f32 / 100.0f32;
    let virtual_index = (n - 1) as f32 * quantile;
    let (previous, next, gamma) = if virtual_index >= (n - 1) as f32 {
        (n - 1, n - 1, (virtual_index as f64 + 1.0) as f32)
    } else {
        let below = virtual_index.floor();
        (below as usize, below as usize + 1, virtual_index - below)
    };
    let (_, a, rest) = values.select_nth_unstable_by(previous, f32::total_cmp);
    let a = *a;
    let b = if next == previous { a } else { rest.iter().copied().fold(f32::INFINITY, f32::min) };
    let difference = b - a;
    if gamma >= 0.5 { b - difference * (1.0f32 - gamma) } else { a + difference * gamma }
}

/// `np.percentile(values, (q1, q2))` of float32 values: NumPy makes the
/// quantiles float64, so the step between order statistics is float64.
fn percentiles32_pair(values: &mut [f32], q: [f64; 2]) -> [f64; 2] {
    let n = values.len();
    let mut result = [0.0f64; 2];
    for (slot, &q) in result.iter_mut().zip(q.iter()) {
        let quantile = q / 100.0;
        let virtual_index = (n - 1) as f64 * quantile;
        let (previous, next, gamma) = if virtual_index >= (n - 1) as f64 {
            (n - 1, n - 1, virtual_index + 1.0)
        } else {
            let below = virtual_index.floor();
            (below as usize, below as usize + 1, virtual_index - below)
        };
        let (_, a, rest) = values.select_nth_unstable_by(previous, f32::total_cmp);
        let a = *a;
        let b = if next == previous { a } else { rest.iter().copied().fold(f32::INFINITY, f32::min) };
        let difference = (b - a) as f64;
        *slot = if gamma >= 0.5 { b as f64 - difference * (1.0 - gamma) } else { a as f64 + difference * gamma };
    }
    result
}

/// `np.percentile(depth, 80)` of integer depths: float64.
fn percentile_int(values: &[i32], q: f64) -> f64 {
    let mut sorted: Vec<i32> = values.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    let quantile = q / 100.0;
    let virtual_index = (n - 1) as f64 * quantile;
    if virtual_index >= (n - 1) as f64 {
        return sorted[n - 1] as f64;
    }
    let below = virtual_index.floor();
    let previous = below as usize;
    let gamma = virtual_index - below;
    let a = sorted[previous];
    let b = sorted[previous + 1];
    let difference = (b - a) as f64;
    if gamma >= 0.5 { b as f64 - difference * (1.0 - gamma) } else { a as f64 + difference * gamma }
}

/// NumPy's float32 pairwise sum of a contiguous row (`np.add.reduce`).
fn pairwise32(values: &[f32]) -> f32 {
    let n = values.len();
    if n < 8 {
        let mut result = -0.0f32;
        for value in values {
            result += value;
        }
        result
    } else if n <= 128 {
        let mut r = [0.0f32; 8];
        r.copy_from_slice(&values[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += values[i + j];
            }
            i += 8;
        }
        let mut result = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            result += values[i];
            i += 1;
        }
        result
    } else {
        let mut half = n / 2;
        half -= half % 8;
        pairwise32(&values[..half]) + pairwise32(&values[half..])
    }
}

/// The float32 sum of a contiguous row as NumPy reduces it: blocks of 8192
/// values by pairwise summation, added in order.
fn sum32(values: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for chunk in values.chunks(8192) {
        total += pairwise32(chunk);
    }
    total
}

// ---------------------------------------------------------------------------
// The luminance picture

/// A float32 luminance picture, row major.
struct Luma {
    data: Vec<f32>,
    height: usize,
    width: usize,
}

impl Luma {
    #[inline]
    fn at(&self, row: usize, column: usize) -> f32 {
        self.data[row * self.width + column]
    }

    fn size(&self) -> usize {
        self.height * self.width
    }

    /// The values of rows `top..bottom`, columns `left..right`, in raster order.
    fn region(&self, top: usize, bottom: usize, left: usize, right: usize) -> Vec<f32> {
        let mut values = Vec::with_capacity(bottom.saturating_sub(top) * right.saturating_sub(left));
        for row in top..bottom {
            values.extend_from_slice(&self.data[row * self.width + left..row * self.width + right]);
        }
        values
    }
}

/// The reduced picture's samples as float32, before scaling.
trait Sample: Copy {
    fn value(self) -> f32;
    const MAX: f32;
}

impl Sample for u8 {
    fn value(self) -> f32 {
        self as f32
    }
    const MAX: f32 = 255.0;
}

impl Sample for u16 {
    fn value(self) -> f32 {
        self as f32
    }
    const MAX: f32 = 65535.0;
}

/// `_luminance`: float32 luminance of the reduced picture, scaled by its
/// 99.5 percentile and clipped to 0..2.
fn luminance<T: Sample>(view: &View<T>, channels: usize) -> Luma {
    let (height, width) = (view.height, view.width);
    let mut maximum = 0.0f32;
    for row in 0..height {
        for column in 0..width {
            for channel in 0..channels {
                maximum = maximum.max(view.at(row, column, channel).value());
            }
        }
    }
    let scale = maximum > 2.0;
    let read = |row: usize, column: usize, channel: usize| -> f32 {
        let value = view.at(row, column, channel).value();
        if scale { value / T::MAX } else { value }
    };
    let mut data = Vec::with_capacity(height * width);
    for row in 0..height {
        for column in 0..width {
            data.push(if channels == 1 {
                read(row, column, 0)
            } else {
                let red = 0.2126f32 * read(row, column, 0);
                let green = 0.7152f32 * read(row, column, 1);
                let blue = 0.0722f32 * read(row, column, 2);
                (red + green) + blue
            });
        }
    }
    let mut sorted = data.clone();
    let anchor = percentile32(&mut sorted, 99.5) as f64;
    let divisor = py_max(anchor, 1e-6) as f32;
    for value in data.iter_mut() {
        *value = (*value / divisor).max(0.0).min(2.0);
    }
    Luma { data, height, width }
}

/// `_fallback`: the rows and columns whose mean is below 0.96.
fn fallback<T: Sample>(view: &View<T>, channels: usize) -> Roi {
    let (height, width) = (view.height, view.width);
    let read = |row: usize, column: usize, channel: usize| view.at(row, column, channel).value() / T::MAX;
    let mut luma = Vec::with_capacity(height * width);
    for row in 0..height {
        for column in 0..width {
            luma.push(if channels == 1 {
                read(row, column, 0)
            } else {
                ((0.2126f32 * read(row, column, 0)) + (0.7152f32 * read(row, column, 1)))
                    + (0.0722f32 * read(row, column, 2))
            });
        }
    }
    let threshold = 0.96f32;
    let rows: Vec<usize> = (0..height)
        .filter(|&row| sum32(&luma[row * width..(row + 1) * width]) / (width as f32) < threshold)
        .collect();
    let mut column_sums = vec![0.0f32; width];
    for row in 0..height {
        for column in 0..width {
            column_sums[column] += luma[row * width + column];
        }
    }
    let columns: Vec<usize> =
        (0..width).filter(|&column| column_sums[column] / (height as f32) < threshold).collect();
    if rows.len() < 10 || columns.len() < 10 {
        return (0, height as i64, 0, width as i64);
    }
    (rows[0] as i64, *rows.last().unwrap() as i64, columns[0] as i64, *columns.last().unwrap() as i64)
}

// ---------------------------------------------------------------------------
// Detection steps

/// `_odd`.
fn odd(value: f64, low: i64, high: i64) -> usize {
    let size = py_round(value).max(low).min(high);
    let result = if size % 2 == 0 && size < high {
        size + 1
    } else if size % 2 == 0 {
        size - 1
    } else {
        size
    };
    result as usize
}

/// `_outer_ring`.
fn outer_ring(luma: &Luma) -> Vec<f32> {
    let (h, w) = (luma.height, luma.width);
    let short = h.min(w);
    let edge = (py_round(0.02 * short as f64).max(2) as usize).min((short / 2).max(1));
    let mut parts = luma.region(0, edge.min(h), 0, w);
    parts.extend(luma.region(h.saturating_sub(edge), h, 0, w));
    if h > 2 * edge {
        parts.extend(luma.region(edge, h - edge, 0, edge.min(w)));
        parts.extend(luma.region(edge, h - edge, w.saturating_sub(edge), w));
    }
    parts
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Polarity {
    Dark,
    Bright,
}

/// `_polarities`.
fn polarities(luma: &Luma, span: f64, ring: f64) -> Vec<Polarity> {
    let (h, w) = (luma.height as f64, luma.width as f64);
    let top = py_round(0.2 * h) as usize;
    let bottom = py_round(0.8 * h) as usize;
    let left = py_round(0.2 * w) as usize;
    let right = py_round(0.8 * w) as usize;
    let mut centre = luma.region(top, bottom.max(top), left, right.max(left));
    let difference = ring - median32(&mut centre) as f64;
    let gate = py_max(0.025, 0.05 * span);
    if difference > gate {
        vec![Polarity::Dark]
    } else if difference < -gate {
        vec![Polarity::Bright]
    } else {
        vec![Polarity::Dark, Polarity::Bright]
    }
}

/// `_levels`.
fn levels(low: f64, high: f64, polarity: Polarity) -> Vec<f64> {
    if high - low < 0.04 {
        return Vec::new();
    }
    let fractions: [f64; 7] = match polarity {
        Polarity::Dark => [0.35, 0.50, 0.62, 0.72, 0.80, 0.87, 0.93],
        Polarity::Bright => [0.07, 0.13, 0.20, 0.28, 0.38, 0.50, 0.65],
    };
    fractions.iter().map(|fraction| low + fraction * (high - low)).collect()
}

/// `_mask`: threshold the blurred luminance, close, then open.
fn mask(blurred: &[f32], height: usize, width: usize, threshold: f64, polarity: Polarity) -> Vec<u8> {
    let level = threshold as f32;
    let selected: Vec<u8> = blurred
        .iter()
        .map(|&value| {
            let on = match polarity {
                Polarity::Dark => value <= level,
                Polarity::Bright => value >= level,
            };
            if on { 255 } else { 0 }
        })
        .collect();
    let minimum = height.min(width) as f64;
    let close = odd(0.010 * minimum, 3, 21);
    let open = odd(0.003 * minimum, 3, 9);
    opencv::close_then_open(&selected, height, width, close, open)
}

/// `_order_quad`.
fn order_quad(quad: &[(f32, f32); 4]) -> [(f32, f32); 4] {
    let sums: Vec<f32> = quad.iter().map(|p| p.0 + p.1).collect();
    let differences: Vec<f32> = quad.iter().map(|p| p.1 - p.0).collect();
    let argmin = |values: &[f32]| {
        let mut best = 0;
        for i in 1..values.len() {
            if values[i] < values[best] {
                best = i;
            }
        }
        best
    };
    let argmax = |values: &[f32]| {
        let mut best = 0;
        for i in 1..values.len() {
            if values[i] > values[best] {
                best = i;
            }
        }
        best
    };
    [quad[argmin(&sums)], quad[argmin(&differences)], quad[argmax(&sums)], quad[argmax(&differences)]]
}

#[inline]
fn norm32(v: (f32, f32)) -> f32 {
    (v.0 * v.0 + v.1 * v.1).sqrt()
}

/// `_polygon_values`: the luminance inside a convex polygon.
fn polygon_values(luma: &Luma, polygon: &[(f32, f32); 4]) -> Vec<f32> {
    let (height, width) = (luma.height as i64, luma.width as i64);
    let mut min_x = polygon[0].0;
    let mut max_x = polygon[0].0;
    let mut min_y = polygon[0].1;
    let mut max_y = polygon[0].1;
    for p in &polygon[1..] {
        min_x = min_x.min(p.0);
        max_x = max_x.max(p.0);
        min_y = min_y.min(p.1);
        max_y = max_y.max(p.1);
    }
    let left = 0.max((min_x as f64).floor() as i64);
    let right = width.min((max_x as f64).ceil() as i64 + 1);
    let top = 0.max((min_y as f64).floor() as i64);
    let bottom = height.min((max_y as f64).ceil() as i64 + 1);
    if right <= left || bottom <= top {
        return Vec::new();
    }
    let local: Vec<(i64, i64)> = polygon
        .iter()
        .map(|p| {
            let x = (p.0 - left as f32).round_ties_even() as i32 as i64;
            let y = (p.1 - top as f32).round_ties_even() as i32 as i64;
            (x, y)
        })
        .collect();
    let (mask_width, mask_height) = ((right - left) as usize, (bottom - top) as usize);
    let mut mask = vec![0u8; mask_width * mask_height];
    opencv::fill_convex_poly(&mut mask, mask_width, mask_height, &local);
    let mut values = Vec::new();
    for row in 0..mask_height {
        for column in 0..mask_width {
            if mask[row * mask_width + column] != 0 {
                values.push(luma.at(top as usize + row, left as usize + column));
            }
        }
    }
    values
}

/// `_boundary_evidence`: (score, supported sides).
fn boundary_evidence(
    luma: &Luma,
    quad: &[(f32, f32); 4],
    polarity: Polarity,
    ring_median: f64,
    span: f64,
) -> (f64, usize) {
    let ordered = order_quad(quad);
    let mut shortest = f32::INFINITY;
    for i in 0..4 {
        let next = ordered[(i + 1) % 4];
        let length = norm32((next.0 - ordered[i].0, next.1 - ordered[i].1));
        if length < shortest || length.is_nan() {
            shortest = length;
        }
    }
    let band = (py_round(0.012 * py_max(1.0, shortest as f64)).min(24).max(2)) as f32;
    let band64 = band as f64;
    let contrast_gate = py_max(0.02, 0.04 * span);
    let contrast_scale = py_max(0.06, 0.20 * span);
    let ring_tolerance = py_max(0.06, 0.16 * span);
    let mut scores: Vec<f64> = Vec::new();
    for index in 0..4 {
        let start = ordered[index];
        let end = ordered[(index + 1) % 4];
        let vector = (end.0 - start.0, end.1 - start.1);
        let length = norm32(vector);
        if (length as f64) < 4.0 {
            continue;
        }
        let eight = 0.08f32;
        let inner_start = (start.0 + eight * vector.0, start.1 + eight * vector.1);
        let inner_end = (end.0 - eight * vector.0, end.1 - eight * vector.1);
        let inward = (-vector.1 / length, vector.0 / length);
        let step = (inward.0 * band, inward.1 * band);
        let inside = polygon_values(
            luma,
            &[inner_start, inner_end, (inner_end.0 + step.0, inner_end.1 + step.1), (inner_start.0 + step.0, inner_start.1 + step.1)],
        );
        let outside = polygon_values(
            luma,
            &[inner_start, inner_end, (inner_end.0 - step.0, inner_end.1 - step.1), (inner_start.0 - step.0, inner_start.1 - step.1)],
        );
        let expected = py_max(8.0, 0.20 * 0.84 * length as f64 * band64);
        if (inside.len() as f64) < expected || (outside.len() as f64) < expected {
            continue;
        }
        let mut inside = inside;
        let mut outside = outside;
        let inside_median = median32(&mut inside) as f64;
        let outside_median = median32(&mut outside) as f64;
        let contrast = match polarity {
            Polarity::Dark => outside_median - inside_median,
            Polarity::Bright => inside_median - outside_median,
        };
        let ring_delta = (outside_median - ring_median).abs();
        if contrast < contrast_gate || ring_delta > ring_tolerance {
            continue;
        }
        let first = (contrast / contrast_scale).max(0.0).min(1.0);
        let second = (1.0 - ring_delta / ring_tolerance).max(0.0).min(1.0);
        scores.push(0.75 * first + 0.25 * second);
    }
    let mut total = 0.0f64;
    for score in &scores {
        total += score;
    }
    (total / 4.0, scores.len())
}

struct Candidate {
    roi: Roi,
    score: f64,
    angle: f64,
    polarity: Polarity,
    trial: usize,
}

/// `_candidate_boxes`.
fn candidate_boxes(
    mask: &[u8],
    luma: &Luma,
    ring_median: f64,
    span: f64,
    polarity: Polarity,
    trial: usize,
    arith: Arith,
    out: &mut Vec<Candidate>,
) {
    let (height, width) = (luma.height, luma.width);
    let area = (height * width) as f64;
    let contours = opencv::find_contours(mask, height, width);
    let mut ranked: Vec<(f64, &Vec<Point>)> =
        contours.iter().map(|contour| (opencv::contour_area(contour), contour)).collect();
    // Python's stable sort, largest area first.
    ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let fused = arith.scalar_fused;
    for (contour_area, contour) in ranked.into_iter().take(12) {
        let rectangle = opencv::min_area_rect(contour, fused);
        let (rect_width, rect_height) = (rectangle.width as f64, rectangle.height as f64);
        let rect_area = rect_width * rect_height;
        if rect_area <= 0.0 {
            continue;
        }
        let coverage = rect_area / py_max(area, 1.0);
        let short = py_min(rect_width, rect_height);
        let long = py_max(rect_width, rect_height);
        let fill = contour_area / rect_area;
        let short_limit = py_max(8.0, 0.04 * height.min(width) as f64);
        if coverage < 0.08 || coverage > 1.02 || short < short_limit || long / py_max(short, 1.0) > 8.0 || fill < 0.30 {
            continue;
        }
        let quad = opencv::box_points(&rectangle, fused);
        let (boundary_score, supported) = boundary_evidence(luma, &quad, polarity, ring_median, span);
        if supported < 2 {
            continue;
        }
        let (x, y, box_width, box_height) = opencv::bounding_rect_f32(&quad);
        let (x, y, box_width, box_height) = (x as i64, y as i64, box_width as i64, box_height as i64);
        let roi = (0.max(y), (height as i64).min(y + box_height), 0.max(x), (width as i64).min(x + box_width));
        let edge = py_max(rect_width, rect_height);
        let mut longest = 0usize;
        let mut longest_norm = f32::NEG_INFINITY;
        let vectors: Vec<(f32, f32)> =
            (0..4).map(|i| (quad[(i + 1) % 4].0 - quad[i].0, quad[(i + 1) % 4].1 - quad[i].1)).collect();
        for (i, vector) in vectors.iter().enumerate() {
            let value = norm32(*vector);
            if value > longest_norm {
                longest_norm = value;
                longest = i;
            }
        }
        let vector = vectors[longest];
        let mut angle = (vector.1 as f64).atan2(vector.0 as f64) * (180.0 / std::f64::consts::PI);
        while angle >= 90.0 {
            angle -= 180.0;
        }
        while angle < -90.0 {
            angle += 180.0;
        }
        if angle > 45.0 {
            angle -= 90.0;
        } else if angle < -45.0 {
            angle += 90.0;
        }
        let rectangularity = ((fill - 0.30) / 0.65).max(0.0).min(1.0);
        let geometry = 0.70 * rectangularity + 0.30 * (supported as f64 / 4.0);
        let score = (boundary_score * geometry).max(0.0).min(1.0);
        out.push(Candidate { roi, score, angle: if edge != 0.0 { angle } else { 0.0 }, polarity, trial });
    }
}

/// `_iou`.
fn iou(first: Roi, second: Roi) -> f64 {
    let (top, bottom) = (first.0.max(second.0), first.1.min(second.1));
    let (left, right) = (first.2.max(second.2), first.3.min(second.3));
    let overlap = 0.max(bottom - top) * 0.max(right - left);
    let a = (first.1 - first.0) * (first.3 - first.2);
    let b = (second.1 - second.0) * (second.3 - second.2);
    overlap as f64 / py_max((a + b - overlap) as f64, 1.0)
}

/// `_edge_distance`.
fn edge_distance(first: Roi, second: Roi, height: usize, width: usize) -> f64 {
    let scales = [height.max(1) as i64, height.max(1) as i64, width.max(1) as i64, width.max(1) as i64];
    let a = [first.0, first.1, first.2, first.3];
    let b = [second.0, second.1, second.2, second.3];
    let mut result = f64::NEG_INFINITY;
    for i in 0..4 {
        let value = (a[i] - b[i]).abs() as f64 / scales[i] as f64;
        if i == 0 || value > result {
            result = value;
        }
    }
    result
}

/// Python slicing bounds `start:stop` of a sequence of `len` items.
fn slice_bounds(start: i64, stop: i64, len: usize) -> (usize, usize) {
    let len = len as i64;
    let fix = |value: i64| -> i64 { if value < 0 { (value + len).max(0) } else { value.min(len) } };
    let (a, b) = (fix(start), fix(stop));
    (a as usize, b.max(a) as usize)
}

/// `_surround_is_plausible`.
fn surround_is_plausible(luma: &Luma, roi: Roi) -> bool {
    let (height, width) = (luma.height, luma.width);
    let (top, bottom) = slice_bounds(roi.0, roi.1, height);
    let (left, right) = slice_bounds(roi.2, roi.3, width);
    let mut outside = Vec::with_capacity(luma.size());
    for row in 0..height {
        for column in 0..width {
            if !(row >= top && row < bottom && column >= left && column < right) {
                outside.push(luma.at(row, column));
            }
        }
    }
    if (outside.len() as f64) < 0.005 * luma.size() as f64 {
        return true;
    }
    let outside_median = median32(&mut outside.clone()) as f64;
    let outside_high = percentile32(&mut outside, 90.0) as f64;
    let inside_median = median32(&mut luma.region(top, bottom, left, right)) as f64;
    (outside_median >= 0.85 && outside_high >= 0.98)
        || (outside_median <= 0.30 && outside_median <= inside_median - 0.15)
}

/// `_trim_opaque_border`.
fn trim_opaque_border(luma: &Luma, roi: Roi) -> Roi {
    let (top, bottom) = slice_bounds(roi.0, roi.1, luma.height);
    let (left, right) = slice_bounds(roi.2, roi.3, luma.width);
    let (h, w) = (bottom - top, right - left);
    if h < 4 || w < 4 {
        return roi;
    }
    let level = 0.02f32;
    let mut row_counts = vec![0usize; h];
    let mut column_counts = vec![0usize; w];
    for row in 0..h {
        for column in 0..w {
            if luma.at(top + row, left + column) < level {
                row_counts[row] += 1;
                column_counts[column] += 1;
            }
        }
    }
    let row_black: Vec<f64> = row_counts.iter().map(|&count| count as f64 / w as f64).collect();
    let column_black: Vec<f64> = column_counts.iter().map(|&count| count as f64 / h as f64).collect();
    let run = |profile: &[f64], limit: i64, from_start: bool| -> i64 {
        let mut index = 0i64;
        while index < limit {
            let position = if from_start { index as usize } else { profile.len() - 1 - index as usize };
            if profile[position] < 0.70 {
                break;
            }
            index += 1;
        }
        if index >= limit { 0 } else { index }
    };
    let vertical_limit = py_round(0.20 * h as f64);
    let horizontal_limit = py_round(0.20 * w as f64);
    let trim_top = run(&row_black, vertical_limit, true);
    let trim_bottom = run(&row_black, vertical_limit, false);
    let trim_left = run(&column_black, horizontal_limit, true);
    let trim_right = run(&column_black, horizontal_limit, false);
    let refined = (roi.0 + trim_top, roi.1 - trim_bottom, roi.2 + trim_left, roi.3 - trim_right);
    if refined.1 <= refined.0 || refined.3 <= refined.2 { roi } else { refined }
}

/// One side of a crop box seen from its edge: `lines[i][j]` is the `i`-th
/// line in from the edge, `j`-th along it.
struct Lines<'a> {
    luma: &'a Luma,
    top: usize,
    left: usize,
    height: usize,
    width: usize,
    side: u8,
    offset: usize,
    count: usize,
    along: usize,
}

impl Lines<'_> {
    #[inline]
    fn at(&self, i: usize, j: usize) -> f32 {
        let j = j + self.offset;
        let (row, column) = match self.side {
            0 => (i, j),
            1 => (self.height - 1 - i, j),
            2 => (j, i),
            _ => (j, self.width - 1 - i),
        };
        self.luma.at(self.top + row, self.left + column)
    }
}

/// `_walk_border_depth`.
fn walk_border_depth(lines: &Lines, limit: usize, bridge: i32, relative_step: bool) -> Vec<i32> {
    let columns = lines.along;
    let head_rows = (limit + 1).min(lines.count);
    let reference_rows = EDGE_REBATE_REF.min(lines.count.saturating_sub(limit));
    let picture: Vec<f32> = (0..columns)
        .map(|j| {
            let mut values: Vec<f32> = (limit..limit + reference_rows).map(|i| lines.at(i, j)).collect();
            median32(&mut values)
        })
        .collect();
    let mask_level = EDGE_MASK_LEVEL as f32;
    let base_level = EDGE_BASE_LEVEL as f32;
    let rebate = EDGE_REBATE_MARGIN as f32;
    let shade = EDGE_SHADE_MARGIN as f32;
    let firm_at = |i: usize, j: usize| {
        let value = lines.at(i, j);
        value < mask_level || value > base_level
    };
    let border_at = |i: usize, j: usize| {
        let value = lines.at(i, j);
        firm_at(i, j) || value > picture[j] + rebate || value < picture[j] - shade
    };
    let mut depth = vec![0i32; columns];
    let mut last = vec![-1i32; columns];
    let mut soft = vec![false; columns];
    let mut alive = vec![true; columns];
    let mut firm_depth = vec![0i32; columns];
    let mut firm_last = vec![-1i32; columns];
    let mut firm_alive = vec![true; columns];
    for index in 0..head_rows {
        let i = index as i32;
        let mut any = false;
        for j in 0..columns {
            alive[j] &= (i - last[j]) <= bridge;
            firm_alive[j] &= (i - firm_last[j]) <= bridge;
            any |= alive[j] || firm_alive[j];
        }
        if !any {
            break;
        }
        for j in 0..columns {
            let firm = firm_at(index, j);
            if alive[j] && border_at(index, j) {
                last[j] = i;
                depth[j] = i + 1;
                soft[j] = !firm;
            }
            if firm_alive[j] && firm {
                firm_last[j] = i;
                firm_depth[j] = i + 1;
            }
        }
    }
    let ninety = 0.9f32;
    let step_floor = EDGE_STEP_FLOOR as f32;
    let step_share = EDGE_STEP_SHARE as f32;
    let fixed_gate = EDGE_REBATE_STEP as f32;
    (0..columns)
        .map(|j| {
            let mut peak = f32::NEG_INFINITY;
            let mut spans = vec![-1.0f32; limit];
            for (i, slot) in spans.iter_mut().enumerate() {
                if (i as i32) < depth[j] {
                    *slot = (lines.at(i + 3, j) - lines.at(i, j)).abs();
                }
                if *slot > peak || slot.is_nan() {
                    peak = *slot;
                }
            }
            if limit == 0 {
                peak = f32::NEG_INFINITY;
            }
            let level = ninety * peak;
            let peak_at = spans.iter().position(|&value| value >= level).unwrap_or(0) as i64;
            let resolved = (peak_at + 3).clamp(0, limit as i64) as i32;
            let gate = if relative_step {
                let mut outer = [lines.at(0, j), lines.at(1, j), lines.at(2, j)];
                let outer = median32(&mut outer);
                step_floor.max(step_share * (outer - picture[j]).abs())
            } else {
                fixed_gate
            };
            let value = if soft[j] { if peak >= gate { resolved } else { 0 } } else { depth[j] };
            value.max(firm_depth[j])
        })
        .collect()
}

/// `_pool_border_depth`.
fn pool_border_depth(depth: &[i32], limit: usize) -> i64 {
    let live = depth.iter().filter(|&&value| value > 0).count();
    if (live as f64 / depth.len() as f64) < EDGE_MIN_SUPPORT {
        return 0;
    }
    let value = percentile_int(depth, 80.0);
    py_min(limit as f64, value) as i64
}

/// `_border_edge_scatter`.
fn border_edge_scatter(depth: &[i32]) -> f64 {
    let indexes: Vec<f64> =
        depth.iter().enumerate().filter(|(_, value)| **value > 0).map(|(i, _)| i as f64).collect();
    if indexes.len() < 8 {
        return f64::INFINITY;
    }
    let values: Vec<f64> = depth.iter().filter(|&&value| value > 0).map(|&value| value as f64).collect();
    let step = (indexes.len() / 48).max(1);
    let sample_indexes: Vec<f64> = indexes.iter().step_by(step).copied().collect();
    let sample_values: Vec<f64> = values.iter().step_by(step).copied().collect();
    let mut slopes = Vec::new();
    for a in 0..sample_indexes.len() {
        for b in a + 1..sample_indexes.len() {
            let delta_index = sample_indexes[a] - sample_indexes[b];
            if delta_index != 0.0 {
                slopes.push((sample_values[a] - sample_values[b]) / delta_index);
            }
        }
    }
    let slope = if slopes.is_empty() { 0.0 } else { npy::median(&mut slopes) };
    let mut offsets: Vec<f64> = values.iter().zip(&indexes).map(|(v, i)| v - slope * i).collect();
    let intercept = npy::median(&mut offsets);
    let mut residuals: Vec<f64> =
        values.iter().zip(&indexes).map(|(v, i)| (v - (slope * i + intercept)).abs()).collect();
    npy::median(&mut residuals)
}

/// `_edge_depth`.
fn edge_depth(luma: &Luma, roi: (usize, usize, usize, usize), side: u8, limit: i64, deep_limit: i64) -> i64 {
    let (top, bottom, left, right) = roi;
    let (height, width) = (bottom - top, right - left);
    let (count, line_count) = if side < 2 { (height, width) } else { (width, height) };
    let margin = py_round((1.0 - EDGE_CORE) * 0.5 * line_count as f64) as usize;
    let (offset, along) = if line_count as i64 - 2 * margin as i64 >= 8 {
        (margin, line_count - 2 * margin)
    } else {
        (0, line_count)
    };
    let lines = Lines { luma, top, left, height, width, side, offset, count, along };
    if limit < 2 || (count as i64) < limit + 8 || along < 8 {
        return 0;
    }
    let limit_u = limit as usize;
    let near = pool_border_depth(&walk_border_depth(&lines, limit_u, EDGE_BRIDGE, false), limit_u);
    if deep_limit <= limit || (count as i64) < deep_limit + EDGE_REBATE_REF as i64 {
        return near;
    }
    let deep_u = deep_limit as usize;
    let deep = walk_border_depth(&lines, deep_u, EDGE_DEEP_BRIDGE, true);
    let far = pool_border_depth(&deep, deep_u);
    if far <= near || far as f64 >= EDGE_DEEP_FULL * deep_limit as f64 {
        return near;
    }
    if border_edge_scatter(&deep) > EDGE_DEEP_STRAIGHT * deep_limit as f64 {
        return near;
    }
    let mut outer: Vec<f32> = (0..along)
        .filter(|&j| deep[j] > 0)
        .map(|j| {
            let mut values = [lines.at(0, j), lines.at(1, j), lines.at(2, j)];
            median32(&mut values)
        })
        .collect();
    if outer.is_empty() {
        return near;
    }
    let centre = median32(&mut outer.clone());
    let mut spread: Vec<f32> = outer.iter_mut().map(|value| (*value - centre).abs()).collect();
    if median32(&mut spread) as f64 > EDGE_DEEP_OUTER_SPREAD {
        return near;
    }
    far
}

/// `_trim_edges`.
fn trim_edges(luma: &Luma, roi: Roi) -> Roi {
    let (top, bottom) = slice_bounds(roi.0, roi.1, luma.height);
    let (left, right) = slice_bounds(roi.2, roi.3, luma.width);
    let (h, w) = ((bottom - top) as f64, (right - left) as f64);
    if h < 16.0 || w < 16.0 {
        return roi;
    }
    let region = (top, bottom, left, right);
    let top_depth = edge_depth(luma, region, 0, py_round(EDGE_TRIM_CAP * h), py_round(EDGE_DEEP_CAP * h));
    let bottom_depth = edge_depth(luma, region, 1, py_round(EDGE_TRIM_CAP * h), py_round(EDGE_DEEP_CAP * h));
    let left_depth = edge_depth(luma, region, 2, py_round(EDGE_TRIM_CAP * w), py_round(EDGE_DEEP_CAP * w));
    let right_depth = edge_depth(luma, region, 3, py_round(EDGE_TRIM_CAP * w), py_round(EDGE_DEEP_CAP * w));
    let refined = (roi.0 + top_depth, roi.1 - bottom_depth, roi.2 + left_depth, roi.3 - right_depth);
    if ((refined.1 - refined.0) as f64) < 0.5 * h || ((refined.3 - refined.2) as f64) < 0.5 * w {
        return roi;
    }
    refined
}

/// `detect` on the reduced picture. Returns the bounds (left, top, right,
/// bottom as fractions), the confidence and the angle.
fn detect<T: Sample>(
    view: &View<T>,
    channels: usize,
    source_height: usize,
    source_width: usize,
    scale: f64,
    arith: Arith,
) -> ([f64; 4], f64, f64) {
    let luma = luminance(view, channels);
    let (height, width) = (luma.height, luma.width);
    let mut sorted = luma.data.clone();
    let [low, high] = percentiles32_pair(&mut sorted, [2.0, 98.0]);
    let span = high - low;
    let mut candidates: Vec<Candidate> = Vec::new();
    let ring_median = median32(&mut outer_ring(&luma)) as f64;
    if span >= 0.04 {
        let size = odd(0.004 * height.min(width) as f64, 3, 9);
        let blurred = opencv::gaussian_blur(&luma.data, height, width, size, arith);
        for polarity in polarities(&luma, span, ring_median) {
            for (trial, threshold) in levels(low, high, polarity).into_iter().enumerate() {
                let selected = mask(&blurred, height, width, threshold, polarity);
                candidate_boxes(&selected, &luma, ring_median, span, polarity, trial, arith, &mut candidates);
            }
        }
    }
    let mut best: Option<(f64, Roi, f64)> = None;
    // The surround check depends only on the box; clusters often agree.
    let mut surround: std::collections::HashMap<Roi, bool> = std::collections::HashMap::new();
    for candidate in &candidates {
        let cluster: Vec<&Candidate> = candidates
            .iter()
            .filter(|other| {
                other.polarity == candidate.polarity
                    && iou(candidate.roi, other.roi) >= 0.78
                    && edge_distance(candidate.roi, other.roi, height, width) <= 0.035
            })
            .collect();
        let mut trials: Vec<usize> = cluster.iter().map(|other| other.trial).collect();
        trials.sort_unstable();
        trials.dedup();
        if trials.len() < 3 {
            continue;
        }
        let edge = |pick: fn(&Roi) -> i64| -> i64 {
            let mut values: Vec<f64> = cluster.iter().map(|other| pick(&other.roi) as f64).collect();
            py_round(npy::median(&mut values))
        };
        let edges: Roi = (edge(|r| r.0), edge(|r| r.1), edge(|r| r.2), edge(|r| r.3));
        let coverage = ((edges.1 - edges.0) * (edges.3 - edges.2)) as f64 / luma.size() as f64;
        if coverage < MIN_FILM_COVERAGE
            || !*surround.entry(edges).or_insert_with(|| surround_is_plausible(&luma, edges))
        {
            continue;
        }
        let mut scores: Vec<f64> = cluster.iter().map(|other| other.score).collect();
        let confidence = 0.40 * py_min(1.0, trials.len() as f64 / THRESHOLD_COUNT)
            + 0.35 * py_min(1.0, npy::median(&mut scores))
            + 0.25;
        let mut angles: Vec<f64> = cluster.iter().map(|other| other.angle).collect();
        let angle = npy::median(&mut angles);
        if confidence >= 0.55 && best.is_none_or(|current| confidence > current.0) {
            best = Some((confidence, edges, angle));
        }
    }
    let (roi, confidence, angle) = match best {
        None => (fallback(view, channels), 0.0, 0.0),
        Some((confidence, edges, angle)) => (edges, confidence, angle),
    };
    let roi = trim_edges(&luma, trim_opaque_border(&luma, roi));
    let (mut top, mut bottom, mut left, mut right) = roi;
    let (source_height_i, source_width_i) = (source_height as i64, source_width as i64);
    if scale < 1.0 {
        top = 0.max(py_round(top as f64 / scale));
        bottom = source_height_i.min(py_round(bottom as f64 / scale));
        left = 0.max(py_round(left as f64 / scale));
        right = source_width_i.min(py_round(right as f64 / scale));
    }
    let (mut top, mut bottom, mut left, mut right) =
        (0.max(top + 2), source_height_i.min(bottom - 2), 0.max(left + 2), source_width_i.min(right - 2));
    let (crop_width, crop_height) = (right - left, bottom - top);
    if crop_width > 0 && crop_height > 0 {
        let detected_ratio = crop_width as f64 / crop_height as f64;
        let landscape = crop_width >= crop_height;
        let candidates: Vec<f64> = FILM_RATIOS
            .iter()
            .filter(|(w, h)| (w >= h) == landscape || w == h)
            .map(|(w, h)| w / h)
            .collect();
        let nearest = |reference: f64| -> f64 {
            let mut best = candidates[0];
            let mut best_distance = (reference.ln() - best.ln()).abs();
            for &value in &candidates[1..] {
                let distance = (reference.ln() - value.ln()).abs();
                if distance < best_distance {
                    best = value;
                    best_distance = distance;
                }
            }
            best
        };
        let mut target = nearest(detected_ratio);
        let image_ratio = source_width as f64 / source_height as f64;
        if detected_ratio.ln().abs() > image_ratio.ln().abs() && (image_ratio.ln() - target.ln()).abs() > 0.3 {
            target = nearest(image_ratio);
        }
        if detected_ratio > target {
            let target_width = crop_height as f64 * target;
            let adjusted_left = left as f64 + (crop_width as f64 - target_width) / 2.0;
            let adjusted_right = adjusted_left + target_width;
            left = adjusted_left.trunc() as i64;
            right = adjusted_right.trunc() as i64;
        } else if detected_ratio < target {
            let target_height = crop_width as f64 / target;
            let adjusted_top = top as f64 + (crop_height as f64 - target_height) / 2.0;
            let adjusted_bottom = adjusted_top + target_height;
            top = adjusted_top.trunc() as i64;
            bottom = adjusted_bottom.trunc() as i64;
        }
    }
    let bounds = [
        left as f64 / source_width as f64,
        top as f64 / source_height as f64,
        right as f64 / source_width as f64,
        bottom as f64 / source_height as f64,
    ];
    (bounds.map(|value| value.max(0.0).min(1.0)), confidence, angle)
}

/// `autocrop.detect` of a reduced picture.
///
/// `pixels` holds the picture reduced to the detection size (H by W by C,
/// C = 1 or C >= 3, 8-bit or 16-bit samples, strided); `source_height` and
/// `source_width` are the full picture's size and `scale` the reduction.
/// `result` receives the four bounds, the confidence and the angle.
///
/// # Safety
///
/// `pixels` must address the view; `result` 6 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_autocrop_detect(
    pixels: *const u8,
    dtype: u32,
    height: usize,
    width: usize,
    channels: usize,
    row_stride: usize,
    pixel_stride: usize,
    source_height: usize,
    source_width: usize,
    scale: f64,
    result: *mut f64,
) -> i32 {
    if pixels.is_null() || result.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width == 0 || source_height == 0 || source_width == 0 || !(channels == 1 || channels >= 3) {
        return INVALID_ARGUMENT;
    }
    let arith = Arith::host();
    let read = channels;
    let output = match dtype {
        DTYPE_U8 => {
            let Some(view) = (unsafe { View::new(pixels, height, width, row_stride, pixel_stride, read) }) else {
                return INVALID_ARGUMENT;
            };
            detect(&view, channels, source_height, source_width, scale, arith)
        }
        DTYPE_U16 => {
            let Some(view) =
                (unsafe { View::new(pixels as *const u16, height, width, row_stride, pixel_stride, read) })
            else {
                return INVALID_ARGUMENT;
            };
            detect(&view, channels, source_height, source_width, scale, arith)
        }
        _ => return INVALID_ARGUMENT,
    };
    let result = unsafe { slice::from_raw_parts_mut(result, 6) };
    result[..4].copy_from_slice(&output.0);
    result[4] = output.1;
    result[5] = output.2;
    OK
}

// ---------------------------------------------------------------------------
// Test entry points: each OpenCV routine alone, for the parity tests.

/// `cv::GaussianBlur(source, (size, size), 0)` of an H by W float32 picture.
///
/// # Safety
///
/// `source` and `output` must address `height * width` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_autocrop_test_blur(
    source: *const f32,
    height: usize,
    width: usize,
    size: usize,
    output: *mut f32,
) -> i32 {
    if source.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    if !matches!(size, 1 | 3 | 5 | 7 | 9) || height == 0 || width == 0 {
        return INVALID_ARGUMENT;
    }
    let source = unsafe { slice::from_raw_parts(source, height * width) };
    let blurred = opencv::gaussian_blur(source, height, width, size, Arith::host());
    unsafe { slice::from_raw_parts_mut(output, height * width) }.copy_from_slice(&blurred);
    OK
}

/// `cv::morphologyEx` close (`close` square) then open (`open` square).
///
/// # Safety
///
/// `mask` and `output` must address `height * width` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_autocrop_test_morphology(
    mask: *const u8,
    height: usize,
    width: usize,
    close: usize,
    open: usize,
    output: *mut u8,
) -> i32 {
    if mask.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    let mask = unsafe { slice::from_raw_parts(mask, height * width) };
    let result = opencv::close_then_open(mask, height, width, close, open);
    unsafe { slice::from_raw_parts_mut(output, height * width) }.copy_from_slice(&result);
    OK
}

/// `cv::findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)`, each contour's
/// `cv::contourArea`, `cv::minAreaRect` and `cv::boxPoints`.
///
/// `points` receives every contour's points (x, y pairs, in order) up to
/// `capacity` points; `counts` each contour's point count, up to
/// `max_contours`; `rects` five float32 values per contour (centre x, y,
/// width, height, angle); `boxes` eight float32 values per contour; `areas`
/// one float64 per contour. `found` receives the number of contours and
/// `total` the number of points.
///
/// # Safety
///
/// Every pointer must address its stated values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_autocrop_test_contours(
    mask: *const u8,
    height: usize,
    width: usize,
    points: *mut i32,
    capacity: usize,
    counts: *mut usize,
    rects: *mut f32,
    boxes: *mut f32,
    areas: *mut f64,
    max_contours: usize,
    found: *mut usize,
    total: *mut usize,
) -> i32 {
    if mask.is_null() || points.is_null() || counts.is_null() || rects.is_null() || boxes.is_null() || areas.is_null() {
        return INVALID_POINTER;
    }
    let mask = unsafe { slice::from_raw_parts(mask, height * width) };
    let contours = opencv::find_contours(mask, height, width);
    let point_total: usize = contours.iter().map(|c| c.len()).sum();
    unsafe {
        *found = contours.len();
        *total = point_total;
    }
    if contours.len() > max_contours || point_total > capacity {
        return INVALID_ARGUMENT;
    }
    let points = unsafe { slice::from_raw_parts_mut(points, 2 * capacity) };
    let counts = unsafe { slice::from_raw_parts_mut(counts, max_contours) };
    let rects = unsafe { slice::from_raw_parts_mut(rects, 5 * max_contours) };
    let boxes = unsafe { slice::from_raw_parts_mut(boxes, 8 * max_contours) };
    let areas = unsafe { slice::from_raw_parts_mut(areas, max_contours) };
    let fused = Arith::host().scalar_fused;
    let mut at = 0;
    for (index, contour) in contours.iter().enumerate() {
        counts[index] = contour.len();
        for point in contour {
            points[2 * at] = point.x;
            points[2 * at + 1] = point.y;
            at += 1;
        }
        areas[index] = opencv::contour_area(contour);
        let rect = opencv::min_area_rect(contour, fused);
        rects[5 * index..5 * index + 5].copy_from_slice(&[rect.cx, rect.cy, rect.width, rect.height, rect.angle]);
        let corners = opencv::box_points(&rect, fused);
        for (corner, value) in corners.iter().enumerate() {
            boxes[8 * index + 2 * corner] = value.0;
            boxes[8 * index + 2 * corner + 1] = value.1;
        }
    }
    OK
}

/// `cv::minAreaRect` and `cv::boxPoints` of `count` integer points, and the
/// float32 `cv::boundingRect` of the box.
///
/// # Safety
///
/// `points` must address `2 * count` values; `rect` 5; `corners` 8; `bounds` 4.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_autocrop_test_min_area_rect(
    points: *const i32,
    count: usize,
    rect: *mut f32,
    corners: *mut f32,
    bounds: *mut i32,
) -> i32 {
    if points.is_null() || rect.is_null() || corners.is_null() || bounds.is_null() || count == 0 {
        return INVALID_POINTER;
    }
    let values = unsafe { slice::from_raw_parts(points, 2 * count) };
    let points: Vec<Point> = values.chunks_exact(2).map(|pair| Point { x: pair[0], y: pair[1] }).collect();
    let fused = Arith::host().scalar_fused;
    let result = opencv::min_area_rect(&points, fused);
    unsafe { slice::from_raw_parts_mut(rect, 5) }
        .copy_from_slice(&[result.cx, result.cy, result.width, result.height, result.angle]);
    let quad = opencv::box_points(&result, fused);
    let out = unsafe { slice::from_raw_parts_mut(corners, 8) };
    for (corner, value) in quad.iter().enumerate() {
        out[2 * corner] = value.0;
        out[2 * corner + 1] = value.1;
    }
    let (x, y, w, h) = opencv::bounding_rect_f32(&quad);
    unsafe { slice::from_raw_parts_mut(bounds, 4) }.copy_from_slice(&[x, y, w, h]);
    OK
}

/// `cv::fillConvexPoly(mask, points, 1)` on a zeroed `height` by `width` mask.
///
/// # Safety
///
/// `points` must address `2 * count` values; `mask` `height * width` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_autocrop_test_fill(
    points: *const i32,
    count: usize,
    height: usize,
    width: usize,
    mask: *mut u8,
) -> i32 {
    if points.is_null() || mask.is_null() {
        return INVALID_POINTER;
    }
    let values = unsafe { slice::from_raw_parts(points, 2 * count) };
    let polygon: Vec<(i64, i64)> = values.chunks_exact(2).map(|pair| (pair[0] as i64, pair[1] as i64)).collect();
    let mask = unsafe { slice::from_raw_parts_mut(mask, height * width) };
    mask.fill(0);
    opencv::fill_convex_poly(mask, width, height, &polygon);
    OK
}
