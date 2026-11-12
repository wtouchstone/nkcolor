//! Nikon's Digital DEE (port step 3, 2026-11-11).
//!
//! The reference is `nkcolor/nikon/dee_core.py`, itself an exact port of the
//! DEE processor in `DRAGNKL1.dll`. This file follows the reference line by
//! line: each `f32` store of the reference is an `as f32` here, and each
//! float64 intermediate stays `f64`. The comments name the reference
//! function. `pow` calls go through `libm_pow`, as NumPy and Python call the
//! C library's `pow`.

// The negated comparisons copy NumPy's `np.where(x < k, ...)` on NaN.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use rayon::prelude::*;
use std::slice;

use crate::lch::libm_pow;
use crate::parallel;

const OK: i32 = 0;
const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;

const MAX_LEVELS: u32 = 5;
const EPSILON: f32 = f32::EPSILON; // 0x10059c34, 2^-23
const HIST_BINS: usize = 1024;
const BORDER: usize = 0;
/// The mask pyramid splits its rows over threads from this many pixels.
const PARALLEL_PIXELS: usize = 16_384;

#[inline]
fn f(value: f64) -> f32 {
    value as f32
}

#[inline]
fn d(value: f32) -> f64 {
    f64::from(value)
}

/// `_floor`: floor of a float64, as an integer.
#[inline]
fn floor_i64(value: f64) -> i64 {
    value.floor() as i64
}

// ---------------------------------------------------------------------------
// Phase 0

/// `luminance` for one pixel.
#[inline]
fn luminance(pixel: &[u16]) -> f32 {
    let r = f32::from(pixel[0]);
    let g = f64::from(pixel[1]);
    let b = f64::from(pixel[2]);
    let a1 = r * r;
    let t = f(g * g * 0.7);
    let a3 = f(b * b * 0.3);
    let s = f(d(a3) + d(t));
    let v = if a1 > s { a1 } else { s };
    f(d(v).sqrt())
}

/// `_reduce_axis_last` for one line of 16 values.
#[inline]
fn reduce16(x: &[f32; 16]) -> [f32; 9] {
    let x: [f64; 16] = x.map(d);
    let mut out = [0.0_f32; 9];
    out[0] = f(0.25 * x[1] + 0.5 * x[0]);
    for i in (2..16).step_by(2) {
        out[i / 2] = f((0.25 * x[i - 1] + 0.25 * x[i + 1]) + 0.5 * x[i]);
    }
    out[8] = f(0.25 * x[15]);
    out
}

/// `statistics`: phase 0 up to the float image before normalisation.
fn statistics(rgb: &[u16], height: usize, width: usize) -> Vec<f32> {
    let rh = height / 2;
    let rw = width / 2;
    let nby = height.div_ceil(16);
    let nbx = width.div_ceil(16);
    // Block (by, bx) gives its 9 by 9 reduction.
    let blocks: Vec<[[f32; 9]; 9]> = parallel::run(|| {
        (0..nby * nbx)
            .into_par_iter()
            .map(|index| {
                let (by, bx) = (index / nbx, index % nbx);
                let mut rows = [[0.0_f32; 9]; 16];
                for (r, row) in rows.iter_mut().enumerate() {
                    let y = by * 16 + r;
                    let mut line = [0.0_f32; 16];
                    if y < height {
                        for (c, value) in line.iter_mut().enumerate() {
                            let x = bx * 16 + c;
                            if x < width {
                                let at = (y * width + x) * 3;
                                *value = luminance(&rgb[at..at + 3]);
                            }
                        }
                    }
                    *row = reduce16(&line);
                }
                let mut red = [[0.0_f32; 9]; 9];
                for i in 0..9 {
                    let column: [f32; 16] = std::array::from_fn(|r| rows[r][i]);
                    let reduced = reduce16(&column);
                    for j in 0..9 {
                        red[j][i] = reduced[j];
                    }
                }
                red
            })
            .collect()
    });
    let red = |by: usize, bx: usize, j: usize, i: usize| blocks[by * nbx + bx][j][i];
    let aw = nbx * 8 + 9;
    let ah = nby * 8 + 9;
    let mut acc = vec![0.0_f32; ah * aw];
    for by in 0..nby {
        for bx in 0..nbx {
            for j in 1..9 {
                for i in 1..9 {
                    acc[(8 * by + j) * aw + 8 * bx + i] = red(by, bx, j, i);
                }
            }
        }
    }
    let add = |acc: &mut Vec<f32>, at: usize, value: f32| acc[at] = f(d(acc[at]) + d(value));
    for i in 1..8 {
        for by in 0..nby {
            for bx in 0..nbx {
                add(&mut acc, (8 * by) * aw + 8 * bx + i, red(by, bx, 0, i));
            }
        }
    }
    for j in 1..8 {
        for by in 0..nby {
            for bx in 0..nbx {
                add(&mut acc, (8 * by + j) * aw + 8 * bx, red(by, bx, j, 0));
            }
        }
    }
    for by in 1..nby {
        for bx in 0..nbx {
            add(&mut acc, (8 * by) * aw + 8 * bx, red(by - 1, bx, 8, 0));
        }
    }
    for by in 0..nby {
        for bx in 1..nbx {
            add(&mut acc, (8 * by) * aw + 8 * bx, red(by, bx - 1, 0, 8));
        }
    }
    for by in 0..nby {
        for bx in 0..nbx {
            add(&mut acc, (8 * by) * aw + 8 * bx, red(by, bx, 0, 0));
        }
    }
    let mut out = vec![0.0_f32; rh * rw];
    for y in 0..rh {
        out[y * rw..(y + 1) * rw].copy_from_slice(&acc[y * aw..y * aw + rw]);
    }
    for value in out.iter_mut().take(rw) {
        *value = f(d(*value) * 1.3333);
    }
    for y in 0..rh {
        out[y * rw] = f(d(out[y * rw]) * 1.3333);
    }
    out
}

fn max32(values: &[f32]) -> f32 {
    values.iter().copied().fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a })
}

fn min32(values: &[f32]) -> f32 {
    values.iter().copied().fold(f32::INFINITY, |a, b| if b < a { b } else { a })
}

/// `analyze`: the decoded luminance image and its maximum.
fn analyze(rgb: &[u16], height: usize, width: usize) -> (Vec<f32>, f32) {
    let acc = statistics(rgb, height, width);
    let mn = min32(&acc);
    let mx = max32(&acc);
    let rng = f(d(mx) - d(mn));
    let decoded: Vec<f32> = acc
        .iter()
        .map(|&value| {
            let code = if rng == 0.0 {
                0.0
            } else {
                d(f((d(value) - d(mn)) / d(rng) * 65535.0)).round_ties_even()
            };
            f(code * (1.0 / 65535.0) * d(rng) + d(mn))
        })
        .collect();
    let maximum = max32(&decoded);
    (decoded, maximum)
}

// ---------------------------------------------------------------------------
// Highlight (DH) LUT

/// `_histogram`.
fn histogram(values: &[f32]) -> [f32; HIST_BINS] {
    let scale = f(d(1023.0_f32) / d(65535.0_f32));
    let mut counts = [0_i64; HIST_BINS];
    for &value in values {
        let mut v = f(d(scale) * d(value) + 0.5);
        if !(v < 1023.0) {
            v = 1023.0;
        }
        if v <= 0.0 {
            v = 0.0;
        }
        counts[floor_i64(d(v)) as usize] += 1;
    }
    counts.map(|count| count.min(1 << 24) as f32)
}

/// `_hazard`: the cumulative share and the hazard curve.
fn hazard(mut hist: [f32; HIST_BINS], dh: f32) -> ([f32; HIST_BINS], [f32; HIST_BINS]) {
    let g4 = 4.0_f32;
    let mut out = [0.0_f32; HIST_BINS];
    let mut total = 0.0_f32;
    for &x in &hist {
        total = f(d(total) + d(x));
    }
    let mut rem = total;
    for i in (0..HIST_BINS).rev() {
        out[i] = if hist[i] == 0.0 { 0.0 } else { f(d(hist[i]) / d(rem) * d((i + 1) as f32)) };
        let tmp = f(d(rem) / d(total));
        rem = f(d(rem) - d(hist[i]));
        if rem < 0.0 {
            rem = 0.0;
        }
        hist[i] = tmp;
    }
    for i in 0..HIST_BINS {
        let c = d(hist[i]);
        let s = d(f(c * c));
        let y = f((1.0 - s) + s * d(out[i]));
        let dd = d(f(c - 0.5));
        let k = f((d(g4) - 1.0) * dd * dd * 4.0 + 1.0);
        let mut value = if hist[i] < 0.5 { y } else { f(d(y) * d(k)) };
        value = if value > 0.0 { f(libm_pow(d(value), d(dh))) } else { 0.0 };
        if value > 1.0 {
            value = f((d(value) + 1.0) * 0.5);
        }
        out[i] = value;
    }
    (hist, out)
}

/// `_cumulate`.
fn cumulate(curve: &[f32; HIST_BINS], gt: f32) -> [f32; HIST_BINS] {
    let mut a = *curve;
    let k = floor_i64(d(f(d(HIST_BINS as f32) * d(gt)))).clamp(0, HIST_BINS as i64) as usize;
    for value in a.iter_mut().take(k) {
        *value = 1.0;
    }
    let b = a;
    let mut total = 0.0_f32;
    for &x in &a {
        total = f(d(total) + d(x));
    }
    let t = f(d(total) - (d(a[HIST_BINS - 1]) + d(a[0])) * 0.5);
    let mut out = [0.0_f32; HIST_BINS];
    for i in 1..HIST_BINS {
        out[i] = f(((d(b[i]) + d(b[i - 1])) * 0.5) / d(t) + d(out[i - 1]));
    }
    out
}

/// `_lut_unit`: interpolate the LUT over 0..1 (float32 result).
#[inline]
fn lut_unit(lut: &[f32; HIST_BINS], x: f32) -> f32 {
    if !(x < 1.0) {
        return lut[HIST_BINS - 1];
    }
    if !(x > 0.0) {
        return lut[0];
    }
    let t = f((d(HIST_BINS as f32) - 1.0) * d(x));
    let i = floor_i64(d(t)).clamp(0, HIST_BINS as i64 - 2) as usize;
    let fraction = f(d(t) - d(i as f32));
    f((d(lut[i + 1]) - d(lut[i])) * d(fraction) + d(lut[i]))
}

/// `_lut_index`: interpolate the LUT over 0..1023 (float64 result).
#[inline]
fn lut_index(lut: &[f32; HIST_BINS], x: f32) -> f64 {
    if !(x < 1023.0) {
        return d(lut[1023]);
    }
    if !(x > 0.0) {
        return d(lut[0]);
    }
    let i = floor_i64(d(x)).clamp(0, 1022) as usize;
    let fraction = d(f(d(x) - d(i as f32)));
    (1.0 - fraction) * d(lut[i]) + fraction * d(lut[i + 1])
}

// ---------------------------------------------------------------------------
// Shadow (SB) mask pyramid

const INTERIOR_ORDER: [usize; 24] =
    [6, 7, 8, 11, 13, 16, 17, 18, 0, 1, 2, 3, 4, 5, 9, 10, 14, 15, 19, 20, 21, 22, 23, 24];

/// `_edge_filter` for one pixel.
#[inline]
#[allow(clippy::too_many_arguments)]
fn edge_pixel(src: &[f32], h: usize, w: usize, y: usize, x: usize, inv: f32, neg: f64, pos: f64) -> f32 {
    let top = y.min(2);
    let bottom = (h - 1 - y).min(2);
    let left = x.min(2);
    let right = (w - 1 - x).min(2);
    let ww = left + right + 1;
    let centre_index = top * ww + left;
    let c = d(src[y * w + x]);
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut m: Option<f32> = None;
    let interior = top == 2 && bottom == 2 && left == 2 && right == 2;
    let count = (top + bottom + 1) * ww;
    let mut visit = |index: usize| {
        let dy = (index / ww) as isize - top as isize;
        let dx = (index % ww) as isize - left as isize;
        let yy = (y as isize + dy) as usize;
        let xx = (x as isize + dx) as usize;
        let v = d(src[yy * w + xx]);
        let dd = d(f((v - c) * d(inv)));
        let t = if dd < 0.0 { f(-(neg * dd)) } else { f(pos * dd) };
        let weight = if t < 1.0 { f(1.0 - d(t)) } else { 0.0 };
        s1 = f(d(weight) * v + d(s1));
        s2 = f(d(weight) + d(s2));
        if dy.abs() <= 1 && dx.abs() <= 1 {
            m = Some(match m {
                None => weight,
                Some(current) => {
                    if current <= weight {
                        current
                    } else {
                        weight
                    }
                }
            });
        }
    };
    if interior {
        for index in INTERIOR_ORDER {
            visit(index);
        }
    } else {
        for index in 0..count {
            if index != centre_index {
                visit(index);
            }
        }
    }
    let m = m.unwrap_or(0.0);
    f((d(m) * d(s1) + c) / (d(m) * d(s2) + 1.0))
}

/// `_edge_filter`.
fn edge_filter(src: &[f32], h: usize, w: usize, coef: f32, g: f32) -> Vec<f32> {
    if coef == 0.0 || h == 0 || w == 0 {
        return src.to_vec();
    }
    let inv = f(1.0 / d(coef));
    let neg = d(g) + 1.0;
    let pos = 1.0 - d(g);
    let mut out = vec![0.0_f32; h * w];
    let apply = |(y, row): (usize, &mut [f32])| {
        for (x, value) in row.iter_mut().enumerate() {
            *value = edge_pixel(src, h, w, y, x, inv, neg, pos);
        }
    };
    // Each pixel reads up to 24 neighbours, so smaller images than the
    // general threshold already gain from threads.
    if h * w >= PARALLEL_PIXELS && parallel::threads() > 1 {
        parallel::run(|| out.par_chunks_mut(w).enumerate().for_each(apply));
    } else {
        out.chunks_mut(w).enumerate().for_each(apply);
    }
    out
}

/// `_cubic_weights`.
fn cubic_weights() -> [f32; 9] {
    let mut weights = [0.0_f32; 9];
    for (i, weight) in weights.iter_mut().enumerate() {
        let mut t = f(d(i as f32) * 0.5 - 2.0);
        t = f(d(t) + 2.0);
        let mut cubes = [0.0_f64; 4];
        for cube in cubes.iter_mut() {
            *cube = if t > 0.0 { d(f(libm_pow(d(t), 3.0))) } else { 0.0 };
            t = f(d(t) - 1.0);
        }
        let [p0, p1, p2, p3] = cubes;
        *weight = f((((p0 - p1 * 4.0) + p2 * 6.0) - p3 * 4.0) * d(f(1.0 / 6.0)));
    }
    weights
}

/// `_upsample`: BicubicUpsample, with its flat-buffer indexing.
fn upsample(src: &[f32], h2: usize, w2: usize, w: usize, h: usize, weights: &[f32; 9]) -> Vec<f32> {
    let wp = w2 + 4;
    let mut padded = vec![0.0_f32; (h2 + 4) * wp];
    for y in 0..h2 {
        let row = &mut padded[(y + 2) * wp..(y + 3) * wp];
        row[2..w2 + 2].copy_from_slice(&src[y * w2..(y + 1) * w2]);
        row[0] = src[y * w2];
        row[1] = src[y * w2];
        row[w2 + 2] = src[y * w2 + w2 - 1];
        row[w2 + 3] = src[y * w2 + w2 - 1];
    }
    let copy_row = |padded: &mut Vec<f32>, from: usize, to: usize| {
        let (source, target) = (from * wp, to * wp);
        padded.copy_within(source..source + wp, target);
    };
    copy_row(&mut padded, 2, 0);
    copy_row(&mut padded, 2, 1);
    copy_row(&mut padded, h2 + 1, h2 + 2);
    copy_row(&mut padded, h2 + 1, h2 + 3);
    let mut flat: Vec<f64> = padded.iter().map(|&value| d(value)).collect();
    flat.resize(flat.len() + 5 * wp + 8, 0.0);
    let mut out = vec![0.0_f32; h * w];
    const TAPS: [(usize, bool); 4] = [(6, false), (4, false), (2, false), (0, true)];
    let apply = |(r, row): (usize, &mut [f32])| {
        let (sr, pr) = (r >> 1, r & 1);
        for (c, value) in row.iter_mut().enumerate() {
            let (sc, pc) = (c >> 1, c & 1);
            let mut acc = 0.0_f32;
            for j in 0..4 {
                let wr = d(weights[2 - pr + 2 * j]);
                let base = (sr + 1 + j) * wp + sc + 1;
                for (k, (tap, order_last)) in TAPS.iter().enumerate() {
                    let wc = d(weights[tap + pc]);
                    let v = flat[base + k];
                    let term = if *order_last { (wr * v) * wc } else { (v * wc) * wr };
                    acc = f(term + d(acc));
                }
            }
            *value = acc;
        }
    };
    if h * w >= PARALLEL_PIXELS && parallel::threads() > 1 {
        parallel::run(|| out.par_chunks_mut(w).enumerate().for_each(apply));
    } else {
        out.chunks_mut(w).enumerate().for_each(apply);
    }
    out
}

/// `_level_coef`.
fn level_coef(p0: f32, p1: f32, level: u32) -> f32 {
    let x = f((d(p1) + 1.0) - d(level as f32));
    if x > 0.0 { f(d(f(d(f(d(x) / d(p1))).sqrt())) * d(p0)) } else { 0.0 }
}

struct Pyramid {
    p0: f32,
    p1: f32,
    p2: f32,
    weights: [f32; 9],
}

impl Pyramid {
    /// `_pyramid`.
    fn run(&self, a: &[f32], h: usize, w: usize, level: u32) -> Vec<f32> {
        let e = edge_filter(a, h, w, level_coef(self.p0, self.p1, level), self.p2);
        if level >= MAX_LEVELS {
            return e.iter().zip(a).map(|(&ev, &av)| f(d(ev) - d(av))).collect();
        }
        let (nh, nw) = (h >> 1, w >> 1);
        let mut n = vec![0.0_f32; nh * nw];
        for y in 0..nh {
            for x in 0..nw {
                n[y * nw + x] = e[(2 * y) * w + 2 * x];
            }
        }
        let r = self.run(&n, nh, nw, level + 1);
        let u = if r.is_empty() { vec![0.0_f32; h * w] } else { upsample(&r, nh, nw, w, h, &self.weights) };
        if level == 1 {
            u.iter().zip(&e).map(|(&uv, &ev)| f(d(uv) + d(ev))).collect()
        } else {
            e.iter()
                .zip(a)
                .zip(&u)
                .map(|((&ev, &av), &uv)| f(d(f(d(ev) - d(av))) + d(uv)))
                .collect()
        }
    }
}

/// `_depth_scale` (not the preview form).
fn depth_scale(width: usize, height: usize) -> f32 {
    let g = f(1.0 / libm_pow(d(3000.0_f32) * d(2000.0_f32), 0.5));
    let s = f(libm_pow((width * height) as f64, 0.5));
    let mut v = f(d(g) * d(s));
    v = f(libm_pow(d(v), 0.5));
    f(d(5.0_f32) * d(v))
}

// ---------------------------------------------------------------------------
// Phase 1

struct Plan {
    mask: Vec<f32>,
    multiplier: Option<Vec<f32>>,
    lut: [f32; HIST_BINS],
    gain: f32,
    maximum: f32,
    ratio: f32,
    mh: usize,
    mw: usize,
}

/// `plan`. None means the identity.
#[allow(clippy::too_many_arguments)]
fn plan(
    luminance: &[f32],
    mh: usize,
    mw: usize,
    maximum: f32,
    height: usize,
    width: usize,
    sb_value: f32,
    gt: u8,
    dh: u8,
) -> Option<Plan> {
    let gt_value = f(f64::from(gt) * d(0.003_921_568_859_368_563_f64 as f32));
    let dh_value = f(f64::from(dh) * 0.00392156862745098);
    if sb_value == 0.0 && dh_value == 0.0 {
        return None;
    }
    let mut a = luminance.to_vec();
    let lmax = maximum;
    let mut multiplier: Option<Vec<f32>> = None;
    let mut lut = [0.0_f32; HIST_BINS];
    let mut gain = 0.0_f32;
    if dh_value != 0.0 {
        let (cdf, curve) = hazard(histogram(&a), dh_value);
        lut = cumulate(&curve, gt_value);
        let mut idx = 0_usize;
        if cdf[0] < 0.5 {
            while idx < HIST_BINS {
                idx += 1;
                if idx >= HIST_BINS || !(cdf[idx] < 0.5) {
                    break;
                }
            }
        }
        gain = f(d(idx as f32) / (d(lut[idx.min(HIST_BINS - 1)]) * d(1023.0_f32)));
        let unit = d(f(1.0 / d(65535.0_f32)));
        let values: Vec<f32> = a
            .iter()
            .map(|&value| {
                let r = lut_unit(&lut, f(unit * d(value)));
                if sb_value != 0.0 {
                    let scaled = d(r) * d(lmax);
                    f(if scaled < 65535.0 { scaled } else { 65535.0 })
                } else {
                    r
                }
            })
            .collect();
        a = values.clone();
        multiplier = Some(values);
    }
    if sb_value != 0.0 {
        let pyramid = Pyramid {
            p0: f(65535.0 * 0.25),
            p1: depth_scale(width, height),
            p2: f(0.1),
            weights: cubic_weights(),
        };
        a = pyramid.run(&a, mh, mw, 1);
        a = pyramid.run(&a, mh, mw, 1);
        let mut hi = max32(&a);
        let mut lo = min32(&a);
        let k = 65535.0_f32;
        if !(hi < k) {
            hi = k;
        }
        if lo <= 0.0 {
            lo = 0.0;
        }
        let base = f((1.0 - d(sb_value)) * d(k));
        let g = d(k) * d(gt_value) - d(lo);
        let scale = if g > 1.0 { (d(hi) - d(base)) / g } else { d(hi) - d(base) };
        for value in a.iter_mut() {
            let mut v = (d(*value) - d(lo)) * scale + d(base);
            v = if v < d(hi) { v } else { d(hi) };
            v = if v > d(base) { v } else { d(base) };
            *value = f(v);
        }
        if let Some(values) = multiplier.as_mut() {
            for (m, &av) in values.iter_mut().zip(&a) {
                *m = if av == 0.0 { 1.0 } else { f(d(f(1.0 / d(av))) * d(*m)) };
            }
        }
    }
    let mask = if multiplier.is_some() { luminance.to_vec() } else { a };
    let ratio = f(mw as f64 / width as f64);
    Some(Plan { mask, multiplier, lut, gain, maximum: lmax, ratio, mh, mw })
}

/// `_sample` axis set-up for one coordinate: index, weight, next index.
#[inline]
fn axis(position: usize, ratio: f32, size: usize) -> (usize, f32, usize) {
    let fp = f(((position + BORDER) as f64) * d(ratio));
    let inside = fp < (size - 1) as f32;
    let index = if inside { floor_i64(d(fp)) as usize } else { size - 1 };
    let weight = if inside { f(d(fp) - d(index as f32)) } else { 0.0 };
    let next = if weight > 0.0 { index + 1 } else { index };
    (index, weight, next)
}

#[inline]
fn sample(mask: &[f32], mw: usize, y: (usize, f32, usize), x: (usize, f32, usize)) -> f32 {
    let (iy, wy, iy1) = y;
    let (ix, wx, ix1) = x;
    let p00 = d(mask[iy * mw + ix]);
    let p01 = d(mask[iy * mw + ix1]);
    let p10 = d(mask[iy1 * mw + ix]);
    let p11 = d(mask[iy1 * mw + ix1]);
    let wxd = d(wx);
    let a = d(f((p01 - p00) * wxd + p00));
    let b = d(f((p11 - p10) * wxd + p10));
    f((b - a) * d(wy) + a)
}

/// `apply_rows` for one row.
fn apply_row(plan: &Plan, input: &[u16], output: &mut [u16], y: usize, columns: &[(usize, f32, usize)]) {
    let row_axis = axis(y, plan.ratio, plan.mh);
    let k = f(d(1023.0_f32) / 65535.0);
    for (x, column) in columns.iter().enumerate() {
        let m32 = sample(&plan.mask, plan.mw, row_axis, *column);
        let m = d(m32);
        let valid = m > d(EPSILON);
        let inv = if valid { 1.0 / m } else { 0.0 };
        let mut extra = None;
        if let Some(multiplier) = &plan.multiplier {
            let m2 = sample(multiplier, plan.mw, row_axis, *column);
            let positive = m > 0.0;
            let lx = f(d(k) * m);
            let gain = (lut_index(&plan.lut, lx) * 1023.0) / (d(k) * if positive { m } else { 1.0 })
                * d(plan.gain);
            extra = Some((m2, positive, gain));
        }
        for c in 0..3 {
            let channel = f64::from(input[x * 3 + c]);
            let mut v = if valid { f(inv * channel) } else { 1.0 };
            if let Some((m2, positive, gain)) = extra {
                let g2 = if positive && v > 0.0 { f((d(v) - 1.0) * gain + 1.0) } else { v };
                v = if m2 > EPSILON { f(d(g2) * d(m2)) } else { 0.0 };
            }
            v = f(d(plan.maximum) * d(v));
            output[x * 3 + c] = if v > 65535.0 {
                65535
            } else if v <= 0.0 {
                0
            } else {
                floor_i64(d(v)) as u16
            };
        }
    }
}

/// DEE phase 0: the decoded luminance (`(height / 2) * (width / 2)`
/// values) and its maximum (`dee_core.analyze`).
///
/// # Safety
///
/// `rgb` must address `height * width * 3` words and `luminance`
/// `(height / 2) * (width / 2)` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_dee_analyze_rgb16(
    rgb: *const u16,
    height: usize,
    width: usize,
    luminance: *mut f32,
    maximum: *mut f32,
) -> i32 {
    if rgb.is_null() || luminance.is_null() || maximum.is_null() {
        return INVALID_POINTER;
    }
    if height < 2 || width < 2 {
        return INVALID_ARGUMENT;
    }
    let Some(words) = height.checked_mul(width).and_then(|value| value.checked_mul(3)) else {
        return INVALID_ARGUMENT;
    };
    let rgb = unsafe { slice::from_raw_parts(rgb, words) };
    let (decoded, top) = analyze(rgb, height, width);
    let target = unsafe { slice::from_raw_parts_mut(luminance, decoded.len()) };
    target.copy_from_slice(&decoded);
    unsafe { *maximum = top };
    OK
}

/// DEE phase 1 and the pixel pass (`dee_core.apply_positive` with a given
/// analysis). `sb_value` is the stored SB level (`_sb_stored(sb)`); `gt`
/// and `dh` are the DLL bytes. Returns 0 and writes the result; a neutral
/// setting copies the input.
///
/// # Safety
///
/// `rgb` and `output` must address `height * width * 3` words;
/// `luminance` must address `mh * mw` values.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nkcolor_dee_apply_rgb16(
    rgb: *const u16,
    output: *mut u16,
    height: usize,
    width: usize,
    luminance: *const f32,
    mh: usize,
    mw: usize,
    maximum: f32,
    gt: u8,
    dh: u8,
    sb_value: f32,
) -> i32 {
    if rgb.is_null() || output.is_null() || luminance.is_null() {
        return INVALID_POINTER;
    }
    if mh == 0 || mw == 0 || width == 0 {
        return INVALID_ARGUMENT;
    }
    let Some(words) = height.checked_mul(width).and_then(|value| value.checked_mul(3)) else {
        return INVALID_ARGUMENT;
    };
    let rgb = unsafe { slice::from_raw_parts(rgb, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let luminance = unsafe { slice::from_raw_parts(luminance, mh * mw) };
    let Some(plan) = plan(luminance, mh, mw, maximum, height, width, sb_value, gt, dh) else {
        output.copy_from_slice(rgb);
        return OK;
    };
    let columns: Vec<(usize, f32, usize)> = (0..width).map(|x| axis(x, plan.ratio, plan.mw)).collect();
    let row_words = width * 3;
    let apply = |(y, (input, result)): (usize, (&[u16], &mut [u16]))| {
        apply_row(&plan, input, result, y, &columns);
    };
    if parallel::should_parallel(height * width) {
        parallel::run(|| {
            rgb.par_chunks(row_words).zip(output.par_chunks_mut(row_words)).enumerate().for_each(apply)
        });
    } else {
        rgb.chunks(row_words).zip(output.chunks_mut(row_words)).enumerate().for_each(apply);
    }
    OK
}

/// The cubic weights, for the parity test (`dee_core._W9`).
///
/// # Safety
///
/// `output` must address 9 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_dee_cubic_weights(output: *mut f32) -> i32 {
    if output.is_null() {
        return INVALID_POINTER;
    }
    let target = unsafe { slice::from_raw_parts_mut(output, 9) };
    target.copy_from_slice(&cubic_weights());
    OK
}
