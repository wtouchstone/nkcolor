//! Colour fringe correction measured from each picture: the Rust port of
//! `nkcolor.lens_fringe` (2026-11-11).
//!
//! The steps follow the Python reference operation by operation, in the same
//! precision (float32 pixels, float64 sums and phase correlation). The image
//! operations that the reference takes from OpenCV are written here with
//! OpenCV's own arithmetic: the Gaussian kernel and its separable filter
//! with mirrored borders, the area reduction, the bilinear and bicubic
//! resampling on OpenCV's 1/32 pixel grid, and the phase correlation with a
//! Hann window and a 5 by 5 weighted peak. The results come close to the
//! reference, but not to the bit: the order of some float32 sums differs.
//! `tests/test_lens_fringe_native.py` states the agreement.

use crate::parallel;
use rayon::prelude::*;
use std::sync::OnceLock;

pub const GRID_LONG: usize = 8;
pub const GRID_SHORT: usize = 6;
const DETAIL_SIGMA: f64 = 3.0;
const WIDE_SIGMA: f64 = 25.0;
const DETAIL_LEAST: f32 = 0.04;
const NEUTRAL_LOG: f32 = 0.25;
const LEAST_PIXELS: i64 = 1500;
const LEAST_RESPONSE: f64 = 0.15;
const LOSS_FULL: f64 = 0.25;
const DETAIL_FACTOR: f64 = 5.0;
const DETAIL_MIN: f64 = 2.0;
const DETAIL_MAX: f64 = 16.0;
const BLURS: [f64; 7] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0];
const CHANNELS: [usize; 2] = [0, 2];
const WIDE_STEP: usize = 4;
const TAB: i32 = 32;

// ---------------------------------------------------------------------------
// Pictures and planes

/// A view of the first three channels of a rendered picture, strides in samples.
#[derive(Clone, Copy)]
pub struct Image {
    pub pixels: *const u16,
    pub height: usize,
    pub width: usize,
    pub row_stride: usize,
    pub pixel_stride: usize,
}

unsafe impl Send for Image {}
unsafe impl Sync for Image {}

impl Image {
    #[inline]
    fn get(&self, row: usize, column: usize, channel: usize) -> u16 {
        unsafe {
            *self
                .pixels
                .add(row * self.row_stride + column * self.pixel_stride + channel)
        }
    }

    /// One channel in linear light.
    #[inline]
    fn linear(&self, row: usize, column: usize, channel: usize) -> f32 {
        linear_table()[self.get(row, column, channel) as usize]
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

/// One float32 channel, rows one after another.
#[derive(Clone)]
struct Plane {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

impl Plane {
    fn new(width: usize, height: usize) -> Plane {
        Plane { width, height, data: vec![0.0; width * height] }
    }

    fn from_fn(width: usize, height: usize, value: impl Fn(usize, usize) -> f32) -> Plane {
        let mut data = Vec::with_capacity(width * height);
        for row in 0..height {
            for column in 0..width {
                data.push(value(row, column));
            }
        }
        Plane { width, height, data }
    }

    fn crop(&self, top: usize, left: usize, height: usize, width: usize) -> Plane {
        let mut data = Vec::with_capacity(width * height);
        for row in top..top + height {
            data.extend_from_slice(&self.data[row * self.width + left..row * self.width + left + width]);
        }
        Plane { width, height, data }
    }
}

// ---------------------------------------------------------------------------
// sRGB encoding

/// `to_linear` for every 16-bit code, in float32 as NumPy computes it.
fn linear_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..65_536u32)
            .map(|code| {
                let v = code as f32 / 65535.0f32;
                if v <= 0.04045f32 {
                    v / 12.92f32
                } else {
                    ((v + 0.055f32) / 1.055f32).powf(2.4f32)
                }
            })
            .collect()
    })
}

/// `from_linear` for one value: sRGB encoding in float32, rounded half to even.
#[inline]
fn encode(value: f32) -> u16 {
    let v = value.clamp(0.0, 1.0);
    let v = if v <= 0.0031308f32 {
        v * 12.92f32
    } else {
        1.055f32 * v.powf(1.0f32 / 2.4f32) - 0.055f32
    };
    (v * 65535.0f32).round_ties_even().clamp(0.0, 65535.0) as u16
}

// ---------------------------------------------------------------------------
// Gaussian blur (OpenCV `GaussianBlur`, float32, BORDER_REFLECT)

/// `borderInterpolate` with BORDER_REFLECT (fedcba|abcdef|fedcba).
#[inline]
fn reflect(mut p: isize, len: usize) -> usize {
    let n = len as isize;
    if n == 1 {
        return 0;
    }
    while p < 0 || p >= n {
        if p < 0 {
            p = -p - 1;
        } else {
            p = n - 1 - (p - n);
        }
    }
    p as usize
}

/// OpenCV's Gaussian kernel for a float32 picture: size round(8 sigma + 1) | 1.
fn kernel(sigma: f64) -> Vec<f32> {
    let size = ((sigma * 8.0 + 1.0).round_ties_even() as i64 | 1) as usize;
    let half = (size - 1) / 2;
    let scale = -0.125 / (sigma * sigma);
    let mut values = Vec::with_capacity(half);
    let mut sum = 0.0f64;
    let mut x = 1 - size as i64;
    for _ in 0..half {
        let t = ((x * x) as f64 * scale).exp();
        values.push(t);
        sum += t;
        x += 2;
    }
    sum = sum * 2.0 + 1.0;
    let mul = 1.0 / sum;
    let mut out = vec![0.0f32; size];
    for (index, value) in values.iter().enumerate() {
        let t = (value * mul) as f32;
        out[index] = t;
        out[size - 1 - index] = t;
    }
    out[half] = mul as f32;
    out
}

/// The horizontal pass for one row.
fn blur_row(source: &[f32], taps: &[f32], padded: &mut Vec<f32>, out: &mut [f32]) {
    let width = source.len();
    let size = taps.len();
    let half = size / 2;
    padded.clear();
    for index in 0..width + 2 * half {
        padded.push(source[reflect(index as isize - half as isize, width)]);
    }
    if size == 1 {
        out.copy_from_slice(source);
        return;
    }
    if size <= 5 {
        // SymmRowSmallFilter: k0 S0 + k1 (S-1 + S1) + k2 (S-2 + S2)
        let k0 = taps[half];
        let k1 = taps[half + 1];
        if size == 3 {
            for x in 0..width {
                let c = x + half;
                out[x] = k0 * padded[c] + k1 * (padded[c - 1] + padded[c + 1]);
            }
        } else {
            let k2 = taps[half + 2];
            for x in 0..width {
                let c = x + half;
                out[x] = k0 * padded[c] + k1 * (padded[c - 1] + padded[c + 1])
                    + k2 * (padded[c - 2] + padded[c + 2]);
            }
        }
        return;
    }
    let first = taps[0];
    for (o, p) in out.iter_mut().zip(&padded[..width]) {
        *o = first * p;
    }
    for (k, &tap) in taps.iter().enumerate().skip(1) {
        for (o, p) in out.iter_mut().zip(&padded[k..k + width]) {
            *o += tap * p;
        }
    }
}

/// The vertical pass for one output row: k0 S0 + sum k_i (S_i + S_-i).
fn blur_column_row(rows: &[f32], width: usize, height: usize, taps: &[f32], row: usize, out: &mut [f32]) {
    let half = taps.len() / 2;
    let centre = &rows[row * width..(row + 1) * width];
    let k0 = taps[half];
    for (o, c) in out.iter_mut().zip(centre) {
        *o = k0 * c;
    }
    for k in 1..=half {
        let up = reflect(row as isize - k as isize, height);
        let down = reflect(row as isize + k as isize, height);
        let a = &rows[down * width..(down + 1) * width];
        let b = &rows[up * width..(up + 1) * width];
        let tap = taps[half + k];
        for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
            *o += tap * (a + b);
        }
    }
}

/// `cv2.GaussianBlur(x, (0, 0), sigma, borderType=BORDER_REFLECT)` for a
/// float32 plane; `sigma <= 0` returns a copy (`_blur`).
fn blur(source: &Plane, sigma: f64, parallel: bool) -> Plane {
    if sigma <= 0.0 {
        return source.clone();
    }
    let (width, height) = (source.width, source.height);
    let taps = kernel(sigma);
    let row_taps: Vec<f32> = if width == 1 { vec![1.0] } else { taps.clone() };
    let column_taps: Vec<f32> = if height == 1 { vec![1.0] } else { taps };
    if row_taps.len() == 1 && column_taps.len() == 1 {
        return source.clone();
    }
    let mut rows = vec![0.0f32; width * height];
    let mut out = vec![0.0f32; width * height];
    if parallel && parallel::should_parallel(width * height) {
        rows.par_chunks_mut(width).enumerate().for_each_init(Vec::new, |padded, (row, line)| {
            blur_row(&source.data[row * width..(row + 1) * width], &row_taps, padded, line);
        });
        out.par_chunks_mut(width).enumerate().for_each(|(row, line)| {
            blur_column_row(&rows, width, height, &column_taps, row, line);
        });
    } else {
        let mut padded = Vec::new();
        for (row, line) in rows.chunks_mut(width).enumerate() {
            blur_row(&source.data[row * width..(row + 1) * width], &row_taps, &mut padded, line);
        }
        for (row, line) in out.chunks_mut(width).enumerate() {
            blur_column_row(&rows, width, height, &column_taps, row, line);
        }
    }
    Plane { width, height, data: out }
}

// ---------------------------------------------------------------------------
// Area reduction (OpenCV `resize`, INTER_AREA, float32)

/// One axis of OpenCV's general area reduction: (output, input, weight).
fn area_table(source: usize, target: usize, scale: f64) -> Vec<(usize, usize, f32)> {
    let mut table = Vec::new();
    for dx in 0..target {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell = scale.min(source as f64 - fsx1);
        let mut sx1 = fsx1.ceil() as i64;
        let mut sx2 = fsx2.floor() as i64;
        sx2 = sx2.min(source as i64 - 1);
        sx1 = sx1.min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 {
            table.push((dx, (sx1 - 1) as usize, ((sx1 as f64 - fsx1) / cell) as f32));
        }
        for sx in sx1..sx2 {
            table.push((dx, sx as usize, (1.0 / cell) as f32));
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            table.push((dx, sx2 as usize, ((fsx2 - sx2 as f64).min(1.0).min(cell) / cell) as f32));
        }
    }
    table
}

/// `cv2.resize(x, (width, height), interpolation=cv2.INTER_AREA)` for a
/// reduction, one channel read through `value(row, column)`.
fn resize_area(
    source_height: usize,
    source_width: usize,
    height: usize,
    width: usize,
    value: &(impl Fn(usize, usize) -> f32 + Sync),
) -> Plane {
    let scale_x = 1.0 / (width as f64 / source_width as f64);
    let scale_y = 1.0 / (height as f64 / source_height as f64);
    let iscale_x = scale_x.round_ties_even() as usize;
    let iscale_y = scale_y.round_ties_even() as usize;
    let fast = (scale_x - iscale_x as f64).abs() < f64::EPSILON
        && (scale_y - iscale_y as f64).abs() < f64::EPSILON;
    if fast {
        let area = iscale_x * iscale_y;
        let scale = 1.0f32 / area as f32;
        let mut data = vec![0.0f32; width * height];
        data.par_chunks_mut(width).enumerate().for_each(|(dy, line)| {
            let sy0 = dy * iscale_y;
            for (dx, out) in line.iter_mut().enumerate() {
                let sx0 = dx * iscale_x;
                let mut sum = 0.0f32;
                let mut k = 0;
                let sample = |k: usize| value(sy0 + k / iscale_x, sx0 + k % iscale_x);
                while k + 4 <= area {
                    sum += sample(k) + sample(k + 1) + sample(k + 2) + sample(k + 3);
                    k += 4;
                }
                while k < area {
                    sum += sample(k);
                    k += 1;
                }
                *out = sum * scale;
            }
        });
        return Plane { width, height, data };
    }
    let xtab = area_table(source_width, width, scale_x);
    let ytab = area_table(source_height, height, scale_y);
    let mut data = vec![0.0f32; width * height];
    let mut buf = vec![0.0f32; width];
    let mut sum = vec![0.0f32; width];
    let mut previous = ytab[0].0;
    for &(dy, sy, beta) in &ytab {
        buf.iter_mut().for_each(|v| *v = 0.0);
        for &(dx, sx, alpha) in &xtab {
            buf[dx] += value(sy, sx) * alpha;
        }
        if dy != previous {
            data[previous * width..(previous + 1) * width].copy_from_slice(&sum);
            for dx in 0..width {
                sum[dx] = beta * buf[dx];
            }
            previous = dy;
        } else {
            for dx in 0..width {
                sum[dx] += beta * buf[dx];
            }
        }
    }
    data[previous * width..(previous + 1) * width].copy_from_slice(&sum);
    Plane { width, height, data }
}

// ---------------------------------------------------------------------------
// The wide-area blur (`_wide_small`, `_wide_at`)

/// OpenCV's bilinear weights on the 1/32 pixel grid (`BilinearTab_f`).
fn bilinear_table() -> &'static [[f32; 4]] {
    static TABLE: OnceLock<Vec<[f32; 4]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let step = 1.0f32 / TAB as f32;
        let one = |i: i32| [1.0f32 - i as f32 * step, i as f32 * step];
        let mut table = Vec::with_capacity((TAB * TAB) as usize);
        for i in 0..TAB {
            let vy = one(i);
            for j in 0..TAB {
                let vx = one(j);
                table.push([vy[0] * vx[0], vy[0] * vx[1], vy[1] * vx[0], vy[1] * vx[1]]);
            }
        }
        table
    })
}

/// OpenCV's bicubic weights on the 1/32 pixel grid (`BicubicTab_f`).
fn bicubic_table() -> &'static [[f32; 16]] {
    static TABLE: OnceLock<Vec<[f32; 16]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let step = 1.0f32 / TAB as f32;
        let cubic = |i: i32| {
            let x = i as f32 * step;
            let a = -0.75f32;
            let c0 = ((a * (x + 1.0) - 5.0 * a) * (x + 1.0) + 8.0 * a) * (x + 1.0) - 4.0 * a;
            let c1 = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
            let c2 = ((a + 2.0) * (1.0 - x) - (a + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
            let c3 = 1.0f32 - c0 - c1 - c2;
            [c0, c1, c2, c3]
        };
        let mut table = Vec::with_capacity((TAB * TAB) as usize);
        for i in 0..TAB {
            let vy = cubic(i);
            for j in 0..TAB {
                let vx = cubic(j);
                let mut w = [0.0f32; 16];
                for k1 in 0..4 {
                    for k2 in 0..4 {
                        w[k1 * 4 + k2] = vy[k1] * vx[k2];
                    }
                }
                table.push(w);
            }
        }
        table
    })
}

/// The wide-area blur of the three channels on a copy reduced 4 times, and
/// the map that reads it back at full size (`cv2.remap`, INTER_LINEAR,
/// BORDER_REPLICATE, map coordinates rounded to 1/32 pixel).
struct Wide {
    planes: [Plane; 3],
    columns: Vec<(i32, i32)>,
    rows: Vec<(i32, i32)>,
}

impl Wide {
    fn new(height: usize, width: usize, px: f64, value: &(impl Fn(usize, usize, usize) -> f32 + Sync)) -> Wide {
        let small_height = (height / WIDE_STEP).max(1);
        let small_width = (width / WIDE_STEP).max(1);
        let planes = [0usize, 1, 2].map(|channel| {
            let small = resize_area(height, width, small_height, small_width, &|r, c| value(r, c, channel));
            blur(&small, WIDE_SIGMA * px / WIDE_STEP as f64, true)
        });
        // full pixel p sits at small coordinate (p + 0.5) * small / full - 0.5
        let map = |full: usize, small: usize| -> Vec<(i32, i32)> {
            (0..full)
                .map(|p| {
                    let coordinate = ((p as f64 + 0.5) * small as f64 / full as f64 - 0.5) as f32;
                    let fixed = (coordinate * TAB as f32).round_ties_even() as i32;
                    (fixed >> 5, fixed & (TAB - 1))
                })
                .collect()
        };
        Wide {
            columns: map(width, small_width),
            rows: map(height, small_height),
            planes,
        }
    }

    /// One channel of row `row`, columns `left..left + out.len()`.
    fn row(&self, channel: usize, row: usize, left: usize, out: &mut [f32]) {
        let plane = &self.planes[channel];
        let (sw, sh) = (plane.width as i32, plane.height as i32);
        let table = bilinear_table();
        let (iy, fy) = self.rows[row];
        let y0 = iy.clamp(0, sh - 1) as usize;
        let y1 = (iy + 1).clamp(0, sh - 1) as usize;
        let r0 = &plane.data[y0 * plane.width..(y0 + 1) * plane.width];
        let r1 = &plane.data[y1 * plane.width..(y1 + 1) * plane.width];
        for (index, out) in out.iter_mut().enumerate() {
            let (ix, fx) = self.columns[left + index];
            let x0 = ix.clamp(0, sw - 1) as usize;
            let x1 = (ix + 1).clamp(0, sw - 1) as usize;
            let w = &table[(fy * TAB + fx) as usize];
            *out = r0[x0] * w[0] + r0[x1] * w[1] + r1[x0] * w[2] + r1[x1] * w[3];
        }
    }

    /// One channel of a box of the full picture.
    fn area(&self, channel: usize, top: usize, bottom: usize, left: usize, right: usize) -> Plane {
        let mut plane = Plane::new(right - left, bottom - top);
        for (index, line) in plane.data.chunks_mut(right - left).enumerate() {
            self.row(channel, top + index, left, line);
        }
        plane
    }
}

// ---------------------------------------------------------------------------
// Scaling a channel about the centre (`_scale_channel`: `cv2.warpAffine`,
// INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REFLECT)

#[derive(Clone, Copy)]
struct Warp {
    x0: i32,
    m0: f64,
    m4: f64,
    m5: f64,
    height: usize,
    width: usize,
}

impl Warp {
    fn new(height: usize, width: usize, factor: f64) -> Warp {
        let cx = (width as f64 - 1.0) / 2.0;
        let cy = (height as f64 - 1.0) / 2.0;
        // The reference passes the matrix as float32.
        let m0 = factor as f32 as f64;
        let m2 = (cx - cx * factor) as f32 as f64;
        let m5 = (cy - cy * factor) as f32 as f64;
        Warp {
            x0: (m2 * 1024.0).round_ties_even() as i32 + 16,
            m0,
            m4: m0,
            m5,
            height,
            width,
        }
    }

    /// Rows `top..top + out.len() / width` and columns `left..left + width`
    /// of the scaled channel read through `value(row, column)`.
    fn region(&self, value: &impl Fn(usize, usize) -> f32, top: usize, left: usize, width: usize, out: &mut [f32]) {
        let table = bicubic_table();
        let (w1, h1) = ((self.width as i32 - 3).max(0), (self.height as i32 - 3).max(0));
        let columns: Vec<(i32, i32)> = (left..left + width)
            .map(|x| {
                let adelta = (self.m0 * x as f64 * 1024.0).round_ties_even() as i32;
                let fixed = (self.x0 + adelta) >> 5;
                (fixed >> 5, fixed & (TAB - 1))
            })
            .collect();
        for (index, line) in out.chunks_mut(width).enumerate() {
            let y = top + index;
            let y0 = ((self.m4 * y as f64 + self.m5) * 1024.0).round_ties_even() as i32 + 16;
            let fixed = y0 >> 5;
            let (iy, fy) = (fixed >> 5, fixed & (TAB - 1));
            let sy = iy - 1;
            for (out, &(ix, fx)) in line.iter_mut().zip(&columns) {
                let w = &table[(fy * TAB + fx) as usize];
                let sx = ix - 1;
                if (sx as u32) < w1 as u32 && (sy as u32) < h1 as u32 {
                    let (sx, sy) = (sx as usize, sy as usize);
                    let row = |r: usize, k: usize| {
                        value(sy + r, sx) * w[k] + value(sy + r, sx + 1) * w[k + 1]
                            + value(sy + r, sx + 2) * w[k + 2]
                            + value(sy + r, sx + 3) * w[k + 3]
                    };
                    let mut sum = row(0, 0);
                    sum += row(1, 4);
                    sum += row(2, 8);
                    sum += row(3, 12);
                    *out = sum;
                } else {
                    let xs = [0, 1, 2, 3].map(|i| reflect((sx + i) as isize, self.width));
                    let ys = [0, 1, 2, 3].map(|i| reflect((sy + i) as isize, self.height));
                    let mut sum = 0.0f32;
                    for i in 0..4 {
                        for j in 0..4 {
                            sum += value(ys[i], xs[j]) * w[i * 4 + j];
                        }
                    }
                    *out = sum;
                }
            }
        }
    }
}

/// True when `_scale_channel` leaves the channel as it is.
#[inline]
fn unscaled(factor: f64) -> bool {
    (factor - 1.0).abs() < 1e-7
}

// ---------------------------------------------------------------------------
// Maximum filters (`cv2.dilate` with a square of ones)

fn dilate_parallel(source: &[f32], width: usize, height: usize, size: usize) -> Vec<f32> {
    let half = size / 2;
    let mut rows = vec![0.0f32; width * height];
    rows.par_chunks_mut(width).enumerate().for_each(|(row, out)| {
        let line = &source[row * width..(row + 1) * width];
        for x in 0..width {
            let a = x.saturating_sub(half);
            let b = (x + size - half).min(width);
            out[x] = line[a..b].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        }
    });
    let mut out = vec![0.0f32; width * height];
    out.par_chunks_mut(width).enumerate().for_each(|(row, line)| {
        let a = row.saturating_sub(half);
        let b = (row + size - half).min(height);
        line.copy_from_slice(&rows[a * width..(a + 1) * width]);
        for r in a + 1..b {
            for x in 0..width {
                line[x] = line[x].max(rows[r * width + x]);
            }
        }
    });
    out
}

fn dilate_mask(mask: &[bool], width: usize, height: usize, size: usize) -> Vec<bool> {
    let half = size / 2;
    let mut rows = vec![false; width * height];
    for row in 0..height {
        let line = &mask[row * width..(row + 1) * width];
        for x in 0..width {
            let a = x.saturating_sub(half);
            let b = (x + size - half).min(width);
            rows[row * width + x] = line[a..b].iter().any(|&v| v);
        }
    }
    let mut out = vec![false; width * height];
    for row in 0..height {
        let a = row.saturating_sub(half);
        let b = (row + size - half).min(height);
        for x in 0..width {
            out[row * width + x] = (a..b).any(|r| rows[r * width + x]);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Fourier transform (mixed radix 2, 3, 4, 5; the kiss_fft structure)

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    #[inline]
    fn new(re: f64, im: f64) -> Complex {
        Complex { re, im }
    }
    #[inline]
    fn mul(self, other: Complex) -> Complex {
        Complex::new(self.re * other.re - self.im * other.im, self.re * other.im + self.im * other.re)
    }
    #[inline]
    fn add(self, other: Complex) -> Complex {
        Complex::new(self.re + other.re, self.im + other.im)
    }
    #[inline]
    fn sub(self, other: Complex) -> Complex {
        Complex::new(self.re - other.re, self.im - other.im)
    }
    #[inline]
    fn conj(self) -> Complex {
        Complex::new(self.re, -self.im)
    }
}

struct Fft {
    n: usize,
    factors: Vec<(usize, usize)>,
    twiddles: Vec<Complex>,
}

impl Fft {
    fn new(n: usize) -> Fft {
        let twiddles = (0..n)
            .map(|i| {
                let phase = -2.0 * std::f64::consts::PI * i as f64 / n as f64;
                Complex::new(phase.cos(), phase.sin())
            })
            .collect();
        let mut factors = Vec::new();
        let mut rest = n;
        let mut p = 4;
        let root = (n as f64).sqrt().floor() as usize;
        while rest > 1 {
            while rest % p != 0 {
                p = match p {
                    4 => 2,
                    2 => 3,
                    _ => p + 2,
                };
                if p > root {
                    p = rest;
                }
            }
            rest /= p;
            factors.push((p, rest));
        }
        if factors.is_empty() {
            factors.push((1, 1));
        }
        Fft { n, factors, twiddles }
    }

    /// Unscaled forward transform of `input` (stride 1) into `out`.
    fn forward(&self, input: &[Complex], out: &mut [Complex]) {
        if self.n == 1 {
            out[0] = input[0];
            return;
        }
        self.work(out, input, 0, 1, 0);
    }

    fn work(&self, out: &mut [Complex], input: &[Complex], start: usize, fstride: usize, stage: usize) {
        let (p, m) = self.factors[stage];
        if m == 1 {
            for k in 0..p {
                out[k] = input[start + k * fstride];
            }
        } else {
            for k in 0..p {
                self.work(&mut out[k * m..(k + 1) * m], input, start + k * fstride, fstride * p, stage + 1);
            }
        }
        match p {
            2 => self.butterfly2(out, fstride, m),
            4 => self.butterfly4(out, fstride, m),
            _ => self.butterfly(out, fstride, m, p),
        }
    }

    fn butterfly2(&self, out: &mut [Complex], fstride: usize, m: usize) {
        for k in 0..m {
            let t = out[m + k].mul(self.twiddles[k * fstride]);
            out[m + k] = out[k].sub(t);
            out[k] = out[k].add(t);
        }
    }

    fn butterfly4(&self, out: &mut [Complex], fstride: usize, m: usize) {
        for k in 0..m {
            let s0 = out[k + m].mul(self.twiddles[k * fstride]);
            let s1 = out[k + 2 * m].mul(self.twiddles[k * fstride * 2]);
            let s2 = out[k + 3 * m].mul(self.twiddles[k * fstride * 3]);
            let s5 = out[k].sub(s1);
            out[k] = out[k].add(s1);
            let s3 = s0.add(s2);
            let s4 = s0.sub(s2);
            out[k + 2 * m] = out[k].sub(s3);
            out[k] = out[k].add(s3);
            out[k + m] = Complex::new(s5.re + s4.im, s5.im - s4.re);
            out[k + 3 * m] = Complex::new(s5.re - s4.im, s5.im + s4.re);
        }
    }

    fn butterfly(&self, out: &mut [Complex], fstride: usize, m: usize, p: usize) {
        let mut scratch = vec![Complex::default(); p];
        for u in 0..m {
            for q in 0..p {
                scratch[q] = out[u + q * m];
            }
            for q1 in 0..p {
                let k = u + q1 * m;
                let mut twiddle = 0usize;
                let mut value = scratch[0];
                for item in scratch.iter().skip(1) {
                    twiddle += fstride * k;
                    if twiddle >= self.n {
                        twiddle -= self.n;
                    }
                    value = value.add(item.mul(self.twiddles[twiddle]));
                }
                out[k] = value;
            }
        }
    }
}

/// An unscaled two-dimensional transform, forward or inverse, in place.
fn fft2(data: &mut [Complex], rows: usize, columns: usize, row_fft: &Fft, column_fft: &Fft, inverse: bool) {
    let mut line = vec![Complex::default(); rows.max(columns)];
    let mut out = vec![Complex::default(); rows.max(columns)];
    if inverse {
        data.iter_mut().for_each(|v| *v = v.conj());
    }
    for r in 0..rows {
        let row = &mut data[r * columns..(r + 1) * columns];
        line[..columns].copy_from_slice(row);
        row_fft.forward(&line[..columns], row);
    }
    for c in 0..columns {
        for r in 0..rows {
            line[r] = data[r * columns + c];
        }
        column_fft.forward(&line[..rows], &mut out[..rows]);
        for r in 0..rows {
            data[r * columns + c] = out[r];
        }
    }
    if inverse {
        data.iter_mut().for_each(|v| *v = v.conj());
    }
}

/// `cv::getOptimalDFTSize`: the least 2^a 3^b 5^c at or above `n`.
fn optimal_size(n: usize) -> usize {
    let mut best = usize::MAX;
    let mut a = 1usize;
    while a < 2 * n.max(1) {
        let mut b = a;
        while b < 2 * n.max(1) {
            let mut c = b;
            while c < 2 * n.max(1) {
                if c >= n && c < best {
                    best = c;
                }
                c *= 5;
            }
            b *= 3;
        }
        a *= 2;
    }
    best
}

/// `cv2.createHanningWindow((side, side), cv2.CV_64F)`.
fn hanning(side: usize) -> Vec<f64> {
    let coeff = 2.0 * std::f64::consts::PI / (side as f64 - 1.0);
    let wc: Vec<f64> = (0..side).map(|j| 0.5 * (1.0 - (coeff * j as f64).cos())).collect();
    let mut out = Vec::with_capacity(side * side);
    for i in 0..side {
        let wr = 0.5 * (1.0 - (coeff * i as f64).cos());
        for &c in &wc {
            out.push((wr * c).sqrt());
        }
    }
    out
}

/// The transforms for one square of side `side`, zero-padded as OpenCV pads.
struct Correlator {
    side: usize,
    size: usize,
    fft: Fft,
    window: Vec<f64>,
}

impl Correlator {
    fn new(side: usize) -> Correlator {
        let size = optimal_size(side);
        Correlator { side, size, fft: Fft::new(size), window: hanning(side) }
    }

    /// The windowed, zero-padded transform of two real squares at once:
    /// returns the spectra of `a` and `b`.
    fn spectra(&self, a: &[f64], b: Option<&[f64]>) -> (Vec<Complex>, Vec<Complex>) {
        let (side, size) = (self.side, self.size);
        let mut z = vec![Complex::default(); size * size];
        for r in 0..side {
            for c in 0..side {
                let w = self.window[r * side + c];
                let im = b.map_or(0.0, |b| w * b[r * side + c]);
                z[r * size + c] = Complex::new(w * a[r * side + c], im);
            }
        }
        fft2(&mut z, size, size, &self.fft, &self.fft, false);
        if b.is_none() {
            return (z, Vec::new());
        }
        let mut sa = vec![Complex::default(); size * size];
        let mut sb = vec![Complex::default(); size * size];
        for r in 0..size {
            let rr = (size - r) % size;
            for c in 0..size {
                let cc = (size - c) % size;
                let zk = z[r * size + c];
                let zm = z[rr * size + cc].conj();
                sa[r * size + c] = Complex::new((zk.re + zm.re) * 0.5, (zk.im + zm.im) * 0.5);
                let d = zk.sub(zm);
                sb[r * size + c] = Complex::new(d.im * 0.5, -d.re * 0.5);
            }
        }
        (sa, sb)
    }

    /// `cv2.phaseCorrelate(src1, src2, window)` for two `src2` squares at once,
    /// given the transform of `src1`. Returns ((dx, dy), response) for each.
    fn correlate(&self, first: &[Complex], a: &[f64], b: &[f64]) -> [((f64, f64), f64); 2] {
        let size = self.size;
        let (sa, sb) = self.spectra(a, Some(b));
        let normalise = |p: Complex| {
            let m = (p.re * p.re + p.im * p.im).sqrt();
            let denom = m * m + f64::EPSILON;
            Complex::new(p.re * m / denom, p.im * m / denom)
        };
        // OpenCV keeps the spectrum in its packed real form. There, the
        // entries that are real (the zero frequency and, for an even size,
        // the highest one on each axis) are divided by their own size:
        // P / (|P| + eps) (`divSpectrums`).
        let real = |p: Complex| Complex::new(p.re / (p.re.abs() + f64::EPSILON), 0.0);
        let mid = size / 2;
        let is_real = |r: usize, c: usize| {
            (r == 0 || (size % 2 == 0 && r == mid)) && (c == 0 || (size % 2 == 0 && c == mid))
        };
        let mut q = vec![Complex::default(); size * size];
        for k in 0..size * size {
            let pa = first[k].mul(sa[k].conj());
            let pb = first[k].mul(sb[k].conj());
            let (ca, cb) = if is_real(k / size, k % size) {
                (real(pa), real(pb))
            } else {
                (normalise(pa), normalise(pb))
            };
            q[k] = Complex::new(ca.re - cb.im, ca.im + cb.re);
        }
        fft2(&mut q, size, size, &self.fft, &self.fft, true);
        let real: Vec<f64> = q.iter().map(|v| v.re).collect();
        let imag: Vec<f64> = q.iter().map(|v| v.im).collect();
        [self.peak(real), self.peak(imag)]
    }

    /// `fftShift`, `minMaxLoc` and `weightedCentroid` (5 by 5).
    fn peak(&self, values: Vec<f64>) -> ((f64, f64), f64) {
        let size = self.size;
        // OpenCV's quadrant swap is a cyclic shift by size / 2 (rounded
        // down) on both axes, for odd sizes too.
        let mid = size >> 1;
        let mut c = vec![0.0f64; size * size];
        for r in 0..size {
            for col in 0..size {
                c[((r + mid) % size) * size + (col + mid) % size] = values[r * size + col];
            }
        }
        let mut best = 0usize;
        for (index, &v) in c.iter().enumerate() {
            if v > c[best] {
                best = index;
            }
        }
        let (py, px) = ((best / size) as i64, (best % size) as i64);
        let (minr, maxr) = ((py - 2).max(0), (py + 2).min(size as i64 - 1));
        let (minc, maxc) = ((px - 2).max(0), (px + 2).min(size as i64 - 1));
        let (mut cx, mut cy, mut sum) = (0.0f64, 0.0f64, 0.0f64);
        for y in minr..=maxr {
            for x in minc..=maxc {
                let v = c[y as usize * size + x as usize];
                cx += x as f64 * v;
                cy += y as f64 * v;
                sum += v;
            }
        }
        let response = sum / (size * size) as f64;
        let total = sum + f64::EPSILON;
        let centre = size as f64 / 2.0;
        ((centre - cx / total, centre - cy / total), response)
    }
}

// ---------------------------------------------------------------------------
// Measurement

/// One picture's measured colour fringe (`FringeMeasurement`).
pub struct Measurement {
    pub scale: [f64; 2],
    /// Red and blue, grid rows by grid columns.
    pub loss: Vec<f64>,
    pub blur: [f64; 2],
    pub counts: Vec<i64>,
    pub rows: usize,
    pub columns: usize,
    pub grey: [f64; 2],
}

/// Grid rows and columns for a picture (`_grid`).
pub fn grid(height: usize, width: usize) -> (usize, usize) {
    if width >= height { (GRID_SHORT, GRID_LONG) } else { (GRID_LONG, GRID_SHORT) }
}

/// `np.linspace(0, length, parts + 1).astype(int)`.
fn cuts(length: usize, parts: usize) -> Vec<usize> {
    let step = length as f64 / parts as f64;
    (0..=parts)
        .map(|i| if i == parts { length } else { (i as f64 * step) as usize })
        .collect()
}

#[derive(Clone, Copy)]
struct Area {
    row: usize,
    column: usize,
    inner: (usize, usize, usize, usize),
    outer: (usize, usize, usize, usize),
}

fn areas(height: usize, width: usize, rows: usize, columns: usize, margin: usize) -> Vec<Area> {
    let ys = cuts(height, rows);
    let xs = cuts(width, columns);
    let mut out = Vec::with_capacity(rows * columns);
    for i in 0..rows {
        for j in 0..columns {
            let (y0, y1, x0, x1) = (ys[i], ys[i + 1], xs[j], xs[j + 1]);
            out.push(Area {
                row: i,
                column: j,
                inner: (y0, y1, x0, x1),
                outer: (y0.saturating_sub(margin), (y1 + margin).min(height),
                        x0.saturating_sub(margin), (x1 + margin).min(width)),
            });
        }
    }
    out
}

/// `_masks`: strong fine detail in green where the wide-area colour is near grey.
struct Masks {
    mask: Vec<bool>,
    ratios: [Vec<f32>; 2],
    level: Vec<f32>,
    /// green less its detail blur
    fine: Vec<f32>,
}

fn masks(area: &[Plane; 3], wide: &[Plane; 3], grey: [f32; 2], px: f64) -> Masks {
    let (width, height) = (area[1].width, area[1].height);
    let n = width * height;
    let g = &area[1];
    let level: Vec<f32> = wide[1].data.iter().map(|&v| v.max(1e-4f32)).collect();
    let smooth = blur(g, DETAIL_SIGMA * px, false);
    let fine: Vec<f32> = g.data.iter().zip(&smooth.data).map(|(a, b)| a - b).collect();
    let magnitude = Plane { width, height, data: fine.iter().map(|v| v.abs()).collect() };
    let strong = blur(&magnitude, 2.0 * px, false);
    let ratios = [0usize, 1].map(|k| {
        let c = CHANNELS[k];
        wide[c].data.iter().zip(&level).map(|(&v, &l)| v.max(1e-5f32) / l).collect::<Vec<f32>>()
    });
    let mut mask = vec![false; n];
    for i in 0..n {
        let mut neutral = true;
        for k in 0..2 {
            neutral &= (ratios[k][i].ln() - grey[k]).abs() < NEUTRAL_LOG;
        }
        let top = area[0].data[i].max(area[1].data[i]).max(area[2].data[i]);
        mask[i] = strong.data[i] / level[i] > DETAIL_LEAST && neutral && g.data[i] > 0.002f32 && top < 0.98f32;
    }
    Masks { mask, ratios, level, fine }
}

/// NumPy's median of float32 values (the mean of the two middle values for
/// an even count, in float32).
fn median_f32(values: &mut [f32]) -> f32 {
    let n = values.len();
    let cmp = |a: &f32, b: &f32| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
    let (_, upper, _) = values.select_nth_unstable_by(n / 2, cmp);
    let upper = *upper;
    if n % 2 == 1 {
        return upper;
    }
    let lower = values[..n / 2].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (lower + upper) / 2.0
}

/// `_grain`: grain variance of relative fine detail away from detail.
fn grain(fine_rel: &[f32], near: &[bool]) -> f64 {
    let mut flat: Vec<f32> = fine_rel.iter().zip(near).filter(|(_, n)| !**n).map(|(v, _)| *v).collect();
    if flat.len() < 1000 {
        return 0.0;
    }
    let centre = median_f32(&mut flat);
    let mut deviation: Vec<f32> = flat.iter().map(|v| (v - centre).abs()).collect();
    let mad = median_f32(&mut deviation) as f64;
    (1.4826 * mad) * (1.4826 * mad)
}

/// One phase-correlation square of pass 1.
struct Spot {
    top: usize,
    left: usize,
    side: usize,
    first: Vec<Complex>,
    centre: (f64, f64),
    ratios: [Vec<f32>; 2],
    level: Vec<f32>,
    count: i64,
}

/// Read a box of the picture in linear light; red and blue scaled about the
/// centre by `scale` first (the reference's aligned picture).
fn read_box(image: Image, scale: [f64; 2], top: usize, left: usize, height: usize, width: usize) -> [Plane; 3] {
    [0usize, 1, 2].map(|channel| {
        let factor = match channel {
            0 => scale[0],
            2 => scale[1],
            _ => 1.0,
        };
        if unscaled(factor) {
            Plane::from_fn(width, height, |r, c| image.linear(top + r, left + c, channel))
        } else {
            // The scaled box reads the source within a few pixels of the
            // box; read that window once, in linear light.
            let warp = Warp::new(image.height, image.width, factor);
            let reach = ((factor - 1.0).abs() * image.height.max(image.width) as f64).ceil() as usize + 4;
            let (r0, c0) = (top.saturating_sub(reach), left.saturating_sub(reach));
            let r1 = (top + height + reach).min(image.height);
            let c1 = (left + width + reach).min(image.width);
            let window = Plane::from_fn(c1 - c0, r1 - r0, |r, c| image.linear(r0 + r, c0 + c, channel));
            let mut plane = Plane::new(width, height);
            warp.region(&|r, c| window.data[(r - r0) * window.width + c - c0], top, left, width, &mut plane.data);
            plane
        }
    })
}

fn detail_rel(channel: &Plane, level: &[f32], px: f64) -> Vec<f32> {
    let smooth = blur(channel, DETAIL_SIGMA * px, false);
    channel.data.iter().zip(&smooth.data).zip(level).map(|((a, b), l)| (a - b) / l).collect()
}

fn mean_product(a: &[f32], b: &[f32]) -> f64 {
    let sum: f64 = a.iter().zip(b).map(|(x, y)| (x * y) as f64).sum();
    sum / a.len() as f64
}

/// Measure one rendered picture (`measure`). `px`: pixels per 4000 dpi pixel.
pub fn measure(image: Image, px: f64) -> Measurement {
    parallel::run_small(|| measure_inner(image, px))
}

fn measure_inner(image: Image, px: f64) -> Measurement {
    let (h, w) = (image.height, image.width);
    let (rows, columns) = grid(h, w);
    let margin = (6.0 * DETAIL_SIGMA * px).ceil() as usize + 8;
    let wide = Wide::new(h, w, px, &|r, c, channel| image.linear(r, c, channel));

    // The picture's grey from every 8th pixel.
    let grey = [0usize, 2].map(|c| {
        let mut values = Vec::with_capacity(h.div_ceil(8) * w.div_ceil(8));
        for r in (0..h).step_by(8) {
            for col in (0..w).step_by(8) {
                let v = image.linear(r, col, c).max(1e-5f32);
                let g = image.linear(r, col, 1).max(1e-5f32);
                values.push((v / g).ln());
            }
        }
        median_f32(&mut values)
    });
    let all = areas(h, w, rows, columns, margin);

    // Pass 1: the detail count of each area and its phase-correlation square.
    let found: Vec<(i64, Option<Spot>)> = all
        .par_iter()
        .map(|area| {
            let (y0, y1, x0, x1) = area.inner;
            let (oy0, oy1, ox0, ox1) = area.outer;
            let (ah, aw) = (oy1 - oy0, ox1 - ox0);
            let planes = read_box(image, [1.0, 1.0], oy0, ox0, ah, aw);
            let wides = [0, 1, 2].map(|c| wide.area(c, oy0, oy1, ox0, ox1));
            let found = masks(&planes, &wides, grey, px);
            let mut count = 0i64;
            for r in y0 - oy0..y1 - oy0 {
                for c in x0 - ox0..x1 - ox0 {
                    count += found.mask[r * aw + c] as i64;
                }
            }
            if count < LEAST_PIXELS {
                return (count, None);
            }
            // The square with the most detail (a box filter of the mask).
            let side = 512.min(ah).min(aw);
            let half = side / 2;
            let mut integral = vec![0i64; (ah + 1) * (aw + 1)];
            for r in 0..ah {
                let mut run = 0i64;
                for c in 0..aw {
                    run += found.mask[r * aw + c] as i64;
                    integral[(r + 1) * (aw + 1) + c + 1] = integral[r * (aw + 1) + c + 1] + run;
                }
            }
            let window = |r: usize, c: usize| {
                let (r0, r1) = (r.saturating_sub(half), (r + side - half).min(ah));
                let (c0, c1) = (c.saturating_sub(half), (c + side - half).min(aw));
                integral[r1 * (aw + 1) + c1] - integral[r0 * (aw + 1) + c1] - integral[r1 * (aw + 1) + c0]
                    + integral[r0 * (aw + 1) + c0]
            };
            let (mut sy, mut sx, mut best) = (0usize, 0usize, 0i64);
            for r in half..ah.saturating_sub(half) {
                for c in half..aw.saturating_sub(half) {
                    let v = window(r, c);
                    if v > best {
                        best = v;
                        sy = r;
                        sx = c;
                    }
                }
            }
            sy = sy.max(half).min(ah - half);
            sx = sx.max(half).min(aw - half);
            let (top, left) = (sy - half, sx - half);
            let g = planes[1].crop(top, left, side, side);
            let level: Vec<f32> = blur(&g, WIDE_SIGMA * px / 2.0, false).data.iter().map(|v| v.max(1e-4f32)).collect();
            let gf: Vec<f64> = detail_rel(&g, &level, px).iter().map(|&v| v as f64).collect();
            let crop_ratio = |k: usize| {
                let mut out = Vec::with_capacity(side * side);
                for r in top..top + side {
                    out.extend_from_slice(&found.ratios[k][r * aw + left..r * aw + left + side]);
                }
                out
            };
            let correlator = correlator(side);
            let (first, _) = correlator.spectra(&gf, None);
            let spot = Spot {
                top: oy0 + top,
                left: ox0 + left,
                side,
                first,
                centre: ((ox0 + sx) as f64 - (w as f64 - 1.0) / 2.0, (oy0 + sy) as f64 - (h as f64 - 1.0) / 2.0),
                ratios: [crop_ratio(0), crop_ratio(1)],
                level,
                count,
            };
            (count, Some(spot))
        })
        .collect();
    let mut counts = vec![0i64; rows * columns];
    for (area, (count, _)) in all.iter().zip(&found) {
        counts[area.row * columns + area.column] = *count;
    }
    let spots: Vec<&Spot> = found.iter().filter_map(|(_, spot)| spot.as_ref()).collect();

    let shifts_for = |scale: [f64; 2]| -> [f64; 2] {
        let results: Vec<[((f64, f64), f64); 2]> = spots
            .par_iter()
            .map(|spot| {
                let planes = read_box(image, scale, spot.top, spot.left, spot.side, spot.side);
                let cf = [0usize, 1].map(|k| {
                    let c = CHANNELS[k];
                    let ch = Plane {
                        width: spot.side,
                        height: spot.side,
                        data: planes[c].data.iter().zip(&spot.ratios[k]).map(|(v, r)| v / r).collect(),
                    };
                    detail_rel(&ch, &spot.level, px).iter().map(|&v| v as f64).collect::<Vec<f64>>()
                });
                correlator(spot.side).correlate(&spot.first, &cf[0], &cf[1])
            })
            .collect();
        let mut out = [1.0f64; 2];
        for k in 0..2 {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (spot, result) in spots.iter().zip(&results) {
                let ((dx, dy), response) = result[k];
                if response >= LEAST_RESPONSE && dx.abs() < 4.0 * px && dy.abs() < 4.0 * px {
                    let n = spot.count as f64;
                    let (cx, cy) = spot.centre;
                    num += n * (dx * cx + dy * cy);
                    den += n * (cx * cx + cy * cy);
                }
            }
            out[k] = if den > 0.0 { 1.0 + num / den } else { 1.0 };
        }
        out
    };
    // Phase correlation reads small shifts short, so measure again after the
    // first correction and add what is left.
    let first = shifts_for([1.0, 1.0]);
    let rest = shifts_for(first);
    let scale = [first[0] * rest[0], first[1] * rest[1]];
    drop(spots);
    drop(found);

    // Pass 2: softness after the shift, per area.
    let measured: Vec<(usize, [f64; 2], [f64; 2])> = all
        .par_iter()
        .enumerate()
        .filter(|(index, _)| counts[*index] >= LEAST_PIXELS)
        .map(|(index, area)| {
            let (y0, y1, x0, x1) = area.inner;
            let (oy0, oy1, ox0, ox1) = area.outer;
            let (ah, aw) = (oy1 - oy0, ox1 - ox0);
            let planes = read_box(image, scale, oy0, ox0, ah, aw);
            let wides = [0, 1, 2].map(|c| wide.area(c, oy0, oy1, ox0, ox1));
            let found = masks(&planes, &wides, grey, px);
            drop(wides);
            let mut sel = vec![false; ah * aw];
            for r in y0 - oy0..y1 - oy0 {
                for c in x0 - ox0..x1 - ox0 {
                    sel[r * aw + c] = found.mask[r * aw + c];
                }
            }
            let near = dilate_mask(&found.mask, aw, ah, 9);
            let g_rel: Vec<f32> = found.fine.iter().zip(&found.level).map(|(f, l)| f / l).collect();
            let pick = |values: &[f32]| -> Vec<f32> {
                values.iter().zip(&sel).filter(|(_, s)| **s).map(|(v, _)| *v).collect()
            };
            let gf = pick(&g_rel);
            // Grain is independent in each channel. It adds to green's
            // variance and not to the shared part, so it is taken off.
            let power = mean_product(&gf, &gf);
            let g_signal = (power - grain(&g_rel, &near)).max(0.25 * power);
            let blurred: Vec<Vec<f32>> = BLURS
                .iter()
                .map(|&b| {
                    let gb = blur(&planes[1], b * px, false);
                    pick(&detail_rel(&gb, &found.level, px))
                })
                .collect();
            let mut loss = [0.0f64; 2];
            let mut best_blur = [0.0f64; 2];
            for k in 0..2 {
                let c = CHANNELS[k];
                let ch = Plane {
                    width: aw,
                    height: ah,
                    data: planes[c].data.iter().zip(&found.ratios[k]).map(|(v, r)| v / r).collect(),
                };
                let cf = pick(&detail_rel(&ch, &found.level, px));
                let kept = mean_product(&cf, &gf) / g_signal.max(1e-12);
                loss[k] = (1.0 - kept).clamp(0.0, 1.0);
                let mut best: Option<(f64, f64)> = None;
                for (&b, gbf) in BLURS.iter().zip(&blurred) {
                    let cross: f64 = gbf.iter().zip(&cf).map(|(x, y)| (x * y) as f64).sum();
                    let power: f64 = gbf.iter().map(|x| (x * x) as f64).sum();
                    let gain = (cross / power.max(1e-12)) as f32;
                    let err: f64 = cf.iter().zip(gbf).map(|(y, x)| {
                        let d = y - gain * x;
                        (d * d) as f64
                    }).sum::<f64>() / cf.len() as f64;
                    if best.is_none_or(|(e, _)| err < e) {
                        best = Some((err, b));
                    }
                }
                best_blur[k] = best.map_or(0.0, |(_, b)| b);
            }
            (index, loss, best_blur)
        })
        .collect();
    let mut loss = vec![0.0f64; 2 * rows * columns];
    let mut votes: [Vec<(f64, i64)>; 2] = [Vec::new(), Vec::new()];
    for (index, area_loss, area_blur) in &measured {
        for k in 0..2 {
            loss[k * rows * columns + index] = area_loss[k];
            votes[k].push((area_blur[k], counts[*index]));
        }
    }
    let blur = [0usize, 1].map(|k| {
        let mut list = votes[k].clone();
        if list.is_empty() {
            return 0.0;
        }
        list.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let total: i64 = list.iter().map(|(_, n)| n).sum();
        let mut run = 0i64;
        for (b, n) in &list {
            run += n;
            if run as f64 >= total as f64 / 2.0 {
                return *b;
            }
        }
        list.last().map_or(0.0, |(b, _)| *b)
    });
    Measurement { scale, loss, blur, counts, rows, columns, grey: [grey[0] as f64, grey[1] as f64] }
}

/// One correlator per square size, shared by the areas.
fn correlator(side: usize) -> &'static Correlator {
    static CACHE: OnceLock<std::sync::Mutex<Vec<&'static Correlator>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    let mut list = cache.lock().expect("correlator cache");
    if let Some(found) = list.iter().find(|c| c.side == side) {
        return found;
    }
    let made: &'static Correlator = Box::leak(Box::new(Correlator::new(side)));
    list.push(made);
    made
}

// ---------------------------------------------------------------------------
// Correction

/// `_fill`: areas without a measurement take the count-weighted mean of
/// measured neighbours.
fn fill(grid: &[f64], counts: &[i64], rows: usize, columns: usize) -> Vec<f64> {
    let have: Vec<bool> = counts.iter().map(|&n| n >= LEAST_PIXELS).collect();
    if have.iter().all(|&v| v) || !have.iter().any(|&v| v) {
        return grid.iter().zip(&have).map(|(&g, &h)| if h { g } else { 0.0 }).collect();
    }
    let mut out = grid.to_vec();
    for i in 0..rows {
        for j in 0..columns {
            if have[i * columns + j] {
                continue;
            }
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for di in -1i64..=1 {
                for dj in -1i64..=1 {
                    let (a, b) = (i as i64 + di, j as i64 + dj);
                    if a >= 0 && a < rows as i64 && b >= 0 && b < columns as i64 {
                        let index = a as usize * columns + b as usize;
                        if have[index] {
                            num += grid[index] * counts[index] as f64;
                            den += counts[index] as f64;
                        }
                    }
                }
            }
            out[i * columns + j] = if den > 0.0 { num / den } else { 0.0 };
        }
    }
    out
}

/// `_weight_map` read back at full size: `cv2.resize` INTER_LINEAR of the
/// filled grid over the loss that gets all of green's detail.
struct WeightMap {
    /// each grid row resized along x: rows by width
    horizontal: Vec<Vec<f32>>,
    vertical: Vec<(usize, usize, f32, f32)>,
}

impl WeightMap {
    fn new(grid: &[f64], counts: &[i64], rows: usize, columns: usize, height: usize, width: usize) -> WeightMap {
        let filled: Vec<f32> = fill(grid, counts, rows, columns)
            .iter()
            .map(|v| (v / LOSS_FULL).clamp(0.0, 1.0) as f32)
            .collect();
        let axis = |target: usize, source: usize| -> Vec<(usize, usize, f32, f32)> {
            let scale = 1.0 / (target as f64 / source as f64);
            (0..target)
                .map(|d| {
                    let mut f = ((d as f64 + 0.5) * scale - 0.5) as f32;
                    let mut s = f.floor() as i64;
                    f -= s as f32;
                    if s < 0 {
                        f = 0.0;
                        s = 0;
                    }
                    if s >= source as i64 - 1 {
                        f = 0.0;
                        s = source as i64 - 1;
                    }
                    let s = s as usize;
                    (s, (s + 1).min(source - 1), 1.0f32 - f, f)
                })
                .collect()
        };
        let xs = axis(width, columns);
        let horizontal = (0..rows)
            .map(|r| {
                let line = &filled[r * columns..(r + 1) * columns];
                xs.iter().map(|&(s0, s1, a0, a1)| line[s0] * a0 + line[s1] * a1).collect()
            })
            .collect();
        WeightMap { horizontal, vertical: axis(height, rows) }
    }

    fn row(&self, row: usize, out: &mut [f32]) {
        let (s0, s1, b0, b1) = self.vertical[row];
        let (a, b) = (&self.horizontal[s0], &self.horizontal[s1]);
        for x in 0..out.len() {
            out[x] = a[x] * b0 + b[x] * b1;
        }
    }
}

/// Correct a rendered picture (`apply`). `px`: its pixels per 4000 dpi pixel.
pub fn apply(image: Image, output: Output, measurement: &Measurement, px: f64) {
    parallel::run_small(|| apply_inner(image, output, measurement, px))
}

fn apply_inner(image: Image, output: Output, measurement: &Measurement, px: f64) {
    let (h, w) = (image.height, image.width);
    let plane_of = |channel: usize| -> Plane {
        let mut plane = Plane::new(w, h);
        plane.data.par_chunks_mut(w).enumerate().for_each(|(r, line)| {
            for (c, v) in line.iter_mut().enumerate() {
                *v = image.linear(r, c, channel);
            }
        });
        plane
    };
    let scaled = |channel: usize, factor: f64| -> Plane {
        if unscaled(factor) {
            return plane_of(channel);
        }
        let warp = Warp::new(h, w, factor);
        let mut plane = Plane::new(w, h);
        let rows_per = 16usize;
        plane.data.par_chunks_mut(w * rows_per).enumerate().for_each(|(chunk, out)| {
            warp.region(&|r, c| image.linear(r, c, channel), chunk * rows_per, 0, w, out);
        });
        plane
    };
    let mut red = scaled(0, measurement.scale[0]);
    let green = plane_of(1);
    let mut blue = scaled(2, measurement.scale[1]);
    let wide = {
        let lin = [&red, &green, &blue];
        Wide::new(h, w, px, &|r, c, channel| lin[channel].data[r * w + c])
    };
    let grey = [measurement.grey[0] as f32, measurement.grey[1] as f32];

    // Work only near strong detail where the wide-area colour is near grey,
    // the places the measurement used. Grain in flat areas keeps its colour.
    let smooth = blur(&green, DETAIL_SIGMA * px, true);
    let mut magnitude = smooth;
    magnitude.data.par_iter_mut().zip(&green.data).for_each(|(s, g)| *s = (g - *s).abs());
    let strong = blur(&magnitude, 2.0 * px, true);
    drop(magnitude);
    let mut detail = strong;
    detail.data.par_chunks_mut(w).enumerate().for_each_init(
        || vec![0.0f32; w],
        |wide_g, (r, line)| {
            wide.row(1, r, 0, wide_g);
            for (v, g) in line.iter_mut().zip(wide_g.iter()) {
                *v = ((*v / g.max(1e-5f32) / DETAIL_LEAST * 2.0f32 - 1.0f32)).clamp(0.0, 1.0);
            }
        },
    );
    let dilated = Plane { width: w, height: h, data: dilate_parallel(&detail.data, w, h, 5) };
    drop(detail);
    let mut place = blur(&dilated, 2.0 * px, true);
    drop(dilated);
    place.data.par_chunks_mut(w).enumerate().for_each_init(
        || (vec![0.0f32; w], vec![0.0f32; w], vec![0.0f32; w]),
        |(wr, wg, wb), (r, line)| {
            wide.row(0, r, 0, wr);
            wide.row(1, r, 0, wg);
            wide.row(2, r, 0, wb);
            for x in 0..w {
                let g = wg[x].max(1e-5f32);
                let mut neutral = 1.0f32;
                for (k, value) in [wr[x], wb[x]].iter().enumerate() {
                    let ratio = value / g;
                    let off = (ratio.max(1e-5f32).ln() - grey[k]).abs();
                    neutral *= (2.0f32 - off / NEUTRAL_LOG).clamp(0.0, 1.0);
                }
                line[x] *= neutral;
            }
        },
    );
    let place = place;
    let rc = measurement.rows * measurement.columns;
    let maps = [0usize, 1].map(|k| {
        WeightMap::new(&measurement.loss[k * rc..(k + 1) * rc], &measurement.counts,
                       measurement.rows, measurement.columns, h, w)
    });
    // The ratio of a channel to green from the wide-area blur, for one row.
    let ratio_row = |k: usize, r: usize, ratio: &mut [f32], wg: &mut [f32]| {
        wide.row(1, r, 0, wg);
        wide.row(CHANNELS[k], r, 0, ratio);
        for (v, g) in ratio.iter_mut().zip(wg.iter()) {
            *v /= g.max(1e-5f32);
        }
    };
    for k in 0..2 {
        let sigma = (DETAIL_FACTOR * measurement.blur[k]).clamp(DETAIL_MIN, DETAIL_MAX) * px;
        if sigma < 0.7 {
            continue;
        }
        let any = (0..h).into_par_iter().any(|r| {
            let mut weight = vec![0.0f32; w];
            maps[k].row(r, &mut weight);
            weight.iter().zip(&place.data[r * w..(r + 1) * w]).any(|(a, b)| a * b != 0.0)
        });
        if !any {
            continue;
        }
        let green_smooth = blur(&green, sigma, true);
        let channel = if k == 0 { &mut red } else { &mut blue };
        let own_smooth = blur(channel, sigma, true);
        channel.data.par_chunks_mut(w).enumerate().for_each_init(
            || (vec![0.0f32; w], vec![0.0f32; w], vec![0.0f32; w]),
            |(weight, ratio, wg), (r, line)| {
                maps[k].row(r, weight);
                ratio_row(k, r, ratio, wg);
                let span = r * w..(r + 1) * w;
                let (g, gs, os, p) = (&green.data[span.clone()], &green_smooth.data[span.clone()],
                                      &own_smooth.data[span.clone()], &place.data[span]);
                for x in 0..w {
                    let wmap = weight[x] * p[x];
                    let g_fine = g[x] - gs[x];
                    let own_fine = line[x] - os[x];
                    line[x] += wmap * (g_fine * ratio[x] - own_fine);
                }
            },
        );
    }
    // Colour left beside strong edges, removed in proportion to the loss.
    let strength_row = |r: usize, a: &mut [f32], b: &mut [f32], out: &mut [f32]| {
        maps[0].row(r, a);
        maps[1].row(r, b);
        let p = &place.data[r * w..(r + 1) * w];
        for x in 0..w {
            out[x] = 0.5f32 * (a[x] * p[x]).max(b[x] * p[x]);
        }
    };
    let any_strength = px >= 0.35
        && (0..h).into_par_iter().any(|r| {
            let (mut a, mut b, mut s) = (vec![0.0f32; w], vec![0.0f32; w], vec![0.0f32; w]);
            strength_row(r, &mut a, &mut b, &mut s);
            s.iter().any(|&v| v != 0.0)
        });
    (0..h).into_par_iter().for_each_init(
        || vec![vec![0.0f32; w]; 6],
        |buffers, r| {
            let [a, b, s, ratio, wg, _] = &mut buffers[..] else { unreachable!() };
            let span = r * w..(r + 1) * w;
            let g = &green.data[span.clone()];
            let mut rows = [red.data[span.clone()].to_vec(), blue.data[span].to_vec()];
            if any_strength {
                strength_row(r, a, b, s);
                for k in 0..2 {
                    ratio_row(k, r, ratio, wg);
                    for x in 0..w {
                        rows[k][x] -= s[x] * (rows[k][x] - g[x] * ratio[x]);
                    }
                }
            }
            for x in 0..w {
                output.set(r, x, 0, encode(rows[0][x]));
                output.set(r, x, 1, encode(g[x]));
                output.set(r, x, 2, encode(rows[1][x]));
            }
        },
    );
}

// ---------------------------------------------------------------------------
// C entry points

const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;

/// Measure the colour fringe of a rendered picture.
///
/// # Safety
///
/// `pixels` addresses `height` rows of `row_stride` samples, each pixel
/// `pixel_stride` samples with red, green and blue first. `rows` and
/// `columns` must be the grid of `grid(height, width)`. `scale`, `blur` and
/// `grey` hold 2 values, `loss` 2 * rows * columns and `counts`
/// rows * columns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_fringe_measure(
    pixels: *const u16,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    px: f64,
    rows: usize,
    columns: usize,
    scale: *mut f64,
    loss: *mut f64,
    blur: *mut f64,
    counts: *mut i64,
    grey: *mut f64,
) -> i32 {
    if pixels.is_null() || scale.is_null() || loss.is_null() || blur.is_null() || counts.is_null() || grey.is_null() {
        return INVALID_POINTER;
    }
    if height < 2 || width < 2 || pixel_stride < 3 || !(px > 0.0) || grid(height, width) != (rows, columns) {
        return INVALID_ARGUMENT;
    }
    let image = Image { pixels, height, width, row_stride, pixel_stride };
    let found = measure(image, px);
    unsafe {
        std::slice::from_raw_parts_mut(scale, 2).copy_from_slice(&found.scale);
        std::slice::from_raw_parts_mut(blur, 2).copy_from_slice(&found.blur);
        std::slice::from_raw_parts_mut(grey, 2).copy_from_slice(&found.grey);
        std::slice::from_raw_parts_mut(loss, 2 * rows * columns).copy_from_slice(&found.loss);
        std::slice::from_raw_parts_mut(counts, rows * columns).copy_from_slice(&found.counts);
    }
    0
}

/// Correct a rendered picture into `output` (the first three channels).
///
/// # Safety
///
/// As `nkcolor_fringe_measure` for the picture and the measurement, which
/// here are inputs; `output` addresses a picture of the same size with its
/// own strides, and must not be `pixels`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_fringe_apply(
    pixels: *const u16,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    output: *mut u16,
    output_row_stride: usize,
    output_pixel_stride: usize,
    px: f64,
    rows: usize,
    columns: usize,
    scale: *const f64,
    loss: *const f64,
    blur: *const f64,
    counts: *const i64,
    grey: *const f64,
) -> i32 {
    if pixels.is_null() || output.is_null() || scale.is_null() || loss.is_null() || blur.is_null()
        || counts.is_null() || grey.is_null()
    {
        return INVALID_POINTER;
    }
    if height < 2 || width < 2 || pixel_stride < 3 || output_pixel_stride < 3 || !(px > 0.0)
        || rows == 0 || columns == 0
    {
        return INVALID_ARGUMENT;
    }
    let read = |p: *const f64, n: usize| unsafe { std::slice::from_raw_parts(p, n).to_vec() };
    let scale = read(scale, 2);
    let blur = read(blur, 2);
    let grey = read(grey, 2);
    let measurement = Measurement {
        scale: [scale[0], scale[1]],
        loss: read(loss, 2 * rows * columns),
        blur: [blur[0], blur[1]],
        counts: unsafe { std::slice::from_raw_parts(counts, rows * columns).to_vec() },
        rows,
        columns,
        grey: [grey[0], grey[1]],
    };
    let image = Image { pixels, height, width, row_stride, pixel_stride };
    let output = Output { pixels: output, row_stride: output_row_stride, pixel_stride: output_pixel_stride };
    apply(image, output, &measurement, px);
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernel_sums_to_one_and_has_opencv_sizes() {
        for (sigma, size) in [(0.5, 5usize), (2.0, 17), (3.0, 25), (6.25, 51), (12.5, 101)] {
            let k = kernel(sigma);
            assert_eq!(k.len(), size);
            let sum: f64 = k.iter().map(|&v| v as f64).sum();
            assert!((sum - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn reflect_mirrors_with_the_edge_pixel_repeated() {
        assert_eq!(reflect(-1, 5), 0);
        assert_eq!(reflect(-2, 5), 1);
        assert_eq!(reflect(5, 5), 4);
        assert_eq!(reflect(6, 5), 3);
        assert_eq!(reflect(-7, 3), 0);
    }

    #[test]
    fn the_transform_matches_a_plain_sum() {
        for n in [1usize, 2, 3, 4, 5, 8, 12, 30, 45, 64] {
            let input: Vec<Complex> = (0..n).map(|i| Complex::new((i as f64 * 0.7).sin(), (i as f64).cos())).collect();
            let mut out = vec![Complex::default(); n];
            Fft::new(n).forward(&input, &mut out);
            for k in 0..n {
                let mut sum = Complex::default();
                for (j, v) in input.iter().enumerate() {
                    let phase = -2.0 * std::f64::consts::PI * (j * k) as f64 / n as f64;
                    sum = sum.add(v.mul(Complex::new(phase.cos(), phase.sin())));
                }
                assert!((sum.re - out[k].re).abs() < 1e-9 && (sum.im - out[k].im).abs() < 1e-9, "n {n} k {k}");
            }
        }
    }

    #[test]
    fn optimal_sizes_follow_opencv() {
        assert_eq!(optimal_size(512), 512);
        assert_eq!(optimal_size(373), 375);
        assert_eq!(optimal_size(500), 500);
        assert_eq!(optimal_size(1), 1);
    }

    #[test]
    fn phase_correlation_finds_a_known_shift() {
        let side = 64;
        let mut seed = 99u64;
        let noise = Plane {
            width: side,
            height: side,
            data: (0..side * side)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 40) as f32 / (1u64 << 24) as f32
                })
                .collect(),
        };
        let a = blur(&noise, 2.0, false);
        // b(x) = a(x - d), d = (3, 1), wrapping round as np.roll does
        let b: Vec<f64> = (0..side * side)
            .map(|i| {
                let (r, c) = (i / side, i % side);
                a.data[((r + side - 1) % side) * side + (c + side - 3) % side] as f64
            })
            .collect();
        let a: Vec<f64> = a.data.iter().map(|&v| v as f64).collect();
        let correlator = Correlator::new(side);
        let (first, _) = correlator.spectra(&a, None);
        let [((dx, dy), response), _] = correlator.correlate(&first, &b, &a);
        assert!((dx - 3.0).abs() < 0.3 && (dy - 1.0).abs() < 0.3, "{dx} {dy}");
        assert!(response > 0.1);
    }

    #[test]
    fn encoding_round_trips_every_code() {
        let table = linear_table();
        for code in (0..65_536u32).step_by(7) {
            assert_eq!(encode(table[code as usize]) as u32, code);
        }
    }

    fn scene(height: usize, width: usize, soft_red: f64) -> Vec<u16> {
        // A grey sky with thin dark lines, red optionally softer.
        let mut base = Plane::new(width, height);
        for r in 0..height {
            for c in 0..width {
                let line = ((c as f64 * 0.37 + r as f64 * 0.11) % 23.0) < 2.5
                    || ((r as f64 * 0.41 - c as f64 * 0.07).rem_euclid(31.0)) < 2.0;
                base.data[r * width + c] = if line { 0.06 } else { 0.55 };
            }
        }
        let red = blur(&base, soft_red, false);
        let mut out = vec![0u16; height * width * 3];
        let mut seed = 12345u64;
        let mut noise = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5) as f32 * 0.004
        };
        for i in 0..height * width {
            out[i * 3] = encode(red.data[i] * 0.9 + noise());
            out[i * 3 + 1] = encode(base.data[i] + noise());
            out[i * 3 + 2] = encode(base.data[i] * 1.1 + noise());
        }
        out
    }

    fn image_of(pixels: &[u16], height: usize, width: usize) -> Image {
        Image { pixels: pixels.as_ptr(), height, width, row_stride: width * 3, pixel_stride: 3 }
    }

    #[test]
    fn a_soft_red_channel_is_measured_and_corrected_and_matching_channels_are_left_alone() {
        let (h, w) = (600, 900);
        let sharp = scene(h, w, 0.0);
        let found = measure(image_of(&sharp, h, w), 1.0);
        let measured: Vec<f64> = (0..found.counts.len())
            .filter(|&i| found.counts[i] >= LEAST_PIXELS)
            .map(|i| found.loss[i])
            .collect();
        assert!(!measured.is_empty());
        assert!(measured.iter().all(|&v| v < 0.1), "{measured:?}");

        let soft = scene(h, w, 1.6);
        let found = measure(image_of(&soft, h, w), 1.0);
        let rc = found.rows * found.columns;
        let red: Vec<f64> = (0..rc).filter(|&i| found.counts[i] >= LEAST_PIXELS).map(|i| found.loss[i]).collect();
        let blue: Vec<f64> = (0..rc).filter(|&i| found.counts[i] >= LEAST_PIXELS).map(|i| found.loss[rc + i]).collect();
        assert!(red.iter().all(|&v| v > 0.25), "{red:?}");
        assert!(blue.iter().all(|&v| v < 0.1), "{blue:?}");
        assert!(found.blur[0] >= 1.0);
        let mut out = vec![0u16; h * w * 3];
        let output = Output { pixels: out.as_mut_ptr(), row_stride: w * 3, pixel_stride: 3 };
        apply(image_of(&soft, h, w), output, &found, 1.0);
        // The red detail moves towards green's.
        let off = |pixels: &[u16]| -> f64 {
            let table = linear_table();
            (0..h * w)
                .map(|i| (table[pixels[i * 3] as usize] as f64 / 0.9 - table[pixels[i * 3 + 1] as usize] as f64).abs())
                .sum::<f64>()
        };
        assert!(off(&out) < 0.8 * off(&soft));
    }
}
