//! Optical dust/heal fill: LightCraft's PatchMatch completion over a caller mask.
//!
//! The algorithm lives vendored in `third_party/artcraft-inpaint`
//! (MIT OR Apache-2.0, ArtCraft Team and LightCraft contributors).
//! This module only adapts its buffers to the native calling convention.

use crate::dust_cnn;
use crate::dust_tree;
use crate::inpaint;
use crate::parallel;
use rayon::prelude::*;

const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;
const DETECT_LONG_EDGE: f32 = 2000.0;

/// Fill every hole pixel of an interleaved float32 RGB image in place.
///
/// `pixels` holds `height * row_stride` floats, each pixel `pixel_stride`
/// floats with red, green, blue first; `hole` holds one byte per pixel
/// (`height * width`), nonzero to rebuild. Reads and writes only inside
/// those bounds. Returns 0, 1 for a null pointer, 2 for a bad shape.
/// A hole with nothing to copy from keeps its input pixels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_heal_patchmatch(
    pixels: *mut f32,
    hole: *const u8,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
) -> i32 {
    if pixels.is_null() || hole.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width == 0 || pixel_stride < 3 {
        return INVALID_ARGUMENT;
    }
    let (flat, mask) = unsafe {
        let mut flat = vec![0.0f32; height * width * 3];
        for y in 0..height {
            let src = std::slice::from_raw_parts(
                pixels.add(y * row_stride),
                width * pixel_stride,
            );
            for x in 0..width {
                flat[(y * width + x) * 3..][..3]
                    .copy_from_slice(&src[x * pixel_stride..][..3]);
            }
        }
        let mask =
            std::slice::from_raw_parts(hole, height * width).to_vec();
        (flat, mask)
    };
    if mask.iter().all(|&v| v == 0) {
        return 0;
    }
    let hole: Vec<bool> = mask.iter().map(|&v| v != 0).collect();
    let filled = inpaint::complete(
        width,
        height,
        3,
        &flat,
        &hole,
        &inpaint::CompleteParams::default(),
    )
    .unwrap_or_else(|| inpaint::membrane_fill(width, height, 3, &flat, &hole));
    let (pixels3, _) = filled.as_chunks::<3>();
    unsafe {
        for y in 0..height {
            let dst = std::slice::from_raw_parts_mut(
                pixels.add(y * row_stride),
                width * pixel_stride,
            );
            for x in 0..width {
                dst[x * pixel_stride..][..3]
                    .copy_from_slice(&pixels3[y * width + x]);
            }
        }
    }
    0
}

const PAINT_SEED_BAR: f32 = 2.25;
const PAINT_GROW_FLOOR: f32 = 1.30;
const AUTO_REFINE_SEED_BAR: f32 = 2.6;
const AUTO_REFINE_GROW_FLOOR: f32 = 1.55;
const PAINT_MIN_PIXEL_EXCESS: f32 = 0.015;
const PAINT_COARSE_UP_EXCESS: f32 = 0.018;
const AUTO_SEED_BAR: f32 = 5.3;
const AUTO_GROW_FLOOR: f32 = 2.15;
const AUTO_MIN_EXCESS: f32 = 0.056;
const AUTO_FLAT_MIN_EXCESS: f32 = 0.040;
const AUTO_MIN_SIGMA: f32 = 0.012;
const AUTO_FLAT_CEIL: f32 = 0.015;
const AUTO_FLAT_BOOST: f32 = 0.80;
const AUTO_TEXTURE_FLOOR: f32 = 0.016;
const AUTO_TEXTURE_GAIN: f32 = 85.0;
const AUTO_TEXTURE_CAP: f32 = 0.065;
const AUTO_CROWD_SCORE_THR: f32 = 3.2;
const AUTO_CROWD_FLOOR: f32 = 0.018;
const AUTO_CROWD_GAIN: f32 = 30.0;
const AUTO_MAX_BUSY_SC: f32 = 0.040;
const AUTO_MAX_BUSY_FLAT: f32 = 0.060;
const AUTO_NBR_RADIUS_S2: isize = 24;
const AUTO_NBR_TEX_FLOOR: f32 = 0.015;
const AUTO_PIN_TEX: f32 = 0.013;
const AUTO_PIN_DARK_BG: f32 = 0.48;
const AUTO_PIN_EX_DARK: f32 = 0.105;
const AUTO_PIN_EX_LIGHT: f32 = 0.170;
const AUTO_PIN_SC: f32 = 7.8;
const AUTO_PIN_SIG: f32 = 0.038;
const AUTO_PIN_BUSY: f32 = 0.016;

/// O(N) separable box mean with edge-replicate padding in f64 (matches OpenCV BORDER_REPLICATE and JS Number).
fn box_mean_replicate(src: &[f32], rh: usize, rw: usize, radius: usize) -> Vec<f32> {
    let n = rh * rw;
    if n == 0 {
        return Vec::new();
    }
    let win = (2 * radius + 1) as f64;
    let inv_win = 1.0 / win;
    let mut tmp = vec![0.0f64; n];
    for y in 0..rh {
        let row = &src[y * rw..(y + 1) * rw];
        let dst = &mut tmp[y * rw..(y + 1) * rw];
        let mut acc = 0.0f64;
        for d in -(radius as isize)..=(radius as isize) {
            let x = d.clamp(0, rw as isize - 1) as usize;
            acc += row[x] as f64;
        }
        dst[0] = acc * inv_win;
        for x in 1..rw {
            let x_out = (x as isize - 1 - radius as isize).clamp(0, rw as isize - 1) as usize;
            let x_in = (x as isize + radius as isize).clamp(0, rw as isize - 1) as usize;
            acc += row[x_in] as f64 - row[x_out] as f64;
            dst[x] = acc * inv_win;
        }
    }
    let mut out = vec![0.0f32; n];
    for x in 0..rw {
        let mut acc = 0.0f64;
        for d in -(radius as isize)..=(radius as isize) {
            let y = d.clamp(0, rh as isize - 1) as usize;
            acc += tmp[y * rw + x];
        }
        out[x] = (acc * inv_win) as f32;
        for y in 1..rh {
            let y_out = (y as isize - 1 - radius as isize).clamp(0, rh as isize - 1) as usize;
            let y_in = (y as isize + radius as isize).clamp(0, rh as isize - 1) as usize;
            acc += tmp[y_in * rw + x] - tmp[y_out * rw + x];
            out[y * rw + x] = (acc * inv_win) as f32;
        }
    }
    out
}

/// O(N) separable local standard deviation with edge-replicate padding in f64.
fn box_std_replicate(src: &[f32], rh: usize, rw: usize, radius: usize) -> Vec<f32> {
    let n = rh * rw;
    if n == 0 {
        return Vec::new();
    }
    let m1 = box_mean_replicate(src, rh, rw, radius);
    let sq: Vec<f32> = src.iter().map(|&v| v * v).collect();
    let m2 = box_mean_replicate(&sq, rh, rw, radius);
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let var = (m2[i] as f64 - (m1[i] as f64) * (m1[i] as f64)).max(0.0);
        out[i] = var.sqrt() as f32;
    }
    out
}

#[inline]
fn median_in_place(slice: &mut [f32]) -> f32 {
    let mid = slice.len() / 2;
    let (_, med, _) = slice.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    *med
}

/// Separable 9x9 grey opening on a `rh x rw` density plane.
fn separable_grey_opening_9x9(dens: &[f32], rh: usize, rw: usize) -> Vec<f32> {
    let r_foot: usize = 4;
    let mut tmp = vec![0.0f32; rw * rh];
    let mut eroded = vec![0.0f32; rw * rh];
    let mut opened = vec![0.0f32; rw * rh];
    let use_par = parallel::threads() > 1 && rw * rh >= 32_768;

    let min_h = |y: usize, dst: &mut [f32]| {
        let row = &dens[y * rw..(y + 1) * rw];
        for x in 0..rw {
            let a = x.saturating_sub(r_foot);
            let b = (x + r_foot).min(rw - 1);
            let mut m = f32::INFINITY;
            for &v in &row[a..=b] {
                if v < m {
                    m = v;
                }
            }
            dst[x] = m;
        }
    };
    if use_par {
        parallel::run(|| {
            tmp.par_chunks_exact_mut(rw)
                .enumerate()
                .for_each(|(y, dst)| min_h(y, dst));
        });
    } else {
        for (y, dst) in tmp.chunks_exact_mut(rw).enumerate() {
            min_h(y, dst);
        }
    }

    let min_v = |y: usize, dst: &mut [f32]| {
        let a = y.saturating_sub(r_foot);
        let b = (y + r_foot).min(rh - 1);
        for x in 0..rw {
            let mut m = f32::INFINITY;
            for k in a..=b {
                let v = tmp[k * rw + x];
                if v < m {
                    m = v;
                }
            }
            dst[x] = m;
        }
    };
    if use_par {
        parallel::run(|| {
            eroded
                .par_chunks_exact_mut(rw)
                .enumerate()
                .for_each(|(y, dst)| min_v(y, dst));
        });
    } else {
        for (y, dst) in eroded.chunks_exact_mut(rw).enumerate() {
            min_v(y, dst);
        }
    }

    let max_h = |y: usize, dst: &mut [f32]| {
        let row = &eroded[y * rw..(y + 1) * rw];
        for x in 0..rw {
            let a = x.saturating_sub(r_foot);
            let b = (x + r_foot).min(rw - 1);
            let mut m = f32::NEG_INFINITY;
            for &v in &row[a..=b] {
                if v > m {
                    m = v;
                }
            }
            dst[x] = m;
        }
    };
    if use_par {
        parallel::run(|| {
            tmp.par_chunks_exact_mut(rw)
                .enumerate()
                .for_each(|(y, dst)| max_h(y, dst));
        });
    } else {
        for (y, dst) in tmp.chunks_exact_mut(rw).enumerate() {
            max_h(y, dst);
        }
    }

    let max_v = |y: usize, dst: &mut [f32]| {
        let a = y.saturating_sub(r_foot);
        let b = (y + r_foot).min(rh - 1);
        for x in 0..rw {
            let mut m = f32::NEG_INFINITY;
            for k in a..=b {
                let v = tmp[k * rw + x];
                if v > m {
                    m = v;
                }
            }
            dst[x] = m;
        }
    };
    if use_par {
        parallel::run(|| {
            opened
                .par_chunks_exact_mut(rw)
                .enumerate()
                .for_each(|(y, dst)| max_v(y, dst));
        });
    } else {
        for (y, dst) in opened.chunks_exact_mut(rw).enumerate() {
            max_v(y, dst);
        }
    }

    opened
}

/// Compute `(med9, excess)` where `med9` is the strided 5x5 median over 9x9 and
/// `excess = dens - max(med9, opened)`.
fn strided_excess_with_med(
    dens: &[f32],
    opened: &[f32],
    rh: usize,
    rw: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut med9 = vec![0.0f32; rw * rh];
    let mut excess = vec![0.0f32; rw * rh];
    let compute_row = |y: usize, m_dst: &mut [f32], e_dst: &mut [f32]| {
        let mut win = [0.0f32; 25];
        let row = y * rw;
        for x in 0..rw {
            let mut n = 0usize;
            let mut dy: isize = -4;
            while dy <= 4 {
                let yy = (y as isize + dy).clamp(0, rh as isize - 1) as usize * rw;
                let mut dx: isize = -4;
                while dx <= 4 {
                    let xx = (x as isize + dx).clamp(0, rw as isize - 1) as usize;
                    win[n] = dens[yy + xx];
                    n += 1;
                    dx += 2;
                }
                dy += 2;
            }
            let med = median_in_place(&mut win[..n]);
            let bg = med.max(opened[row + x]);
            m_dst[x] = med;
            e_dst[x] = dens[row + x] - bg;
        }
    };
    if parallel::threads() > 1 && rw * rh >= 32_768 {
        parallel::run(|| {
            med9.par_chunks_exact_mut(rw)
                .zip(excess.par_chunks_exact_mut(rw))
                .enumerate()
                .for_each(|(y, (m_dst, e_dst))| compute_row(y, m_dst, e_dst));
        });
    } else {
        for y in 0..rh {
            let off = y * rw;
            compute_row(y, &mut med9[off..off + rw], &mut excess[off..off + rw]);
        }
    }
    (med9, excess)
}

/// Density excess over `max(strided 9x9 median, grey opening)`.
fn strided_excess_5x5(dens: &[f32], opened: &[f32], rh: usize, rw: usize) -> Vec<f32> {
    strided_excess_with_med(dens, opened, rh, rw).1
}

/// Refinement stride pyramid bridging fine (1), intermediate (2), and coarse scales.
#[inline]
fn refine_strides(coarse_stride: usize) -> Vec<usize> {
    if coarse_stride <= 1 {
        vec![1]
    } else if coarse_stride == 2 {
        vec![1, 2]
    } else {
        vec![1, 2, coarse_stride]
    }
}

/// Score `(3x3 mean + 4-angle 5-px line filter) / MAD` for coarse refinement strides.
#[inline]
fn excess_signal_coarse_at(excess: &[f32], rh: usize, rw: usize, sy: usize, sx: usize) -> f32 {
    let mut sum = 0.0f32;
    for dy in -1isize..=1 {
        let yy = (sy as isize + dy).clamp(0, rh as isize - 1) as usize * rw;
        for dx in -1isize..=1 {
            let xx = (sx as isize + dx).clamp(0, rw as isize - 1) as usize;
            sum += excess[yy + xx];
        }
    }
    let avg = sum * (1.0f32 / 9.0f32);
    if excess[sy * rw + sx] <= 0.0 {
        return avg;
    }
    let (mut s0, mut s90, mut s45, mut s135) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for k in -2isize..=2 {
        let xk = (sx as isize + k).clamp(0, rw as isize - 1) as usize;
        let yk = (sy as isize + k).clamp(0, rh as isize - 1) as usize;
        let xmk = (sx as isize - k).clamp(0, rw as isize - 1) as usize;
        s0 += excess[sy * rw + xk];
        s90 += excess[yk * rw + sx];
        s45 += excess[yk * rw + xk];
        s135 += excess[yk * rw + xmk];
    }
    let line_max = s0.max(s90).max(s45.max(s135)) * (1.0f32 / 5.0f32);
    avg.max(line_max * 1.25)
}

/// Prevent large painted defects from inflating their own local MAD estimate.
#[inline]
fn unpainted_mad_sigma(
    excess: &[f32],
    local_paint: &[u8],
    rh: usize,
    rw: usize,
    sy: usize,
    sx: usize,
    base_sigma: f32,
) -> f32 {
    let mut buf = [0.0f32; 81];
    let mut cnt = 0usize;
    let mut dy: isize = -12;
    while dy <= 12 {
        let yy = (sy as isize + dy).clamp(0, rh as isize - 1) as usize * rw;
        let mut dx: isize = -12;
        while dx <= 12 {
            let xx = (sx as isize + dx).clamp(0, rw as isize - 1) as usize;
            let idx = yy + xx;
            if local_paint[idx] == 0 {
                buf[cnt] = excess[idx];
                cnt += 1;
            }
            dx += 3;
        }
        dy += 3;
    }
    if cnt < 24 {
        return base_sigma;
    }
    let med = median_in_place(&mut buf[..cnt]);
    for k in 0..cnt {
        buf[k] = (buf[k] - med).abs();
    }
    let u_sig = (median_in_place(&mut buf[..cnt]) * 1.4826).max(AUTO_MIN_SIGMA);
    base_sigma.min(u_sig * 1.10)
}

const K11: [isize; 11] = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5];
const NEG_K11: [isize; 11] = [5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5];
const HALF11: [isize; 11] = [-2, -2, -1, -1, 0, 0, 0, 1, 1, 2, 2];
const NEG_HALF11: [isize; 11] = [2, 2, 1, 1, 0, 0, 0, -1, -1, -2, -2];
const ZERO11: [isize; 11] = [0; 11];

/// Eight integer 11-tap ridge kernels closed under D4 (quarter-turns and flips).
const RIDGE_KERNELS: [([isize; 11], [isize; 11], isize, isize); 8] = [
    (K11, ZERO11, 0, 2),
    (ZERO11, K11, 2, 0),
    (K11, K11, 2, -2),
    (K11, NEG_K11, 2, 2),
    (K11, HALF11, -1, 2),
    (K11, NEG_HALF11, 1, 2),
    (HALF11, K11, 2, -1),
    (NEG_HALF11, K11, 2, 1),
];

/// Max-over-8-angles ridge-minus-flank contrast for thin 1-2 px and subpixel hairs.
#[inline]
fn ridge_d4_at(dens: &[f32], rh: usize, rw: usize, sy: usize, sx: usize) -> f32 {
    let rh_max = rh as isize - 1;
    let rw_max = rw as isize - 1;
    let sy_i = sy as isize;
    let sx_i = sx as isize;
    let mut best = f32::NEG_INFINITY;
    let inv = 1.0f32 / 11.0f32;
    for &(ref dxs, ref dys, fx, fy) in &RIDGE_KERNELS {
        let (mut c, mut l, mut r) = (0.0f32, 0.0f32, 0.0f32);
        for k in 0..11 {
            let x = sx_i + dxs[k];
            let y = sy_i + dys[k];
            let cx = x.clamp(0, rw_max) as usize;
            let cy = y.clamp(0, rh_max) as usize;
            let lx = (x + fx).clamp(0, rw_max) as usize;
            let ly = (y + fy).clamp(0, rh_max) as usize;
            let rx = (x - fx).clamp(0, rw_max) as usize;
            let ry = (y - fy).clamp(0, rh_max) as usize;
            c += dens[cy * rw + cx];
            l += dens[ly * rw + lx];
            r += dens[ry * rw + rx];
        }
        let rv = (c - l).min(c - r) * inv;
        if rv > best {
            best = rv;
        }
    }
    best
}

/// Score `(3x3 mean + optional 4-angle 7-px line filter) / strided 21x21 MAD` at `(sy, sx)`.
#[inline]
fn excess_signal_at(
    excess: &[f32],
    rh: usize,
    rw: usize,
    sy: usize,
    sx: usize,
    use_line_filter: bool,
) -> f32 {
    let mut sum = 0.0f32;
    for dy in -1isize..=1 {
        let yy = (sy as isize + dy).clamp(0, rh as isize - 1) as usize * rw;
        for dx in -1isize..=1 {
            let xx = (sx as isize + dx).clamp(0, rw as isize - 1) as usize;
            sum += excess[yy + xx];
        }
    }
    let avg = sum * (1.0f32 / 9.0f32);
    let si = sy * rw + sx;
    if !use_line_filter || excess[si] <= 0.0 {
        return avg;
    }
    let (mut s0, mut s90, mut s45, mut s135) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for k in -3isize..=3 {
        let xk = (sx as isize + k).clamp(0, rw as isize - 1) as usize;
        let yk = (sy as isize + k).clamp(0, rh as isize - 1) as usize;
        let xmk = (sx as isize - k).clamp(0, rw as isize - 1) as usize;
        s0 += excess[sy * rw + xk];
        s90 += excess[yk * rw + sx];
        s45 += excess[yk * rw + xk];
        s135 += excess[yk * rw + xmk];
    }
    let line_max = s0.max(s90).max(s45.max(s135)) * (1.0f32 / 7.0f32);
    avg.max(line_max * 1.35)
}

#[inline]
fn strided_mad_sigma(excess: &[f32], rh: usize, rw: usize, sy: usize, sx: usize) -> f32 {
    let mut mad = [0.0f32; 49];
    let mut mn = 0usize;
    let mut dy: isize = -9;
    while dy <= 9 {
        let yy = (sy as isize + dy).clamp(0, rh as isize - 1) as usize * rw;
        let mut dx: isize = -9;
        while dx <= 9 {
            let xx = (sx as isize + dx).clamp(0, rw as isize - 1) as usize;
            mad[mn] = excess[yy + xx];
            mn += 1;
            dx += 3;
        }
        dy += 3;
    }
    let med = median_in_place(&mut mad[..mn]);
    for k in 0..mn {
        mad[k] = (mad[k] - med).abs();
    }
    (median_in_place(&mut mad[..mn]) * 1.4826).max(AUTO_MIN_SIGMA)
}

struct Component {
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
    pixels: Vec<usize>,
}

fn refine_component_at_stride(
    rgb: &[u16],
    height: usize,
    width: usize,
    channels: usize,
    comp: &Component,
    stride: usize,
    sign: f32,
    seed_bar: f32,
    grow_floor: f32,
    brush_hint: bool,
) -> Vec<usize> {
    let pad = 16 * stride;
    let rx0 = comp.min_x.saturating_sub(pad);
    let ry0 = comp.min_y.saturating_sub(pad);
    let rx1 = (comp.max_x + pad + 1).min(width);
    let ry1 = (comp.max_y + pad + 1).min(height);
    let rw = (rx1 - rx0).div_ceil(stride).max(1);
    let rh = (ry1 - ry0).div_ceil(stride).max(1);

    // 1. Optical density on strided ROI.
    let inv_scale = 1.0f32 / (3.0f32 * 65535.0f32);
    let mut dens = vec![0.0f32; rw * rh];
    for sy in 0..rh {
        let src_y = (ry0 + sy * stride).min(height - 1);
        let row_off = src_y * width * channels;
        let dst_off = sy * rw;
        for sx in 0..rw {
            let src_x = (rx0 + sx * stride).min(width - 1);
            let p = row_off + src_x * channels;
            let mean = (rgb[p] as f32 + rgb[p + 1] as f32 + rgb[p + 2] as f32) * inv_scale;
            let d = -mean.clamp(1e-4, 1.0).log10();
            dens[dst_off + sx] = if sign < 0.0 { -d } else { d };
        }
    }

    // 2. Separable 9x9 grey opening & density excess over max(strided 9x9 median, opening).
    let opened = separable_grey_opening_9x9(&dens, rh, rw);
    let (med9, excess) = strided_excess_with_med(&dens, &opened, rh, rw);

    // 3. Project component pixels onto the strided ROI.
    let mut local_paint = vec![0u8; rw * rh];
    for &idx in &comp.pixels {
        let y = idx / width;
        let x = idx - y * width;
        let sx = ((x - rx0) / stride).min(rw - 1);
        let sy = ((y - ry0) / stride).min(rh - 1);
        local_paint[sy * rw + sx] = 1;
    }

    // 4. Score inside painted cells using unpainted-surround MAD to avoid self-contamination.
    let mut score = vec![0.0f32; rw * rh];
    let mut sigma_map = vec![AUTO_MIN_SIGMA; rw * rh];
    let mut seeds: Vec<usize> = Vec::new();
    for sy in 0..rh {
        for sx in 0..rw {
            let si = sy * rw + sx;
            if local_paint[si] == 0 {
                continue;
            }
            let signal = if stride == 1 {
                excess_signal_at(&excess, rh, rw, sy, sx, true)
            } else {
                excess_signal_coarse_at(&excess, rh, rw, sy, sx)
            };
            let base_sigma = strided_mad_sigma(&excess, rh, rw, sy, sx);
            let sigma = unpainted_mad_sigma(&excess, &local_paint, rh, rw, sy, sx, base_sigma);
            let sc = signal / sigma;
            sigma_map[si] = sigma;
            score[si] = sc;
            if sc >= seed_bar && (dens[si] - opened[si]) >= PAINT_MIN_PIXEL_EXCESS {
                seeds.push(si);
            }
        }
    }

    let do_ridge = stride == 1 && brush_hint;
    if seeds.is_empty() && !do_ridge {
        return Vec::new();
    }

    // 5. 8-connected hysteresis growth inside local_paint (gated by pixel excess).
    let mut grown = vec![0u8; rw * rh];
    let mut any_grown = false;
    if !seeds.is_empty() {
        let mut queue: Vec<usize> = Vec::with_capacity(seeds.len() * 4);
        for &s in &seeds {
            if grown[s] == 0 {
                grown[s] = 1;
                any_grown = true;
                queue.push(s);
            }
        }
        let mut head = 0usize;
        while head < queue.len() {
            let cur = queue[head];
            head += 1;
            let sy = cur / rw;
            let sx = cur - sy * rw;
            let y0 = sy.saturating_sub(1);
            let y1 = (sy + 1).min(rh - 1);
            let x0 = sx.saturating_sub(1);
            let x1 = (sx + 1).min(rw - 1);
            for ny in y0..=y1 {
                let row_off = ny * rw;
                for nx in x0..=x1 {
                    let nb = row_off + nx;
                    if grown[nb] == 0
                        && local_paint[nb] != 0
                        && score[nb] >= grow_floor
                        && (dens[nb] - opened[nb]) >= PAINT_MIN_PIXEL_EXCESS
                    {
                        grown[nb] = 1;
                        queue.push(nb);
                    }
                }
            }
        }
    }

    // 6. D4-symmetric 8-angle ridge pass + 1-px gap bridge for thin hairs under brush hints.
    if do_ridge {
        let mut r_norm = vec![0.0f32; rw * rh];
        let mut r_seeds: Vec<usize> = Vec::new();
        for sy in 0..rh {
            for sx in 0..rw {
                let si = sy * rw + sx;
                if local_paint[si] == 0 {
                    continue;
                }
                let rn = ridge_d4_at(&dens, rh, rw, sy, sx) / sigma_map[si];
                r_norm[si] = rn;
                if rn >= 1.60
                    && (dens[si] - opened[si]) >= 0.015
                    && (dens[si] - med9[si]) >= 0.010
                {
                    r_seeds.push(si);
                }
            }
        }
        if !r_seeds.is_empty() {
            let mut r_vis = vec![0u8; rw * rh];
            let mut r_queue: Vec<usize> = Vec::new();
            for &s in &r_seeds {
                if r_vis[s] != 0 {
                    continue;
                }
                r_vis[s] = 1;
                r_queue.clear();
                r_queue.push(s);
                let mut head = 0usize;
                let (mut cmin_x, mut cmax_x, mut cmin_y, mut cmax_y) = (rw, 0usize, rh, 0usize);
                let mut touches_grown = false;
                while head < r_queue.len() {
                    let cur = r_queue[head];
                    head += 1;
                    let sy = cur / rw;
                    let sx = cur - sy * rw;
                    cmin_x = cmin_x.min(sx);
                    cmax_x = cmax_x.max(sx);
                    cmin_y = cmin_y.min(sy);
                    cmax_y = cmax_y.max(sy);
                    if grown[cur] != 0 {
                        touches_grown = true;
                    }
                    let y0 = sy.saturating_sub(1);
                    let y1 = (sy + 1).min(rh - 1);
                    let x0 = sx.saturating_sub(1);
                    let x1 = (sx + 1).min(rw - 1);
                    for ny in y0..=y1 {
                        let row_off = ny * rw;
                        for nx in x0..=x1 {
                            let nb = row_off + nx;
                            if r_vis[nb] == 0
                                && local_paint[nb] != 0
                                && r_norm[nb] >= 0.95
                                && (dens[nb] - opened[nb]) >= 0.012
                                && (dens[nb] - med9[nb]) >= 0.005
                            {
                                r_vis[nb] = 1;
                                r_queue.push(nb);
                            }
                        }
                    }
                }
                let bw = cmax_x - cmin_x + 1;
                let bh = cmax_y - cmin_y + 1;
                let area = r_queue.len();
                let elong = (bw * bw + bh * bh) as f32 / (area as f32).max(1.0);
                if (bw.max(bh) >= 8 && elong >= 3.8) || touches_grown {
                    for &idx in &r_queue {
                        grown[idx] = 1;
                    }
                    any_grown = true;
                }
            }
        }
        if any_grown {
            let mut dil = vec![0u8; rw * rh];
            for sy in 0..rh {
                let y0 = sy.saturating_sub(1);
                let y1 = (sy + 1).min(rh - 1);
                for sx in 0..rw {
                    let x0 = sx.saturating_sub(1);
                    let x1 = (sx + 1).min(rw - 1);
                    let mut hit = false;
                    'outer_d: for ny in y0..=y1 {
                        let row_off = ny * rw;
                        for nx in x0..=x1 {
                            if grown[row_off + nx] != 0 {
                                hit = true;
                                break 'outer_d;
                            }
                        }
                    }
                    if hit {
                        dil[sy * rw + sx] = 1;
                    }
                }
            }
            for sy in 0..rh {
                let y0 = sy.saturating_sub(1);
                let y1 = (sy + 1).min(rh - 1);
                for sx in 0..rw {
                    let si = sy * rw + sx;
                    if grown[si] != 0 || local_paint[si] == 0 {
                        continue;
                    }
                    if (dens[si] - opened[si]) < 0.014 || (r_norm[si] < 0.65 && score[si] < 1.05) {
                        continue;
                    }
                    let x0 = sx.saturating_sub(1);
                    let x1 = (sx + 1).min(rw - 1);
                    let mut all_on = true;
                    'outer_e: for ny in y0..=y1 {
                        let row_off = ny * rw;
                        for nx in x0..=x1 {
                            if dil[row_off + nx] == 0 {
                                all_on = false;
                                break 'outer_e;
                            }
                        }
                    }
                    if all_on {
                        grown[si] = 1;
                    }
                }
            }
        }
    }

    if !any_grown {
        return Vec::new();
    }

    let mut out = Vec::new();
    for &idx in &comp.pixels {
        let y = idx / width;
        let x = idx - y * width;
        let sx = ((x - rx0) / stride).min(rw - 1);
        let sy = ((y - ry0) / stride).min(rh - 1);
        let si = sy * rw + sx;
        if grown[si] != 0 {
            if stride == 1 {
                out.push(idx);
            } else {
                let p = idx * channels;
                let mean = (rgb[p] as f32 + rgb[p + 1] as f32 + rgb[p + 2] as f32) * inv_scale;
                let d = -mean.clamp(1e-4, 1.0).log10();
                let sd = if sign < 0.0 { -d } else { d };
                let coarse_bg = dens[si] - excess[si];
                if sd - coarse_bg >= PAINT_COARSE_UP_EXCESS {
                    out.push(idx);
                }
            }
        }
    }
    out
}

fn refine_dust_mask_impl(
    rgb: *const u16,
    painted: *const u8,
    out_mask: *mut u8,
    height: usize,
    width: usize,
    channels: usize,
    sign: f32,
    seed_bar: f32,
    grow_floor: f32,
    full_long_edge: usize,
) -> i32 {
    if rgb.is_null() || painted.is_null() || out_mask.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width == 0 || channels < 3 {
        return INVALID_ARGUMENT;
    }
    let total = height * width;
    let (rgb_slice, painted_slice, out_slice) = unsafe {
        (
            std::slice::from_raw_parts(rgb, total * channels),
            std::slice::from_raw_parts(painted, total),
            std::slice::from_raw_parts_mut(out_mask, total),
        )
    };
    out_slice.fill(0);

    // 4-connected components of painted mask.
    let mut visited = vec![0u8; total];
    let mut components: Vec<Component> = Vec::new();
    let mut queue: Vec<usize> = Vec::new();
    for idx in 0..total {
        if painted_slice[idx] == 0 || visited[idx] != 0 {
            continue;
        }
        queue.clear();
        visited[idx] = 1;
        queue.push(idx);
        let mut head = 0usize;
        let mut min_x = width;
        let mut min_y = height;
        let mut max_x = 0usize;
        let mut max_y = 0usize;
        while head < queue.len() {
            let cur = queue[head];
            head += 1;
            let y = cur / width;
            let x = cur - y * width;
            if x < min_x { min_x = x; }
            if x > max_x { max_x = x; }
            if y < min_y { min_y = y; }
            if y > max_y { max_y = y; }
            if x > 0 && painted_slice[cur - 1] != 0 && visited[cur - 1] == 0 {
                visited[cur - 1] = 1;
                queue.push(cur - 1);
            }
            if x + 1 < width && painted_slice[cur + 1] != 0 && visited[cur + 1] == 0 {
                visited[cur + 1] = 1;
                queue.push(cur + 1);
            }
            if y > 0 && painted_slice[cur - width] != 0 && visited[cur - width] == 0 {
                visited[cur - width] = 1;
                queue.push(cur - width);
            }
            if y + 1 < height && painted_slice[cur + width] != 0 && visited[cur + width] == 0 {
                visited[cur + width] = 1;
                queue.push(cur + width);
            }
        }
        components.push(Component {
            min_x,
            min_y,
            max_x,
            max_y,
            pixels: queue.clone(),
        });
    }

    if components.is_empty() {
        return 0;
    }

    let long_edge = if full_long_edge > 0 {
        full_long_edge
    } else {
        height.max(width)
    };
    let coarse_stride = ((long_edge as f32) / DETECT_LONG_EDGE)
        .round()
        .max(1.0) as usize;
    let strides = refine_strides(coarse_stride);

    let hits: Vec<Vec<usize>> = if components.len() > 1 && parallel::threads() > 1 {
        parallel::run(|| {
            components
                .par_iter()
                .map(|comp| {
                    let mut combined = Vec::new();
                    for &stride in &strides {
                        combined.extend(refine_component_at_stride(
                            rgb_slice, height, width, channels, comp, stride, sign, seed_bar,
                            grow_floor, true,
                        ));
                    }
                    combined
                })
                .collect()
        })
    } else {
        components
            .iter()
            .map(|comp| {
                let mut combined = Vec::new();
                for &stride in &strides {
                    combined.extend(refine_component_at_stride(
                        rgb_slice, height, width, channels, comp, stride, sign, seed_bar,
                        grow_floor, true,
                    ));
                }
                combined
            })
            .collect()
    };

    for comp_hits in hits {
        for idx in comp_hits {
            out_slice[idx] = 1;
        }
    }
    0
}

fn nearest_clean_shift_slice(
    clean: &[u8],
    hole: &[u8],
    height: usize,
    width: usize,
    limit: usize,
) -> Option<(isize, isize)> {
    let mut coords: Vec<(isize, isize)> = Vec::new();
    let (mut min_y, mut max_y) = (height as isize, -1isize);
    let (mut min_x, mut max_x) = (width as isize, -1isize);
    for y in 0..height {
        let row = y * width;
        let yi = y as isize;
        for x in 0..width {
            if hole[row + x] != 0 {
                let xi = x as isize;
                min_y = min_y.min(yi);
                max_y = max_y.max(yi);
                min_x = min_x.min(xi);
                max_x = max_x.max(xi);
                coords.push((yi, xi));
            }
        }
    }
    if coords.is_empty() {
        return None;
    }
    let dy_min = -min_y;
    let dy_max = (height as isize - 1) - max_y;
    let dx_min = -min_x;
    let dx_max = (width as isize - 1) - max_x;
    let w_isize = width as isize;
    let check_shift = |dy: isize, dx: isize| -> bool {
        if dy < dy_min || dy > dy_max || dx < dx_min || dx > dx_max {
            return false;
        }
        let offset = dy * w_isize + dx;
        for &(y, x) in &coords {
            let idx = (y * w_isize + x + offset) as usize;
            if clean[idx] == 0 {
                return false;
            }
        }
        true
    };
    let lim = limit as isize;
    for radius in 1..=lim {
        for dy in -radius..=radius {
            if dy < dy_min || dy > dy_max {
                continue;
            }
            for &dx in &[-radius, radius] {
                if check_shift(dy, dx) {
                    return Some((dy, dx));
                }
            }
        }
        for dx in (-radius + 1)..radius {
            if dx < dx_min || dx > dx_max {
                continue;
            }
            for &dy in &[-radius, radius] {
                if check_shift(dy, dx) {
                    return Some((dy, dx));
                }
            }
        }
    }
    None
}

#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let mut i = idx;
    let n = len as isize;
    while i < 0 || i >= n {
        if i < 0 {
            i = -i - 1;
        } else {
            i = 2 * n - i - 1;
        }
    }
    i as usize
}

fn gaussian_blur_rgb_reflect(src: &[f32], height: usize, width: usize, sigma: f32) -> Vec<f32> {
    let radius = (sigma * 3.0).ceil() as isize;
    let klen = (2 * radius + 1) as usize;
    let mut kernel = vec![0.0f32; klen];
    let mut ksum = 0.0f32;
    let inv2s2 = 1.0f32 / (2.0f32 * sigma * sigma);
    for (i, k) in (-radius..=radius).enumerate() {
        let v = (-(k * k) as f32 * inv2s2).exp();
        kernel[i] = v;
        ksum += v;
    }
    for v in &mut kernel {
        *v /= ksum;
    }

    let mut tmp = vec![0.0f32; height * width * 3];
    for y in 0..height {
        let row = y * width * 3;
        for x in 0..width {
            let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
            for (ki, k) in (-radius..=radius).enumerate() {
                let xx = reflect_index(x as isize + k, width);
                let p = row + xx * 3;
                let w = kernel[ki];
                r += src[p] * w;
                g += src[p + 1] * w;
                b += src[p + 2] * w;
            }
            let dst = row + x * 3;
            tmp[dst] = r;
            tmp[dst + 1] = g;
            tmp[dst + 2] = b;
        }
    }

    let mut out = vec![0.0f32; height * width * 3];
    for y in 0..height {
        let row = y * width * 3;
        for x in 0..width {
            let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
            for (ki, k) in (-radius..=radius).enumerate() {
                let yy = reflect_index(y as isize + k, height);
                let p = (yy * width + x) * 3;
                let w = kernel[ki];
                r += tmp[p] * w;
                g += tmp[p + 1] * w;
                b += tmp[p + 2] * w;
            }
            let dst = row + x * 3;
            out[dst] = r;
            out[dst + 1] = g;
            out[dst + 2] = b;
        }
    }
    out
}

/// Exact Euclidean distance inside `hole` (`hole != 0`) to the nearest `hole == 0` pixel.
fn distance_transform_l2(hole: &[u8], height: usize, width: usize) -> Vec<f32> {
    let inf = 1e12f32;
    let mut f = vec![0.0f32; height * width];
    for i in 0..(height * width) {
        f[i] = if hole[i] != 0 { inf } else { 0.0 };
    }
    // 1D squared distance transform (Felzenszwalb & Huttenlocher).
    let edt1d = |line: &[f32], out: &mut [f32], n: usize| {
        let mut v = vec![0usize; n];
        let mut z = vec![0.0f32; n + 1];
        let mut k = 0usize;
        v[0] = 0;
        z[0] = f32::NEG_INFINITY;
        z[1] = f32::INFINITY;
        for q in 1..n {
            let fq = line[q];
            let mut s;
            loop {
                let r = v[k];
                s = ((fq + (q * q) as f32) - (line[r] + (r * r) as f32)) / (2 * (q - r)) as f32;
                if s > z[k] || k == 0 {
                    if s <= z[k] {
                        // k == 0: replace root
                        v[0] = q;
                        z[0] = f32::NEG_INFINITY;
                        z[1] = f32::INFINITY;
                        break;
                    }
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            }
        }
        k = 0;
        for q in 0..n {
            while z[k + 1] < q as f32 {
                k += 1;
            }
            let dx = q as f32 - v[k] as f32;
            out[q] = dx * dx + line[v[k]];
        }
    };

    let mut tmp = vec![0.0f32; height * width];
    let mut col_in = vec![0.0f32; height];
    let mut col_out = vec![0.0f32; height];
    for x in 0..width {
        for y in 0..height {
            col_in[y] = f[y * width + x];
        }
        edt1d(&col_in, &mut col_out, height);
        for y in 0..height {
            tmp[y * width + x] = col_out[y];
        }
    }
    let mut row_out = vec![0.0f32; width];
    let mut dist = vec![0.0f32; height * width];
    for y in 0..height {
        edt1d(&tmp[y * width..(y + 1) * width], &mut row_out, width);
        for x in 0..width {
            dist[y * width + x] = row_out[x].max(0.0).sqrt();
        }
    }
    dist
}

/// Full optical heal pipeline in Rust: 2-px cross skirt dilation, 4-connected
/// component decomposition, parallel PatchMatch + shifted-residual grain +
/// cosine-feathered blend, writing healed uint16 pixels in place.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_heal_optical(
    rgb: *mut u16,
    mask: *const u8,
    height: usize,
    width: usize,
    channels: usize,
) -> i32 {
    if rgb.is_null() || mask.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width == 0 || channels < 3 {
        return INVALID_ARGUMENT;
    }
    let rgb_slice = unsafe { std::slice::from_raw_parts_mut(rgb, height * width * channels) };
    let mask_slice = unsafe { std::slice::from_raw_parts(mask, height * width) };

    let (mut min_y, mut max_y) = (height, 0usize);
    let (mut min_x, mut max_x) = (width, 0usize);
    let mut any = false;
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            if mask_slice[row + x] != 0 {
                any = true;
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                min_x = min_x.min(x);
                max_x = max_x.max(x);
            }
        }
    }
    if !any {
        return 0;
    }

    let my0 = min_y.saturating_sub(4);
    let my1 = (max_y + 5).min(height);
    let mx0 = min_x.saturating_sub(4);
    let mx1 = (max_x + 5).min(width);
    let mh = my1 - my0;
    let mw = mx1 - mx0;

    // 2 iterations of 3x3 cross dilation (Manhattan distance <= 2).
    let mut cur = vec![0u8; mh * mw];
    for ly in 0..mh {
        let src_row = (my0 + ly) * width + mx0;
        let dst_row = ly * mw;
        for lx in 0..mw {
            if mask_slice[src_row + lx] != 0 {
                cur[dst_row + lx] = 1;
            }
        }
    }
    let mut nxt = vec![0u8; mh * mw];
    for _ in 0..2 {
        nxt.fill(0);
        for ly in 0..mh {
            let row = ly * mw;
            for lx in 0..mw {
                let mut hit = cur[row + lx] != 0;
                if !hit && ly > 0 {
                    hit = cur[(ly - 1) * mw + lx] != 0;
                }
                if !hit && ly + 1 < mh {
                    hit = cur[(ly + 1) * mw + lx] != 0;
                }
                if !hit && lx > 0 {
                    hit = cur[row + lx - 1] != 0;
                }
                if !hit && lx + 1 < mw {
                    hit = cur[row + lx + 1] != 0;
                }
                if hit {
                    nxt[row + lx] = 1;
                }
            }
        }
        std::mem::swap(&mut cur, &mut nxt);
    }

    // 4-connected components on dilated mask.
    let mut visited = vec![0u8; mh * mw];
    let mut boxes: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut queue: Vec<usize> = Vec::new();
    for ly in 0..mh {
        for lx in 0..mw {
            let start = ly * mw + lx;
            if cur[start] == 0 || visited[start] != 0 {
                continue;
            }
            visited[start] = 1;
            queue.clear();
            queue.push(start);
            let mut head = 0usize;
            let (mut cmin_y, mut cmax_y, mut cmin_x, mut cmax_x) = (ly, ly, lx, lx);
            while head < queue.len() {
                let idx = queue[head];
                head += 1;
                let cy = idx / mw;
                let cx = idx - cy * mw;
                cmin_y = cmin_y.min(cy);
                cmax_y = cmax_y.max(cy);
                cmin_x = cmin_x.min(cx);
                cmax_x = cmax_x.max(cx);
                let neighbors = [
                    if cy > 0 { Some((cy - 1) * mw + cx) } else { None },
                    if cy + 1 < mh { Some((cy + 1) * mw + cx) } else { None },
                    if cx > 0 { Some(cy * mw + cx - 1) } else { None },
                    if cx + 1 < mw { Some(cy * mw + cx + 1) } else { None },
                ];
                for nb in neighbors.into_iter().flatten() {
                    if cur[nb] != 0 && visited[nb] == 0 {
                        visited[nb] = 1;
                        queue.push(nb);
                    }
                }
            }
            let by0 = my0 + cmin_y;
            let by1 = my0 + cmax_y + 1;
            let bx0 = mx0 + cmin_x;
            let bx1 = mx0 + cmax_x + 1;
            let radius = (by1 - by0).max(bx1 - bx0) / 2 + 1;
            let pad = (2 * radius).min(96);
            boxes.push((
                by0.saturating_sub(pad),
                (by1 + pad).min(height),
                bx0.saturating_sub(pad),
                (bx1 + pad).min(width),
            ));
        }
    }

    let heal_box = |&(y0, y1, x0, x1): &(usize, usize, usize, usize)| -> Vec<(usize, [u16; 3])> {
        let bh = y1 - y0;
        let bw = x1 - x0;
        let mut box_hole_bool = vec![false; bh * bw];
        let mut box_hole_u8 = vec![0u8; bh * bw];
        let mut clean_u8 = vec![1u8; bh * bw];
        let mut any_hole = false;
        let oy0 = y0.max(my0);
        let oy1 = y1.min(my1);
        let ox0 = x0.max(mx0);
        let ox1 = x1.min(mx1);
        for y in oy0..oy1 {
            let src_row = (y - my0) * mw;
            let dst_row = (y - y0) * bw;
            for x in ox0..ox1 {
                if cur[src_row + (x - mx0)] != 0 {
                    let idx = dst_row + (x - x0);
                    box_hole_bool[idx] = true;
                    box_hole_u8[idx] = 1;
                    clean_u8[idx] = 0;
                    any_hole = true;
                }
            }
        }
        if !any_hole {
            return Vec::new();
        }

        let inv = 1.0f32 / 65535.0f32;
        let mut flat = vec![0.0f32; bh * bw * 3];
        for ly in 0..bh {
            let src_row = (y0 + ly) * width * channels + x0 * channels;
            let dst_row = ly * bw * 3;
            for lx in 0..bw {
                let sp = src_row + lx * channels;
                let dp = dst_row + lx * 3;
                flat[dp] = rgb_slice[sp] as f32 * inv;
                flat[dp + 1] = rgb_slice[sp + 1] as f32 * inv;
                flat[dp + 2] = rgb_slice[sp + 2] as f32 * inv;
            }
        }

        let filled = inpaint::complete(
            bw,
            bh,
            3,
            &flat,
            &box_hole_bool,
            &inpaint::CompleteParams::default(),
        )
        .unwrap_or_else(|| inpaint::membrane_fill(bw, bh, 3, &flat, &box_hole_bool));

        let blur = gaussian_blur_rgb_reflect(&flat, bh, bw, 2.5);
        let mut residual = vec![0.0f32; bh * bw * 3];
        let (mut sum_r, mut sum_g, mut sum_b, mut clean_cnt) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        for i in 0..(bh * bw) {
            let p = i * 3;
            let rr = flat[p] - blur[p];
            let rg = flat[p + 1] - blur[p + 1];
            let rb = flat[p + 2] - blur[p + 2];
            residual[p] = rr;
            residual[p + 1] = rg;
            residual[p + 2] = rb;
            if !box_hole_bool[i] {
                sum_r += rr as f64;
                sum_g += rg as f64;
                sum_b += rb as f64;
                clean_cnt += 1;
            }
        }
        if clean_cnt > 0 {
            let mr = (sum_r / clean_cnt as f64) as f32;
            let mg = (sum_g / clean_cnt as f64) as f32;
            let mb = (sum_b / clean_cnt as f64) as f32;
            for i in 0..(bh * bw) {
                let p = i * 3;
                residual[p] -= mr;
                residual[p + 1] -= mg;
                residual[p + 2] -= mb;
            }
        }

        let mut clean_abs: Vec<f32> = Vec::with_capacity(clean_cnt);
        for i in 0..(bh * bw) {
            if !box_hole_bool[i] {
                let p = i * 3;
                clean_abs.push(
                    (residual[p].abs() + residual[p + 1].abs() + residual[p + 2].abs())
                        * (1.0f32 / 3.0f32),
                );
            }
        }
        let grain_cap = if clean_abs.len() >= 8 {
            (median_in_place(&mut clean_abs) * 1.4826 * 3.5).clamp(0.015, 0.14)
        } else {
            0.08f32
        };

        let shift = nearest_clean_shift_slice(&clean_u8, &box_hole_u8, bh, bw, 60);
        let edge = distance_transform_l2(&box_hole_u8, bh, bw);
        let mut updates = Vec::new();
        for ly in 0..bh {
            for lx in 0..bw {
                let i = ly * bw + lx;
                if !box_hole_bool[i] {
                    continue;
                }
                let p = i * 3;
                let (gr, gg, gb) = if let Some((dy, dx)) = shift {
                    let sy = ((ly as isize - dy).rem_euclid(bh as isize)) as usize;
                    let sx = ((lx as isize - dx).rem_euclid(bw as isize)) as usize;
                    let sp = (sy * bw + sx) * 3;
                    // Attenuate and clamp grain residual when the shifted donor crosses a
                    // high-contrast image edge relative to the PatchMatch fill.
                    let tone_diff = ((blur[sp] - filled[p]).abs()
                        + (blur[sp + 1] - filled[p + 1]).abs()
                        + (blur[sp + 2] - filled[p + 2]).abs())
                        * (1.0f32 / 3.0f32);
                    let edge_w = (1.0f32 - ((tone_diff - 0.04).max(0.0) / 0.12)).clamp(0.0, 1.0);
                    (
                        residual[sp].clamp(-grain_cap, grain_cap) * edge_w,
                        residual[sp + 1].clamp(-grain_cap, grain_cap) * edge_w,
                        residual[sp + 2].clamp(-grain_cap, grain_cap) * edge_w,
                    )
                } else {
                    (0.0f32, 0.0f32, 0.0f32)
                };
                let t = (edge[i] / 1.5).clamp(0.0, 1.0);
                let alpha = 0.5 - 0.5 * (std::f32::consts::PI * t).cos();
                let r = ((filled[p] + alpha * gr) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                let g = ((filled[p + 1] + alpha * gg) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                let b = ((filled[p + 2] + alpha * gb) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                let global_px = (y0 + ly) * width + (x0 + lx);
                updates.push((global_px, [r, g, b]));
            }
        }
        updates
    };

    let all_updates: Vec<Vec<(usize, [u16; 3])>> = if boxes.len() > 1 && parallel::threads() > 1 {
        parallel::run(|| boxes.par_iter().map(heal_box).collect())
    } else {
        boxes.iter().map(heal_box).collect()
    };

    for comp_updates in all_updates {
        for (global_px, px) in comp_updates {
            let dst = global_px * channels;
            rgb_slice[dst] = px[0];
            rgb_slice[dst + 1] = px[1];
            rgb_slice[dst + 2] = px[2];
        }
    }
    0
}

/// Find the smallest-Chebyshev-radius offset `(dy, dx)` within `1..=limit`
/// such that every nonzero pixel of `hole` shifted by `(dy, dx)` lands inside
/// the image and has `clean[...] != 0`.
///
/// Returns `0` and writes `out_dy`/`out_dx` if found, `1` if no valid shift
/// exists within `limit`, or `2` on invalid pointers/dimensions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_nearest_clean_shift(
    clean: *const u8,
    hole: *const u8,
    height: usize,
    width: usize,
    limit: usize,
    out_dy: *mut i32,
    out_dx: *mut i32,
) -> i32 {
    if clean.is_null() || hole.is_null() || out_dy.is_null() || out_dx.is_null() {
        return 2;
    }
    if height == 0 || width == 0 || limit == 0 {
        return 1;
    }
    let len = height * width;
    let clean_slice = unsafe { std::slice::from_raw_parts(clean, len) };
    let hole_slice = unsafe { std::slice::from_raw_parts(hole, len) };

    let mut coords: Vec<(isize, isize)> = Vec::new();
    let (mut min_y, mut max_y) = (height as isize, -1isize);
    let (mut min_x, mut max_x) = (width as isize, -1isize);
    for y in 0..height {
        let row = y * width;
        let yi = y as isize;
        for x in 0..width {
            if hole_slice[row + x] != 0 {
                let xi = x as isize;
                min_y = min_y.min(yi);
                max_y = max_y.max(yi);
                min_x = min_x.min(xi);
                max_x = max_x.max(xi);
                coords.push((yi, xi));
            }
        }
    }
    if coords.is_empty() {
        return 1;
    }

    let dy_min = -min_y;
    let dy_max = (height as isize - 1) - max_y;
    let dx_min = -min_x;
    let dx_max = (width as isize - 1) - max_x;
    let w_isize = width as isize;

    let check_shift = |dy: isize, dx: isize| -> bool {
        if dy < dy_min || dy > dy_max || dx < dx_min || dx > dx_max {
            return false;
        }
        let offset = dy * w_isize + dx;
        for &(y, x) in &coords {
            let idx = (y * w_isize + x + offset) as usize;
            if clean_slice[idx] == 0 {
                return false;
            }
        }
        true
    };

    let lim = limit as isize;
    for radius in 1..=lim {
        for dy in -radius..=radius {
            if dy < dy_min || dy > dy_max {
                continue;
            }
            for &dx in &[-radius, radius] {
                if check_shift(dy, dx) {
                    unsafe {
                        *out_dy = dy as i32;
                        *out_dx = dx as i32;
                    }
                    return 0;
                }
            }
        }
        for dx in (-radius + 1)..radius {
            if dx < dx_min || dx > dx_max {
                continue;
            }
            for &dy in &[-radius, radius] {
                if check_shift(dy, dx) {
                    unsafe {
                        *out_dy = dy as i32;
                        *out_dx = dx as i32;
                    }
                    return 0;
                }
            }
        }
    }
    1
}

/// Multi-scale density-excess edge snapping for user-painted dust hints.
///
/// Mirrors `optical_heal.refine_painted_mask` and `dust-tile-engine.js`,
/// parallelized across painted connected components on the shared CPU pool.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_refine_dust_mask(
    rgb: *const u16,
    painted: *const u8,
    out_mask: *mut u8,
    height: usize,
    width: usize,
    channels: usize,
    sign: f32,
    seed_bar: f32,
    grow_floor: f32,
) -> i32 {
    refine_dust_mask_impl(
        rgb, painted, out_mask, height, width, channels, sign, seed_bar, grow_floor, 0,
    )
}

/// Same as `nkcolor_refine_dust_mask`, using `full_long_edge` to determine the
/// multi-scale coarse stride when refining a cropped local ROI tile.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_refine_dust_mask_with_stride(
    rgb: *const u16,
    painted: *const u8,
    out_mask: *mut u8,
    height: usize,
    width: usize,
    channels: usize,
    sign: f32,
    seed_bar: f32,
    grow_floor: f32,
    full_long_edge: usize,
) -> i32 {
    refine_dust_mask_impl(
        rgb,
        painted,
        out_mask,
        height,
        width,
        channels,
        sign,
        seed_bar,
        grow_floor,
        full_long_edge,
    )
}

// ---------------------------------------------------------------------------
// Whole-frame Rust optical dust auto-detector matching Frame Dusting Mode.

const DMAX_MARGIN: f32 = 0.15;

/// Fast whole-frame optical dust & hair detector in Rust with optional strip Dmax ceiling.
///
/// Mirrors the tuned `stride <= 2` + 9x9 grey-opening/strided-median excess +
/// 4-angle 7-px oriented line filter + 21x21 strided MAD + hysteresis +
/// big-dust/hairlike shape filter + multi-scale `[1, 2?, coarse_stride]` refinement
/// used in Frame Dusting Mode (`dust-tile-engine.js`). Writes `0`/`1` bytes to
/// `out_mask` (`height * width`).
fn detect_optical_dust_impl(
    rgb: *const u16,
    height: usize,
    width: usize,
    channels: usize,
    dmax_ceiling: f32,
    out_mask: *mut u8,
) -> i32 {
    if rgb.is_null() || out_mask.is_null() || height == 0 || width == 0 || channels < 3 {
        return 1;
    }
    let rgb_slice = unsafe { std::slice::from_raw_parts(rgb, height * width * channels) };
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out_mask, height * width) };
    out_slice.fill(0);

    let long_edge = height.max(width);
    let stride = ((long_edge as f32) / DETECT_LONG_EDGE)
        .round()
        .clamp(1.0, 2.0) as usize;
    let sh = height.div_ceil(stride).max(1);
    let sw = width.div_ceil(stride).max(1);
    if sh < 24 || sw < 24 {
        return 0;
    }

    // 1. Compute optical density plane at detection stride (parallel over rows).
    let inv_scale = 1.0f32 / (3.0f32 * 65535.0f32);
    let mut density = vec![0.0f32; sh * sw];
    let fill_row = |sy: usize, dst: &mut [f32]| {
        let y = (sy * stride).min(height - 1);
        let row_off = y * width * channels;
        for sx in 0..sw {
            let x = (sx * stride).min(width - 1);
            let p = row_off + x * channels;
            let m = (rgb_slice[p] as f32 + rgb_slice[p + 1] as f32 + rgb_slice[p + 2] as f32)
                * inv_scale;
            dst[sx] = -m.clamp(1e-4, 1.0).log10();
        }
    };
    if parallel::threads() > 1 && sh * sw >= 32_768 {
        parallel::run(|| {
            density
                .par_chunks_exact_mut(sw)
                .enumerate()
                .for_each(|(sy, dst)| fill_row(sy, dst));
        });
    } else {
        for (sy, dst) in density.chunks_exact_mut(sw).enumerate() {
            fill_row(sy, dst);
        }
    }

    // 2. Separable 9x9 grey opening + density excess over max(strided 9x9 median, opening).
    let opened = separable_grey_opening_9x9(&density, sh, sw);
    let excess = strided_excess_5x5(&density, &opened, sh, sw);
    let bg: Vec<f32> = density
        .iter()
        .zip(excess.iter())
        .map(|(&d, &e)| d - e)
        .collect();

    // 3. Score plane + dust-free/grain-free background texture + competing-ridge crowding.
    let inset = 8usize.max(sh / 96).max(sw / 96);
    if inset * 2 >= sh || inset * 2 >= sw {
        return 0;
    }
    let mut score = vec![0.0f32; sh * sw];
    let mut signal_buf = vec![0.0f32; sh * sw];
    let mut sigma_buf = vec![AUTO_MIN_SIGMA; sh * sw];
    let compute_score_row = |sy: usize, sc_row: &mut [f32], sig_row: &mut [f32], sgm_row: &mut [f32]| {
        if sy < inset || sy >= sh - inset {
            return;
        }
        for sx in inset..(sw - inset) {
            let signal = excess_signal_at(&excess, sh, sw, sy, sx, true);
            if signal <= 0.0 {
                continue;
            }
            let sigma = strided_mad_sigma(&excess, sh, sw, sy, sx);
            sig_row[sx] = signal;
            sgm_row[sx] = sigma;
            sc_row[sx] = signal / sigma;
        }
    };
    if parallel::threads() > 1 && sh * sw >= 32_768 {
        parallel::run(|| {
            score
                .par_chunks_exact_mut(sw)
                .zip(signal_buf.par_chunks_exact_mut(sw))
                .zip(sigma_buf.par_chunks_exact_mut(sw))
                .enumerate()
                .for_each(|(sy, ((sc_r, sig_r), sgm_r))| compute_score_row(sy, sc_r, sig_r, sgm_r));
        });
    } else {
        for sy in 0..sh {
            let r = sy * sw;
            compute_score_row(
                sy,
                &mut score[r..r + sw],
                &mut signal_buf[r..r + sw],
                &mut sigma_buf[r..r + sw],
            );
        }
    }

    // Dust-free, grain-free background std at radii 8 (17x17) and 24 (49x49),
    // plus local fraction of competing high-score ridges (radius 24 = 49x49).
    let bg_std17 = box_std_replicate(&bg, sh, sw, 8);
    let bg_std49 = box_std_replicate(&bg, sh, sw, 24);
    let hi_sc: Vec<f32> = score
        .iter()
        .map(|&s| if s >= AUTO_CROWD_SCORE_THR { 1.0 } else { 0.0 })
        .collect();
    let busy_sc = box_mean_replicate(&hi_sc, sh, sw, 24);

    let mut seeds: Vec<usize> = Vec::new();
    let mut pin_mask = vec![0u8; sh * sw];
    let mut super_dmax_mask = vec![0u8; sh * sw];
    for sy in inset..(sh - inset) {
        let row = sy * sw;
        for sx in inset..(sw - inset) {
            let si = row + sx;
            let sig = signal_buf[si];
            let sc = score[si];
            if sig <= 0.0 {
                continue;
            }
            let tex = bg_std17[si].max(bg_std49[si]);
            let bsc = busy_sc[si];
            let over = (tex - AUTO_TEXTURE_FLOOR).clamp(0.0, AUTO_TEXTURE_CAP);
            let ft = ((AUTO_FLAT_CEIL - tex) / AUTO_FLAT_CEIL).clamp(0.0, 1.0);
            let bar = AUTO_SEED_BAR
                * (1.0 + over * AUTO_TEXTURE_GAIN)
                * (1.0 - (1.0 - AUTO_FLAT_BOOST) * ft);
            let eff_min_ex = AUTO_MIN_EXCESS - (AUTO_MIN_EXCESS - AUTO_FLAT_MIN_EXCESS) * ft;

            let mut seeded = sig >= eff_min_ex && sc >= bar;

            // Smooth dark-area pinpoint detector (catches ~3 px bright dust specks in shadows).
            if tex < AUTO_PIN_TEX && bsc < AUTO_PIN_BUSY && sig >= AUTO_PIN_SIG {
                let pin_ex = if bg[si] < AUTO_PIN_DARK_BG {
                    AUTO_PIN_EX_DARK
                } else {
                    AUTO_PIN_EX_LIGHT
                };
                if excess[si] >= pin_ex && (excess[si] / sigma_buf[si]) >= AUTO_PIN_SC {
                    pin_mask[si] = 1;
                    seeded = true;
                }
            }

            // Opaque dust denser than the strip's macroscopic Dmax ceiling plus safety margin.
            if dmax_ceiling > 0.0
                && density[si] >= dmax_ceiling + DMAX_MARGIN
                && excess[si] >= 0.05
                && sc >= 3.2
            {
                super_dmax_mask[si] = 1;
                seeded = true;
            }

            if seeded {
                seeds.push(si);
            }
        }
    }

    let mut occupied_s2 = vec![0u8; sh * sw];
    if !seeds.is_empty() {
        // 4. 8-connected hysteresis growth + flat-aware shape, crowding, and hair-cluster filter.
        let mut visited = vec![0u8; sh * sw];
        struct CandComp {
            min_x: usize,
            min_y: usize,
            max_x: usize,
            max_y: usize,
            cx: usize,
            cy: usize,
            loc_tex: f32,
            is_super_dmax: bool,
            cells: Vec<usize>,
        }
        let mut cands: Vec<CandComp> = Vec::new();
        let mut queue = Vec::new();
        let mut comp = Vec::new();
        let min_big = if stride == 1 { 48 } else { 16 };
        let min_big_flat = if stride == 1 { 16 } else { 5 };
        let min_hair = if stride == 1 { 24 } else { 8 };
        let min_pin = if stride == 1 { 6 } else { 2 };
        let min_core = if stride == 1 { 6 } else { 2 };

    for &seed in &seeds {
        if visited[seed] != 0 {
            continue;
        }
        visited[seed] = 1;
        queue.clear();
        comp.clear();
        queue.push(seed);
        let mut head = 0usize;
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (sw, 0usize, sh, 0usize);
        let (mut sum_x, mut sum_y) = (0usize, 0usize);
        let mut has_pin = false;
        let mut has_super_dmax = false;
        let mut core_area = 0usize;
        let mut self_hi = 0usize;
        let mut peak_sc = 0.0f32;
        while head < queue.len() {
            let cur = queue[head];
            head += 1;
            let cy = cur / sw;
            let cx = cur - cy * sw;
            min_x = min_x.min(cx);
            max_x = max_x.max(cx);
            min_y = min_y.min(cy);
            max_y = max_y.max(cy);
            sum_x += cx;
            sum_y += cy;
            if pin_mask[cur] != 0 {
                has_pin = true;
            }
            if super_dmax_mask[cur] != 0 {
                has_super_dmax = true;
            }
            if excess[cur] >= 0.035 {
                core_area += 1;
            }
            if score[cur] >= AUTO_CROWD_SCORE_THR {
                self_hi += 1;
            }
            if score[cur] > peak_sc {
                peak_sc = score[cur];
            }
            comp.push(cur);
            for dy in -1..=1isize {
                let ny = cy as isize + dy;
                if ny < inset as isize || ny >= (sh - inset) as isize {
                    continue;
                }
                for dx in -1..=1isize {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = cx as isize + dx;
                    if nx < inset as isize || nx >= (sw - inset) as isize {
                        continue;
                    }
                    let nidx = ny as usize * sw + nx as usize;
                    if visited[nidx] == 0
                        && (score[nidx] >= AUTO_GROW_FLOOR
                            || pin_mask[nidx] != 0
                            || super_dmax_mask[nidx] != 0)
                    {
                        visited[nidx] = 1;
                        queue.push(nidx);
                    }
                }
            }
        }
        let area = comp.len();
        if area > 2500 || core_area < min_core {
            continue;
        }
        let cx = ((sum_x as f32 / area as f32).round() as usize).min(sw - 1);
        let cy = ((sum_y as f32 / area as f32).round() as usize).min(sh - 1);
        let loc_tex = bg_std17[cy * sw + cx].max(bg_std49[cy * sw + cx]);
        let dx = (max_x - min_x + 1) as f32;
        let dy = (max_y - min_y + 1) as f32;
        let span2 = dx * dx + dy * dy;
        let eff_min_big = if loc_tex < AUTO_FLAT_CEIL {
            min_big_flat
        } else {
            min_big
        };
        let is_big = area >= eff_min_big;
        let is_hair = area >= min_hair && (span2 / area as f32) >= 3.2;
        let is_pin = has_pin && core_area >= min_pin;
        let is_super_dmax = has_super_dmax && core_area >= min_core;
        if !(is_big || is_hair || is_pin || is_super_dmax) {
            continue;
        }
        if !is_super_dmax {
            // Subtract exact self high-score contribution inside the 49x49 box so large
            // isolated hairs/scratches never suppress themselves!
            let self_frac = (self_hi as f32 / (49.0 * 49.0)).min(1.0);
            let ext_busy = (busy_sc[cy * sw + cx] - self_frac).max(0.0);
            let busy_cap = if loc_tex < AUTO_FLAT_CEIL {
                AUTO_MAX_BUSY_FLAT
            } else {
                AUTO_MAX_BUSY_SC
            };
            if ext_busy > busy_cap {
                continue;
            }
            if !is_pin && ext_busy > AUTO_CROWD_FLOOR {
                let over = (loc_tex - AUTO_TEXTURE_FLOOR).clamp(0.0, AUTO_TEXTURE_CAP);
                let ft = ((AUTO_FLAT_CEIL - loc_tex) / AUTO_FLAT_CEIL).clamp(0.0, 1.0);
                let crowd_bar = AUTO_SEED_BAR
                    * (1.0 + over * AUTO_TEXTURE_GAIN)
                    * (1.0 - (1.0 - AUTO_FLAT_BOOST) * ft)
                    * (1.0 + (ext_busy - AUTO_CROWD_FLOOR) * AUTO_CROWD_GAIN);
                if peak_sc < crowd_bar {
                    continue;
                }
            }
        }
        cands.push(CandComp {
            min_x,
            min_y,
            max_x,
            max_y,
            cx,
            cy,
            loc_tex,
            is_super_dmax,
            cells: comp.clone(),
        });
    }

    // Reject tightly clustered candidates in non-flat regions (grass/foliage/tree needles).
    let nbr_r = if stride == 1 {
        AUTO_NBR_RADIUS_S2 * 2
    } else {
        AUTO_NBR_RADIUS_S2
    };
    let nbr_r2 = nbr_r * nbr_r;
    let mut kept_components: Vec<(usize, usize, usize, usize, Vec<usize>)> = Vec::new();
    for i in 0..cands.len() {
        if !cands[i].is_super_dmax && cands[i].loc_tex >= AUTO_NBR_TEX_FLOOR && cands.len() > 1 {
            let mut nbrs = 0usize;
            let xi = cands[i].cx as isize;
            let yi = cands[i].cy as isize;
            for j in 0..cands.len() {
                if i == j {
                    continue;
                }
                let ddx = cands[j].cx as isize - xi;
                let ddy = cands[j].cy as isize - yi;
                if ddx * ddx + ddy * ddy <= nbr_r2 {
                    nbrs += 1;
                    if nbrs > 1 {
                        break;
                    }
                }
            }
            if nbrs > 1 {
                continue;
            }
        }
        kept_components.push((
            cands[i].min_x,
            cands[i].min_y,
            cands[i].max_x,
            cands[i].max_y,
            cands[i].cells.clone(),
        ));
    }

    if !kept_components.is_empty() {
        for (_, _, _, _, cells) in &kept_components {
            for &cell in cells {
                occupied_s2[cell] = 1;
            }
        }
        // 5. Refine each kept component inside its brush-radius envelope at [1, coarse_stride],
        // matching `autoDetectTileStrokes` + `refineTileMask` in `dust-tile-engine.js`.
        let radius = ((stride as f32 * 5.0).max(long_edge as f32 * 0.0025)) * 0.5;
        let r_ceil = radius.ceil() as isize;
        let r2 = radius * radius;
        let coarse_stride = ((long_edge as f32) / DETECT_LONG_EDGE)
            .round()
            .max(1.0) as usize;
        let strides = refine_strides(coarse_stride);

        let refine_one = |(min_cx, min_cy, max_cx, max_cy, cells): &(usize, usize, usize, usize, Vec<usize>)| -> Vec<usize> {
            let bx0 = (min_cx * stride).saturating_sub(r_ceil.max(0) as usize);
            let by0 = (min_cy * stride).saturating_sub(r_ceil.max(0) as usize);
            let bx1 = ((max_cx * stride + stride).min(width) + r_ceil.max(0) as usize).min(width - 1);
            let by1 = ((max_cy * stride + stride).min(height) + r_ceil.max(0) as usize).min(height - 1);
            let bw = bx1 - bx0 + 1;
            let bh = by1 - by0 + 1;
            let mut stamped = vec![0u8; bw * bh];
            for &c in cells {
                let cy = c / sw;
                let cx = c - cy * sw;
                let fx = (cx * stride) as f32 + stride as f32 * 0.5;
                let fy = (cy * stride) as f32 + stride as f32 * 0.5;
                let x0 = ((fx - radius).floor() as isize).max(bx0 as isize) as usize;
                let x1 = ((fx + radius).ceil() as isize).min(bx1 as isize) as usize;
                let y0 = ((fy - radius).floor() as isize).max(by0 as isize) as usize;
                let y1 = ((fy + radius).ceil() as isize).min(by1 as isize) as usize;
                for y in y0..=y1 {
                    let dy = y as f32 - fy;
                    let dy2 = dy * dy;
                    let row = (y - by0) * bw;
                    for x in x0..=x1 {
                        let dx = x as f32 - fx;
                        if dx * dx + dy2 <= r2 {
                            stamped[row + (x - bx0)] = 1;
                        }
                    }
                }
            }
            let mut pixels = Vec::new();
            let (mut pmin_x, mut pmin_y, mut pmax_x, mut pmax_y) = (width, height, 0usize, 0usize);
            for ly in 0..bh {
                let y = by0 + ly;
                let row = ly * bw;
                for lx in 0..bw {
                    if stamped[row + lx] != 0 {
                        let x = bx0 + lx;
                        pmin_x = pmin_x.min(x);
                        pmax_x = pmax_x.max(x);
                        pmin_y = pmin_y.min(y);
                        pmax_y = pmax_y.max(y);
                        pixels.push(y * width + x);
                    }
                }
            }
            if pixels.is_empty() {
                return Vec::new();
            }
            let comp = Component {
                min_x: pmin_x,
                min_y: pmin_y,
                max_x: pmax_x,
                max_y: pmax_y,
                pixels,
            };
            let mut combined = Vec::new();
            for &s in &strides {
                combined.extend(refine_component_at_stride(
                    rgb_slice, height, width, channels, &comp, s, 1.0, AUTO_REFINE_SEED_BAR,
                    AUTO_REFINE_GROW_FLOOR, false,
                ));
            }
            combined
        };

        let hits: Vec<Vec<usize>> = if kept_components.len() > 1 && parallel::threads() > 1 {
            parallel::run(|| kept_components.par_iter().map(refine_one).collect())
        } else {
            kept_components.iter().map(refine_one).collect()
        };

        for comp_hits in hits {
            for idx in comp_hits {
                out_slice[idx] = 1;
            }
        }
    }
    } // end if !seeds.is_empty()
    apply_tiny_pinpoints_s1(
        rgb_slice,
        channels,
        height,
        width,
        stride,
        sh,
        sw,
        inset,
        &bg,
        &bg_std17,
        &bg_std49,
        &occupied_s2,
        None,
        None,
        out_slice,
    );
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_detect_optical_dust(
    rgb: *const u16,
    height: usize,
    width: usize,
    channels: usize,
    out_mask: *mut u8,
) -> i32 {
    detect_optical_dust_impl(rgb, height, width, channels, 0.0, out_mask)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_detect_optical_dust_with_dmax(
    rgb: *const u16,
    height: usize,
    width: usize,
    channels: usize,
    dmax_ceiling: f32,
    out_mask: *mut u8,
) -> i32 {
    detect_optical_dust_impl(rgb, height, width, channels, dmax_ceiling, out_mask)
}

const ML_SEED_BAR: f32 = 3.6;
const ML_MIN_EXCESS: f32 = 0.032;
const ML_GROW_FLOOR: f32 = 1.8;
const ML_MAX_CANDIDATES: usize = 12000;

/// O(N) 5x5-ellipse grey opening (`[0,0,1,0,0]; [1;5]; [1;5]; [1;5]; [0,0,1,0,0]`) residual `src - open(src)`.
fn fullres_ellipse5_excess(dens: &[f32], h: usize, w: usize) -> Vec<f32> {
    let n = h * w;
    let use_par = parallel::threads() > 1 && n >= 65_536;
    let mut h_min = vec![0.0f32; n];
    let mut eroded = vec![0.0f32; n];
    let mut h_max = vec![0.0f32; n];
    let mut ex = vec![0.0f32; n];

    let row_min5 = |y: usize, dst: &mut [f32]| {
        let row = &dens[y * w..(y + 1) * w];
        for x in 0..w {
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(w - 1);
            let mut m = f32::INFINITY;
            for &v in &row[x0..=x1] {
                if v < m {
                    m = v;
                }
            }
            dst[x] = m;
        }
    };
    if use_par {
        parallel::run(|| h_min.par_chunks_exact_mut(w).enumerate().for_each(|(y, d)| row_min5(y, d)));
    } else {
        for (y, d) in h_min.chunks_exact_mut(w).enumerate() {
            row_min5(y, d);
        }
    }

    let col_erode = |y: usize, dst: &mut [f32]| {
        let ym2 = y.saturating_sub(2) * w;
        let ym1 = y.saturating_sub(1) * w;
        let y0 = y * w;
        let yp1 = (y + 1).min(h - 1) * w;
        let yp2 = (y + 2).min(h - 1) * w;
        for x in 0..w {
            dst[x] = dens[ym2 + x]
                .min(h_min[ym1 + x])
                .min(h_min[y0 + x])
                .min(h_min[yp1 + x])
                .min(dens[yp2 + x]);
        }
    };
    if use_par {
        parallel::run(|| eroded.par_chunks_exact_mut(w).enumerate().for_each(|(y, d)| col_erode(y, d)));
    } else {
        for (y, d) in eroded.chunks_exact_mut(w).enumerate() {
            col_erode(y, d);
        }
    }

    let row_max5 = |y: usize, dst: &mut [f32]| {
        let row = &eroded[y * w..(y + 1) * w];
        for x in 0..w {
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(w - 1);
            let mut m = f32::NEG_INFINITY;
            for &v in &row[x0..=x1] {
                if v > m {
                    m = v;
                }
            }
            dst[x] = m;
        }
    };
    if use_par {
        parallel::run(|| h_max.par_chunks_exact_mut(w).enumerate().for_each(|(y, d)| row_max5(y, d)));
    } else {
        for (y, d) in h_max.chunks_exact_mut(w).enumerate() {
            row_max5(y, d);
        }
    }

    let col_excess = |y: usize, dst: &mut [f32]| {
        let ym2 = y.saturating_sub(2) * w;
        let ym1 = y.saturating_sub(1) * w;
        let y0 = y * w;
        let yp1 = (y + 1).min(h - 1) * w;
        let yp2 = (y + 2).min(h - 1) * w;
        for x in 0..w {
            let open_v = eroded[ym2 + x]
                .max(h_max[ym1 + x])
                .max(h_max[y0 + x])
                .max(h_max[yp1 + x])
                .max(eroded[yp2 + x]);
            dst[x] = dens[y0 + x] - open_v;
        }
    };
    if use_par {
        parallel::run(|| ex.par_chunks_exact_mut(w).enumerate().for_each(|(y, d)| col_excess(y, d)));
    } else {
        for (y, d) in ex.chunks_exact_mut(w).enumerate() {
            col_excess(y, d);
        }
    }
    ex
}

fn sobel_grad_mag(src: &[f32], rh: usize, rw: usize) -> Vec<f32> {
    let mut grad = vec![0.0f32; rh * rw];
    let compute_row = |y: usize, dst: &mut [f32]| {
        let ym1 = y.saturating_sub(1) * rw;
        let y0 = y * rw;
        let yp1 = (y + 1).min(rh - 1) * rw;
        for x in 0..rw {
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(rw - 1);
            let gx = (src[ym1 + xp1] + 2.0 * src[y0 + xp1] + src[yp1 + xp1])
                - (src[ym1 + xm1] + 2.0 * src[y0 + xm1] + src[yp1 + xm1]);
            let gy = (src[yp1 + xm1] + 2.0 * src[yp1 + x] + src[yp1 + xp1])
                - (src[ym1 + xm1] + 2.0 * src[ym1 + x] + src[ym1 + xp1]);
            dst[x] = (gx * gx + gy * gy).sqrt();
        }
    };
    if parallel::threads() > 1 && rh * rw >= 32_768 {
        parallel::run(|| grad.par_chunks_exact_mut(rw).enumerate().for_each(|(y, d)| compute_row(y, d)));
    } else {
        for (y, d) in grad.chunks_exact_mut(rw).enumerate() {
            compute_row(y, d);
        }
    }
    grad
}

fn avg3_and_line_at(excess: &[f32], rh: usize, rw: usize, sy: usize, sx: usize) -> (f32, f32) {
    let mut sum = 0.0f32;
    for dy in -1isize..=1 {
        let yy = (sy as isize + dy).clamp(0, rh as isize - 1) as usize * rw;
        for dx in -1isize..=1 {
            let xx = (sx as isize + dx).clamp(0, rw as isize - 1) as usize;
            sum += excess[yy + xx];
        }
    }
    let avg3 = sum * (1.0f32 / 9.0f32);
    let (mut s0, mut s90, mut s45, mut s135) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for k in -3isize..=3 {
        let xk = (sx as isize + k).clamp(0, rw as isize - 1) as usize;
        let yk = (sy as isize + k).clamp(0, rh as isize - 1) as usize;
        let xmk = (sx as isize - k).clamp(0, rw as isize - 1) as usize;
        s0 += excess[sy * rw + xk];
        s90 += excess[yk * rw + sx];
        s45 += excess[yk * rw + xk];
        s135 += excess[yk * rw + xmk];
    }
    let line_max = s0.max(s90).max(s45.max(s135)) * (1.0f32 / 7.0f32);
    (avg3, line_max)
}

const TINY_PIN_SEED_EX: f32 = 0.08;
const TINY_PIN_Z1_MIN: f32 = 7.5;
const TINY_PIN_EX_MIN: f32 = 0.22;
const TINY_PIN_BG_STD17_MAX: f32 = 0.018;
const TINY_PIN_BG_STD49_MAX: f32 = 0.025;
const TINY_PIN_RING_RATIO_MAX: f32 = 0.60;
const TINY_PIN_BG_LO: f32 = 0.30;
const TINY_PIN_MAD_FLOOR: f32 = 0.012;

/// Deterministic Item 3 Option A fine pass: catch tiny 1-4 px opaque dust specks in
/// flat dark-to-mid-grey areas using full-res 5x5-ellipse excess + 7x7 outer-ring MAD z-score.
#[allow(clippy::too_many_arguments)]
fn apply_tiny_pinpoints_s1(
    rgb_slice: &[u16],
    channels: usize,
    height: usize,
    width: usize,
    stride: usize,
    sh: usize,
    sw: usize,
    inset: usize,
    bg: &[f32],
    bg_std17: &[f32],
    bg_std49: &[f32],
    occupied_s2: &[u8],
    dens_s1_opt: Option<&[f32]>,
    s1_ex_opt: Option<&[f32]>,
    out_slice: &mut [u8],
) {
    if height < 10 || width < 10 || sh < 8 || sw < 8 || inset * 2 >= sh || inset * 2 >= sw {
        return;
    }
    let mut smooth_s2 = vec![0u8; sh * sw];
    let mut has_smooth = false;
    for sy in inset..(sh - inset) {
        let row = sy * sw;
        for sx in inset..(sw - inset) {
            let i = row + sx;
            if bg_std17[i] > TINY_PIN_BG_STD17_MAX
                || bg_std49[i] >= TINY_PIN_BG_STD49_MAX
                || bg[i] < TINY_PIN_BG_LO
            {
                continue;
            }
            let mut near_occ = false;
            'occ_chk: for dy in -2isize..=2 {
                let yy = (sy as isize + dy).clamp(0, sh as isize - 1) as usize * sw;
                for dx in -2isize..=2 {
                    let xx = (sx as isize + dx).clamp(0, sw as isize - 1) as usize;
                    if occupied_s2[yy + xx] != 0 {
                        near_occ = true;
                        break 'occ_chk;
                    }
                }
            }
            if !near_occ {
                smooth_s2[i] = 1;
                has_smooth = true;
            }
        }
    }
    if !has_smooth {
        return;
    }

    let owned_dens: Vec<f32>;
    let dens_s1: &[f32] = if let Some(d) = dens_s1_opt {
        d
    } else {
        let inv_scale = 1.0f32 / (3.0f32 * 65535.0f32);
        let mut d = vec![0.0f32; height * width];
        let fill_row = |y: usize, dst: &mut [f32]| {
            let row_off = y * width * channels;
            for x in 0..width {
                let p = row_off + x * channels;
                let m = (rgb_slice[p] as f32 + rgb_slice[p + 1] as f32 + rgb_slice[p + 2] as f32)
                    * inv_scale;
                dst[x] = -m.clamp(1e-4, 1.0).log10();
            }
        };
        if parallel::threads() > 1 && height * width >= 65_536 {
            parallel::run(|| {
                d.par_chunks_exact_mut(width)
                    .enumerate()
                    .for_each(|(y, r)| fill_row(y, r));
            });
        } else {
            for (y, r) in d.chunks_exact_mut(width).enumerate() {
                fill_row(y, r);
            }
        }
        owned_dens = d;
        &owned_dens
    };

    let owned_ex: Vec<f32>;
    let s1_ex: &[f32] = if let Some(e) = s1_ex_opt {
        e
    } else {
        owned_ex = fullres_ellipse5_excess(dens_s1, height, width);
        &owned_ex
    };

    let fy_lo = inset * stride;
    let fy_hi = ((sh - inset) * stride).min(height);
    let fx_lo = inset * stride;
    let fx_hi = ((sw - inset) * stride).min(width);

    let mut visited = vec![0u8; height * width];
    let mut queue: Vec<usize> = Vec::with_capacity(16);
    let mut ring_d = [0.0f32; 40];
    let mut ring_dev = [0.0f32; 40];

    for fy in fy_lo..fy_hi {
        let sy = (fy / stride).min(sh - 1);
        let row_off = fy * width;
        for fx in fx_lo..fx_hi {
            let idx = row_off + fx;
            if visited[idx] != 0 || s1_ex[idx] < TINY_PIN_SEED_EX {
                continue;
            }
            let sx = (fx / stride).min(sw - 1);
            if smooth_s2[sy * sw + sx] == 0 {
                continue;
            }
            visited[idx] = 1;
            queue.clear();
            queue.push(idx);
            let mut head = 0usize;
            while head < queue.len() {
                let cur = queue[head];
                head += 1;
                let cy_f = cur / width;
                let cx_f = cur - cy_f * width;
                for dy in -1isize..=1 {
                    let ny = cy_f as isize + dy;
                    if ny < fy_lo as isize || ny >= fy_hi as isize {
                        continue;
                    }
                    let ny_u = ny as usize;
                    let nsy = (ny_u / stride).min(sh - 1);
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx_f as isize + dx;
                        if nx < fx_lo as isize || nx >= fx_hi as isize {
                            continue;
                        }
                        let nx_u = nx as usize;
                        let nidx = ny_u * width + nx_u;
                        if visited[nidx] == 0 && s1_ex[nidx] >= TINY_PIN_SEED_EX {
                            let nsx = (nx_u / stride).min(sw - 1);
                            if smooth_s2[nsy * sw + nsx] != 0 {
                                visited[nidx] = 1;
                                queue.push(nidx);
                            }
                        }
                    }
                }
            }
            let farea = queue.len();
            if !(1..=4).contains(&farea) {
                continue;
            }
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (width, 0usize, height, 0usize);
            let (mut pk_ex, mut pk_d) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for &pidx in &queue {
                let py_i = pidx / width;
                let px_i = pidx - py_i * width;
                min_x = min_x.min(px_i);
                max_x = max_x.max(px_i);
                min_y = min_y.min(py_i);
                max_y = max_y.max(py_i);
                let ev = s1_ex[pidx];
                let dv = dens_s1[pidx];
                if ev > pk_ex {
                    pk_ex = ev;
                }
                if dv > pk_d {
                    pk_d = dv;
                }
            }
            if pk_ex < TINY_PIN_EX_MIN {
                continue;
            }
            let fbh = max_y - min_y + 1;
            let fbw = max_x - min_x + 1;
            let cy = min_y + fbh / 2;
            let cx = min_x + fbw / 2;
            if cy < 4 || cy >= height - 4 || cx < 4 || cx >= width - 4 {
                continue;
            }
            let mut rn = 0usize;
            let mut max_ring_ex = f32::NEG_INFINITY;
            for dy in -3isize..=3 {
                let yy = (cy as isize + dy) as usize * width;
                for dx in -3isize..=3 {
                    if dy.abs() <= 1 && dx.abs() <= 1 {
                        continue;
                    }
                    let ridx = yy + (cx as isize + dx) as usize;
                    ring_d[rn] = dens_s1[ridx];
                    let re = s1_ex[ridx];
                    if re > max_ring_ex {
                        max_ring_ex = re;
                    }
                    rn += 1;
                }
            }
            let ring_ratio = max_ring_ex / pk_ex.max(1e-4);
            if ring_ratio > TINY_PIN_RING_RATIO_MAX {
                continue;
            }
            let med = median_in_place(&mut ring_d[..rn]);
            for k in 0..rn {
                ring_dev[k] = (ring_d[k] - med).abs();
            }
            let mad = (median_in_place(&mut ring_dev[..rn]) * 1.4826).max(TINY_PIN_MAD_FLOOR);
            let z1 = (pk_d - med) / mad;
            if z1 >= TINY_PIN_Z1_MIN {
                for &pidx in &queue {
                    out_slice[pidx] = 1;
                }
            }
        }
    }
}

/// Detect optical dust across the full frame using the v5 Tier-2 Cascade (`NKDTRE05` -> `NKDCNN05`)
/// with optional strip Dmax ceiling.
fn detect_optical_dust_ml_impl(
    rgb: *const u16,
    height: usize,
    width: usize,
    channels: usize,
    dmax_ceiling: f32,
    out_mask: *mut u8,
) -> i32 {
    if rgb.is_null() || out_mask.is_null() || height == 0 || width == 0 || channels < 3 {
        return INVALID_POINTER;
    }
    let rgb_slice = unsafe { std::slice::from_raw_parts(rgb, height * width * channels) };
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out_mask, height * width) };
    out_slice.fill(0);

    let long_edge = height.max(width);
    let stride = ((long_edge as f32) / DETECT_LONG_EDGE)
        .round()
        .clamp(1.0, 2.0) as usize;
    let sh = height.div_ceil(stride).max(1);
    let sw = width.div_ceil(stride).max(1);
    if sh < 24 || sw < 24 {
        return 0;
    }
    let inset = 8usize.max(sh / 96).max(sw / 96);
    if inset * 2 >= sh || inset * 2 >= sw {
        return 0;
    }

    // 1. Full-res density plane + stride-2 subsampled density + full-res 5x5 ellipse opening.
    let inv_scale = 1.0f32 / (3.0f32 * 65535.0f32);
    let mut dens_s1 = vec![0.0f32; height * width];
    let fill_s1_row = |y: usize, dst: &mut [f32]| {
        let row_off = y * width * channels;
        for x in 0..width {
            let p = row_off + x * channels;
            let m = (rgb_slice[p] as f32 + rgb_slice[p + 1] as f32 + rgb_slice[p + 2] as f32)
                * inv_scale;
            dst[x] = -m.clamp(1e-4, 1.0).log10();
        }
    };
    if parallel::threads() > 1 && height * width >= 65_536 {
        parallel::run(|| {
            dens_s1
                .par_chunks_exact_mut(width)
                .enumerate()
                .for_each(|(y, d)| fill_s1_row(y, d));
        });
    } else {
        for (y, d) in dens_s1.chunks_exact_mut(width).enumerate() {
            fill_s1_row(y, d);
        }
    }

    let s1_ex = fullres_ellipse5_excess(&dens_s1, height, width);
    let mut dens = vec![0.0f32; sh * sw];
    for sy in 0..sh {
        let fy = (sy * stride).min(height - 1);
        let src_r = &dens_s1[fy * width..(fy + 1) * width];
        let dst_r = &mut dens[sy * sw..(sy + 1) * sw];
        for sx in 0..sw {
            dst_r[sx] = src_r[(sx * stride).min(width - 1)];
        }
    }
    // Keep dens_s1 alive for the Item 3 Option A tiny-pinpoint fine pass.

    // 2. Separable 9x9 grey opening + strided 5x5 median -> bg, excess, signal, sigma, score.
    let opened = separable_grey_opening_9x9(&dens, sh, sw);
    let excess = strided_excess_5x5(&dens, &opened, sh, sw);
    let bg: Vec<f32> = dens
        .iter()
        .zip(excess.iter())
        .map(|(&d, &e)| d - e)
        .collect();

    let mut score = vec![0.0f32; sh * sw];
    let mut signal_buf = vec![0.0f32; sh * sw];
    let mut sigma_buf = vec![AUTO_MIN_SIGMA; sh * sw];
    let compute_score_row = |sy: usize, sc_r: &mut [f32], sig_r: &mut [f32], sgm_r: &mut [f32]| {
        if sy < inset || sy >= sh - inset {
            return;
        }
        for sx in inset..(sw - inset) {
            let signal = excess_signal_at(&excess, sh, sw, sy, sx, true);
            if signal <= 0.0 {
                continue;
            }
            let sigma = strided_mad_sigma(&excess, sh, sw, sy, sx);
            sig_r[sx] = signal;
            sgm_r[sx] = sigma;
            sc_r[sx] = signal / sigma;
        }
    };
    if parallel::threads() > 1 && sh * sw >= 32_768 {
        parallel::run(|| {
            score
                .par_chunks_exact_mut(sw)
                .zip(signal_buf.par_chunks_exact_mut(sw))
                .zip(sigma_buf.par_chunks_exact_mut(sw))
                .enumerate()
                .for_each(|(sy, ((sc_r, sig_r), sgm_r))| compute_score_row(sy, sc_r, sig_r, sgm_r));
        });
    } else {
        for sy in 0..sh {
            let r = sy * sw;
            compute_score_row(
                sy,
                &mut score[r..r + sw],
                &mut signal_buf[r..r + sw],
                &mut sigma_buf[r..r + sw],
            );
        }
    }

    // 3. Context feature maps matching features.py compute_stride2_maps.
    let std9 = box_std_replicate(&dens, sh, sw, 4);
    let std17 = box_std_replicate(&dens, sh, sw, 8);
    let std25 = box_std_replicate(&dens, sh, sw, 12);
    let std33 = box_std_replicate(&dens, sh, sw, 16);
    let bg_std17 = box_std_replicate(&bg, sh, sw, 8);
    let bg_std33 = box_std_replicate(&bg, sh, sw, 16);
    let bg_std49 = box_std_replicate(&bg, sh, sw, 24);

    let grad = sobel_grad_mag(&dens, sh, sw);
    let grad17 = box_mean_replicate(&grad, sh, sw, 8);
    let grad33 = box_mean_replicate(&grad, sh, sw, 16);
    drop(grad);
    let bg_grad = sobel_grad_mag(&bg, sh, sw);
    let bg_grad25 = box_mean_replicate(&bg_grad, sh, sw, 12);
    drop(bg_grad);

    let ex_hi: Vec<f32> = excess.iter().map(|&e| if e > 0.04 { 1.0 } else { 0.0 }).collect();
    let sc_hi: Vec<f32> = score.iter().map(|&s| if s >= 3.2 { 1.0 } else { 0.0 }).collect();
    let busy_ex_16 = box_mean_replicate(&ex_hi, sh, sw, 16);
    let busy_ex_24 = box_mean_replicate(&ex_hi, sh, sw, 24);
    let busy_sc_16 = box_mean_replicate(&sc_hi, sh, sw, 16);
    let busy_sc_24 = box_mean_replicate(&sc_hi, sh, sw, 24);
    let busy_sc_48 = box_mean_replicate(&sc_hi, sh, sw, 48);
    drop(ex_hi);
    drop(sc_hi);

    // Stride-8 macro maps for v5 Structure Tensor heatmap & DualScale-SE wide patches.
    let h8 = (sh / 4).max(8);
    let w8 = (sw / 4).max(8);
    let area_down = |src: &[f32]| -> Vec<f32> {
        let mut dst = vec![0.0f32; h8 * w8];
        for y8 in 0..h8 {
            let sy0 = (y8 * sh) / h8;
            let sy1 = (((y8 + 1) * sh) / h8).max(sy0 + 1).min(sh);
            for x8 in 0..w8 {
                let sx0 = (x8 * sw) / w8;
                let sx1 = (((x8 + 1) * sw) / w8).max(sx0 + 1).min(sw);
                let mut sum = 0.0f32;
                let mut cnt = 0usize;
                for sy in sy0..sy1 {
                    let ro = sy * sw;
                    for sx in sx0..sx1 {
                        sum += src[ro + sx];
                        cnt += 1;
                    }
                }
                dst[y8 * w8 + x8] = sum / (cnt as f32).max(1.0);
            }
        }
        dst
    };
    let dens_s8 = area_down(&dens);
    let bg_s8 = area_down(&bg);
    let ex_s8 = area_down(&excess);
    let score_clamped: Vec<f32> = score.iter().map(|&s| (s / 10.0).clamp(-1.0, 4.0)).collect();
    let sc_s8 = area_down(&score_clamped);
    let st_scaled: Vec<f32> = bg_std17.iter().map(|&s| s * 10.0).collect();
    let st_s8 = area_down(&st_scaled);

    let mut gx8_sq = vec![0.0f32; h8 * w8];
    let mut gy8_sq = vec![0.0f32; h8 * w8];
    let mut gxy8 = vec![0.0f32; h8 * w8];
    for y in 0..h8 {
        let ym1 = y.saturating_sub(1) * w8;
        let y0 = y * w8;
        let yp1 = (y + 1).min(h8 - 1) * w8;
        for x in 0..w8 {
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(w8 - 1);
            let gx = (dens_s8[ym1 + xp1] + 2.0 * dens_s8[y0 + xp1] + dens_s8[yp1 + xp1])
                - (dens_s8[ym1 + xm1] + 2.0 * dens_s8[y0 + xm1] + dens_s8[yp1 + xm1]);
            let gy = (dens_s8[yp1 + xm1] + 2.0 * dens_s8[yp1 + x] + dens_s8[yp1 + xp1])
                - (dens_s8[ym1 + xm1] + 2.0 * dens_s8[ym1 + x] + dens_s8[ym1 + xp1]);
            gx8_sq[y0 + x] = gx * gx;
            gy8_sq[y0 + x] = gy * gy;
            gxy8[y0 + x] = gx * gy;
        }
    }
    let jxx = box_mean_replicate(&gx8_sq, h8, w8, 8);
    let jyy = box_mean_replicate(&gy8_sq, h8, w8, 8);
    let jxy = box_mean_replicate(&gxy8, h8, w8, 8);
    drop(gx8_sq);
    drop(gy8_sq);
    drop(gxy8);
    let bg_std97_map = box_std_replicate(&bg_s8, h8, w8, 6);

    // Resolve strip/frame Dmax ceiling & Dmin floor for v5 Dmax features.
    let mut bg_samples: Vec<f32> = Vec::with_capacity(((sh - 2 * inset) / 2 + 1) * ((sw - 2 * inset) / 2 + 1));
    let mut open_samples: Vec<f32> = if dmax_ceiling > 0.0 { Vec::new() } else { Vec::with_capacity(bg_samples.capacity()) };
    for sy in (inset..(sh - inset)).step_by(2) {
        let ro = sy * sw;
        for sx in (inset..(sw - inset)).step_by(2) {
            bg_samples.push(bg[ro + sx]);
            if dmax_ceiling <= 0.0 {
                open_samples.push(opened[ro + sx]);
            }
        }
    }
    let eff_dmax = if dmax_ceiling > 0.0 {
        dmax_ceiling
    } else if !open_samples.is_empty() {
        let idx = ((open_samples.len() as f64 * 0.999) as usize).min(open_samples.len() - 1);
        let (_, v, _) = open_samples.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
        (*v).max(0.50)
    } else {
        1.25
    };
    let eff_dmin = if !bg_samples.is_empty() {
        let idx = ((bg_samples.len() as f64 * 0.005) as usize).min(bg_samples.len() - 1);
        let (_, v, _) = bg_samples.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
        (*v).clamp(0.0, (eff_dmax - 0.25).max(0.0))
    } else {
        0.05
    };
    let d_span = (eff_dmax - eff_dmin).max(0.25);

    // 4. High-recall hysteresis candidates + smooth-area pinpoints.
    struct MlCand {
        is_pinpoint: bool,
        bx: usize,
        by: usize,
        bw: usize,
        bh: usize,
        area: usize,
        core_area: usize,
        self_hi: usize,
        px: usize,
        py: usize,
        cx: f32,
        cy: f32,
        peak_ex: f32,
        mean_ex: f32,
        peak_sig: f32,
        peak_sc: f32,
        mean_sc: f32,
        cells: Vec<usize>,
        full_pixels: Vec<usize>,
    }

    let mut raw_cands: Vec<MlCand> = Vec::new();
    let mut visited = vec![0u8; sh * sw];
    let mut occupied_s2 = vec![0u8; sh * sw];
    let mut queue = Vec::new();
    let mut comp = Vec::new();

    for sy in inset..(sh - inset) {
        for sx in inset..(sw - inset) {
            let seed = sy * sw + sx;
            if visited[seed] != 0
                || signal_buf[seed] < ML_MIN_EXCESS
                || score[seed] < ML_SEED_BAR
            {
                continue;
            }
            visited[seed] = 1;
            queue.clear();
            comp.clear();
            queue.push(seed);
            let mut head = 0usize;
            while head < queue.len() {
                let cur = queue[head];
                head += 1;
                comp.push(cur);
                let cy_i = cur / sw;
                let cx_i = cur - cy_i * sw;
                for dy in -1isize..=1 {
                    let ny = cy_i as isize + dy;
                    if ny < inset as isize || ny >= (sh - inset) as isize {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx_i as isize + dx;
                        if nx < inset as isize || nx >= (sw - inset) as isize {
                            continue;
                        }
                        let nidx = ny as usize * sw + nx as usize;
                        if visited[nidx] == 0 && score[nidx] >= ML_GROW_FLOOR {
                            visited[nidx] = 1;
                            queue.push(nidx);
                        }
                    }
                }
            }
            let area = comp.len();
            if !(2..=2500).contains(&area) {
                continue;
            }
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (sw, 0usize, sh, 0usize);
            let (mut sum_x, mut sum_y) = (0usize, 0usize);
            let (mut core_area, mut self_hi) = (0usize, 0usize);
            let (mut peak_sc, mut pk_idx) = (f32::NEG_INFINITY, comp[0]);
            let (mut peak_ex, mut peak_sig) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            let (mut sum_ex, mut sum_sc) = (0.0f32, 0.0f32);
            for &idx in &comp {
                occupied_s2[idx] = 1;
                let cy_i = idx / sw;
                let cx_i = idx - cy_i * sw;
                min_x = min_x.min(cx_i);
                max_x = max_x.max(cx_i);
                min_y = min_y.min(cy_i);
                max_y = max_y.max(cy_i);
                sum_x += cx_i;
                sum_y += cy_i;
                let ex_v = excess[idx];
                let sc_v = score[idx];
                let sg_v = signal_buf[idx];
                if ex_v >= 0.035 {
                    core_area += 1;
                }
                if sc_v >= 3.2 {
                    self_hi += 1;
                }
                if sc_v > peak_sc {
                    peak_sc = sc_v;
                    pk_idx = idx;
                }
                if ex_v > peak_ex {
                    peak_ex = ex_v;
                }
                if sg_v > peak_sig {
                    peak_sig = sg_v;
                }
                sum_ex += ex_v;
                sum_sc += sc_v;
            }
            raw_cands.push(MlCand {
                is_pinpoint: false,
                bx: min_x,
                by: min_y,
                bw: max_x - min_x + 1,
                bh: max_y - min_y + 1,
                area,
                core_area,
                self_hi,
                px: pk_idx % sw,
                py: pk_idx / sw,
                cx: sum_x as f32 / area as f32,
                cy: sum_y as f32 / area as f32,
                peak_ex,
                mean_ex: sum_ex / area as f32,
                peak_sig,
                peak_sc,
                mean_sc: sum_sc / area as f32,
                cells: comp.clone(),
                full_pixels: Vec::new(),
            });
        }
    }

    // Smooth-area pinpoint candidates (5x5 dilated occupied exclusion + bg_std17 < 0.018).
    let mut smooth_s2 = vec![0u8; sh * sw];
    let mut has_smooth = false;
    for sy in inset..(sh - inset) {
        for sx in inset..(sw - inset) {
            let i = sy * sw + sx;
            if bg_std17[i] >= 0.018 {
                continue;
            }
            let mut near_occ = false;
            for dy in -2isize..=2 {
                let yy = (sy as isize + dy).clamp(0, sh as isize - 1) as usize * sw;
                for dx in -2isize..=2 {
                    let xx = (sx as isize + dx).clamp(0, sw as isize - 1) as usize;
                    if occupied_s2[yy + xx] != 0 {
                        near_occ = true;
                        break;
                    }
                }
                if near_occ {
                    break;
                }
            }
            if !near_occ {
                smooth_s2[i] = 1;
                has_smooth = true;
            }
        }
    }

    if has_smooth {
        let mut pin_visited = vec![0u8; height * width];
        let mut pqueue = Vec::new();
        let mut pcomp = Vec::new();
        let fy_lo = inset * stride;
        let fy_hi = ((sh - inset) * stride).min(height);
        let fx_lo = inset * stride;
        let fx_hi = ((sw - inset) * stride).min(width);
        for fy in fy_lo..fy_hi {
            let sy = (fy / stride).min(sh - 1);
            for fx in fx_lo..fx_hi {
                let idx = fy * width + fx;
                if pin_visited[idx] != 0 || s1_ex[idx] <= 0.085 {
                    continue;
                }
                let sx = (fx / stride).min(sw - 1);
                if smooth_s2[sy * sw + sx] == 0 {
                    continue;
                }
                pin_visited[idx] = 1;
                pqueue.clear();
                pcomp.clear();
                pqueue.push(idx);
                let mut head = 0usize;
                while head < pqueue.len() {
                    let cur = pqueue[head];
                    head += 1;
                    pcomp.push(cur);
                    let cy_f = cur / width;
                    let cx_f = cur - cy_f * width;
                    for dy in -1isize..=1 {
                        let ny = cy_f as isize + dy;
                        if ny < fy_lo as isize || ny >= fy_hi as isize {
                            continue;
                        }
                        let ny_u = ny as usize;
                        let nsy = (ny_u / stride).min(sh - 1);
                        for dx in -1isize..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = cx_f as isize + dx;
                            if nx < fx_lo as isize || nx >= fx_hi as isize {
                                continue;
                            }
                            let nx_u = nx as usize;
                            let nidx = ny_u * width + nx_u;
                            if pin_visited[nidx] == 0 && s1_ex[nidx] > 0.085 {
                                let nsx = (nx_u / stride).min(sw - 1);
                                if smooth_s2[nsy * sw + nsx] != 0 {
                                    pin_visited[nidx] = 1;
                                    pqueue.push(nidx);
                                }
                            }
                        }
                    }
                }
                let farea = pcomp.len();
                if !(3..=40).contains(&farea) {
                    continue;
                }
                let (mut fmin_x, mut fmax_x, mut fmin_y, mut fmax_y) = (width, 0usize, height, 0usize);
                let (mut sum_x, mut sum_y) = (0usize, 0usize);
                let (mut pk1, mut sum1) = (0.0f32, 0.0f32);
                for &fidx in &pcomp {
                    let fy_i = fidx / width;
                    let fx_i = fidx - fy_i * width;
                    fmin_x = fmin_x.min(fx_i);
                    fmax_x = fmax_x.max(fx_i);
                    fmin_y = fmin_y.min(fy_i);
                    fmax_y = fmax_y.max(fy_i);
                    sum_x += fx_i;
                    sum_y += fy_i;
                    let ev = s1_ex[fidx];
                    if ev > pk1 {
                        pk1 = ev;
                    }
                    sum1 += ev;
                }
                let cx_f = sum_x as f32 / farea as f32;
                let cy_f = sum_y as f32 / farea as f32;
                let sx_c = ((cx_f / stride as f32).round() as usize).min(sw - 1);
                let sy_c = ((cy_f / stride as f32).round() as usize).min(sh - 1);
                if sx_c < inset || sx_c >= sw - inset || sy_c < inset || sy_c >= sh - inset {
                    continue;
                }
                let si = sy_c * sw + sx_c;
                let a_s2 = ((farea + 2) / 4).max(1);
                let fbw = fmax_x - fmin_x + 1;
                let fbh = fmax_y - fmin_y + 1;
                raw_cands.push(MlCand {
                    is_pinpoint: true,
                    bx: fmin_x / stride,
                    by: fmin_y / stride,
                    bw: ((fbw + stride - 1) / stride).max(1),
                    bh: ((fbh + stride - 1) / stride).max(1),
                    area: a_s2,
                    core_area: a_s2,
                    self_hi: usize::from(score[si] >= 3.2),
                    px: sx_c,
                    py: sy_c,
                    cx: cx_f / stride as f32,
                    cy: cy_f / stride as f32,
                    peak_ex: excess[si].max(pk1 * 0.6),
                    mean_ex: sum1 / farea as f32,
                    peak_sig: signal_buf[si],
                    peak_sc: score[si],
                    mean_sc: score[si],
                    cells: vec![si],
                    full_pixels: pcomp.clone(),
                });
            }
        }
    }

    if raw_cands.is_empty() {
        apply_tiny_pinpoints_s1(
            rgb_slice,
            channels,
            height,
            width,
            stride,
            sh,
            sw,
            inset,
            &bg,
            &bg_std17,
            &bg_std49,
            &occupied_s2,
            Some(&dens_s1),
            Some(&s1_ex),
            out_slice,
        );
        return 0;
    }

    if raw_cands.len() > ML_MAX_CANDIDATES {
        raw_cands.sort_by(|a, b| {
            let sa = a.peak_sc + 15.0 * a.peak_ex;
            let sb = b.peak_sc + 15.0 * b.peak_ex;
            sb.total_cmp(&sa)
        });
        raw_cands.truncate(ML_MAX_CANDIDATES);
    }

    // 5. Fast spatial-hash neighbor counts at radii 24, 48, 96 (all cands + hairs).
    let n_cands = raw_cands.len();
    let is_hair: Vec<bool> = raw_cands
        .iter()
        .map(|c| {
            let elong = (c.bw * c.bw + c.bh * c.bh) as f32 / (c.area as f32).max(1.0);
            elong >= 3.2 && c.area >= 5
        })
        .collect();
    let cell_sz = 24.0f32;
    let gw = (sw as f32 / cell_sz).ceil() as usize + 1;
    let gh = (sh as f32 / cell_sz).ceil() as usize + 1;
    let mut grid: Vec<Vec<usize>> = vec![Vec::new(); gh * gw];
    for (i, c) in raw_cands.iter().enumerate() {
        let gx = ((c.cx / cell_sz) as usize).min(gw - 1);
        let gy = ((c.cy / cell_sz) as usize).min(gh - 1);
        grid[gy * gw + gx].push(i);
    }

    let mut nbr24 = vec![0.0f32; n_cands];
    let mut nbr48 = vec![0.0f32; n_cands];
    let mut nbr96 = vec![0.0f32; n_cands];
    let mut nbr192 = vec![0.0f32; n_cands];
    let mut nh48 = vec![0.0f32; n_cands];
    let mut nh96 = vec![0.0f32; n_cands];
    let mut nbr_par_48 = vec![0.0f32; n_cands];
    let mut nbr_par_96 = vec![0.0f32; n_cands];
    let mut nbr_par_192 = vec![0.0f32; n_cands];

    // PCA geometry per candidate (linearity, orientation angle, curvature).
    let mut pca_lin = vec![0.0f32; n_cands];
    let mut theta_cand = vec![0.0f32; n_cands];
    let mut pca_curv = vec![0.0f32; n_cands];
    let mut is_line = vec![false; n_cands];
    for (i, c) in raw_cands.iter().enumerate() {
        let elong = (c.bw * c.bw + c.bh * c.bh) as f32 / (c.area as f32).max(1.0);
        is_line[i] = elong >= 3.2;
        let pts_len = if !c.is_pinpoint { c.cells.len() } else { c.full_pixels.len() };
        if pts_len < 3 {
            continue;
        }
        let inv_n = 1.0f32 / (pts_len as f32);
        let (mut mx, mut my) = (0.0f32, 0.0f32);
        if !c.is_pinpoint {
            for &cell in &c.cells {
                mx += (cell % sw) as f32;
                my += (cell / sw) as f32;
            }
        } else {
            let inv_s = 1.0f32 / (stride as f32);
            for &fp in &c.full_pixels {
                mx += (fp % width) as f32 * inv_s;
                my += (fp / width) as f32 * inv_s;
            }
        }
        mx *= inv_n;
        my *= inv_n;
        let (mut cxx, mut cyy, mut cxy) = (0.0f32, 0.0f32, 0.0f32);
        if !c.is_pinpoint {
            for &cell in &c.cells {
                let xc = (cell % sw) as f32 - mx;
                let yc = (cell / sw) as f32 - my;
                cxx += xc * xc;
                cyy += yc * yc;
                cxy += xc * yc;
            }
        } else {
            let inv_s = 1.0f32 / (stride as f32);
            for &fp in &c.full_pixels {
                let xc = (fp % width) as f32 * inv_s - mx;
                let yc = (fp / width) as f32 * inv_s - my;
                cxx += xc * xc;
                cyy += yc * yc;
                cxy += xc * yc;
            }
        }
        cxx *= inv_n;
        cyy *= inv_n;
        cxy *= inv_n;
        let trc = cxx + cyy;
        if trc < 1e-6 {
            continue;
        }
        let radc = ((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy).max(0.0).sqrt();
        let l1 = 0.5 * (trc + radc);
        let l2 = (0.5 * (trc - radc)).max(0.0);
        let th = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let (uy, ux) = th.sin_cos();
        let (mut pmin, mut pmax, mut perp_sq) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f32);
        if !c.is_pinpoint {
            for &cell in &c.cells {
                let xc = (cell % sw) as f32 - mx;
                let yc = (cell / sw) as f32 - my;
                let proj = xc * ux + yc * uy;
                let perp = -xc * uy + yc * ux;
                if proj < pmin { pmin = proj; }
                if proj > pmax { pmax = proj; }
                perp_sq += perp * perp;
            }
        } else {
            let inv_s = 1.0f32 / (stride as f32);
            for &fp in &c.full_pixels {
                let xc = (fp % width) as f32 * inv_s - mx;
                let yc = (fp / width) as f32 * inv_s - my;
                let proj = xc * ux + yc * uy;
                let perp = -xc * uy + yc * ux;
                if proj < pmin { pmin = proj; }
                if proj > pmax { pmax = proj; }
                perp_sq += perp * perp;
            }
        }
        let span = (pmax - pmin).max(1.0);
        pca_lin[i] = (l1 - l2) / (l1 + l2).max(1e-6);
        theta_cand[i] = th;
        pca_curv[i] = (perp_sq * inv_n).sqrt() / span;
    }

    let reach = 8isize; // 8 * 24 = 192
    let ang_tol = 12.0f32.to_radians();
    for i in 0..n_cands {
        let xi = raw_cands[i].cx;
        let yi = raw_cands[i].cy;
        let thi = theta_cand[i];
        let gx0 = ((xi / cell_sz) as isize).clamp(0, gw as isize - 1);
        let gy0 = ((yi / cell_sz) as isize).clamp(0, gh as isize - 1);
        let (mut c24, mut c48, mut c96, mut c192, mut h48, mut h96) = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
        let (mut p48, mut p96, mut p192) = (0u32, 0u32, 0u32);
        for dgy in -reach..=reach {
            let gy = gy0 + dgy;
            if gy < 0 || gy >= gh as isize {
                continue;
            }
            for dgx in -reach..=reach {
                let gx = gx0 + dgx;
                if gx < 0 || gx >= gw as isize {
                    continue;
                }
                for &j in &grid[gy as usize * gw + gx as usize] {
                    if i == j {
                        continue;
                    }
                    let dx = raw_cands[j].cx - xi;
                    let dy = raw_cands[j].cy - yi;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= 192.0 * 192.0 {
                        c192 += 1;
                        let is_par = if is_line[j] {
                            let d = (theta_cand[j] - thi).abs().rem_euclid(std::f32::consts::PI);
                            d.min(std::f32::consts::PI - d) <= ang_tol
                        } else {
                            false
                        };
                        if is_par {
                            p192 += 1;
                        }
                        if d2 <= 96.0 * 96.0 {
                            c96 += 1;
                            if is_hair[j] { h96 += 1; }
                            if is_par { p96 += 1; }
                            if d2 <= 48.0 * 48.0 {
                                c48 += 1;
                                if is_hair[j] { h48 += 1; }
                                if is_par { p48 += 1; }
                                if d2 <= 24.0 * 24.0 {
                                    c24 += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        nbr24[i] = c24 as f32;
        nbr48[i] = c48 as f32;
        nbr96[i] = c96 as f32;
        nbr192[i] = c192 as f32;
        nh48[i] = h48 as f32;
        nh96[i] = h96 as f32;
        nbr_par_48[i] = p48 as f32;
        nbr_par_96[i] = p96 as f32;
        nbr_par_192[i] = p192 as f32;
    }

    // 6. Build 64 v5 features & score with Tier-2 Cascade (`NKDTRE05` -> `NKDCNN05`).
    let tree_m = dust_tree::model();
    let t_lo = tree_m.cascade_t_lo;
    let t_hi = tree_m.cascade_t_hi;
    let c_alpha = tree_m.cascade_alpha;
    let thr = tree_m.prob_threshold;

    let score_one = |i: usize, ws: &mut dust_cnn::CnnWorkspace| -> bool {
        let c = &raw_cands[i];
        let pidx = c.py * sw + c.px;
        // Skip low-contrast bumps inside deep positive shadows (hardly visible dark-to-dark).
        if bg[pidx] < 0.35 {
            let t = ((0.35 - bg[pidx]) / 0.20).clamp(0.0, 1.0);
            let min_shadow_ex = 0.06 + 0.20 * t;
            if c.peak_ex < min_shadow_ex {
                return false;
            }
        }
        let core_area = c.core_area as f32;
        let area_f = c.area as f32;
        let core_frac = core_area / area_f.max(1.0);
        let elong = (c.bw * c.bw + c.bh * c.bh) as f32 / area_f.max(1.0);
        let fill_r = area_f / ((c.bw * c.bh) as f32).max(1.0);
        let aspect = c.bw.max(c.bh) as f32 / (c.bw.min(c.bh) as f32).max(1.0);

        let (avg3_p, line_p) = avg3_and_line_at(&excess, sh, sw, c.py, c.px);
        let lrat = if avg3_p > 1e-4 {
            (line_p / avg3_p.max(1e-4)).clamp(0.0, 10.0)
        } else {
            1.0
        };

        let ry0 = c.by.saturating_sub(4);
        let ry1 = (c.by + c.bh + 4).min(sh);
        let rx0 = c.bx.saturating_sub(4);
        let rx1 = (c.bx + c.bw + 4).min(sw);
        let ring_cnt = ((ry1 - ry0) * (rx1 - rx0)) as f64;
        let (ring_std, edge_asym) = if ring_cnt > 0.0 {
            let (mut s1, mut s2) = (0.0f64, 0.0f64);
            for y in ry0..ry1 {
                let r = y * sw;
                for x in rx0..rx1 {
                    let v = bg[r + x] as f64;
                    s1 += v;
                    s2 += v * v;
                }
            }
            let mean = s1 / ring_cnt;
            let var = (s2 / ring_cnt - mean * mean).max(0.0);
            let top_m: f32 = bg[ry0 * sw + rx0..ry0 * sw + rx1].iter().sum::<f32>() / (rx1 - rx0) as f32;
            let bot_m: f32 = bg[(ry1 - 1) * sw + rx0..(ry1 - 1) * sw + rx1].iter().sum::<f32>() / (rx1 - rx0) as f32;
            let lft_m: f32 = (ry0..ry1).map(|y| bg[y * sw + rx0]).sum::<f32>() / (ry1 - ry0) as f32;
            let rgt_m: f32 = (ry0..ry1).map(|y| bg[y * sw + (rx1 - 1)]).sum::<f32>() / (ry1 - ry0) as f32;
            (var.sqrt() as f32, (top_m - bot_m).abs().max((lft_m - rgt_m).abs()))
        } else {
            (0.0, 0.0)
        };

        let self_frac16 = (c.self_hi as f32 / (33.0 * 33.0)).min(1.0);
        let self_frac24 = (c.self_hi as f32 / (49.0 * 49.0)).min(1.0);
        let self_frac48 = (c.self_hi as f32 / (97.0 * 97.0)).min(1.0);
        let self_ex16 = (core_area / (33.0 * 33.0)).min(1.0);
        let self_ex24 = (core_area / (49.0 * 49.0)).min(1.0);
        let b_ex16 = (busy_ex_16[pidx] - self_ex16).max(0.0);
        let b_ex24 = (busy_ex_24[pidx] - self_ex24).max(0.0);
        let b_sc16 = (busy_sc_16[pidx] - self_frac16).max(0.0);
        let b_sc24 = (busy_sc_24[pidx] - self_frac24).max(0.0);
        let b_sc48 = (busy_sc_48[pidx] - self_frac48).max(0.0);

        let fy0 = (c.by * stride).saturating_sub(2);
        let fy1 = ((c.by + c.bh) * stride + 2).min(height);
        let fx0 = (c.bx * stride).saturating_sub(2);
        let fx1 = ((c.bx + c.bw) * stride + 2).min(width);
        let (s1_pk, s1_sharp, s1_pk_d) = if fy1 > fy0 && fx1 > fx0 {
            let mut pk = f32::NEG_INFINITY;
            let mut pkd = f32::NEG_INFINITY;
            let mut pos_sum = 0.0f64;
            let cnt = ((fy1 - fy0) * (fx1 - fx0)) as f64;
            for y in fy0..fy1 {
                let row_ex = &s1_ex[y * width + fx0..y * width + fx1];
                let row_d = &dens_s1[y * width + fx0..y * width + fx1];
                for k in 0..row_ex.len() {
                    let v = row_ex[k];
                    if v > pk { pk = v; }
                    if v > 0.0 { pos_sum += v as f64; }
                    let dv = row_d[k];
                    if dv > pkd { pkd = dv; }
                }
            }
            let mean_pos = (pos_sum / cnt) as f32;
            (pk, (pk / mean_pos.max(0.005)).min(50.0), pkd)
        } else {
            (0.0, 0.0, dens[pidx])
        };

        // Peak density in stride-2 component (matches run_v5_overnight.py).
        let pk_d = if !c.is_pinpoint {
            c.cells.iter().fold(f32::NEG_INFINITY, |acc, &cell| acc.max(dens[cell]))
        } else {
            dens[pidx]
        };

        // Dmax features (3)
        let dens_over = pk_d - eff_dmax;
        let s1_over = s1_pk_d - eff_dmax;
        let bg_rel = (bg[pidx] - eff_dmin) / d_span;

        // Low-res stride-8 heatmap features (4)
        let y8 = (c.py / 4).min(h8 - 1);
        let x8 = (c.px / 4).min(w8 - 1);
        let i8 = y8 * w8 + x8;
        let j_xx = jxx[i8];
        let j_yy = jyy[i8];
        let j_xy = jxy[i8];
        let j_tr = j_xx + j_yy;
        let j_diff = j_xx - j_yy;
        let j_rad = (j_diff * j_diff + 4.0 * j_xy * j_xy).max(0.0).sqrt();
        let macro_en = j_tr.max(0.0).sqrt();
        let macro_co = j_rad / j_tr.max(1e-6);
        let angle_align = if pca_lin[i] >= 0.5 {
            let theta_t = 0.5 * (2.0 * j_xy).atan2(j_diff) + std::f32::consts::FRAC_PI_2;
            (theta_cand[i] - theta_t).cos().abs()
        } else {
            0.0
        };
        let bg_s97 = bg_std97_map[i8];

        // Parallel-line / periodic perpendicular profile (65 taps)
        let th = theta_cand[i];
        let nx_v = -th.sin();
        let ny_v = th.cos();
        let mut prof = [0.0f32; 65];
        let mut p_sum = 0.0f32;
        for (ti, off) in (-32isize..=32isize).enumerate() {
            let sy_p = (c.py as f32 + off as f32 * ny_v).round().clamp(0.0, sh as f32 - 1.0) as usize;
            let sx_p = (c.px as f32 + off as f32 * nx_v).round().clamp(0.0, sw as f32 - 1.0) as usize;
            let v = excess[sy_p * sw + sx_p];
            prof[ti] = v;
            p_sum += v;
        }
        let p_mean = p_sum * (1.0f32 / 65.0f32);
        let mut denom_ac = 0.0f32;
        let mut pm = [0.0f32; 65];
        for k in 0..65 {
            let d = prof[k] - p_mean;
            pm[k] = d;
            denom_ac += d * d;
        }
        let perp_ac = if denom_ac > 1e-8 {
            let mut best = 0.0f32;
            for lag in 4..=24 {
                let mut num = 0.0f32;
                for k in 0..(65 - lag) {
                    num += pm[k] * pm[k + lag];
                }
                let val = num / denom_ac;
                if val > best { best = val; }
            }
            best.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pk_thr = 0.03f32.max(0.4 * c.peak_ex);
        let mut perp_peaks = 0u32;
        for k in 1..64 {
            if (30..=34).contains(&k) {
                continue;
            }
            if prof[k] >= prof[k - 1] && prof[k] >= prof[k + 1] && prof[k] >= pk_thr {
                perp_peaks += 1;
            }
        }
        let ay1 = (c.py as f32 + 6.0 * ny_v).round().clamp(0.0, sh as f32 - 1.0) as usize;
        let ax1 = (c.px as f32 + 6.0 * nx_v).round().clamp(0.0, sw as f32 - 1.0) as usize;
        let ay2 = (c.py as f32 - 6.0 * ny_v).round().clamp(0.0, sh as f32 - 1.0) as usize;
        let ax2 = (c.px as f32 - 6.0 * nx_v).round().clamp(0.0, sw as f32 - 1.0) as usize;
        let aligned_asym = (bg[ay1 * sw + ax1] - bg[ay2 * sw + ax2]).abs();

        // SNR & 17x17 excess kurtosis (5)
        let snr_ring = (c.peak_ex / ring_std.max(1e-3)).min(100.0);
        let snr_bg17 = (c.peak_ex / bg_std17[pidx].max(1e-3)).min(100.0);
        let snr_mad = (c.peak_ex / sigma_buf[pidx].max(1e-3)).min(100.0);
        let s1_snr_bg17 = (s1_pk / bg_std17[pidx].max(1e-3)).min(100.0);
        let (mut em1, mut em2) = (0.0f64, 0.0f64);
        for dy in -8isize..=8isize {
            let yy = (c.py as isize + dy).clamp(0, sh as isize - 1) as usize * sw;
            for dx in -8isize..=8isize {
                let xx = (c.px as isize + dx).clamp(0, sw as isize - 1) as usize;
                let v = excess[yy + xx] as f64;
                em1 += v;
                em2 += v * v;
            }
        }
        let inv289 = 1.0 / 289.0;
        let k_mean = em1 * inv289;
        let k_var = (em2 * inv289 - k_mean * k_mean).max(1e-8);
        let mut em4 = 0.0f64;
        for dy in -8isize..=8isize {
            let yy = (c.py as isize + dy).clamp(0, sh as isize - 1) as usize * sw;
            for dx in -8isize..=8isize {
                let xx = (c.px as isize + dx).clamp(0, sw as isize - 1) as usize;
                let d = excess[yy + xx] as f64 - k_mean;
                let d2 = d * d;
                em4 += d2 * d2;
            }
        }
        let inner_kurt = ((em4 * inv289) / (k_var * k_var) - 3.0).clamp(-3.0, 100.0) as f32;

        let tab: [f32; 64] = [
            // F41 (0..41)
            area_f,
            area_f.ln_1p(),
            core_area,
            core_frac,
            c.bw as f32,
            c.bh as f32,
            elong,
            fill_r,
            aspect,
            c.peak_ex,
            c.mean_ex,
            c.peak_sig,
            c.peak_sc,
            c.mean_sc,
            lrat,
            sigma_buf[pidx],
            bg[pidx],
            ring_std,
            edge_asym,
            std9[pidx],
            std17[pidx],
            std25[pidx],
            std33[pidx],
            bg_std17[pidx],
            bg_std33[pidx],
            bg_std49[pidx],
            bg_grad25[pidx],
            grad17[pidx],
            grad33[pidx],
            b_ex16,
            b_ex24,
            b_sc16,
            b_sc24,
            nbr24[i],
            nbr48[i],
            nbr96[i],
            nh48[i],
            nh96[i],
            s1_pk,
            s1_sharp,
            if c.is_pinpoint { 1.0 } else { 0.0 },
            // Dmax (41..44)
            dens_over,
            s1_over,
            bg_rel,
            // Heat (44..48)
            macro_en,
            macro_co,
            angle_align,
            bg_s97,
            // Parallel (48..59)
            pca_lin[i],
            th,
            pca_curv[i],
            nbr_par_48[i],
            nbr_par_96[i],
            nbr_par_192[i],
            perp_ac,
            perp_peaks as f32,
            aligned_asym,
            b_sc48,
            nbr192[i],
            // SNR (59..64)
            snr_ring,
            snr_bg17,
            snr_mad,
            s1_snr_bg17,
            inner_kurt,
        ];

        let tree_margin = dust_tree::predict_margin(&tab);
        let p_tree = dust_tree::sigmoid(tree_margin);

        // Tier-2 Cascade: invoke DualScaleSE CNN only on uncertain band [t_lo, t_hi].
        let base_prob = if p_tree >= t_lo && p_tree <= t_hi {
            let mut p_fine = [0.0f32; 6 * 33 * 33];
            let mut p_wide = [0.0f32; 6 * 33 * 33];
            let bg_c = bg[pidx];
            let plane_sz = 33 * 33;
            for dy in 0..33usize {
                let sy = (c.py as isize + dy as isize - 16).clamp(0, sh as isize - 1) as usize;
                let srow = sy * sw;
                let wy = (y8 as isize + dy as isize - 16).clamp(0, h8 as isize - 1) as usize;
                let wrow = wy * w8;
                let pro = dy * 33;
                for dx in 0..33usize {
                    let sx = (c.px as isize + dx as isize - 16).clamp(0, sw as isize - 1) as usize;
                    let si = srow + sx;
                    let po = pro + dx;
                    let d_v = dens[si];
                    p_fine[po] = d_v - bg_c;
                    p_fine[plane_sz + po] = excess[si];
                    p_fine[2 * plane_sz + po] = (score[si] / 10.0).clamp(-1.0, 4.0);
                    p_fine[3 * plane_sz + po] = bg_std17[si] * 10.0;
                    p_fine[4 * plane_sz + po] = bg[si] - bg_c;
                    p_fine[5 * plane_sz + po] = (d_v - eff_dmax).clamp(-2.0, 2.0);

                    let wx = (x8 as isize + dx as isize - 16).clamp(0, w8 as isize - 1) as usize;
                    let wi = wrow + wx;
                    let wd_v = dens_s8[wi];
                    p_wide[po] = wd_v - bg_c;
                    p_wide[plane_sz + po] = ex_s8[wi];
                    p_wide[2 * plane_sz + po] = sc_s8[wi];
                    p_wide[3 * plane_sz + po] = st_s8[wi];
                    p_wide[4 * plane_sz + po] = bg_s8[wi] - bg_c;
                    p_wide[5 * plane_sz + po] = (wd_v - eff_dmax).clamp(-2.0, 2.0);
                }
            }
            let p_cnn = dust_cnn::score_candidate_with_ws(&p_fine, &p_wide, &tab, ws);
            (1.0 - c_alpha) * p_tree + c_alpha * p_cnn
        } else {
            p_tree
        };

        // v5 already consumes dmax_ceiling via its 3 learned features (dens_over_dmax,
        // s1_over_dmax, bg_rel_dmax); do not apply the old v4 post-hoc margin override.
        base_prob >= thr
    };

    let kept_mask: Vec<bool> = if n_cands > 4 && parallel::threads() > 1 {
        parallel::run(|| {
            (0..n_cands)
                .into_par_iter()
                .map_init(dust_cnn::CnnWorkspace::new, |ws, i| score_one(i, ws))
                .collect()
        })
    } else {
        let mut ws = dust_cnn::CnnWorkspace::new();
        (0..n_cands).map(|i| score_one(i, &mut ws)).collect()
    };

    let kept_indices: Vec<usize> = kept_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i))
        .collect();
    if kept_indices.is_empty() {
        apply_tiny_pinpoints_s1(
            rgb_slice,
            channels,
            height,
            width,
            stride,
            sh,
            sw,
            inset,
            &bg,
            &bg_std17,
            &bg_std49,
            &occupied_s2,
            Some(&dens_s1),
            Some(&s1_ex),
            out_slice,
        );
        return 0;
    }

    // 7. Refine each ML-kept candidate at [1, coarse_stride] tightly around its core mask.
    let radius = (stride as f32 * 1.5).max(2.0);
    let r_ceil = radius.ceil() as isize;
    let r2 = radius * radius;
    let coarse_stride = ((long_edge as f32) / DETECT_LONG_EDGE)
        .round()
        .max(1.0) as usize;
    let strides = refine_strides(coarse_stride);

    let refine_cand = |&cand_idx: &usize| -> Vec<usize> {
        let c = &raw_cands[cand_idx];
        if c.is_pinpoint && !c.full_pixels.is_empty() {
            let (mut min_fx, mut max_fx, mut min_fy, mut max_fy) = (width, 0usize, height, 0usize);
            for &p in &c.full_pixels {
                let py_f = p / width;
                let px_f = p - py_f * width;
                min_fx = min_fx.min(px_f);
                max_fx = max_fx.max(px_f);
                min_fy = min_fy.min(py_f);
                max_fy = max_fy.max(py_f);
            }
            let bx0 = min_fx.saturating_sub(2);
            let by0 = min_fy.saturating_sub(2);
            let bx1 = (max_fx + 2).min(width - 1);
            let by1 = (max_fy + 2).min(height - 1);
            let mut box_pixels = Vec::with_capacity((by1 - by0 + 1) * (bx1 - bx0 + 1));
            for y in by0..=by1 {
                for x in bx0..=bx1 {
                    box_pixels.push(y * width + x);
                }
            }
            let comp = Component {
                min_x: bx0,
                min_y: by0,
                max_x: bx1,
                max_y: by1,
                pixels: box_pixels,
            };
            let mut out = refine_component_at_stride(
                rgb_slice,
                height,
                width,
                channels,
                &comp,
                1,
                1.0,
                AUTO_REFINE_SEED_BAR,
                AUTO_REFINE_GROW_FLOOR,
                false,
            );
            out.extend_from_slice(&c.full_pixels);
            return out;
        }
        let bx0 = (c.bx * stride).saturating_sub(r_ceil.max(0) as usize);
        let by0 = (c.by * stride).saturating_sub(r_ceil.max(0) as usize);
        let bx1 = (((c.bx + c.bw - 1) * stride + stride).min(width) + r_ceil.max(0) as usize)
            .min(width - 1);
        let by1 = (((c.by + c.bh - 1) * stride + stride).min(height) + r_ceil.max(0) as usize)
            .min(height - 1);
        let bw = bx1 - bx0 + 1;
        let bh = by1 - by0 + 1;
        let mut stamped = vec![0u8; bw * bh];
        for &cell in &c.cells {
            let cy_s = cell / sw;
            let cx_s = cell - cy_s * sw;
            let fx = (cx_s * stride) as f32 + stride as f32 * 0.5;
            let fy = (cy_s * stride) as f32 + stride as f32 * 0.5;
            let x0 = ((fx - radius).floor() as isize).max(bx0 as isize) as usize;
            let x1 = ((fx + radius).ceil() as isize).min(bx1 as isize) as usize;
            let y0 = ((fy - radius).floor() as isize).max(by0 as isize) as usize;
            let y1 = ((fy + radius).ceil() as isize).min(by1 as isize) as usize;
            for y in y0..=y1 {
                let dy = y as f32 - fy;
                let dy2 = dy * dy;
                let row = (y - by0) * bw;
                for x in x0..=x1 {
                    let dx = x as f32 - fx;
                    if dx * dx + dy2 <= r2 {
                        stamped[row + (x - bx0)] = 1;
                    }
                }
            }
        }
        let mut pixels = Vec::new();
        let (mut pmin_x, mut pmin_y, mut pmax_x, mut pmax_y) = (width, height, 0usize, 0usize);
        for ly in 0..bh {
            let y = by0 + ly;
            let row = ly * bw;
            for lx in 0..bw {
                if stamped[row + lx] != 0 {
                    let x = bx0 + lx;
                    pmin_x = pmin_x.min(x);
                    pmax_x = pmax_x.max(x);
                    pmin_y = pmin_y.min(y);
                    pmax_y = pmax_y.max(y);
                    pixels.push(y * width + x);
                }
            }
        }
        if pixels.is_empty() {
            return Vec::new();
        }
        let comp = Component {
            min_x: pmin_x,
            min_y: pmin_y,
            max_x: pmax_x,
            max_y: pmax_y,
            pixels,
        };
        let mut combined = Vec::new();
        for &s in &strides {
            combined.extend(refine_component_at_stride(
                rgb_slice,
                height,
                width,
                channels,
                &comp,
                s,
                1.0,
                AUTO_REFINE_SEED_BAR,
                AUTO_REFINE_GROW_FLOOR,
                false,
            ));
        }
        combined
    };

    let hits: Vec<Vec<usize>> = if kept_indices.len() > 1 && parallel::threads() > 1 {
        parallel::run(|| kept_indices.par_iter().map(refine_cand).collect())
    } else {
        kept_indices.iter().map(refine_cand).collect()
    };

    for comp_hits in hits {
        for idx in comp_hits {
            out_slice[idx] = 1;
        }
    }
    apply_tiny_pinpoints_s1(
        rgb_slice,
        channels,
        height,
        width,
        stride,
        sh,
        sw,
        inset,
        &bg,
        &bg_std17,
        &bg_std49,
        &occupied_s2,
        Some(&dens_s1),
        Some(&s1_ex),
        out_slice,
    );
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_detect_optical_dust_ml(
    rgb: *const u16,
    height: usize,
    width: usize,
    channels: usize,
    out_mask: *mut u8,
) -> i32 {
    detect_optical_dust_ml_impl(rgb, height, width, channels, 0.0, out_mask)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_detect_optical_dust_ml_with_dmax(
    rgb: *const u16,
    height: usize,
    width: usize,
    channels: usize,
    dmax_ceiling: f32,
    out_mask: *mut u8,
) -> i32 {
    detect_optical_dust_ml_impl(rgb, height, width, channels, dmax_ceiling, out_mask)
}

/// Apply `iterations` rounds of 3x3 cross dilation to `mask` (`height * width`),
/// writing `0`/`1` bytes to `out_mask`. Uses the exact skirt footprint of
/// `nkcolor_heal_optical` so mask overlays and full-resolution preview healing
/// stay in lockstep.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_dilate_mask_cross(
    mask: *const u8,
    out_mask: *mut u8,
    height: usize,
    width: usize,
    iterations: usize,
) -> i32 {
    if mask.is_null() || out_mask.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width == 0 {
        return INVALID_ARGUMENT;
    }
    let total = height * width;
    let mask_slice = unsafe { std::slice::from_raw_parts(mask, total) };
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out_mask, total) };
    out_slice.fill(0);

    let (mut min_y, mut max_y) = (height, 0usize);
    let (mut min_x, mut max_x) = (width, 0usize);
    let mut any = false;
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            if mask_slice[row + x] != 0 {
                any = true;
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                min_x = min_x.min(x);
                max_x = max_x.max(x);
            }
        }
    }
    if !any {
        return 0;
    }
    if iterations == 0 {
        for y in min_y..=max_y {
            let row = y * width;
            for x in min_x..=max_x {
                if mask_slice[row + x] != 0 {
                    out_slice[row + x] = 1;
                }
            }
        }
        return 0;
    }

    let my0 = min_y.saturating_sub(iterations);
    let my1 = (max_y + iterations + 1).min(height);
    let mx0 = min_x.saturating_sub(iterations);
    let mx1 = (max_x + iterations + 1).min(width);
    let mh = my1 - my0;
    let mw = mx1 - mx0;

    let mut cur = vec![0u8; mh * mw];
    for ly in 0..mh {
        let src_row = (my0 + ly) * width + mx0;
        let dst_row = ly * mw;
        for lx in 0..mw {
            if mask_slice[src_row + lx] != 0 {
                cur[dst_row + lx] = 1;
            }
        }
    }
    let mut nxt = vec![0u8; mh * mw];
    for _ in 0..iterations {
        nxt.fill(0);
        for ly in 0..mh {
            let row = ly * mw;
            for lx in 0..mw {
                let mut hit = cur[row + lx] != 0;
                if !hit && ly > 0 {
                    hit = cur[(ly - 1) * mw + lx] != 0;
                }
                if !hit && ly + 1 < mh {
                    hit = cur[(ly + 1) * mw + lx] != 0;
                }
                if !hit && lx > 0 {
                    hit = cur[row + lx - 1] != 0;
                }
                if !hit && lx + 1 < mw {
                    hit = cur[row + lx + 1] != 0;
                }
                if hit {
                    nxt[row + lx] = 1;
                }
            }
        }
        std::mem::swap(&mut cur, &mut nxt);
    }
    for ly in 0..mh {
        let src_row = ly * mw;
        let dst_row = (my0 + ly) * width + mx0;
        for lx in 0..mw {
            if cur[src_row + lx] != 0 {
                out_slice[dst_row + lx] = 1;
            }
        }
    }
    0
}

/// Project a full-resolution healed ROI `(healed_roi - orig_roi)` into a
/// downsampled `preview` image in place using exact area-box weighting.
///
/// Only preview pixels whose full-resolution footprint overlaps nonzero
/// `healed_roi != orig_roi` changes are modified, preventing seams at ROI
/// borders and keeping preview healing identical to full-resolution healing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_apply_healed_roi_to_preview(
    orig_roi: *const u16,
    healed_roi: *const u16,
    roi_y0: usize,
    roi_x0: usize,
    roi_h: usize,
    roi_w: usize,
    roi_channels: usize,
    full_h: usize,
    full_w: usize,
    preview: *mut u16,
    prev_h: usize,
    prev_w: usize,
    prev_channels: usize,
) -> i32 {
    if orig_roi.is_null() || healed_roi.is_null() || preview.is_null() {
        return INVALID_POINTER;
    }
    if roi_h == 0
        || roi_w == 0
        || full_h == 0
        || full_w == 0
        || prev_h == 0
        || prev_w == 0
        || roi_channels < 3
        || prev_channels < 3
        || roi_y0 + roi_h > full_h
        || roi_x0 + roi_w > full_w
    {
        return INVALID_ARGUMENT;
    }

    let orig = unsafe { std::slice::from_raw_parts(orig_roi, roi_h * roi_w * roi_channels) };
    let healed = unsafe { std::slice::from_raw_parts(healed_roi, roi_h * roi_w * roi_channels) };
    let prev = unsafe { std::slice::from_raw_parts_mut(preview, prev_h * prev_w * prev_channels) };

    // Fast path: find the tight bounding box of pixels that actually changed.
    let (mut min_ly, mut max_ly) = (roi_h, 0usize);
    let (mut min_lx, mut max_lx) = (roi_w, 0usize);
    let mut any_changed = false;
    for ly in 0..roi_h {
        let row = ly * roi_w * roi_channels;
        for lx in 0..roi_w {
            let p = row + lx * roi_channels;
            if orig[p] != healed[p]
                || orig[p + 1] != healed[p + 1]
                || orig[p + 2] != healed[p + 2]
            {
                any_changed = true;
                min_ly = min_ly.min(ly);
                max_ly = max_ly.max(ly);
                min_lx = min_lx.min(lx);
                max_lx = max_lx.max(lx);
            }
        }
    }
    if !any_changed {
        return 0;
    }

    let sy = full_h as f64 / prev_h as f64;
    let sx = full_w as f64 / prev_w as f64;
    let cell_area = sy * sx;
    let cy0 = roi_y0 + min_ly;
    let cy1 = roi_y0 + max_ly + 1;
    let cx0 = roi_x0 + min_lx;
    let cx1 = roi_x0 + max_lx + 1;

    let py0 = ((cy0 as f64 / sy).floor().max(0.0) as usize).min(prev_h - 1);
    let py1 = ((cy1 as f64 / sy).ceil() as usize).min(prev_h);
    let px0 = ((cx0 as f64 / sx).floor().max(0.0) as usize).min(prev_w - 1);
    let px1 = ((cx1 as f64 / sx).ceil() as usize).min(prev_w);

    for py in py0..py1 {
        let fy_lo = py as f64 * sy;
        let fy_hi = (py + 1) as f64 * sy;
        let iy0 = (fy_lo.floor() as usize).max(cy0);
        let iy1 = (fy_hi.ceil() as usize).min(cy1);
        if iy0 >= iy1 {
            continue;
        }
        for px in px0..px1 {
            let fx_lo = px as f64 * sx;
            let fx_hi = (px + 1) as f64 * sx;
            let ix0 = (fx_lo.floor() as usize).max(cx0);
            let ix1 = (fx_hi.ceil() as usize).min(cx1);
            if ix0 >= ix1 {
                continue;
            }
            let (mut dr, mut dg, mut db) = (0.0f64, 0.0f64, 0.0f64);
            let mut touched = false;
            for fy in iy0..iy1 {
                let wy = (fy_hi.min((fy + 1) as f64) - fy_lo.max(fy as f64)).max(0.0);
                if wy <= 0.0 {
                    continue;
                }
                let row = (fy - roi_y0) * roi_w * roi_channels;
                for fx in ix0..ix1 {
                    let p = row + (fx - roi_x0) * roi_channels;
                    let o0 = orig[p];
                    let o1 = orig[p + 1];
                    let o2 = orig[p + 2];
                    let h0 = healed[p];
                    let h1 = healed[p + 1];
                    let h2 = healed[p + 2];
                    if o0 == h0 && o1 == h1 && o2 == h2 {
                        continue;
                    }
                    let wx = (fx_hi.min((fx + 1) as f64) - fx_lo.max(fx as f64)).max(0.0);
                    let w = wy * wx;
                    if w <= 0.0 {
                        continue;
                    }
                    touched = true;
                    dr += w * (h0 as f64 - o0 as f64);
                    dg += w * (h1 as f64 - o1 as f64);
                    db += w * (h2 as f64 - o2 as f64);
                }
            }
            if !touched {
                continue;
            }
            let dp = (py * prev_w + px) * prev_channels;
            prev[dp] = (prev[dp] as f64 + dr / cell_area)
                .round()
                .clamp(0.0, 65535.0) as u16;
            prev[dp + 1] = (prev[dp + 1] as f64 + dg / cell_area)
                .round()
                .clamp(0.0, 65535.0) as u16;
            prev[dp + 2] = (prev[dp + 2] as f64 + db / cell_area)
                .round()
                .clamp(0.0, 65535.0) as u16;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_heal_optical_fills_hole_and_leaves_outside_untouched() {
        let h = 48usize;
        let w = 48usize;
        let mut img = vec![30_000u16; h * w * 3];
        let mut mask = vec![0u8; h * w];
        for y in 20..24 {
            for x in 20..24 {
                mask[y * w + x] = 1;
                let p = (y * w + x) * 3;
                img[p] = 60_000;
                img[p + 1] = 60_000;
                img[p + 2] = 60_000;
            }
        }
        let status = unsafe { nkcolor_heal_optical(img.as_mut_ptr(), mask.as_ptr(), h, w, 3) };
        assert_eq!(status, 0);
        // Outside dilated skirt (distance > 2) is untouched.
        assert_eq!(img[0], 30_000);
        // Center of hole is healed close to surrounding 30_000.
        let center = img[(22 * w + 22) * 3];
        assert!(
            (center as i32 - 30_000).abs() < 2000,
            "expected healed center near 30000, got {center}"
        );
    }

    #[test]
    fn rust_nearest_clean_shift_finds_closest_valid_offset() {
        let h = 32usize;
        let w = 32usize;
        let mut clean = vec![1u8; h * w];
        let mut hole = vec![0u8; h * w];
        for y in 12..16 {
            for x in 12..16 {
                hole[y * w + x] = 1;
                clean[y * w + x] = 0;
            }
        }
        let (mut dy, mut dx) = (0i32, 0i32);
        let status = unsafe {
            nkcolor_nearest_clean_shift(clean.as_ptr(), hole.as_ptr(), h, w, 60, &mut dy, &mut dx)
        };
        assert_eq!(status, 0);
        assert_eq!(dy.abs().max(dx.abs()), 4);
    }

    #[test]
    fn rust_detect_optical_dust_catches_hair_and_skips_tiny_speck() {
        let w = 240usize;
        let h = 240usize;
        let mut img = vec![42_000u16; w * h * 3];
        // Mild deterministic film grain.
        let mut state: u32 = 1234567;
        for px in img.chunks_exact_mut(3) {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = ((state >> 24) as i32) - 128;
            let v = (42_000 + n * 6).clamp(1000, 65000) as u16;
            px[0] = v;
            px[1] = v;
            px[2] = v;
        }
        // Plant a 40-px dark hair (dense on negative = bright white hair on print).
        for k in 0..40usize {
            let y = 100 + k;
            let x = 100 + k / 2;
            for dy in 0..2 {
                let p = ((y + dy) * w + x) * 3;
                img[p] = 10_000;
                img[p + 1] = 10_000;
                img[p + 2] = 10_000;
            }
        }
        // Plant a tiny 1x2 speck that should be skipped.
        for dy in 0..2 {
            let p = ((50 + dy) * w + 50) * 3;
            img[p] = 12_000;
            img[p + 1] = 12_000;
            img[p + 2] = 12_000;
        }
        let mut mask = vec![0u8; w * h];
        let status = unsafe { nkcolor_detect_optical_dust(img.as_ptr(), h, w, 3, mask.as_mut_ptr()) };
        assert_eq!(status, 0);
        let hair_hits: usize = (100..142)
            .map(|y| (98..124).filter(|&x| mask[y * w + x] != 0).count())
            .sum();
        let speck_hits: usize = (48..54)
            .map(|y| (48..54).filter(|&x| mask[y * w + x] != 0).count())
            .sum();
        assert!(hair_hits >= 20, "expected >= 20 hair hits, got {hair_hits}");
        assert_eq!(speck_hits, 0, "tiny 1x2 speck should be filtered out");
    }

    #[test]
    fn rust_refine_dust_mask_with_stride_matches_full_long_edge() {
        let h = 240usize;
        let w = 240usize;
        let mut img = vec![42_000u16; w * h * 3];
        // Plant a dark hair whose width triggers multi-scale coarse_stride=2 growth when full_long_edge=4000.
        for y in 118..122usize {
            for x in 100..136usize {
                let p = (y * w + x) * 3;
                img[p] = 15_000;
                img[p + 1] = 15_000;
                img[p + 2] = 15_000;
            }
        }
        let mut painted = vec![0u8; w * h];
        for y in 116..124usize {
            for x in 112..124usize {
                painted[y * w + x] = 1;
            }
        }
        let mut out_local = vec![0u8; w * h];
        let mut out_scaled = vec![0u8; w * h];
        let st1 = unsafe {
            nkcolor_refine_dust_mask(
                img.as_ptr(),
                painted.as_ptr(),
                out_local.as_mut_ptr(),
                h,
                w,
                3,
                1.0,
                2.6,
                1.15,
            )
        };
        let st2 = unsafe {
            nkcolor_refine_dust_mask_with_stride(
                img.as_ptr(),
                painted.as_ptr(),
                out_scaled.as_mut_ptr(),
                h,
                w,
                3,
                1.0,
                2.6,
                1.15,
                4000,
            )
        };
        assert_eq!(st1, 0);
        assert_eq!(st2, 0);
        let hits_local: usize = out_local.iter().filter(|&&v| v != 0).count();
        let hits_scaled: usize = out_scaled.iter().filter(|&&v| v != 0).count();
        assert!(hits_scaled >= hits_local && hits_scaled > 0);
        // Simulate an actual 4000x4000 image vs an isolated ROI crop? Compare directly on 4000x300 strip.
        let fh = 300usize;
        let fw = 4000usize;
        let mut full_img = vec![42_000u16; fh * fw * 3];
        let mut full_painted = vec![0u8; fh * fw];
        for y in 148..152usize {
            for x in 1980..2020usize {
                let p = (y * fw + x) * 3;
                full_img[p] = 15_000;
                full_img[p + 1] = 15_000;
                full_img[p + 2] = 15_000;
            }
        }
        for y in 146..154usize {
            for x in 1994..2006usize {
                full_painted[y * fw + x] = 1;
            }
        }
        let mut full_out = vec![0u8; fh * fw];
        let st_full = unsafe {
            nkcolor_refine_dust_mask(
                full_img.as_ptr(),
                full_painted.as_ptr(),
                full_out.as_mut_ptr(),
                fh,
                fw,
                3,
                1.0,
                2.6,
                1.15,
            )
        };
        assert_eq!(st_full, 0);
        let rx0 = 1900usize;
        let rx1 = 2100usize;
        let rw = rx1 - rx0;
        let mut roi_img = vec![0u16; fh * rw * 3];
        let mut roi_painted = vec![0u8; fh * rw];
        for y in 0..fh {
            roi_img[y * rw * 3..(y + 1) * rw * 3]
                .copy_from_slice(&full_img[(y * fw + rx0) * 3..(y * fw + rx1) * 3]);
            roi_painted[y * rw..(y + 1) * rw]
                .copy_from_slice(&full_painted[y * fw + rx0..y * fw + rx1]);
        }
        let mut roi_out = vec![0u8; fh * rw];
        let st_roi = unsafe {
            nkcolor_refine_dust_mask_with_stride(
                roi_img.as_ptr(),
                roi_painted.as_ptr(),
                roi_out.as_mut_ptr(),
                fh,
                rw,
                3,
                1.0,
                2.6,
                1.15,
                fw,
            )
        };
        assert_eq!(st_roi, 0);
        for y in 0..fh {
            assert_eq!(
                &roi_out[y * rw..(y + 1) * rw],
                &full_out[y * fw + rx0..y * fw + rx1],
                "row {y} mismatch between full frame and ROI with full_long_edge"
            );
        }
    }

    #[test]
    fn rust_dilate_mask_cross_matches_manhattan_radius_two() {
        let h = 15usize;
        let w = 15usize;
        let mut mask = vec![0u8; h * w];
        mask[7 * w + 7] = 1;
        let mut out = vec![0u8; h * w];
        let st = unsafe { nkcolor_dilate_mask_cross(mask.as_ptr(), out.as_mut_ptr(), h, w, 2) };
        assert_eq!(st, 0);
        for y in 0..h {
            for x in 0..w {
                let d = y.abs_diff(7) + x.abs_diff(7);
                assert_eq!(out[y * w + x], if d <= 2 { 1 } else { 0 }, "at ({x},{y})");
            }
        }
    }

    #[test]
    fn rust_apply_healed_roi_to_preview_updates_only_overlapping_cells() {
        let full_h = 40usize;
        let full_w = 40usize;
        let prev_h = 8usize;
        let prev_w = 8usize;
        // 5x5 full-res pixels per preview pixel.
        let mut preview = vec![20_000u16; prev_h * prev_w * 3];
        let orig_roi = vec![20_000u16; 20 * 20 * 3];
        let mut healed_roi = orig_roi.clone();
        // Change exactly one 5x5 cell at full coords [15..20, 15..20] -> preview cell (3, 3)
        // inside ROI starting at (10, 10).
        for ly in 5..10 {
            for lx in 5..10 {
                let p = (ly * 20 + lx) * 3;
                healed_roi[p] = 30_000;
                healed_roi[p + 1] = 25_000;
                healed_roi[p + 2] = 10_000;
            }
        }
        let st = unsafe {
            nkcolor_apply_healed_roi_to_preview(
                orig_roi.as_ptr(),
                healed_roi.as_ptr(),
                10,
                10,
                20,
                20,
                3,
                full_h,
                full_w,
                preview.as_mut_ptr(),
                prev_h,
                prev_w,
                3,
            )
        };
        assert_eq!(st, 0);
        for py in 0..prev_h {
            for px in 0..prev_w {
                let p = (py * prev_w + px) * 3;
                if py == 3 && px == 3 {
                    assert_eq!(&preview[p..p + 3], &[30_000, 25_000, 10_000]);
                } else {
                    assert_eq!(&preview[p..p + 3], &[20_000, 20_000, 20_000], "cell ({px},{py}) touched");
                }
            }
        }
    }

    #[test]
    fn rust_detect_optical_dust_ml_runs_cleanly_on_synthetic_hair() {
        let h = 240usize;
        let w = 240usize;
        let mut rgb = vec![42_000u16; h * w * 3];
        // Stamp a dark diagonal hair in the flat center
        for k in 80..160 {
            for d in -1isize..=1 {
                let y = (k as isize + d).clamp(0, h as isize - 1) as usize;
                let p = (y * w + k) * 3;
                rgb[p] = 12_000;
                rgb[p + 1] = 12_000;
                rgb[p + 2] = 12_000;
            }
        }
        let mut out = vec![0u8; h * w];
        let st = unsafe { nkcolor_detect_optical_dust_ml(rgb.as_ptr(), h, w, 3, out.as_mut_ptr()) };
        assert_eq!(st, 0);
        let hits: usize = out.iter().filter(|&&v| v != 0).count();
        assert!(hits > 10, "expected synthetic hair detections, got {hits}");
        assert_eq!(out[12 * w + 12], 0, "clean border pixel should not be flagged");
    }

    #[test]
    fn rust_refine_dust_mask_keeps_thin_hair_narrow_at_coarse_stride() {
        let h = 120usize;
        let w = 120usize;
        let mut rgb = vec![42_000u16; h * w * 3];
        // Horizontal 3-px hair across cols 30..90
        for x in 30..90 {
            for y in 59..=61 {
                let p = (y * w + x) * 3;
                rgb[p] = 16_000;
                rgb[p + 1] = 16_000;
                rgb[p + 2] = 16_000;
            }
        }
        let mut painted = vec![0u8; h * w];
        for y in 45..=75 {
            for x in 25..=95 {
                painted[y * w + x] = 1;
            }
        }
        let mut out = vec![0u8; h * w];
        let st = unsafe {
            nkcolor_refine_dust_mask_with_stride(
                rgb.as_ptr(),
                painted.as_ptr(),
                out.as_mut_ptr(),
                h,
                w,
                3,
                1.0,
                PAINT_SEED_BAR,
                PAINT_GROW_FLOOR,
                8964,
            )
        };
        assert_eq!(st, 0);
        // Must detect the 3-px hair without bloating by +/- 4 coarse stride pixels.
        assert_eq!(out[60 * w + 60], 1);
        assert_eq!(out[55 * w + 60], 0, "unexpected coarse-stride bloat above thin hair");
        assert_eq!(out[65 * w + 60], 0, "unexpected coarse-stride bloat below thin hair");
    }

    #[test]
    fn rust_detect_optical_dust_ml_skips_low_contrast_deep_shadow_bump() {
        let h = 180usize;
        let w = 180usize;
        // Deep positive shadow background: mean = 0.65 -> dens = -log10(0.65) = 0.187 < 0.35
        let bg_code = (0.65f32 * 65535.0).round() as u16;
        let mut rgb = vec![bg_code; h * w * 3];
        // Weak bump with peak_ex ~ 0.12 (below ~0.22 shadow gate at bg=0.187)
        let bump_code = (0.49f32 * 65535.0).round() as u16;
        for y in 86..92 {
            for x in 86..92 {
                let p = (y * w + x) * 3;
                rgb[p] = bump_code;
                rgb[p + 1] = bump_code;
                rgb[p + 2] = bump_code;
            }
        }
        let mut out = vec![0u8; h * w];
        let st = unsafe { nkcolor_detect_optical_dust_ml(rgb.as_ptr(), h, w, 3, out.as_mut_ptr()) };
        assert_eq!(st, 0);
        assert_eq!(
            out.iter().filter(|&&v| v != 0).count(),
            0,
            "low-contrast deep-shadow bump should be ignored"
        );
    }

    #[test]
    fn rust_detect_optical_dust_with_dmax_catches_super_dmax_in_texture() {
        let h = 220usize;
        let w = 220usize;
        // Checkerboard-like busy texture around density ~0.40..0.75 (codes ~11600..26000)
        // so normal texture stays well below dmax_ceiling=0.90.
        let mut rgb = vec![0u16; h * w * 3];
        for y in 0..h {
            for x in 0..w {
                let wave = (((x as f32 * 0.45).sin() + (y as f32 * 0.37).cos()) * 0.5)
                    .clamp(-1.0, 1.0);
                let v = (18_000.0 + wave * 6_500.0).round() as u16;
                let p = (y * w + x) * 3;
                rgb[p] = v;
                rgb[p + 1] = v;
                rgb[p + 2] = v;
            }
        }
        // Plant a compact opaque dust speck (code 600 -> dens ~2.04, well above dmax_ceiling + 0.15 = 1.05).
        for y in 108..112 {
            for x in 108..112 {
                let p = (y * w + x) * 3;
                rgb[p] = 600;
                rgb[p + 1] = 600;
                rgb[p + 2] = 600;
            }
        }
        let mut out_no_dmax = vec![0u8; h * w];
        let mut out_with_dmax = vec![0u8; h * w];
        let st1 = unsafe {
            nkcolor_detect_optical_dust(rgb.as_ptr(), h, w, 3, out_no_dmax.as_mut_ptr())
        };
        let st2 = unsafe {
            nkcolor_detect_optical_dust_with_dmax(
                rgb.as_ptr(),
                h,
                w,
                3,
                0.90,
                out_with_dmax.as_mut_ptr(),
            )
        };
        assert_eq!(st1, 0);
        assert_eq!(st2, 0);
        let speck_hits: usize = (106..114)
            .map(|y| (106..114).filter(|&x| out_with_dmax[y * w + x] != 0).count())
            .sum();
        assert!(speck_hits >= 4, "expected super-Dmax speck hit, got {speck_hits}");
        // Distant texture away from the speck must stay clean.
        let corner_hits: usize = (20..60)
            .map(|y| (20..60).filter(|&x| out_with_dmax[y * w + x] != 0).count())
            .sum();
        assert_eq!(corner_hits, 0, "sub-Dmax texture ridge should stay clean");
    }

    #[test]
    fn rust_detect_optical_dust_catches_tiny_1px_speck_in_flat_midgrey() {
        let h = 160usize;
        let w = 160usize;
        // Flat mid-grey negative (code 12000 -> dens ~0.737 >= bg_lo 0.30).
        let bg_code = 12_000u16;
        let mut rgb = vec![bg_code; h * w * 3];
        // Tiny 1-px opaque speck (code 3000 -> dens ~1.34, excess ~0.60, z1 >> 7.5).
        let p = (80 * w + 80) * 3;
        rgb[p] = 3_000;
        rgb[p + 1] = 3_000;
        rgb[p + 2] = 3_000;

        let mut out_h = vec![0u8; h * w];
        let mut out_m = vec![0u8; h * w];
        let st1 = unsafe { nkcolor_detect_optical_dust(rgb.as_ptr(), h, w, 3, out_h.as_mut_ptr()) };
        let st2 = unsafe { nkcolor_detect_optical_dust_ml(rgb.as_ptr(), h, w, 3, out_m.as_mut_ptr()) };
        assert_eq!(st1, 0);
        assert_eq!(st2, 0);
        assert_eq!(out_h[80 * w + 80], 1, "heuristic fine pass must catch 1-px speck");
        assert_eq!(out_m[80 * w + 80], 1, "ML fine pass must catch 1-px speck");
        assert_eq!(out_h.iter().filter(|&&v| v != 0).count(), 1);
        assert_eq!(out_m.iter().filter(|&&v| v != 0).count(), 1);
    }
}
