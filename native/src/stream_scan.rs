//! Phase 1 + Phase 2 streaming scan-time pipeline.
//!
//! Designed to run on a dedicated background worker thread while `nkscan`
//! reads SCSI chunks from the scanner (so scanning dead time does the work):
//!
//! - **Phase 1**:
//!   - Stream raw interleaved `u16` RGB/RGBI strips straight to the destination
//!     packed TIFF file (with trailing IFD written in < 3 ms at `finish()`).
//!   - Compute running SHA-256 on the fly (zero post-scan re-read).
//!   - Incrementally build `display` (~600 px) and `editor` (~2000 px)
//!     area-downsampled `u16` RGB pyramids strip-by-strip.
//!   - Accumulate 3x 65,536-bin histograms for a free (< 0.5 ms) `film_base`
//!     reading at `finish()`.
//! - **Phase 2**:
//!   - Strip-based optical dust auto-detection (`stride = 2` + 4-angle 7-px
//!     oriented line filter + hairlike/big-dust shape filter) with a 48-row
//!     rolling overlap halo so hairs crossing strip borders are never clipped.
//!   - Strip-based IR dust defect detection on 4-channel RGBI streams with a
//!     48-row rolling overlap halo.

use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::formats::error::{Error, Result};
use crate::formats::{fileio, tiff};

pub const STREAM_DATA_OFFSET: u64 = 16;
const HALO_ROWS: usize = 48;
const AUTO_SEED_BAR: f32 = 3.6;
const AUTO_GROW_FLOOR: f32 = 1.3;
const AUTO_TEXTURE_FLOOR: f32 = 0.14;
const AUTO_TEXTURE_GAIN: f32 = 35.0;
const BASE_UNSATURATED_LIMIT: usize = 64_880; // 0.99 * 65535

#[derive(Clone, Debug)]
pub struct StreamConfig {
    pub width: usize,
    pub expected_height: usize,
    pub channels: usize, // 3 (RGB) or 4 (RGBI)
    pub display_long_edge: usize,
    pub editor_long_edge: usize,
    pub destination: Option<PathBuf>,
    pub scan_dpi: Option<(u32, u32)>,
    pub optical_dust: bool,
    pub ir_detect: bool,
}

#[derive(Clone, Debug)]
pub struct StreamFilmBase {
    pub value: [f64; 3],
    pub clipped: bool,
    pub sample_count: u64,
}

#[derive(Clone, Debug)]
pub struct StreamDustStroke {
    pub points: Vec<[f64; 2]>,
    pub size: f64,
}

#[derive(Clone, Debug)]
pub struct StreamResult {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub pixel_sha256: String,
    pub display_width: usize,
    pub display_height: usize,
    pub display_rgb: Vec<u16>,
    pub editor_width: usize,
    pub editor_height: usize,
    pub editor_rgb: Vec<u16>,
    pub film_base: StreamFilmBase,
    pub optical_strokes: Vec<StreamDustStroke>,
    pub ir_defect_pixels: u64,
}

struct PyramidAccumulator {
    src_w: usize,
    src_h_expected: usize,
    dst_w: usize,
    dst_h: usize,
    sums: Vec<f64>,
    weights: Vec<f64>,
}

impl PyramidAccumulator {
    fn new(src_w: usize, src_h: usize, long_edge: usize) -> Self {
        let max_dim = src_w.max(src_h).max(1);
        let (dst_w, dst_h) = if max_dim <= long_edge || long_edge == 0 {
            (src_w.max(1), src_h.max(1))
        } else {
            let scale = long_edge as f64 / max_dim as f64;
            (
                ((src_w as f64 * scale).round() as usize).max(1),
                ((src_h as f64 * scale).round() as usize).max(1),
            )
        };
        Self {
            src_w,
            src_h_expected: src_h.max(1),
            dst_w,
            dst_h,
            sums: vec![0.0f64; dst_w * dst_h * 3],
            weights: vec![0.0f64; dst_w * dst_h],
        }
    }

    fn push_rows(&mut self, rows: &[u16], channels: usize, start_y: usize, strip_h: usize) {
        let scale_y = self.dst_h as f64 / self.src_h_expected as f64;
        let scale_x = self.dst_w as f64 / self.src_w.max(1) as f64;
        for dy in 0..strip_h {
            let sy = start_y + dy;
            let ty = ((sy as f64 * scale_y) as usize).min(self.dst_h - 1);
            let row = &rows[dy * self.src_w * channels..(dy + 1) * self.src_w * channels];
            let dst_row = ty * self.dst_w;
            for sx in 0..self.src_w {
                let tx = ((sx as f64 * scale_x) as usize).min(self.dst_w - 1);
                let idx = dst_row + tx;
                let p = sx * channels;
                self.sums[idx * 3] += row[p] as f64;
                self.sums[idx * 3 + 1] += row[p + 1] as f64;
                self.sums[idx * 3 + 2] += row[p + 2] as f64;
                self.weights[idx] += 1.0;
            }
        }
    }

    fn finalize(self, actual_h: usize) -> (usize, usize, Vec<u16>) {
        // Trim unused trailing rows if the pass finished short.
        let used_h = if actual_h < self.src_h_expected {
            let scale_y = self.dst_h as f64 / self.src_h_expected as f64;
            (((actual_h as f64 * scale_y).ceil() as usize).max(1)).min(self.dst_h)
        } else {
            self.dst_h
        };
        let mut out = vec![0u16; self.dst_w * used_h * 3];
        for i in 0..(self.dst_w * used_h) {
            let w = self.weights[i];
            if w > 0.0 {
                let inv = 1.0 / w;
                out[i * 3] = (self.sums[i * 3] * inv).round().clamp(0.0, 65535.0) as u16;
                out[i * 3 + 1] = (self.sums[i * 3 + 1] * inv).round().clamp(0.0, 65535.0) as u16;
                out[i * 3 + 2] = (self.sums[i * 3 + 2] * inv).round().clamp(0.0, 65535.0) as u16;
            }
        }
        (self.dst_w, used_h, out)
    }
}

#[inline]
fn median_in_place(slice: &mut [f32]) -> f32 {
    let mid = slice.len() / 2;
    let (_, med, _) = slice.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    *med
}

/// Rolling-halo optical dust auto-detector for incoming scan strips.
struct OpticalStripDetector {
    width: usize,
    expected_height: usize,
    stride: usize,
    buf: Vec<f32>,         // buffered density rows (row-major, width floats/row)
    buf_start_y: usize,    // global Y of buf row 0
    processed_y: usize,    // global Y up to which interior rows have been scanned
    strokes: Vec<StreamDustStroke>,
}

impl OpticalStripDetector {
    fn new(width: usize, expected_height: usize) -> Self {
        let long_edge = width.max(expected_height);
        let stride = ((long_edge as f32 / 2000.0).round() as usize).clamp(1, 2);
        Self {
            width,
            expected_height: expected_height.max(1),
            stride,
            buf: Vec::new(),
            buf_start_y: 0,
            processed_y: 0,
            strokes: Vec::new(),
        }
    }

    fn push_rows(&mut self, rows: &[u16], channels: usize, strip_h: usize) {
        let inv_scale = 1.0f32 / (3.0f32 * 65535.0f32);
        let prev_len = self.buf.len();
        self.buf.resize(prev_len + strip_h * self.width, 0.0);
        let dst = &mut self.buf[prev_len..];
        for y in 0..strip_h {
            let src_off = y * self.width * channels;
            let dst_off = y * self.width;
            for x in 0..self.width {
                let p = src_off + x * channels;
                let mean = (rows[p] as f32 + rows[p + 1] as f32 + rows[p + 2] as f32) * inv_scale;
                dst[dst_off + x] = -mean.clamp(1e-4, 1.0).log10();
            }
        }
        let total_y = self.buf_start_y + self.buf.len() / self.width;
        // Process rows that now have at least HALO_ROWS of lookahead below them.
        if total_y > self.processed_y + HALO_ROWS {
            let emit_end = total_y - HALO_ROWS;
            self.detect_range(self.processed_y, emit_end);
            self.processed_y = emit_end;
            // Drop rows older than HALO_ROWS above processed_y.
            let keep_from = self.processed_y.saturating_sub(HALO_ROWS);
            if keep_from > self.buf_start_y {
                let drop_rows = keep_from - self.buf_start_y;
                self.buf.drain(0..drop_rows * self.width);
                self.buf_start_y = keep_from;
            }
        }
    }

    fn flush(&mut self, actual_height: usize) {
        let total_y = self.buf_start_y + self.buf.len() / self.width;
        if total_y > self.processed_y {
            self.detect_range(self.processed_y, total_y);
            self.processed_y = total_y;
        }
        // Rescale normalized Y coordinates if pass finished short.
        if actual_height > 0 && actual_height != self.expected_height {
            let ratio = self.expected_height as f64 / actual_height as f64;
            for s in &mut self.strokes {
                for pt in &mut s.points {
                    pt[1] = (pt[1] * ratio).clamp(0.0, 1.0);
                }
            }
        }
    }

    fn detect_range(&mut self, emit_y0: usize, emit_y1: usize) {
        let buf_h = self.buf.len() / self.width;
        if buf_h < 9 || emit_y1 <= emit_y0 {
            return;
        }
        let stride = self.stride;
        let rw = self.width.div_ceil(stride).max(1);
        let rh = buf_h.div_ceil(stride).max(1);

        let mut dens = vec![0.0f32; rw * rh];
        for sy in 0..rh {
            let src_y = (sy * stride).min(buf_h - 1);
            let src_off = src_y * self.width;
            let dst_off = sy * rw;
            for sx in 0..rw {
                let src_x = (sx * stride).min(self.width - 1);
                dens[dst_off + sx] = self.buf[src_off + src_x];
            }
        }

        // Separable 9x9 grey opening.
        let r_foot: usize = 4;
        let mut tmp = vec![0.0f32; rw * rh];
        let mut eroded = vec![0.0f32; rw * rh];
        let mut opened = vec![0.0f32; rw * rh];
        for y in 0..rh {
            let row = y * rw;
            for x in 0..rw {
                let a = x.saturating_sub(r_foot);
                let b = (x + r_foot).min(rw - 1);
                let mut m = f32::INFINITY;
                for k in a..=b {
                    let v = dens[row + k];
                    if v < m { m = v; }
                }
                tmp[row + x] = m;
            }
        }
        for y in 0..rh {
            let a = y.saturating_sub(r_foot);
            let b = (y + r_foot).min(rh - 1);
            for x in 0..rw {
                let mut m = f32::INFINITY;
                for k in a..=b {
                    let v = tmp[k * rw + x];
                    if v < m { m = v; }
                }
                eroded[y * rw + x] = m;
            }
        }
        for y in 0..rh {
            let row = y * rw;
            for x in 0..rw {
                let a = x.saturating_sub(r_foot);
                let b = (x + r_foot).min(rw - 1);
                let mut m = f32::NEG_INFINITY;
                for k in a..=b {
                    let v = eroded[row + k];
                    if v > m { m = v; }
                }
                tmp[row + x] = m;
            }
        }
        for y in 0..rh {
            let a = y.saturating_sub(r_foot);
            let b = (y + r_foot).min(rh - 1);
            for x in 0..rw {
                let mut m = f32::NEG_INFINITY;
                for k in a..=b {
                    let v = tmp[k * rw + x];
                    if v > m { m = v; }
                }
                opened[y * rw + x] = m;
            }
        }

        let mut excess = vec![0.0f32; rw * rh];
        let mut win = [0.0f32; 25];
        for y in 0..rh {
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
                excess[row + x] = dens[row + x] - bg;
            }
        }

        let sy_min = (emit_y0.saturating_sub(self.buf_start_y)) / stride;
        let sy_max = ((emit_y1.saturating_sub(self.buf_start_y)).saturating_sub(1) / stride).min(rh - 1);
        let mut score = vec![0.0f32; rw * rh];
        let mut seeds: Vec<usize> = Vec::new();
        let mut mad = [0.0f32; 49];

        for sy in sy_min..=sy_max {
            for sx in 0..rw {
                let si = sy * rw + sx;
                let mut sum = 0.0f32;
                for dy in -1isize..=1 {
                    let yy = (sy as isize + dy).clamp(0, rh as isize - 1) as usize * rw;
                    for dx in -1isize..=1 {
                        let xx = (sx as isize + dx).clamp(0, rw as isize - 1) as usize;
                        sum += excess[yy + xx];
                    }
                }
                let avg = sum * (1.0f32 / 9.0f32);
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
                let sigma = (median_in_place(&mut mad[..mn]) * 1.4826).max(1e-4);
                let mut signal = avg;
                if excess[si] >= sigma {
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
                    signal = avg.max(line_max * 1.35);
                }
                let sc = signal / sigma;
                score[si] = sc;
                if sc >= AUTO_SEED_BAR {
                    let (mut s1, mut s2, mut cnt) = (0.0f32, 0.0f32, 0usize);
                    let mut tdy: isize = -16;
                    while tdy <= 16 {
                        let yy = (sy as isize + tdy).clamp(0, rh as isize - 1) as usize * rw;
                        let mut tdx: isize = -16;
                        while tdx <= 16 {
                            let xx = (sx as isize + tdx).clamp(0, rw as isize - 1) as usize;
                            let v = dens[yy + xx];
                            s1 += v;
                            s2 += v * v;
                            cnt += 1;
                            tdx += 4;
                        }
                        tdy += 4;
                    }
                    let m = s1 / cnt as f32;
                    let std = (s2 / cnt as f32 - m * m).max(0.0).sqrt();
                    let bar = AUTO_SEED_BAR
                        * (1.0 + (std - AUTO_TEXTURE_FLOOR).max(0.0) * AUTO_TEXTURE_GAIN);
                    if sc >= bar {
                        seeds.push(si);
                    }
                }
            }
        }

        if seeds.is_empty() {
            return;
        }

        // 8-connected hysteresis growth within [sy_min..=sy_max].
        let mut grown = vec![0u8; rw * rh];
        let mut gq: Vec<usize> = Vec::with_capacity(seeds.len() * 4);
        for &s in &seeds {
            if grown[s] == 0 {
                grown[s] = 1;
                gq.push(s);
            }
        }
        let mut head = 0usize;
        while head < gq.len() {
            let cur = gq[head];
            head += 1;
            let sy = cur / rw;
            let sx = cur - sy * rw;
            let y0 = sy.saturating_sub(1).max(sy_min);
            let y1 = (sy + 1).min(sy_max);
            let x0 = sx.saturating_sub(1);
            let x1 = (sx + 1).min(rw - 1);
            for ny in y0..=y1 {
                let row_off = ny * rw;
                for nx in x0..=x1 {
                    let nb = row_off + nx;
                    if grown[nb] == 0 && score[nb] >= AUTO_GROW_FLOOR {
                        grown[nb] = 1;
                        gq.push(nb);
                    }
                }
            }
        }

        // DFS trace connected components & apply hairlike / big-dust shape filter.
        let mut seen = vec![0u8; rw * rh];
        let long_edge = self.width.max(self.expected_height) as f64;
        let brush_size = ((stride as f64 * 5.0) / long_edge).max(0.0025);
        let min_big = if stride == 1 { 48 } else { 16 };
        let min_hair = if stride == 1 { 24 } else { 8 };
        let max_jump = (stride * 8) as f64;

        for sy in sy_min..=sy_max {
            for sx in 0..rw {
                let start = sy * rw + sx;
                if grown[start] == 0 || seen[start] != 0 {
                    continue;
                }
                let mut stack = vec![start];
                let mut comp = Vec::new();
                seen[start] = 1;
                let (mut min_cx, mut max_cx) = (sx, sx);
                let (mut min_cy, mut max_cy) = (sy, sy);
                while let Some(cur) = stack.pop() {
                    comp.push(cur);
                    let cy = cur / rw;
                    let cx = cur - cy * rw;
                    min_cx = min_cx.min(cx);
                    max_cx = max_cx.max(cx);
                    min_cy = min_cy.min(cy);
                    max_cy = max_cy.max(cy);
                    let y0 = cy.saturating_sub(1).max(sy_min);
                    let y1 = (cy + 1).min(sy_max);
                    let x0 = cx.saturating_sub(1);
                    let x1 = (cx + 1).min(rw - 1);
                    for ny in y0..=y1 {
                        let row_off = ny * rw;
                        for nx in x0..=x1 {
                            let nb = row_off + nx;
                            if grown[nb] != 0 && seen[nb] == 0 {
                                seen[nb] = 1;
                                stack.push(nb);
                            }
                        }
                    }
                }
                if comp.len() > 2500 {
                    continue;
                }
                let bw = max_cx - min_cx + 1;
                let bh = max_cy - min_cy + 1;
                let span_sq = (bw * bw + bh * bh) as f64;
                let is_big = comp.len() >= min_big;
                let is_hair = comp.len() >= min_hair && (span_sq / comp.len() as f64) >= 3.2;
                if !is_big && !is_hair {
                    continue;
                }
                let step = (comp.len() / 80).max(1);
                let mut seg: Vec<[f64; 2]> = Vec::new();
                let mut prev: Option<(f64, f64)> = None;
                for &c in comp.iter().step_by(step) {
                    let cy = c / rw;
                    let cx = c - cy * rw;
                    let gx = (cx * stride) as f64 + stride as f64 * 0.5;
                    let gy = (self.buf_start_y + cy * stride) as f64 + stride as f64 * 0.5;
                    if let Some((px, py)) = prev {
                        if ((gx - px).powi(2) + (gy - py).powi(2)).sqrt() > max_jump {
                            if !seg.is_empty() {
                                self.strokes.push(StreamDustStroke {
                                    points: std::mem::take(&mut seg),
                                    size: brush_size,
                                });
                            }
                        }
                    }
                    seg.push([
                        (gx / self.width as f64).clamp(0.0, 1.0),
                        (gy / self.expected_height as f64).clamp(0.0, 1.0),
                    ]);
                    prev = Some((gx, gy));
                }
                if !seg.is_empty() {
                    self.strokes.push(StreamDustStroke {
                        points: seg,
                        size: brush_size,
                    });
                }
            }
        }
    }
}

/// Rolling-halo IR dust defect counter/detector for incoming 4-channel RGBI strips.
struct IrStripDetector {
    width: usize,
    buf: Vec<f32>,
    buf_start_y: usize,
    processed_y: usize,
    defect_pixels: u64,
}

impl IrStripDetector {
    fn new(width: usize) -> Self {
        Self {
            width,
            buf: Vec::new(),
            buf_start_y: 0,
            processed_y: 0,
            defect_pixels: 0,
        }
    }

    fn push_rows(&mut self, rows: &[u16], strip_h: usize) {
        let inv = 1.0f32 / 65535.0f32;
        let prev = self.buf.len();
        self.buf.resize(prev + strip_h * self.width, 0.0);
        let dst = &mut self.buf[prev..];
        for y in 0..strip_h {
            let src_off = y * self.width * 4;
            let dst_off = y * self.width;
            for x in 0..self.width {
                let ir = (rows[src_off + x * 4 + 3] as f32 * inv).clamp(1e-4, 1.0);
                dst[dst_off + x] = -ir.log10();
            }
        }
        let total_y = self.buf_start_y + self.buf.len() / self.width;
        if total_y > self.processed_y + HALO_ROWS {
            let emit_end = total_y - HALO_ROWS;
            self.scan_range(self.processed_y, emit_end);
            self.processed_y = emit_end;
            let keep_from = self.processed_y.saturating_sub(HALO_ROWS);
            if keep_from > self.buf_start_y {
                let drop_rows = keep_from - self.buf_start_y;
                self.buf.drain(0..drop_rows * self.width);
                self.buf_start_y = keep_from;
            }
        }
    }

    fn flush(&mut self) {
        let total_y = self.buf_start_y + self.buf.len() / self.width;
        if total_y > self.processed_y {
            self.scan_range(self.processed_y, total_y);
            self.processed_y = total_y;
        }
    }

    fn scan_range(&mut self, emit_y0: usize, emit_y1: usize) {
        let buf_h = self.buf.len() / self.width;
        if buf_h < 9 || emit_y1 <= emit_y0 {
            return;
        }
        let y0 = emit_y0.saturating_sub(self.buf_start_y);
        let y1 = (emit_y1.saturating_sub(self.buf_start_y)).min(buf_h);
        let mut win = [0.0f32; 25];
        for y in y0..y1 {
            for x in 0..self.width {
                let mut n = 0usize;
                let mut dy: isize = -4;
                while dy <= 4 {
                    let yy = (y as isize + dy).clamp(0, buf_h as isize - 1) as usize * self.width;
                    let mut dx: isize = -4;
                    while dx <= 4 {
                        let xx = (x as isize + dx).clamp(0, self.width as isize - 1) as usize;
                        win[n] = self.buf[yy + xx];
                        n += 1;
                        dx += 2;
                    }
                    dy += 2;
                }
                let med = median_in_place(&mut win[..n]);
                // IR dust blocks IR light sharply (> 0.12 log10 density excess over clean film).
                if self.buf[y * self.width + x] - med > 0.12 {
                    self.defect_pixels += 1;
                }
            }
        }
    }
}

pub struct StreamingScanProcessor {
    config: StreamConfig,
    writer: Option<BufWriter<File>>,
    dest_path: Option<PathBuf>,
    digest: Sha256,
    rows_written: usize,
    display: PyramidAccumulator,
    editor: PyramidAccumulator,
    hist: [Vec<u64>; 3],
    hist_samples: u64,
    optical: Option<OpticalStripDetector>,
    ir: Option<IrStripDetector>,
}

impl StreamingScanProcessor {
    pub fn begin(config: StreamConfig) -> Result<Self> {
        if config.width == 0 || config.expected_height == 0 || (config.channels != 3 && config.channels != 4) {
            return Err(Error::value("invalid streaming scan geometry"));
        }
        let writer = if let Some(path) = &config.destination {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|e| Error::io(&e, parent))?;
                }
            }
            let file = File::create(path).map_err(|e| Error::io(&e, path))?;
            let mut bw = BufWriter::with_capacity(4 * 1024 * 1024, file);
            bw.write_all(&[0u8; STREAM_DATA_OFFSET as usize])
                .map_err(|e| Error::io(&e, path))?;
            Some(bw)
        } else {
            None
        };
        let display = PyramidAccumulator::new(config.width, config.expected_height, config.display_long_edge);
        let editor = PyramidAccumulator::new(config.width, config.expected_height, config.editor_long_edge);
        let optical = if config.optical_dust {
            Some(OpticalStripDetector::new(config.width, config.expected_height))
        } else {
            None
        };
        let ir = if config.ir_detect && config.channels == 4 {
            Some(IrStripDetector::new(config.width))
        } else {
            None
        };
        let dest_path = config.destination.clone();
        Ok(Self {
            config,
            writer,
            dest_path,
            digest: Sha256::new(),
            rows_written: 0,
            display,
            editor,
            hist: [vec![0u64; 65536], vec![0u64; 65536], vec![0u64; 65536]],
            hist_samples: 0,
            optical,
            ir,
        })
    }

    /// Process one contiguous horizontal strip of interleaved `u16` RGB/RGBI rows.
    pub fn push_strip(&mut self, rows: &[u16], strip_h: usize) -> Result<()> {
        if strip_h == 0 {
            return Ok(());
        }
        let expected_len = strip_h * self.config.width * self.config.channels;
        if rows.len() < expected_len {
            return Err(Error::value("strip slice shorter than strip_h * width * channels"));
        }
        let slice = &rows[..expected_len];
        let byte_slice: &[u8] = unsafe {
            std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 2)
        };

        // 1. Stream raw pixel bytes directly to disk + update running SHA-256.
        self.digest.update(byte_slice);
        if let Some(writer) = self.writer.as_mut() {
            let path = self.dest_path.as_deref().unwrap_or_else(|| Path::new(""));
            writer.write_all(byte_slice).map_err(|e| Error::io(&e, path))?;
        }

        // 2. Incrementally update display & editor pyramids.
        let start_y = self.rows_written;
        self.display.push_rows(slice, self.config.channels, start_y, strip_h);
        self.editor.push_rows(slice, self.config.channels, start_y, strip_h);

        // 3. Accumulate exact 16-bit RGB histograms for free film_base at finish().
        let margin_x = self.config.width / 20;
        let x0 = margin_x;
        let x1 = (self.config.width - margin_x).max(x0 + 1);
        let channels = self.config.channels;
        for dy in 0..strip_h {
            let row = &slice[dy * self.config.width * channels..(dy + 1) * self.config.width * channels];
            for x in x0..x1 {
                let p = x * channels;
                self.hist[0][row[p] as usize] += 1;
                self.hist[1][row[p + 1] as usize] += 1;
                self.hist[2][row[p + 2] as usize] += 1;
                self.hist_samples += 1;
            }
        }

        // 4. Phase 2: rolling-halo optical dust & IR defect detection.
        if let Some(opt) = self.optical.as_mut() {
            opt.push_rows(slice, channels, strip_h);
        }
        if let Some(ir) = self.ir.as_mut() {
            ir.push_rows(slice, strip_h);
        }

        self.rows_written += strip_h;
        Ok(())
    }

    fn compute_film_base(&self) -> StreamFilmBase {
        let mut value = [0.0f64; 3];
        let mut clipped = false;
        for c in 0..3 {
            let unsat: u64 = self.hist[c][..BASE_UNSATURATED_LIMIT].iter().sum();
            if unsat == 0 {
                value[c] = 1.0;
                clipped = true;
                continue;
            }
            if unsat < (self.hist_samples / 2) {
                clipped = true;
            }
            let target = ((unsat as f64) * 0.995).floor() as u64;
            let mut acc = 0u64;
            let mut bin = 0usize;
            for (i, &cnt) in self.hist[c][..BASE_UNSATURATED_LIMIT].iter().enumerate() {
                acc += cnt;
                if acc > target {
                    bin = i;
                    break;
                }
            }
            value[c] = bin as f64 / 65535.0;
        }
        StreamFilmBase {
            value,
            clipped,
            sample_count: self.hist_samples,
        }
    }

    /// Finalize the TIFF header + trailing IFD (< 3 ms), flush Phase 2 halos,
    /// and return the pre-built pyramids, film base, SHA-256, and dust strokes.
    pub fn finish(mut self, private_payload: &[u8]) -> Result<StreamResult> {
        let actual_h = self.rows_written;
        if actual_h == 0 {
            return Err(Error::value("cannot finish a streaming scan with 0 rows"));
        }

        if let Some(opt) = self.optical.as_mut() {
            opt.flush(actual_h);
        }
        if let Some(ir) = self.ir.as_mut() {
            ir.flush();
        }

        let film_base = self.compute_film_base();
        let pixel_sha256 = fileio::hex(&self.digest.finalize());

        if let Some(mut writer) = self.writer.take() {
            let path = self.dest_path.as_deref().unwrap_or_else(|| Path::new(""));
            let nbytes = (actual_h as u64) * (self.config.width as u64) * (self.config.channels as u64) * 2;
            let big = STREAM_DATA_OFFSET + nbytes + private_payload.len() as u64 + 4096 > 4_000_000_000;
            let layout = tiff::trailing_layout(
                actual_h as u64,
                self.config.width as u64,
                self.config.channels as u64,
                self.config.scan_dpi,
                private_payload,
                STREAM_DATA_OFFSET,
                big,
            )?;
            writer.write_all(&layout.trailer).map_err(|e| Error::io(&e, path))?;
            writer.flush().map_err(|e| Error::io(&e, path))?;
            let mut file = writer.into_inner().map_err(|e| Error::io(e.error(), path))?;
            file.seek(SeekFrom::Start(0)).map_err(|e| Error::io(&e, path))?;
            file.write_all(&layout.header).map_err(|e| Error::io(&e, path))?;
            file.flush().map_err(|e| Error::io(&e, path))?;
        }

        let (display_width, display_height, display_rgb) = self.display.finalize(actual_h);
        let (editor_width, editor_height, editor_rgb) = self.editor.finalize(actual_h);
        let optical_strokes = self.optical.map(|o| o.strokes).unwrap_or_default();
        let ir_defect_pixels = self.ir.map(|i| i.defect_pixels).unwrap_or(0);

        Ok(StreamResult {
            width: self.config.width,
            height: actual_h,
            channels: self.config.channels,
            pixel_sha256,
            display_width,
            display_height,
            display_rgb,
            editor_width,
            editor_height,
            editor_rgb,
            film_base,
            optical_strokes,
            ir_defect_pixels,
        })
    }
}

/// Result of a single-pass sequential streaming read of a TIFF file on disk.
pub struct TiffReadResult {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub pixel_sha256: String,
    pub display_width: usize,
    pub display_height: usize,
    pub display_rgb: Vec<u16>,
    pub editor_width: usize,
    pub editor_height: usize,
    pub editor_rgb: Vec<u16>,
    pub film_base: StreamFilmBase,
}

/// Read an uncompressed or multi-strip TIFF in ONE linear sequential pass
/// (bounded ~4-8 MB chunk buffer, 100% HDD-safe, zero full-image RAM
/// allocation) while simultaneously building:
/// - `display` area-averaged `u16` RGB pyramid (when `display_long_edge > 0`),
/// - `editor` area-averaged `u16` RGB pyramid (when `editor_long_edge > 0`),
/// - 3 x 65,536-bin histograms for `film_base`,
/// - optional running `SHA-256` over the raw pixel bytes.
pub fn stream_read_tiff(
    path: &Path,
    display_long_edge: usize,
    editor_long_edge: usize,
    compute_sha256: bool,
) -> Result<TiffReadResult> {
    let file = File::open(path).map_err(|e| Error::io(&e, path))?;
    let tif = tiff::Tiff::open(&file)?;
    let info = tif.page_info()?;
    if info.planar == 2 {
        return Err(Error::value("planar TIFF not supported by stream_read_tiff"));
    }
    let width = info.width as usize;
    let height = info.length as usize;
    let channels = info.samples as usize;
    if width == 0 || height == 0 || channels == 0 {
        return Err(Error::value("empty TIFF dimensions"));
    }
    let is_u16 = info.is_uint16();
    let sample_bytes = if is_u16 {
        2usize
    } else if info.bits == Some(8) {
        1usize
    } else {
        return Err(Error::value("only 8-bit and 16-bit TIFFs are supported"));
    };
    let source = tif.pixel_source(&info)?;
    let row_bytes = width * channels * sample_bytes;

    let mut display = if display_long_edge > 0 {
        Some(PyramidAccumulator::new(width, height, display_long_edge))
    } else {
        None
    };
    let mut editor = if editor_long_edge > 0 {
        Some(PyramidAccumulator::new(width, height, editor_long_edge))
    } else {
        None
    };
    let mut hist = [
        vec![0u64; 65_536],
        vec![0u64; 65_536],
        vec![0u64; 65_536],
    ];
    let mut hasher = if compute_sha256 {
        Some(Sha256::new())
    } else {
        None
    };
    let mut carry: Vec<u8> = Vec::new();
    let mut row_u16: Vec<u16> = Vec::new();
    let mut current_row = 0usize;

    let mut process_rows = |raw_rows: &[u8], n_rows: usize| {
        if n_rows == 0 || current_row >= height {
            return;
        }
        let take_rows = n_rows.min(height - current_row);
        let needed_samples = take_rows * width * channels;
        if is_u16 {
            row_u16.resize(needed_samples, 0);
            for (dst, pair) in row_u16
                .iter_mut()
                .zip(raw_rows[..needed_samples * 2].chunks_exact(2))
            {
                *dst = u16::from_ne_bytes([pair[0], pair[1]]);
            }
        } else {
            row_u16.resize(needed_samples, 0);
            for (dst, &b) in row_u16.iter_mut().zip(&raw_rows[..needed_samples]) {
                *dst = (b as u16) * 257;
            }
        }

        if let Some(acc) = display.as_mut() {
            if channels >= 3 {
                acc.push_rows(&row_u16, channels, current_row, take_rows);
            }
        }
        if let Some(acc) = editor.as_mut() {
            if channels >= 3 {
                acc.push_rows(&row_u16, channels, current_row, take_rows);
            }
        }
        // Update film-base histogram on RGB channels.
        if channels >= 3 {
            for px in row_u16.chunks_exact(channels) {
                hist[0][px[0] as usize] += 1;
                hist[1][px[1] as usize] += 1;
                hist[2][px[2] as usize] += 1;
            }
        } else {
            for &v in &row_u16 {
                let idx = v as usize;
                hist[0][idx] += 1;
                hist[1][idx] += 1;
                hist[2][idx] += 1;
            }
        }
        current_row += take_rows;
    };

    tif.stream_pixels(&info, &source, &mut |chunk| {
        if let Some(h) = hasher.as_mut() {
            h.update(chunk);
        }
        if carry.is_empty() && chunk.len() >= row_bytes {
            let full_rows = chunk.len() / row_bytes;
            let full_bytes = full_rows * row_bytes;
            process_rows(&chunk[..full_bytes], full_rows);
            if full_bytes < chunk.len() {
                carry.extend_from_slice(&chunk[full_bytes..]);
            }
        } else {
            carry.extend_from_slice(chunk);
            if carry.len() >= row_bytes {
                let full_rows = carry.len() / row_bytes;
                let full_bytes = full_rows * row_bytes;
                process_rows(&carry[..full_bytes], full_rows);
                carry.drain(..full_bytes);
            }
        }
        Ok(())
    })?;

    let pixel_sha256 = hasher
        .map(|h| {
            let digest = h.finalize();
            let mut hex = String::with_capacity(64);
            for b in digest {
                hex.push_str(&format!("{b:02x}"));
            }
            hex
        })
        .unwrap_or_default();

    let mut base_val = [0.0f64; 3];
    let mut clipped = false;
    let total_samples = (current_row as u64) * (width as u64);
    for c in 0..3 {
        let mut unsat_count = 0u64;
        for v in 0..BASE_UNSATURATED_LIMIT {
            unsat_count += hist[c][v];
        }
        if unsat_count == 0 {
            clipped = true;
            base_val[c] = 1.0;
        } else {
            let target = ((unsat_count as f64) * 0.995).floor() as u64;
            let mut acc = 0u64;
            let mut found = BASE_UNSATURATED_LIMIT - 1;
            for v in 0..BASE_UNSATURATED_LIMIT {
                acc += hist[c][v];
                if acc > target {
                    found = v;
                    break;
                }
            }
            base_val[c] = (found as f64) / 65535.0;
        }
    }

    let (display_width, display_height, display_rgb) = match display {
        Some(acc) => acc.finalize(current_row),
        None => (0, 0, Vec::new()),
    };
    let (editor_width, editor_height, editor_rgb) = match editor {
        Some(acc) => acc.finalize(current_row),
        None => (0, 0, Vec::new()),
    };

    Ok(TiffReadResult {
        width,
        height: current_row,
        channels,
        pixel_sha256,
        display_width,
        display_height,
        display_rgb,
        editor_width,
        editor_height,
        editor_rgb,
        film_base: StreamFilmBase {
            value: base_val,
            clipped,
            sample_count: total_samples,
        },
    })
}

/// Opaque C ABI handle holding the result of `nkcolor_stream_read_tiff`.
pub struct StreamTiffHandle {
    result: TiffReadResult,
}

/// Read a TIFF file in one sequential Rust pass and return a handle with its
/// display/editor pyramids, film_base, and optional SHA-256. Returns null on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_stream_read_tiff(
    path: *const u8,
    path_len: usize,
    display_long_edge: usize,
    editor_long_edge: usize,
    compute_sha256: u8,
) -> *mut StreamTiffHandle {
    if path.is_null() || path_len == 0 {
        return std::ptr::null_mut();
    }
    let bytes = unsafe { std::slice::from_raw_parts(path, path_len) };
    let Ok(path_str) = std::str::from_utf8(bytes) else {
        return std::ptr::null_mut();
    };
    match stream_read_tiff(
        Path::new(path_str),
        display_long_edge,
        editor_long_edge,
        compute_sha256 != 0,
    ) {
        Ok(result) => Box::into_raw(Box::new(StreamTiffHandle { result })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Inspect metadata and buffer sizes from a `StreamTiffHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_stream_read_tiff_meta(
    handle: *const StreamTiffHandle,
    out_dims: *mut usize, // [width, height, channels, disp_w, disp_h, ed_w, ed_h]
    out_base: *mut f64,   // [r, g, b, clipped (0/1)]
    out_sha256: *mut u8,  // 64 bytes if non-null
) -> i32 {
    if handle.is_null() || out_dims.is_null() || out_base.is_null() {
        return 1;
    }
    let res = unsafe { &(*handle).result };
    let dims = unsafe { std::slice::from_raw_parts_mut(out_dims, 7) };
    dims[0] = res.width;
    dims[1] = res.height;
    dims[2] = res.channels;
    dims[3] = res.display_width;
    dims[4] = res.display_height;
    dims[5] = res.editor_width;
    dims[6] = res.editor_height;
    let base = unsafe { std::slice::from_raw_parts_mut(out_base, 4) };
    base[0] = res.film_base.value[0];
    base[1] = res.film_base.value[1];
    base[2] = res.film_base.value[2];
    base[3] = if res.film_base.clipped { 1.0 } else { 0.0 };
    if !out_sha256.is_null() {
        let sha_dst = unsafe { std::slice::from_raw_parts_mut(out_sha256, 64) };
        sha_dst.fill(0);
        let src = res.pixel_sha256.as_bytes();
        let n = src.len().min(64);
        sha_dst[..n].copy_from_slice(&src[..n]);
    }
    0
}

/// Copy the display and/or editor `u16` RGB buffers out of `StreamTiffHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_stream_read_tiff_copy(
    handle: *const StreamTiffHandle,
    display_out: *mut u16,
    display_len: usize,
    editor_out: *mut u16,
    editor_len: usize,
) -> i32 {
    if handle.is_null() {
        return 1;
    }
    let res = unsafe { &(*handle).result };
    if !display_out.is_null() && display_len >= res.display_rgb.len() {
        let dst = unsafe { std::slice::from_raw_parts_mut(display_out, res.display_rgb.len()) };
        dst.copy_from_slice(&res.display_rgb);
    }
    if !editor_out.is_null() && editor_len >= res.editor_rgb.len() {
        let dst = unsafe { std::slice::from_raw_parts_mut(editor_out, res.editor_rgb.len()) };
        dst.copy_from_slice(&res.editor_rgb);
    }
    0
}

/// Free a `StreamTiffHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_stream_read_tiff_free(handle: *mut StreamTiffHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

/// Opaque handle for the C ABI streaming scan processor.
pub struct StreamHandle {
    processor: Option<StreamingScanProcessor>,
    last_json: Vec<u8>,
}

/// Begin a streaming scan session. Returns an opaque handle, or null on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_stream_begin(
    width: usize,
    expected_height: usize,
    channels: usize,
    display_long_edge: usize,
    editor_long_edge: usize,
    dest_path: *const u8,
    dest_path_len: usize,
    dpi_num: u32,
    dpi_den: u32,
    optical_dust: u8,
    ir_detect: u8,
) -> *mut StreamHandle {
    let destination = if !dest_path.is_null() && dest_path_len > 0 {
        let bytes = unsafe { std::slice::from_raw_parts(dest_path, dest_path_len) };
        std::str::from_utf8(bytes).ok().map(PathBuf::from)
    } else {
        None
    };
    let scan_dpi = if dpi_num > 0 && dpi_den > 0 {
        Some((dpi_num, dpi_den))
    } else {
        None
    };
    let config = StreamConfig {
        width,
        expected_height,
        channels,
        display_long_edge,
        editor_long_edge,
        destination,
        scan_dpi,
        optical_dust: optical_dust != 0,
        ir_detect: ir_detect != 0,
    };
    match StreamingScanProcessor::begin(config) {
        Ok(proc) => Box::into_raw(Box::new(StreamHandle {
            processor: Some(proc),
            last_json: Vec::new(),
        })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Push one contiguous strip of interleaved `u16` rows into the stream.
/// Returns 0 on success, nonzero on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_stream_push_strip(
    handle: *mut StreamHandle,
    rows: *const u16,
    strip_h: usize,
    len_u16: usize,
) -> i32 {
    if handle.is_null() || (strip_h > 0 && rows.is_null()) {
        return 1;
    }
    let h = unsafe { &mut *handle };
    let Some(proc) = h.processor.as_mut() else {
        return 2;
    };
    let slice = if strip_h == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(rows, len_u16) }
    };
    if proc.push_strip(slice, strip_h).is_ok() { 0 } else { 3 }
}

/// Finalize the stream (writes trailing TIFF IFD + header in < 3 ms) and
/// populate `out_json_ptr` / `out_json_len` with a JSON summary (valid until
/// `nkcolor_stream_free`). Returns 0 on success.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_stream_finish(
    handle: *mut StreamHandle,
    payload: *const u8,
    payload_len: usize,
    out_json_ptr: *mut *const u8,
    out_json_len: *mut usize,
) -> i32 {
    if handle.is_null() || out_json_ptr.is_null() || out_json_len.is_null() {
        return 1;
    }
    let h = unsafe { &mut *handle };
    let Some(proc) = h.processor.take() else {
        return 2;
    };
    let payload_slice = if payload.is_null() || payload_len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(payload, payload_len) }
    };
    let Ok(res) = proc.finish(payload_slice) else {
        return 3;
    };
    let json = format!(
        "{{\"width\":{},\"height\":{},\"channels\":{},\"pixel_sha256\":\"{}\",\"display_shape\":[{},{}],\"editor_shape\":[{},{}],\"film_base\":[{:.6},{:.6},{:.6}],\"film_base_clipped\":{},\"optical_stroke_count\":{},\"ir_defect_pixels\":{}}}",
        res.width,
        res.height,
        res.channels,
        res.pixel_sha256,
        res.display_height,
        res.display_width,
        res.editor_height,
        res.editor_width,
        res.film_base.value[0],
        res.film_base.value[1],
        res.film_base.value[2],
        if res.film_base.clipped { "true" } else { "false" },
        res.optical_strokes.len(),
        res.ir_defect_pixels,
    );
    h.last_json = json.into_bytes();
    unsafe {
        *out_json_ptr = h.last_json.as_ptr();
        *out_json_len = h.last_json.len();
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_stream_free(handle: *mut StreamHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::tiff::Tiff;

    fn temp_path(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("nkcolor_stream_test_{}_{}.tif", name, fileio::unique_hex()));
        p
    }

    #[test]
    fn streaming_tiff_matches_direct_write_and_reads_back_cleanly() {
        let width = 120usize;
        let height = 150usize;
        let channels = 3usize;
        let mut full = vec![0u16; width * height * channels];
        for y in 0..height {
            for x in 0..width {
                let p = (y * width + x) * channels;
                full[p] = ((x * 500 + y * 100) % 60000) as u16;
                full[p + 1] = ((x * 300 + y * 200) % 60000) as u16;
                full[p + 2] = ((x * 100 + y * 400) % 60000) as u16;
            }
        }
        let path = temp_path("uneven");
        let mut proc = StreamingScanProcessor::begin(StreamConfig {
            width,
            expected_height: height,
            channels,
            display_long_edge: 60,
            editor_long_edge: 120,
            destination: Some(path.clone()),
            scan_dpi: Some((4000, 1)),
            optical_dust: false,
            ir_detect: false,
        })
        .expect("begin");

        // Feed uneven strip heights summing to 150.
        let strips = [37usize, 53, 19, 41];
        let mut y = 0;
        for &sh in &strips {
            let slice = &full[y * width * channels..(y + sh) * width * channels];
            proc.push_strip(slice, sh).expect("push_strip");
            y += sh;
        }
        let payload = b"nkcolor-stream-test-metadata";
        let res = proc.finish(payload).expect("finish");
        assert_eq!(res.height, height);
        assert_eq!(res.width, width);

        // Read back with nkcolor's own TIFF reader and verify bit-for-bit pixel match.
        let file = File::open(&path).expect("open streamed tiff file");
        let tiff = Tiff::open(&file).expect("open streamed tiff");
        let page = tiff.page.as_ref().expect("page 0");
        let info = tiff.page_info().expect("page_info");
        assert_eq!(info.shape(), vec![height as u64, width as u64, channels as u64]);
        let tag65000 = page.tag(65000).expect("tag 65000");
        let tag_bytes: Vec<u8> = tiff.values(tag65000).expect("tag values").into_iter().map(|v| v as u8).collect();
        assert_eq!(tag_bytes.as_slice(), payload);
        let raw = tiff.decode_strip(&info, 0).expect("decode_strip");
        let expected_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(full.as_ptr() as *const u8, full.len() * 2)
        };
        assert_eq!(raw, expected_bytes);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn streaming_handles_short_pass_cleanly() {
        let width = 80usize;
        let expected_height = 200usize;
        let actual_height = 130usize;
        let channels = 4usize;
        let data = vec![24000u16; width * actual_height * channels];
        let path = temp_path("shortpass");
        let mut proc = StreamingScanProcessor::begin(StreamConfig {
            width,
            expected_height,
            channels,
            display_long_edge: 100,
            editor_long_edge: 200,
            destination: Some(path.clone()),
            scan_dpi: None,
            optical_dust: false,
            ir_detect: false,
        })
        .expect("begin");
        proc.push_strip(&data[..width * 70 * channels], 70).expect("strip 1");
        proc.push_strip(&data[width * 70 * channels..], 60).expect("strip 2");
        let res = proc.finish(b"short-pass").expect("finish");
        assert_eq!(res.height, actual_height);
        let file = File::open(&path).expect("open short pass file");
        let tiff = Tiff::open(&file).expect("open short pass tiff");
        let info = tiff.page_info().expect("page_info");
        assert_eq!(info.shape(), vec![actual_height as u64, width as u64, 4]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn streaming_pyramids_and_film_base_match_full_frame() {
        let width = 200usize;
        let height = 200usize;
        let mut img = vec![0u16; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                let p = (y * width + x) * 3;
                img[p] = 40_000;
                img[p + 1] = 30_000;
                img[p + 2] = 20_000;
            }
        }
        let mut proc = StreamingScanProcessor::begin(StreamConfig {
            width,
            expected_height: height,
            channels: 3,
            display_long_edge: 50,
            editor_long_edge: 100,
            destination: None,
            scan_dpi: None,
            optical_dust: false,
            ir_detect: false,
        })
        .expect("begin");
        proc.push_strip(&img[..width * 100 * 3], 100).expect("s1");
        proc.push_strip(&img[width * 100 * 3..], 100).expect("s2");
        let res = proc.finish(&[]).expect("finish");
        assert_eq!((res.display_width, res.display_height), (50, 50));
        assert_eq!((res.editor_width, res.editor_height), (100, 100));
        assert_eq!(res.display_rgb[0], 40_000);
        assert_eq!(res.display_rgb[1], 30_000);
        assert_eq!(res.display_rgb[2], 20_000);
        assert!((res.film_base.value[0] - 40_000.0 / 65535.0).abs() < 1e-4);
        assert!((res.film_base.value[1] - 30_000.0 / 65535.0).abs() < 1e-4);
        assert!((res.film_base.value[2] - 20_000.0 / 65535.0).abs() < 1e-4);
        assert!(!res.film_base.clipped);
    }

    #[test]
    fn phase2_strip_optical_dust_catches_hair_crossing_strip_boundary() {
        let width = 400usize;
        let height = 400usize;
        let mut img = vec![32_000u16; width * height * 3];
        // Add mild deterministic film grain.
        let mut seed: u32 = 1234567;
        for v in img.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let delta = ((seed >> 24) as i32 - 128) * 3;
            *v = (32_000i32 + delta).clamp(1000, 64000) as u16;
        }
        // Place a bright dust hair (low code = high optical density) crossing the
        // strip boundary at y = 200 (y = 170..230, x = 180..240).
        for k in 0..60usize {
            let y = 170 + k;
            let x = 180 + k;
            for dy in 0..3usize {
                for dx in 0..3usize {
                    let p = ((y + dy) * width + (x + dx)) * 3;
                    img[p] = 10_000;
                    img[p + 1] = 10_000;
                    img[p + 2] = 10_000;
                }
            }
        }
        // Place a tiny 2x2 specular speck at (80, 80) that should be skipped.
        for dy in 0..2usize {
            for dx in 0..2usize {
                let p = ((80 + dy) * width + (80 + dx)) * 3;
                img[p] = 12_000;
                img[p + 1] = 12_000;
                img[p + 2] = 12_000;
            }
        }

        let mut proc = StreamingScanProcessor::begin(StreamConfig {
            width,
            expected_height: height,
            channels: 3,
            display_long_edge: 200,
            editor_long_edge: 400,
            destination: None,
            scan_dpi: None,
            optical_dust: true,
            ir_detect: false,
        })
        .expect("begin");
        // Split right across the hair at y = 200!
        proc.push_strip(&img[..width * 200 * 3], 200).expect("strip 1");
        proc.push_strip(&img[width * 200 * 3..], 200).expect("strip 2");
        let res = proc.finish(&[]).expect("finish");

        assert!(!res.optical_strokes.is_empty(), "expected strip detector to catch hair");
        let hit_hair = res.optical_strokes.iter().any(|s| {
            s.points.iter().any(|&[rx, ry]| rx > 0.42 && rx < 0.65 && ry > 0.40 && ry < 0.62)
        });
        let hit_tiny_speck = res.optical_strokes.iter().any(|s| {
            s.points.iter().any(|&[rx, ry]| rx > 0.17 && rx < 0.23 && ry > 0.17 && ry < 0.23)
        });
        assert!(hit_hair, "hair crossing strip boundary was missed");
        assert!(!hit_tiny_speck, "tiny 2x2 specular dot should have been filtered out");
    }

    #[test]
    fn phase2_strip_ir_detect_catches_ir_dust_specks() {
        let width = 120usize;
        let height = 160usize;
        let mut img = vec![40_000u16; width * height * 4];
        // Plant an 8x8 IR dust speck (dark in IR channel 3) crossing strip boundary y = 80.
        for y in 76..84usize {
            for x in 56..64usize {
                img[(y * width + x) * 4 + 3] = 12_000;
            }
        }
        let mut proc = StreamingScanProcessor::begin(StreamConfig {
            width,
            expected_height: height,
            channels: 4,
            display_long_edge: 60,
            editor_long_edge: 120,
            destination: None,
            scan_dpi: None,
            optical_dust: false,
            ir_detect: true,
        })
        .expect("begin");
        proc.push_strip(&img[..width * 80 * 4], 80).expect("s1");
        proc.push_strip(&img[width * 80 * 4..], 80).expect("s2");
        let res = proc.finish(&[]).expect("finish");
        assert!(res.ir_defect_pixels >= 48, "expected >= 48 IR defect pixels, got {}", res.ir_defect_pixels);
    }

    #[test]
    fn stream_read_tiff_single_pass_builds_pyramids_base_and_sha256() {
        let tmp = std::env::temp_dir().join(format!(
            "nkcolor_stream_read_test_{}.tiff",
            std::process::id()
        ));
        let width = 160usize;
        let height = 120usize;
        let mut pixels = vec![0u16; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                let p = (y * width + x) * 3;
                pixels[p] = 48_000;
                pixels[p + 1] = 32_000;
                pixels[p + 2] = 24_000;
            }
        }
        let mut proc = StreamingScanProcessor::begin(StreamConfig {
            width,
            expected_height: height,
            channels: 3,
            display_long_edge: 40,
            editor_long_edge: 80,
            destination: Some(tmp.clone()),
            scan_dpi: Some((4000, 1)),
            optical_dust: false,
            ir_detect: false,
        })
        .expect("begin");
        proc.push_strip(&pixels, height).expect("push");
        let wrote = proc.finish(b"meta").expect("finish");

        let read = stream_read_tiff(&tmp, 40, 80, true).expect("stream_read_tiff");
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(read.width, width);
        assert_eq!(read.height, height);
        assert_eq!(read.channels, 3);
        assert_eq!(read.display_width, 40);
        assert_eq!(read.display_height, 30);
        assert_eq!(read.editor_width, 80);
        assert_eq!(read.editor_height, 60);
        assert_eq!(read.pixel_sha256, wrote.pixel_sha256);
        assert!((read.film_base.value[0] - 48_000.0 / 65535.0).abs() < 0.001);
        assert!((read.film_base.value[1] - 32_000.0 / 65535.0).abs() < 0.001);
        assert!((read.film_base.value[2] - 24_000.0 / 65535.0).abs() < 0.001);
    }
}
