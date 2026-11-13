//! The OpenCV 4.12 routines that the automatic crop calls, repeated step by
//! step so the results keep the same bits.
//!
//! - `gaussian_blur`: `cv::GaussianBlur` of a float32 picture with sigma 0
//!   (OpenCV's fixed binomial kernels) and the default border
//!   (`BORDER_REFLECT_101`). OpenCV filters each row, then each column, in
//!   float32 (`filter.simd.hpp`). Its vector code uses a fused multiply-add
//!   on ARM and on x86-64 with AVX2; its scalar code for the last columns of
//!   a row is fused only where the compiler fuses it (Apple clang on ARM
//!   joins `a * b + c` in one expression; MSVC does not). `Arith` holds these
//!   choices for the computer that runs the code.
//! - `morphology`: `cv::morphologyEx` close and open of a 0/255 mask with a
//!   square kernel and the default border, which ignores pixels outside the
//!   picture.
//! - `find_contours`: `cv::findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)`,
//!   the Suzuki border follower of `contours_new.cpp`, in its output order
//!   (the last contour found comes first).
//! - `contour_area`, `min_area_rect` (with `convex_hull`), `box_points`,
//!   `bounding_rect_f32` and `fill_convex_poly`.

use rayon::prelude::*;

use crate::parallel;

/// Floating-point choices of OpenCV's build on this computer.
#[derive(Clone, Copy, Debug)]
pub struct Arith {
    /// float32 lanes in one vector of OpenCV's universal intrinsics.
    pub lanes: usize,
    /// The vector code fuses multiply and add.
    pub simd_fused: bool,
    /// The scalar code fuses `a * b + c` within one expression.
    pub scalar_fused: bool,
}

impl Arith {
    pub fn host() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Arith { lanes: 4, simd_fused: true, scalar_fused: true }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
            {
                Arith { lanes: 8, simd_fused: true, scalar_fused: false }
            } else {
                Arith { lanes: 4, simd_fused: false, scalar_fused: false }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            Arith { lanes: 4, simd_fused: false, scalar_fused: false }
        }
    }
}

/// `a * b + c`, with one rounding when `fused`.
#[inline(always)]
pub fn madd(fused: bool, a: f32, b: f32, c: f32) -> f32 {
    if fused { a.mul_add(b, c) } else { a * b + c }
}

// ---------------------------------------------------------------------------
// Gaussian blur

/// `cv::borderInterpolate` for `BORDER_REFLECT_101`.
pub fn reflect101(mut p: isize, len: usize) -> usize {
    let len = len as isize;
    if len == 1 {
        return 0;
    }
    while p < 0 || p >= len {
        if p < 0 {
            p = -p;
        } else {
            p = len - 1 - (p - len) - 1;
        }
    }
    p as usize
}

/// OpenCV's float32 Gaussian kernel for sigma 0 (`getGaussianKernelBitExact`).
fn kernel(size: usize) -> Vec<f32> {
    match size {
        1 => vec![1.0],
        3 => vec![0.25, 0.5, 0.25],
        5 => vec![0.0625, 0.25, 0.375, 0.25, 0.0625],
        7 => vec![0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125],
        9 => [4.0, 13.0, 30.0, 51.0, 60.0, 51.0, 30.0, 13.0, 4.0].iter().map(|v| v / 256.0).collect(),
        _ => panic!("the automatic crop uses Gaussian kernels of 1 to 9 taps"),
    }
}

/// One row of the row pass. `padded` holds the row with `size / 2` reflected
/// samples on each side; `out` receives `width` values.
fn blur_row(padded: &[f32], out: &mut [f32], k: &[f32], arith: Arith) {
    let width = out.len();
    let size = k.len();
    let half = size / 2;
    let vector_end = width / arith.lanes * arith.lanes;
    let fs = arith.simd_fused;
    let fc = arith.scalar_fused;
    if size == 1 {
        out.copy_from_slice(&padded[..width]);
        return;
    }
    if size <= 5 {
        // SymmRowSmallFilter with SymmRowSmallVec_32f.
        let k0 = k[half];
        let k1 = k[half + 1];
        let k2 = if size == 5 { k[half + 2] } else { 0.0 };
        let pair = |i: usize, fused: bool| -> f32 {
            let s = &padded[i + half..];
            let centre = s[0];
            let a = padded[i + half - 1] + padded[i + half + 1];
            if size == 3 {
                madd(fused, centre, k0, a * k1)
            } else {
                let b = padded[i + half + 2] + padded[i + half - 2];
                madd(fused, b, k2, madd(fused, centre, k0, a * k1))
            }
        };
        let mut i = 0;
        while i < vector_end {
            out[i] = pair(i, fs);
            i += 1;
        }
        // The scalar loop takes two columns at a time, then the last one.
        while i + 2 <= width {
            out[i] = pair(i, fc);
            out[i + 1] = pair(i + 1, fc);
            i += 2;
        }
        while i < width {
            let centre = padded[i + half];
            let mut s = k0 * centre;
            for tap in 1..=half {
                let a = padded[i + half + tap] + padded[i + half - tap];
                s = madd(fc, k[half + tap], a, s);
            }
            out[i] = s;
            i += 1;
        }
    } else {
        // RowFilter with RowVec_32f: the taps from the left, in order.
        let chain = |i: usize, fused: bool| -> f32 {
            let mut s = padded[i] * k[0];
            for tap in 1..size {
                s = madd(fused, padded[i + tap], k[tap], s);
            }
            s
        };
        for (i, value) in out.iter_mut().enumerate() {
            *value = chain(i, if i < vector_end { fs } else { fc });
        }
    }
}

/// One output row of the column pass from the `size` row-pass rows around it.
fn blur_column(rows: &[&[f32]], out: &mut [f32], k: &[f32], arith: Arith) {
    let width = out.len();
    let size = k.len();
    let half = size / 2;
    let vector_end = width / arith.lanes * arith.lanes;
    for (i, value) in out.iter_mut().enumerate() {
        let fused = if i < vector_end { arith.simd_fused } else { arith.scalar_fused };
        let centre = rows[half][i];
        *value = if size == 3 {
            // SymmColumnSmallFilter with SymmColumnSmallVec_32f.
            let a = rows[0][i] + rows[2][i];
            madd(fused, a, k[2], centre * k[1])
        } else {
            // SymmColumnFilter with SymmColumnVec_32f (delta 0).
            let mut s = centre * k[half];
            for tap in 1..=half {
                let a = rows[half + tap][i] + rows[half - tap][i];
                s = madd(fused, a, k[half + tap], s);
            }
            s
        };
    }
}

/// `cv::GaussianBlur(source, (size, size), 0)` of an H by W float32 picture.
pub fn gaussian_blur(source: &[f32], height: usize, width: usize, size: usize, arith: Arith) -> Vec<f32> {
    let kx = if width == 1 { 1 } else { size };
    let ky = if height == 1 { 1 } else { size };
    if kx == 1 && ky == 1 {
        return source.to_vec();
    }
    let row_kernel = kernel(kx);
    let column_kernel = kernel(ky);
    let half_x = kx / 2;
    // Row pass over every source row.
    let mut rows = vec![0.0f32; height * width];
    let filter_row = |(row, out): (usize, &mut [f32])| {
        let line = &source[row * width..(row + 1) * width];
        let padded: Vec<f32> = (0..width + 2 * half_x)
            .map(|index| line[reflect101(index as isize - half_x as isize, width)])
            .collect();
        blur_row(&padded, out, &row_kernel, arith);
    };
    if parallel::should_parallel(height * width) {
        parallel::run(|| rows.par_chunks_mut(width).enumerate().for_each(filter_row));
    } else {
        rows.chunks_mut(width).enumerate().for_each(filter_row);
    }
    // Column pass; border rows reflect.
    let half_y = ky / 2;
    let mut output = vec![0.0f32; height * width];
    let filter_column = |(row, out): (usize, &mut [f32])| {
        let taps: Vec<&[f32]> = (0..ky)
            .map(|tap| {
                let index = reflect101(row as isize + tap as isize - half_y as isize, height);
                &rows[index * width..(index + 1) * width]
            })
            .collect();
        blur_column(&taps, out, &column_kernel, arith);
    };
    if parallel::should_parallel(height * width) {
        parallel::run(|| output.par_chunks_mut(width).enumerate().for_each(filter_column));
    } else {
        output.chunks_mut(width).enumerate().for_each(filter_column);
    }
    output
}

// ---------------------------------------------------------------------------
// Morphology of a 0/255 mask

/// One pass of a square-kernel dilation (any pixel set) or erosion (every
/// pixel set) along rows (`horizontal`) or columns. Pixels outside the
/// picture do not count, as OpenCV's default morphology border.
fn morph_pass(mask: &[u8], height: usize, width: usize, radius: usize, dilate: bool, horizontal: bool) -> Vec<u8> {
    let mut output = vec![0u8; height * width];
    let decide = |set: usize, span: usize| -> u8 {
        let on = if dilate { set > 0 } else { set == span };
        if on { 255 } else { 0 }
    };
    if horizontal {
        let work = |(row, out): (usize, &mut [u8])| {
            let line = &mask[row * width..(row + 1) * width];
            // A running count of set pixels in the window [x - radius, x + radius].
            let mut set = 0usize;
            for x in 0..radius.min(width) {
                set += (line[x] != 0) as usize;
            }
            for x in 0..width {
                if x + radius < width {
                    set += (line[x + radius] != 0) as usize;
                }
                if x > radius {
                    set -= (line[x - radius - 1] != 0) as usize;
                }
                let span = (x + radius + 1).min(width) - x.saturating_sub(radius);
                out[x] = decide(set, span);
            }
        };
        if parallel::should_parallel(height * width) {
            parallel::run(|| output.par_chunks_mut(width).enumerate().for_each(work));
        } else {
            output.chunks_mut(width).enumerate().for_each(work);
        }
    } else {
        // Running counts down each column, over stripes of columns.
        const STRIPE: usize = 256;
        let stripes = width.div_ceil(STRIPE);
        let results: Vec<(usize, Vec<u8>)> = {
            let work = |stripe: usize| -> (usize, Vec<u8>) {
                let x0 = stripe * STRIPE;
                let x1 = (x0 + STRIPE).min(width);
                let columns = x1 - x0;
                let mut out = vec![0u8; height * columns];
                let mut counts = vec![0u32; columns];
                for y in 0..radius.min(height) {
                    for (c, count) in counts.iter_mut().enumerate() {
                        *count += (mask[y * width + x0 + c] != 0) as u32;
                    }
                }
                for y in 0..height {
                    if y + radius < height {
                        let row = (y + radius) * width + x0;
                        for (c, count) in counts.iter_mut().enumerate() {
                            *count += (mask[row + c] != 0) as u32;
                        }
                    }
                    if y > radius {
                        let row = (y - radius - 1) * width + x0;
                        for (c, count) in counts.iter_mut().enumerate() {
                            *count -= (mask[row + c] != 0) as u32;
                        }
                    }
                    let span = (y + radius + 1).min(height) - y.saturating_sub(radius);
                    for (c, &count) in counts.iter().enumerate() {
                        out[y * columns + c] = decide(count as usize, span);
                    }
                }
                (x0, out)
            };
            if parallel::should_parallel(height * width) {
                parallel::run(|| (0..stripes).into_par_iter().map(work).collect())
            } else {
                (0..stripes).map(work).collect()
            }
        };
        for (x0, block) in results {
            let columns = block.len() / height.max(1);
            for y in 0..height {
                output[y * width + x0..y * width + x0 + columns].copy_from_slice(&block[y * columns..(y + 1) * columns]);
            }
        }
    }
    output
}

fn morph(mask: &[u8], height: usize, width: usize, size: usize, dilate: bool) -> Vec<u8> {
    let radius = size / 2;
    let rows = morph_pass(mask, height, width, radius, dilate, true);
    morph_pass(&rows, height, width, radius, dilate, false)
}

/// `cv::morphologyEx(MORPH_CLOSE)` with a `size` square, then
/// `MORPH_OPEN` with an `open` square.
pub fn close_then_open(mask: &[u8], height: usize, width: usize, close: usize, open: usize) -> Vec<u8> {
    let dilated = morph(mask, height, width, close, true);
    let closed = morph(&dilated, height, width, close, false);
    let eroded = morph(&closed, height, width, open, false);
    morph(&eroded, height, width, open, true)
}

// ---------------------------------------------------------------------------
// Contours

const CHAIN_DELTAS: [(i32, i32); 8] = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)];
const MASK8_RIGHT: i8 = -128; // 0x80
const MASK8_NEW: i8 = 2;
const MASK8_FLAGS: i8 = -2; // 0xFE
const MASK8_BLACK: i8 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

struct Scanner {
    image: Vec<i8>,
    step: usize,
    width: usize,
    height: usize,
    pt: (usize, usize),
    lnbd: (usize, usize),
    contours: Vec<Vec<Point>>,
}

impl Scanner {
    #[inline]
    fn delta(&self, s: i32) -> isize {
        let (dx, dy) = CHAIN_DELTAS[(s % 8) as usize];
        dx as isize + dy as isize * self.step as isize
    }

    /// `icvFetchContourEx<schar>` for an outer border with `CHAIN_APPROX_SIMPLE`.
    fn fetch(&mut self, start: (usize, usize)) -> Vec<Point> {
        let mut points = Vec::new();
        let i0 = (start.1 * self.step + start.0) as isize;
        let mut pt = Point { x: start.0 as i32 - 1, y: start.1 as i32 - 1 };
        let nbd = MASK8_NEW;
        let mut s_end: i32 = 4;
        let mut s = s_end;
        let mut i1;
        loop {
            s = (s - 1) & 7;
            i1 = i0 + self.delta(s);
            if self.image[i1 as usize] != 0 || s == s_end {
                break;
            }
        }
        if s == s_end {
            self.image[i0 as usize] = nbd | MASK8_RIGHT;
            points.push(pt);
            return points;
        }
        let mut i3 = i0;
        let mut prev_s = s ^ 4;
        loop {
            s_end = s;
            s = s.min(15);
            let mut i4 = i3;
            while s < 15 {
                s += 1;
                i4 = i3 + self.delta(s);
                if self.image[i4 as usize] != 0 {
                    break;
                }
            }
            s &= 7;
            if ((s - 1) as u32) < (s_end as u32) {
                self.image[i3 as usize] = nbd | MASK8_RIGHT;
            } else if self.image[i3 as usize] == MASK8_BLACK {
                self.image[i3 as usize] = nbd;
            }
            if s != prev_s {
                points.push(pt);
            }
            prev_s = s;
            let (dx, dy) = CHAIN_DELTAS[s as usize];
            pt.x += dx;
            pt.y += dy;
            if i4 == i0 && i3 == i1 {
                break;
            }
            i3 = i4;
            s = (s + 4) & 7;
        }
        points
    }

    /// `ContourScanner_::contourScan` for `RETR_EXTERNAL`.
    fn contour_scan(&mut self, prev: i8, p: i8, last_pos: &mut (usize, usize), x: usize, y: usize) -> bool {
        let mut is_hole = false;
        if !(prev == 0 && p == 1) {
            if p != 0 || prev < 1 {
                return false;
            }
            if prev & MASK8_FLAGS != 0 {
                last_pos.0 = x - 1;
            }
            is_hole = true;
        }
        if is_hole || self.image[last_pos.1 * self.step + last_pos.0] > 0 {
            return false;
        }
        last_pos.0 = x;
        let points = self.fetch((x, y));
        self.contours.push(points);
        self.pt = (x + 1, y);
        true
    }

    /// `ContourScanner_::findNext`.
    fn find_next(&mut self) -> bool {
        let (mut x, mut y) = self.pt;
        let width = self.width - 1;
        let height = self.height - 1;
        let mut last_pos = self.lnbd;
        let mut prev = self.image[y * self.step + x - 1];
        while y < height {
            let mut p: i8 = 0;
            while x < width {
                while x < width {
                    p = self.image[y * self.step + x];
                    if p != prev {
                        break;
                    }
                    x += 1;
                }
                if x >= width {
                    break;
                }
                if self.contour_scan(prev, p, &mut last_pos, x, y) {
                    self.lnbd = last_pos;
                    return true;
                }
                prev = p;
                if prev & MASK8_FLAGS != 0 {
                    last_pos.0 = x;
                }
                x += 1;
            }
            let _ = p;
            last_pos = (0, y + 1);
            x = 1;
            prev = 0;
            y += 1;
        }
        false
    }
}

/// `cv::findContours(mask, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)` of an H by W
/// mask; any non-zero pixel is set. The contours come in OpenCV's order.
pub fn find_contours(mask: &[u8], height: usize, width: usize) -> Vec<Vec<Point>> {
    let step = width + 2;
    let rows = height + 2;
    let mut image = vec![0i8; step * rows];
    for y in 0..height {
        for x in 0..width {
            image[(y + 1) * step + x + 1] = (mask[y * width + x] != 0) as i8;
        }
    }
    let mut scanner = Scanner { image, step, width: step, height: rows, pt: (1, 1), lnbd: (0, 1), contours: Vec::new() };
    while scanner.find_next() {}
    let mut contours = scanner.contours;
    contours.reverse();
    contours
}

/// `cv::contourArea(points)` (not oriented).
pub fn contour_area(points: &[Point]) -> f64 {
    if points.is_empty() {
        return 0.0;
    }
    let mut area = 0.0f64;
    let mut prev = points[points.len() - 1];
    for &p in points {
        area += prev.x as f64 * p.y as f64 - prev.y as f64 * p.x as f64;
        prev = p;
    }
    (area * 0.5).abs()
}

// ---------------------------------------------------------------------------
// Convex hull and minimum area rectangle

fn sign(value: i64) -> i32 {
    (value > 0) as i32 - (value < 0) as i32
}

/// `Sklansky_<int, int64>`.
fn sklansky(points: &[Point], order: &[usize], start: usize, end: usize, stack: &mut [usize], nsign: i32, sign2: i32) -> usize {
    let at = |index: usize| points[order[index]];
    let incr: isize = if end > start { 1 } else { -1 };
    let mut pprev = start as isize;
    let mut pcur = pprev + incr;
    let mut pnext = pcur + incr;
    let mut stacksize = 3usize;
    if start == end || (at(start).x == at(end).x && at(start).y == at(end).y) {
        stack[0] = start;
        return 1;
    }
    stack[0] = pprev as usize;
    stack[1] = pcur as usize;
    stack[2] = pnext as usize;
    let end = end as isize + incr;
    while pnext != end {
        let cury = at(pcur as usize).y as i64;
        let nexty = at(pnext as usize).y as i64;
        let by = nexty - cury;
        if sign(by) != nsign {
            let ax = at(pcur as usize).x as i64 - at(pprev as usize).x as i64;
            let bx = at(pnext as usize).x as i64 - at(pcur as usize).x as i64;
            let ay = cury - at(pprev as usize).y as i64;
            let convexity = ay * bx - ax * by;
            if sign(convexity) == sign2 && (ax != 0 || ay != 0) {
                pprev = pcur;
                pcur = pnext;
                pnext += incr;
                stack[stacksize] = pnext as usize;
                stacksize += 1;
            } else if pprev == start as isize {
                pcur = pnext;
                stack[1] = pcur as usize;
                pnext += incr;
                stack[2] = pnext as usize;
            } else {
                stack[stacksize - 2] = pnext as usize;
                pcur = pprev;
                pprev = stack[stacksize - 4] as isize;
                stacksize -= 1;
            }
        } else {
            pnext += incr;
            stack[stacksize - 1] = pnext as usize;
        }
    }
    stacksize - 1
}

/// `cv::convexHull(points, clockwise=false, returnPoints=true)` of integer points.
pub fn convex_hull(points: &[Point]) -> Vec<Point> {
    let total = points.len();
    if total == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by(|&a, &b| (points[a].x, points[a].y, a).cmp(&(points[b].x, points[b].y, b)));
    let (mut miny, mut maxy) = (0usize, 0usize);
    for i in 1..total {
        let y = points[order[i]].y;
        if points[order[miny]].y > y {
            miny = i;
        }
        if points[order[maxy]].y < y {
            maxy = i;
        }
    }
    let mut hull: Vec<usize> = Vec::with_capacity(total);
    let first = points[order[0]];
    let last = points[order[total - 1]];
    if first.x == last.x && first.y == last.y {
        hull.push(order[0]);
    } else {
        let mut stack = vec![0usize; total + 2];
        let tl_count = {
            let (tl, _) = stack.split_at_mut(total + 2);
            sklansky(points, &order, 0, maxy, tl, -1, 1)
        };
        let mut tr_stack = vec![0usize; total + 2];
        let tr_count = sklansky(points, &order, total - 1, maxy, &mut tr_stack, -1, -1);
        let tl_stack = stack[..tl_count.max(1)].to_vec();
        // Counter-clockwise: swap the upper halves.
        let (tl_stack, tl_count, tr_stack, tr_count) = (tr_stack, tr_count, tl_stack, tl_count);
        for i in 0..tl_count.saturating_sub(1) {
            hull.push(order[tl_stack[i]]);
        }
        let mut i = tr_count as isize - 1;
        while i > 0 {
            hull.push(order[tr_stack[i as usize]]);
            i -= 1;
        }
        let stop_idx: isize = if tr_count > 2 {
            tr_stack[1] as isize
        } else if tl_count > 2 {
            tl_stack[tl_count - 2] as isize
        } else {
            -1
        };
        let mut bl_stack = vec![0usize; total + 2];
        let mut bl_count = sklansky(points, &order, 0, miny, &mut bl_stack, 1, -1);
        let mut br_stack = vec![0usize; total + 2];
        let mut br_count = sklansky(points, &order, total - 1, miny, &mut br_stack, 1, 1);
        if stop_idx >= 0 {
            let check_idx: isize = if bl_count > 2 {
                bl_stack[1] as isize
            } else if bl_count + br_count > 2 {
                br_stack[2 - bl_count] as isize
            } else {
                -1
            };
            if check_idx == stop_idx
                || (check_idx >= 0
                    && points[order[check_idx as usize]].x == points[order[stop_idx as usize]].x
                    && points[order[check_idx as usize]].y == points[order[stop_idx as usize]].y)
            {
                bl_count = bl_count.min(2);
                br_count = br_count.min(2);
            }
        }
        for i in 0..bl_count.saturating_sub(1) {
            hull.push(order[bl_stack[i]]);
        }
        let mut i = br_count as isize - 1;
        while i > 0 {
            hull.push(order[br_stack[i as usize]]);
            i -= 1;
        }
        // Try to make the hull indices ascending or descending by a cyclic shift.
        let nout = hull.len();
        if nout >= 3 {
            let (mut min_idx, mut max_idx, mut lt) = (0usize, 0usize, 0usize);
            for i in 1..nout {
                let idx = hull[i];
                lt += (hull[i - 1] < idx) as usize;
                if lt > 1 && lt + 2 <= i {
                    break;
                }
                if idx < hull[min_idx] {
                    min_idx = i;
                }
                if idx > hull[max_idx] {
                    max_idx = i;
                }
            }
            let mmdist = (max_idx as isize - min_idx as isize).unsigned_abs();
            if (mmdist == 1 || mmdist == nout - 1) && (lt <= 1 || lt + 2 >= nout) {
                let ascending = (max_idx + 1) % nout == min_idx;
                let i0 = if ascending { min_idx } else { max_idx };
                let mut j = i0;
                if i0 > 0 {
                    let mut shifted = vec![0usize; nout];
                    let mut i = 0;
                    while i < nout {
                        let curr = hull[j];
                        shifted[i] = curr;
                        let next_j = if j + 1 < nout { j + 1 } else { 0 };
                        let next = hull[next_j];
                        if i < nout - 1 && (ascending != (curr < next)) {
                            break;
                        }
                        j = next_j;
                        i += 1;
                    }
                    if i == nout {
                        hull = shifted;
                    }
                }
            }
        }
    }
    hull.into_iter().map(|index| points[index]).collect()
}

#[derive(Clone, Copy, Debug)]
pub struct RotatedRect {
    pub cx: f32,
    pub cy: f32,
    pub width: f32,
    pub height: f32,
    pub angle: f32,
}

/// `rotatingCalipers(..., CALIPERS_MINAREARECT)`.
fn rotating_calipers(points: &[(f32, f32)], fused: bool) -> [f32; 6] {
    let n = points.len();
    let mut minarea = f32::MAX;
    let mut vect = vec![(0.0f32, 0.0f32); n];
    let mut inv = vec![0.0f32; n];
    let (mut left, mut bottom, mut right, mut top) = (0usize, 0usize, 0usize, 0usize);
    let mut pt0 = points[0];
    let (mut left_x, mut right_x, mut top_y, mut bottom_y) = (pt0.0, pt0.0, pt0.1, pt0.1);
    for i in 0..n {
        if pt0.0 < left_x {
            left_x = pt0.0;
            left = i;
        }
        if pt0.0 > right_x {
            right_x = pt0.0;
            right = i;
        }
        if pt0.1 > top_y {
            top_y = pt0.1;
            top = i;
        }
        if pt0.1 < bottom_y {
            bottom_y = pt0.1;
            bottom = i;
        }
        let pt = points[if i + 1 < n { i + 1 } else { 0 }];
        let dx = (pt.0 - pt0.0) as f64;
        let dy = (pt.1 - pt0.1) as f64;
        vect[i] = (dx as f32, dy as f32);
        inv[i] = (1.0 / (dx * dx + dy * dy).sqrt()) as f32;
        pt0 = pt;
    }
    let mut orientation = 0.0f32;
    {
        let (mut ax, mut ay) = (vect[n - 1].0 as f64, vect[n - 1].1 as f64);
        for v in vect.iter() {
            let (bx, by) = (v.0 as f64, v.1 as f64);
            let convexity = ax * by - ay * bx;
            if convexity != 0.0 {
                orientation = if convexity > 0.0 { 1.0 } else { -1.0 };
                break;
            }
            ax = bx;
            ay = by;
        }
    }
    // OpenCV starts the base vector at (orientation, 0); every step sets it
    // before it is read.
    let _ = orientation;
    let mut base_a: f32;
    let mut base_b: f32;
    let mut seq = [bottom, right, top, left];
    let mut buffer_index = [0usize; 2];
    let mut buffer = [0.0f32; 5];
    let rotate90cw = |v: (f32, f32)| (v.1, -v.0);
    let rotate180 = |v: (f32, f32)| (-v.0, -v.1);
    let rotate90ccw = |v: (f32, f32)| (-v.1, v.0);
    let first_is_right = |a: (f32, f32), b: (f32, f32)| {
        let t = rotate90cw(a);
        madd(fused, t.0, b.0, t.1 * b.1) < 0.0
    };
    for _ in 0..n {
        let rot = [vect[seq[0]], rotate90cw(vect[seq[1]]), rotate180(vect[seq[2]]), rotate90ccw(vect[seq[3]])];
        let mut main = 0usize;
        for i in 1..4 {
            if first_is_right(rot[i], rot[main]) {
                main = i;
            }
        }
        let pindex = seq[main];
        let lead_x = vect[pindex].0 * inv[pindex];
        let lead_y = vect[pindex].1 * inv[pindex];
        match main {
            0 => {
                base_a = lead_x;
                base_b = lead_y;
            }
            1 => {
                base_a = lead_y;
                base_b = -lead_x;
            }
            2 => {
                base_a = -lead_x;
                base_b = -lead_y;
            }
            _ => {
                base_a = -lead_y;
                base_b = lead_x;
            }
        }
        seq[main] += 1;
        if seq[main] == n {
            seq[main] = 0;
        }
        let dx = points[seq[1]].0 - points[seq[3]].0;
        let dy = points[seq[1]].1 - points[seq[3]].1;
        let width = madd(fused, dx, base_a, dy * base_b);
        let dx = points[seq[2]].0 - points[seq[0]].0;
        let dy = points[seq[2]].1 - points[seq[0]].1;
        let height = madd(fused, -dx, base_b, dy * base_a);
        let area = width * height;
        if area <= minarea {
            minarea = area;
            buffer_index = [seq[3], seq[0]];
            buffer = [base_a, width, base_b, height, area];
        }
    }
    let a1 = buffer[0];
    let b1 = buffer[2];
    let a2 = -buffer[2];
    let b2 = buffer[0];
    let p = points[buffer_index[0]];
    let q = points[buffer_index[1]];
    let c1 = madd(fused, a1, p.0, p.1 * b1);
    let c2 = madd(fused, a2, q.0, q.1 * b2);
    let idet = 1.0f32 / madd(fused, a1, b2, -(a2 * b1));
    let px = madd(fused, c1, b2, -(c2 * b1)) * idet;
    let py = madd(fused, a1, c2, -(a2 * c1)) * idet;
    [px, py, a1 * buffer[1], b1 * buffer[1], a2 * buffer[3], b2 * buffer[3]]
}

/// `cv::minAreaRect` of integer points.
pub fn min_area_rect(points: &[Point], fused: bool) -> RotatedRect {
    let hull: Vec<(f32, f32)> = convex_hull(points).iter().map(|p| (p.x as f32, p.y as f32)).collect();
    let n = hull.len();
    let mut rect = RotatedRect { cx: 0.0, cy: 0.0, width: 0.0, height: 0.0, angle: 0.0 };
    if n > 2 {
        let out = rotating_calipers(&hull, fused);
        rect.cx = madd(fused, out[2] + out[4], 0.5, out[0]);
        rect.cy = madd(fused, out[3] + out[5], 0.5, out[1]);
        rect.width = ((out[2] as f64) * (out[2] as f64) + (out[3] as f64) * (out[3] as f64)).sqrt() as f32;
        rect.height = ((out[4] as f64) * (out[4] as f64) + (out[5] as f64) * (out[5] as f64)).sqrt() as f32;
        rect.angle = (out[3] as f64).atan2(out[2] as f64) as f32;
    } else if n == 2 {
        rect.cx = (hull[0].0 + hull[1].0) * 0.5;
        rect.cy = (hull[0].1 + hull[1].1) * 0.5;
        let dx = (hull[1].0 - hull[0].0) as f64;
        let dy = (hull[1].1 - hull[0].1) as f64;
        rect.width = (dx * dx + dy * dy).sqrt() as f32;
        rect.height = 0.0;
        rect.angle = dy.atan2(dx) as f32;
    } else if n == 1 {
        rect.cx = hull[0].0;
        rect.cy = hull[0].1;
    }
    rect.angle = ((rect.angle * 180.0f32) as f64 / std::f64::consts::PI) as f32;
    rect
}

/// `cv::boxPoints` (`RotatedRect::points`).
pub fn box_points(rect: &RotatedRect, fused: bool) -> [(f32, f32); 4] {
    let angle = rect.angle as f64 * std::f64::consts::PI / 180.0;
    let b = angle.cos() as f32 * 0.5;
    let a = angle.sin() as f32 * 0.5;
    let (cx, cy, w, h) = (rect.cx, rect.cy, rect.width, rect.height);
    let p0x = madd(fused, -b, w, madd(fused, -a, h, cx));
    let p0y = madd(fused, -a, w, madd(fused, b, h, cy));
    let p1x = madd(fused, -b, w, madd(fused, a, h, cx));
    let p1y = madd(fused, -a, w, madd(fused, -b, h, cy));
    [(p0x, p0y), (p1x, p1y), (2.0 * cx - p0x, 2.0 * cy - p0y), (2.0 * cx - p1x, 2.0 * cy - p1y)]
}

/// `cv::boundingRect` of float32 points: (x, y, width, height).
pub fn bounding_rect_f32(points: &[(f32, f32)]) -> (i32, i32, i32, i32) {
    let mut min_x = points[0].0;
    let mut max_x = points[0].0;
    let mut min_y = points[0].1;
    let mut max_y = points[0].1;
    for p in &points[1..] {
        min_x = min_x.min(p.0);
        max_x = max_x.max(p.0);
        min_y = min_y.min(p.1);
        max_y = max_y.max(p.1);
    }
    let (x0, x1) = (min_x.floor() as i32, max_x.floor() as i32);
    let (y0, y1) = (min_y.floor() as i32, max_y.floor() as i32);
    (x0, y0, x1 - x0 + 1, y1 - y0 + 1)
}

// ---------------------------------------------------------------------------
// Convex polygon fill

const XY_SHIFT: i64 = 16;
const XY_ONE: i64 = 1 << XY_SHIFT;

/// `clipLine` for an image of `width` by `height`.
fn clip_line(width: i64, height: i64, p1: &mut (i64, i64), p2: &mut (i64, i64)) -> bool {
    let right = width - 1;
    let bottom = height - 1;
    if width <= 0 || height <= 0 {
        return false;
    }
    let (x1, y1) = (&mut p1.0, &mut p1.1);
    let (x2, y2) = (&mut p2.0, &mut p2.1);
    let code = |x: i64, y: i64| (x < 0) as i32 + (x > right) as i32 * 2 + (y < 0) as i32 * 4 + (y > bottom) as i32 * 8;
    let mut c1 = code(*x1, *y1);
    let mut c2 = code(*x2, *y2);
    if (c1 & c2) == 0 && (c1 | c2) != 0 {
        if c1 & 12 != 0 {
            let a = if c1 < 8 { 0 } else { bottom };
            *x1 += ((a - *y1) as f64 * (*x2 - *x1) as f64 / (*y2 - *y1) as f64) as i64;
            *y1 = a;
            c1 = (*x1 < 0) as i32 + (*x1 > right) as i32 * 2;
        }
        if c2 & 12 != 0 {
            let a = if c2 < 8 { 0 } else { bottom };
            *x2 += ((a - *y2) as f64 * (*x2 - *x1) as f64 / (*y2 - *y1) as f64) as i64;
            *y2 = a;
            c2 = (*x2 < 0) as i32 + (*x2 > right) as i32 * 2;
        }
        if (c1 & c2) == 0 && (c1 | c2) != 0 {
            if c1 != 0 {
                let a = if c1 == 1 { 0 } else { right };
                *y1 += ((a - *x1) as f64 * (*y2 - *y1) as f64 / (*x2 - *x1) as f64) as i64;
                *x1 = a;
                c1 = 0;
            }
            if c2 != 0 {
                let a = if c2 == 1 { 0 } else { right };
                *y2 += ((a - *x2) as f64 * (*y2 - *y1) as f64 / (*x2 - *x1) as f64) as i64;
                *x2 = a;
                c2 = 0;
            }
        }
    }
    (c1 | c2) == 0
}

/// `Line(img, pt1, pt2, color, 8)` through `LineIterator` (left to right).
fn draw_line(mask: &mut [u8], width: usize, height: usize, pt1: (i64, i64), pt2: (i64, i64)) {
    let (mut p1, mut p2) = (pt1, pt2);
    let (w, h) = (width as i64, height as i64);
    if (p1.0 as u64) >= w as u64 || (p2.0 as u64) >= w as u64 || (p1.1 as u64) >= h as u64 || (p2.1 as u64) >= h as u64 {
        if !clip_line(w, h, &mut p1, &mut p2) {
            return;
        }
    }
    let mut dx = p2.0 - p1.0;
    let mut dy = p2.1 - p1.1;
    let mut start = p1;
    let mut delta_x: i64 = 1;
    let mut delta_y: i64 = 1;
    if dx < 0 {
        dx = -dx;
        dy = -dy;
        start = p2;
    }
    if dy < 0 {
        dy = -dy;
        delta_y = -1;
    }
    let vert = dy > dx;
    if vert {
        std::mem::swap(&mut dx, &mut dy);
        std::mem::swap(&mut delta_x, &mut delta_y);
    }
    let mut err = dx - (dy + dy);
    let plus_delta = dx + dx;
    let minus_delta = -(dy + dy);
    let (mut minus_shift, mut plus_shift, mut minus_step, mut plus_step) = (delta_x, 0i64, 0i64, delta_y);
    let count = dx + 1;
    if vert {
        std::mem::swap(&mut plus_step, &mut plus_shift);
        std::mem::swap(&mut minus_step, &mut minus_shift);
    }
    let (mut x, mut y) = start;
    for _ in 0..count {
        mask[y as usize * width + x as usize] = 1;
        let m = if err < 0 { -1i64 } else { 0 };
        err += minus_delta + (plus_delta & m);
        x += minus_shift + (plus_shift & m);
        y += minus_step + (plus_step & m);
    }
}

/// `cv::fillConvexPoly(mask, points, 1)` with 8-connected edges and no
/// fractional bits.
pub fn fill_convex_poly(mask: &mut [u8], width: usize, height: usize, v: &[(i64, i64)]) {
    let npts = v.len();
    if npts == 0 {
        return;
    }
    let delta1 = XY_ONE >> 1;
    let delta2 = XY_ONE >> 1;
    let mut p0 = v[npts - 1];
    p0.0 <<= XY_SHIFT;
    p0.1 <<= XY_SHIFT;
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (v[0].0, v[0].0, v[0].1, v[0].1);
    let mut imin = 0usize;
    for (i, &point) in v.iter().enumerate() {
        let mut p = point;
        if p.1 < ymin {
            ymin = p.1;
            imin = i;
        }
        ymax = ymax.max(p.1);
        xmax = xmax.max(p.0);
        xmin = xmin.min(p.0);
        p.0 <<= XY_SHIFT;
        p.1 <<= XY_SHIFT;
        let pt0 = ((p0.0 >> XY_SHIFT) as i32 as i64, (p0.1 >> XY_SHIFT) as i32 as i64);
        let pt1 = ((p.0 >> XY_SHIFT) as i32 as i64, (p.1 >> XY_SHIFT) as i32 as i64);
        draw_line(mask, width, height, pt0, pt1);
        p0 = p;
    }
    if npts < 3 || (xmax as i32) < 0 || (ymax as i32) < 0 || (xmin as i32) >= width as i32 || (ymin as i32) >= height as i32 {
        return;
    }
    let ymax = ymax.min(height as i64 - 1);
    #[derive(Clone, Copy)]
    struct Edge {
        idx: usize,
        di: usize,
        x: i64,
        dx: i64,
        ye: i32,
    }
    let mut edge = [Edge { idx: imin, di: 1, x: -XY_ONE, dx: 0, ye: ymin as i32 }; 2];
    edge[1].di = npts - 1;
    let mut edges = npts as i64;
    let mut y = ymin as i32;
    loop {
        for i in 0..2 {
            if y >= edge[i].ye {
                let mut idx0 = edge[i].idx;
                let di = edge[i].di;
                let mut idx = idx0 + di;
                if idx >= npts {
                    idx -= npts;
                }
                loop {
                    let remaining = edges;
                    edges -= 1;
                    if remaining <= 0 {
                        break;
                    }
                    let ty = v[idx].1 as i32;
                    if ty > y {
                        let xs = v[idx0].0 << XY_SHIFT;
                        let xe = v[idx].0 << XY_SHIFT;
                        edge[i].ye = ty;
                        let span = ty as i64 - y as i64;
                        edge[i].dx = ((xe - xs) * 2 + span) / (2 * span);
                        edge[i].x = xs;
                        edge[i].idx = idx;
                        break;
                    }
                    idx0 = idx;
                    idx += di;
                    if idx >= npts {
                        idx -= npts;
                    }
                }
            }
        }
        if edges < 0 {
            break;
        }
        if y >= 0 {
            let (left, right) = if edge[0].x > edge[1].x { (1, 0) } else { (0, 1) };
            let mut xx1 = ((edge[left].x + delta1) >> XY_SHIFT) as i32;
            let mut xx2 = ((edge[right].x + delta2) >> XY_SHIFT) as i32;
            if xx2 >= 0 && xx1 < width as i32 {
                if xx1 < 0 {
                    xx1 = 0;
                }
                if xx2 >= width as i32 {
                    xx2 = width as i32 - 1;
                }
                let row = y as usize * width;
                for x in xx1..=xx2 {
                    mask[row + x as usize] = 1;
                }
            }
        }
        edge[0].x += edge[0].dx;
        edge[1].x += edge[1].dx;
        y += 1;
        if y > ymax as i32 {
            break;
        }
    }
}
