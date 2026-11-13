//! Test chart pixel steps (port step 5, 2026-11-13): `nkcolor.test_chart`.
//!
//! - `warp_view`: the chart view, drawn through the inverse corner map with
//!   bilinear sampling;
//! - `chart_view_codes`: the chart view at twice the find size, averaged 2 by
//!   2, and the pixels inside the corners;
//! - `find_patches` and `patch_colour`: the patches from the density
//!   histogram, and the grey chain.
//!
//! The corner map (a singular value decomposition) and its inverse stay in
//! Python; these functions take the inverse map.
//!
//! The Python reference maps the view pixels with a NumPy matrix product,
//! which BLAS computes. Both BLAS libraries behind the two NumPy versions
//! give `fma(y, m1, x * m0) + m2` for each coordinate; only Apple's library,
//! behind NumPy 2.2 on macOS, sometimes adds the last pixel of an odd count
//! without the fused step. The reference computes that last pixel by name,
//! so every pixel follows the same rule. The reference's vector lengths and
//! dot products follow NumPy 2.2 with Apple's library, which adds the
//! products in order without fused steps; NumPy 1.24 with OpenBLAS fused
//! them, and the reference now writes them out.

use std::collections::HashMap;
use std::slice;

use crate::npy;
use crate::prepare::{View, DTYPE_U16, DTYPE_U8};

const OK: i32 = 0;
const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;
/// `patch_colour` errors, as their Python messages.
const TOO_FEW_PIXELS: i32 = 10;
const NO_PEAK: i32 = 11;

const MARGIN: f64 = 0.04;
const MIN_PATCH_PIXELS: usize = 4;
const DENSITY_CELL: f64 = 0.025;
const PEAK_RADIUS: f64 = 0.04;
const COLOUR_RADIUS: f64 = 0.02;
const PLACE_CELL: f64 = 0.04;
const PLACE_RADIUS: f64 = 0.05;
const MIN_PEAK_SHARE: f64 = 0.002;
const MIN_FILL: f64 = 0.8;
const GREY_TOLERANCE: f64 = 0.035;
const GREY_ANGLE: f64 = 35.0;
const GREY_BEND: f64 = 25.0;
const GREY_STEP: f64 = 0.45;

#[inline]
fn degrees(radians: f64) -> f64 {
    radians * (180.0 / std::f64::consts::PI)
}

/// Python's `max(a, b)`.
#[inline]
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

// ---------------------------------------------------------------------------
// The chart view

/// The source position of view pixel (`column`, `row`): the inverse map of
/// its centre, scaled to source pixels.
#[inline]
fn source_position(inverse: &[f64; 9], column: usize, row: usize, out_width: usize, out_height: usize, width: usize, height: usize) -> (f64, f64) {
    let x = (column as f64 + 0.5) / out_width as f64;
    let y = (row as f64 + 0.5) / out_height as f64;
    let map = |r: usize| (y.mul_add(inverse[3 * r + 1], x * inverse[3 * r])) + inverse[3 * r + 2];
    let (mx, my, mz) = (map(0), map(1), map(2));
    (mx / mz * width as f64 - 0.5, my / mz * height as f64 - 0.5)
}

/// The bilinear sample of every channel at one source position, as
/// `warp_view` computes it in float64 (before rounding).
#[inline]
fn bilinear<T: Copy + Into<f64>>(view: &View<T>, channels: usize, sx: f64, sy: f64, out: &mut [f64]) {
    let (width, height) = (view.width, view.height);
    let inside = sx > -1.0 && sx < width as f64 && sy > -1.0 && sy < height as f64;
    let fx_floor = sx.floor();
    let fy_floor = sy.floor();
    let x0 = (fx_floor as i64).clamp(0, width as i64 - 1) as usize;
    let y0 = (fy_floor as i64).clamp(0, height as i64 - 1) as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = (sx - fx_floor).max(0.0).min(1.0);
    let fy = (sy - fy_floor).max(0.0).min(1.0);
    let gx = 1.0 - fx;
    let gy = 1.0 - fy;
    let mask = if inside { 1.0 } else { 0.0 };
    for (channel, slot) in out.iter_mut().enumerate().take(channels) {
        let top = view.at(y0, x0, channel).into() * gx + view.at(y0, x1, channel).into() * fx;
        let bottom = view.at(y1, x0, channel).into() * gx + view.at(y1, x1, channel).into() * fx;
        *slot = (top * gy + bottom * fy) * mask;
    }
}

trait Code: Copy + Into<f64> {
    const MAX: f64;
    fn from_f64(value: f64) -> Self;
}

impl Code for u8 {
    const MAX: f64 = 255.0;
    fn from_f64(value: f64) -> Self {
        value as u8
    }
}

impl Code for u16 {
    const MAX: f64 = 65535.0;
    fn from_f64(value: f64) -> Self {
        value as u16
    }
}

/// `np.clip(np.round(value), 0, MAX).astype(dtype)`.
#[inline]
fn round_code<T: Code>(value: f64) -> T {
    let rounded = value.round_ties_even();
    let clipped = if rounded.is_nan() { rounded } else { rounded.max(0.0).min(T::MAX) };
    T::from_f64(clipped)
}

fn warp<T: Code>(view: &View<T>, channels: usize, inverse: &[f64; 9], out_width: usize, out_height: usize, output: &mut [T]) {
    let mut values = vec![0.0f64; channels];
    for row in 0..out_height {
        for column in 0..out_width {
            let (sx, sy) = source_position(inverse, column, row, out_width, out_height, view.width, view.height);
            bilinear(view, channels, sx, sy, &mut values);
            let base = (row * out_width + column) * channels;
            for channel in 0..channels {
                output[base + channel] = round_code(values[channel]);
            }
        }
    }
}

/// `test_chart.warp_view` of an 8-bit or 16-bit picture with `channels`
/// channels; `inverse` is `np.linalg.inv(transform)` (9 values, row major).
///
/// # Safety
///
/// `pixels` must address the view; `output` `out_height * out_width *
/// channels` samples of the same type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_chart_warp(
    pixels: *const u8,
    dtype: u32,
    height: usize,
    width: usize,
    channels: usize,
    row_stride: usize,
    pixel_stride: usize,
    inverse: *const f64,
    out_width: usize,
    out_height: usize,
    output: *mut u8,
) -> i32 {
    if pixels.is_null() || inverse.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    if height == 0 || width == 0 || channels == 0 {
        return INVALID_ARGUMENT;
    }
    let inverse: [f64; 9] = unsafe { slice::from_raw_parts(inverse, 9) }.try_into().unwrap();
    let count = out_width * out_height * channels;
    match dtype {
        DTYPE_U8 => {
            let Some(view) = (unsafe { View::new(pixels, height, width, row_stride, pixel_stride, channels) }) else {
                return INVALID_ARGUMENT;
            };
            let output = unsafe { slice::from_raw_parts_mut(output, count) };
            warp(&view, channels, &inverse, out_width, out_height, output);
        }
        DTYPE_U16 => {
            let Some(view) =
                (unsafe { View::new(pixels as *const u16, height, width, row_stride, pixel_stride, channels) })
            else {
                return INVALID_ARGUMENT;
            };
            let output = unsafe { slice::from_raw_parts_mut(output as *mut u16, count) };
            warp(&view, channels, &inverse, out_width, out_height, output);
        }
        _ => return INVALID_ARGUMENT,
    }
    OK
}

/// `_chart_view_codes`: the chart view of a 16-bit scan at `out_width` by
/// `out_height` (both even), averaged 2 by 2, and the codes and positions of
/// the averaged pixels inside the corners with every channel at least 1.
fn chart_view_codes(view: &View<u16>, inverse: &[f64; 9], out_width: usize, out_height: usize) -> (Vec<[f64; 3]>, Vec<[f64; 2]>) {
    let mut warped = vec![0u16; out_width * out_height * 3];
    warp(view, 3, inverse, out_width, out_height, &mut warped);
    let (view_width, view_height) = (out_width / 2, out_height / 2);
    let mut codes = Vec::new();
    let mut places = Vec::new();
    for row in 0..view_height {
        let fy = (row as f64 + 0.5) / view_height as f64;
        for column in 0..view_width {
            let fx = (column as f64 + 0.5) / view_width as f64;
            let mut mean = [0.0f64; 3];
            for (channel, slot) in mean.iter_mut().enumerate() {
                let at = |r: usize, c: usize| warped[(r * out_width + c) * 3 + channel] as f64;
                let sum = ((at(2 * row, 2 * column) + at(2 * row, 2 * column + 1)) + at(2 * row + 1, 2 * column))
                    + at(2 * row + 1, 2 * column + 1);
                *slot = sum / 4.0;
            }
            let inside = fx > MARGIN && fx < 1.0 - MARGIN && fy > MARGIN && fy < 1.0 - MARGIN;
            if inside && mean.iter().all(|&value| value >= 1.0) {
                codes.push(mean);
                places.push([fx, fy]);
            }
        }
    }
    (codes, places)
}

// ---------------------------------------------------------------------------
// Patches

fn density_of(codes: &[[f64; 3]]) -> Vec<[f64; 3]> {
    codes.iter().map(|code| code.map(|value| -(value.max(1.0) / 65535.0).log10())).collect()
}

/// `np.linalg.norm(rows - centre, axis=1)` of three columns.
#[inline]
fn distance3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    ((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]).sqrt()
}

/// The column means of the selected rows, added row by row.
fn mean_rows<const N: usize>(rows: &[[f64; N]], selected: &[bool]) -> [f64; N] {
    let mut sum = [0.0f64; N];
    let mut count = 0usize;
    for (row, &keep) in rows.iter().zip(selected) {
        if keep {
            for k in 0..N {
                sum[k] += row[k];
            }
            count += 1;
        }
    }
    sum.map(|value| value / count as f64)
}

/// `_peak`: move `centre` to the mean of the rows within `radius`, three
/// times; return the centre and the rows near it.
fn peak(density: &[[f64; 3]], seed: [f64; 3], radius: f64) -> ([f64; 3], Vec<bool>) {
    let mut centre = seed;
    for _ in 0..3 {
        let near: Vec<bool> = density.iter().map(|row| distance3(row, &centre) < radius).collect();
        if !near.iter().any(|&value| value) {
            return (centre, near);
        }
        centre = mean_rows(density, &near);
    }
    let near = density.iter().map(|row| distance3(row, &centre) < radius).collect();
    (centre, near)
}

/// `_peaks`: density histogram cells that hold the most rows among their 26
/// neighbours, in sorted cell order.
fn peaks(density: &[[f64; 3]], minimum: f64) -> Vec<[f64; 3]> {
    let mut cells: Vec<[i64; 3]> =
        density.iter().map(|row| row.map(|value| (value / DENSITY_CELL).floor() as i64)).collect();
    cells.sort_unstable();
    let mut keys: Vec<([i64; 3], usize)> = Vec::new();
    for cell in cells {
        match keys.last_mut() {
            Some((key, count)) if *key == cell => *count += 1,
            _ => keys.push((cell, 1)),
        }
    }
    let lookup: HashMap<[i64; 3], usize> = keys.iter().copied().collect();
    let mut result = Vec::new();
    for &(key, count) in &keys {
        if (count as f64) < minimum {
            continue;
        }
        let mut highest = true;
        'around: for a in -1i64..=1 {
            for b in -1i64..=1 {
                for c in -1i64..=1 {
                    if (a, b, c) == (0, 0, 0) {
                        continue;
                    }
                    let other = lookup.get(&[key[0] + a, key[1] + b, key[2] + c]).copied().unwrap_or(0);
                    if other > count {
                        highest = false;
                        break 'around;
                    }
                }
            }
        }
        if highest {
            result.push(key.map(|value| (value as f64 + 0.5) * DENSITY_CELL));
        }
    }
    result
}

/// NumPy 2.2's vector length (Apple's BLAS: products added in order).
#[inline]
fn length3(v: &[f64; 3]) -> f64 {
    ((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]).sqrt()
}

#[inline]
fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

/// `_grey_chain`: indexes of the greys among patch densities, thin to dense.
fn grey_chain(points: &[[f64; 3]]) -> Vec<usize> {
    let n = points.len();
    let mut best: Vec<usize> = Vec::new();
    let third = 1.0 / 3.0f64.sqrt();
    let equal = [third, third, third];
    let ptp = |line: &[usize]| -> f64 {
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for &k in line {
            low = low.min(points[k][1]);
            high = high.max(points[k][1]);
        }
        high - low
    };
    for i in 0..n {
        for j in 0..n {
            if points[j][1] - points[i][1] < 0.15 {
                continue;
            }
            let difference = [points[j][0] - points[i][0], points[j][1] - points[i][1], points[j][2] - points[i][2]];
            let length = length3(&difference);
            let direction = difference.map(|value| value / length);
            if degrees(dot3(&direction, &equal).clamp(-1.0, 1.0).acos()) > GREY_ANGLE {
                continue;
            }
            let mut line: Vec<usize> = (0..n)
                .filter(|&k| {
                    let offset = [points[k][0] - points[i][0], points[k][1] - points[i][1], points[k][2] - points[i][2]];
                    let projection = dot3(&offset, &direction);
                    let rest = [
                        offset[0] - projection * direction[0],
                        offset[1] - projection * direction[1],
                        offset[2] - projection * direction[2],
                    ];
                    ((rest[0] * rest[0] + rest[1] * rest[1]) + rest[2] * rest[2]).sqrt() < GREY_TOLERANCE
                })
                .collect();
            line.sort_by(|&a, &b| points[a][1].partial_cmp(&points[b][1]).unwrap_or(std::cmp::Ordering::Equal));
            if line.len() > best.len() || (line.len() == best.len() && ptp(&line) > ptp(&best)) {
                best = line;
            }
        }
    }
    if best.len() < 3 {
        return Vec::new();
    }
    let mut chain = best;
    for end in [0usize, 1] {
        loop {
            let (before, last) = if end == 0 {
                (points[chain[1]], points[chain[0]])
            } else {
                (points[chain[chain.len() - 2]], points[chain[chain.len() - 1]])
            };
            let difference = [last[0] - before[0], last[1] - before[1], last[2] - before[2]];
            let length = length3(&difference);
            let step = difference.map(|value| value / length);
            let mut options: Vec<(f64, usize)> = Vec::new();
            for k in 0..n {
                if chain.contains(&k) {
                    continue;
                }
                let movement = [points[k][0] - last[0], points[k][1] - last[1], points[k][2] - last[2]];
                let length = length3(&movement);
                if (0.03..=GREY_STEP).contains(&length)
                    && degrees((dot3(&movement, &step) / length).clamp(-1.0, 1.0).acos()) <= GREY_BEND
                {
                    options.push((length, k));
                }
            }
            if options.is_empty() {
                break;
            }
            let mut pick = options[0];
            for &option in &options[1..] {
                if option.0 < pick.0 || (option.0 == pick.0 && option.1 < pick.1) {
                    pick = option;
                }
            }
            if end == 0 {
                chain.insert(0, pick.1);
            } else {
                chain.push(pick.1);
            }
        }
    }
    chain
}

struct Found {
    density: [f64; 3],
    code: [f64; 3],
    center: [f64; 2],
    count: usize,
    pixels: usize,
}

/// One found patch: grey or colour, its display square, code and pixel count.
pub struct Patch {
    pub grey: bool,
    pub rect: [f64; 4],
    pub code: [f64; 3],
    pub pixels: usize,
}

/// `find_patches` from the chart view codes and positions.
fn find_patches(codes: &[[f64; 3]], places: &[[f64; 2]]) -> Vec<Patch> {
    if codes.is_empty() {
        return Vec::new();
    }
    let density = density_of(codes);
    let minimum = py_max(8.0, MIN_PEAK_SHARE * density.len() as f64);
    let mut found: Vec<Found> = Vec::new();
    for seed in peaks(&density, minimum) {
        let (_centre, near) = peak(&density, seed, PEAK_RADIUS);
        if !near.iter().any(|&value| value) {
            continue;
        }
        let (_colour_centre, colour) = peak(&density, seed, COLOUR_RADIUS);
        let place: Vec<[f64; 2]> = places.iter().zip(&near).filter_map(|(p, &k)| k.then_some(*p)).collect();
        let mut cells: Vec<[i64; 2]> =
            place.iter().map(|p| p.map(|value| (value / PLACE_CELL).floor() as i64)).collect();
        cells.sort_unstable();
        let mut best_cell = cells[0];
        let mut best_count = 0usize;
        let mut index = 0;
        while index < cells.len() {
            let mut end = index;
            while end < cells.len() && cells[end] == cells[index] {
                end += 1;
            }
            if end - index > best_count {
                best_count = end - index;
                best_cell = cells[index];
            }
            index = end;
        }
        let mut spot = best_cell.map(|value| (value as f64 + 0.5) * PLACE_CELL);
        let mut here: Vec<bool> = Vec::new();
        for _ in 0..3 {
            here = place
                .iter()
                .map(|p| {
                    let d = [p[0] - spot[0], p[1] - spot[1]];
                    (d[0] * d[0] + d[1] * d[1]).sqrt() < PLACE_RADIUS
                })
                .collect();
            spot = mean_rows(&place, &here);
        }
        let members = here.iter().filter(|&&value| value).count();
        if (members as f64) < minimum {
            continue;
        }
        if !colour.iter().any(|&value| value) {
            continue;
        }
        let patch = Found {
            density: mean_rows(&density, &colour),
            code: mean_rows(codes, &colour),
            center: spot,
            count: members,
            pixels: colour.iter().filter(|&&value| value).count(),
        };
        let same = found.iter().position(|other| {
            let d = [other.center[0] - spot[0], other.center[1] - spot[1]];
            (d[0] * d[0] + d[1] * d[1]).sqrt() < PLACE_RADIUS
        });
        if let Some(position) = same {
            if found[position].count >= patch.count {
                continue;
            }
            found.remove(position);
        }
        found.push(patch);
    }
    if found.is_empty() {
        return Vec::new();
    }
    let mut counts: Vec<f64> = found.iter().map(|patch| patch.count as f64).collect();
    let typical = npy::median(&mut counts);
    found.retain(|patch| patch.count as f64 >= MIN_FILL * typical);
    let densities: Vec<[f64; 3]> = found.iter().map(|patch| patch.density).collect();
    let greys = if found.is_empty() { Vec::new() } else { grey_chain(&densities) };
    let mut order = greys.clone();
    order.extend((0..found.len()).filter(|k| !greys.contains(k)));
    let half = PLACE_RADIUS * 0.7;
    order
        .into_iter()
        .map(|k| {
            let patch = &found[k];
            let (x, y) = (patch.center[0], patch.center[1]);
            Patch { grey: greys.contains(&k), rect: [x - half, y - half, x + half, y + half], code: patch.code, pixels: patch.pixels }
        })
        .collect()
}

/// `patch_colour` from the chart view codes and positions: the code and
/// pixel count, or `TOO_FEW_PIXELS` / `NO_PEAK`.
fn patch_colour(codes: &[[f64; 3]], places: &[[f64; 2]], rect: [f64; 4]) -> Result<([f64; 3], usize), i32> {
    let [x0, y0, x1, y1] = rect;
    let inside: Vec<bool> =
        places.iter().map(|p| p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1).collect();
    if inside.iter().filter(|&&value| value).count() < MIN_PATCH_PIXELS {
        return Err(TOO_FEW_PIXELS);
    }
    let density = density_of(codes);
    let centre: [f64; 3] = std::array::from_fn(|channel| {
        let mut column: Vec<f64> =
            density.iter().zip(&inside).filter_map(|(row, &k)| k.then_some(row[channel])).collect();
        npy::median(&mut column)
    });
    let (_centre, near) = peak(&density, centre, COLOUR_RADIUS);
    if !near.iter().any(|&value| value) {
        return Err(NO_PEAK);
    }
    Ok((mean_rows(codes, &near), near.iter().filter(|&&value| value).count()))
}

unsafe fn view_codes_from(
    pixels: *const u16,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    inverse: *const f64,
    out_width: usize,
    out_height: usize,
) -> Option<(Vec<[f64; 3]>, Vec<[f64; 2]>)> {
    if pixels.is_null() || inverse.is_null() || height == 0 || width == 0 || out_width < 2 || out_height < 2 {
        return None;
    }
    let view = unsafe { View::new(pixels, height, width, row_stride, pixel_stride, 3) }?;
    let inverse: [f64; 9] = unsafe { slice::from_raw_parts(inverse, 9) }.try_into().ok()?;
    Some(chart_view_codes(&view, &inverse, out_width, out_height))
}

/// `find_patches` of a 16-bit scan. `out_width` and `out_height` are the
/// chart view size before the 2 by 2 average. Up to `capacity` patches come
/// back: `kinds` (1 grey, 0 colour), `rects` (4 values each), `codes` (3
/// each) and `pixels`; `found` receives the patch count.
///
/// # Safety
///
/// The scan view and the inverse map (9 values) must be valid; every output
/// must address `capacity` patches.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_chart_find_patches(
    pixels: *const u16,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    inverse: *const f64,
    out_width: usize,
    out_height: usize,
    kinds: *mut u8,
    rects: *mut f64,
    codes: *mut f64,
    counts: *mut usize,
    capacity: usize,
    found: *mut usize,
) -> i32 {
    if kinds.is_null() || rects.is_null() || codes.is_null() || counts.is_null() || found.is_null() {
        return INVALID_POINTER;
    }
    let Some((view_codes, places)) =
        (unsafe { view_codes_from(pixels, height, width, row_stride, pixel_stride, inverse, out_width, out_height) })
    else {
        return INVALID_ARGUMENT;
    };
    let patches = find_patches(&view_codes, &places);
    unsafe { *found = patches.len() };
    if patches.len() > capacity {
        return INVALID_ARGUMENT;
    }
    let kinds = unsafe { slice::from_raw_parts_mut(kinds, capacity) };
    let rects = unsafe { slice::from_raw_parts_mut(rects, 4 * capacity) };
    let codes = unsafe { slice::from_raw_parts_mut(codes, 3 * capacity) };
    let counts = unsafe { slice::from_raw_parts_mut(counts, capacity) };
    for (index, patch) in patches.iter().enumerate() {
        kinds[index] = patch.grey as u8;
        rects[4 * index..4 * index + 4].copy_from_slice(&patch.rect);
        codes[3 * index..3 * index + 3].copy_from_slice(&patch.code);
        counts[index] = patch.pixels;
    }
    OK
}

/// `patch_colour` of a 16-bit scan: `code` receives the mean code (3
/// values) and `count` the pixel count. Status 10: the patch covers too few
/// pixels; 11: the patch has no histogram peak.
///
/// # Safety
///
/// The scan view and the inverse map (9 values) must be valid; `rect` 4
/// values; `code` 3; `count` one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_chart_patch_colour(
    pixels: *const u16,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    inverse: *const f64,
    out_width: usize,
    out_height: usize,
    rect: *const f64,
    code: *mut f64,
    count: *mut usize,
) -> i32 {
    if rect.is_null() || code.is_null() || count.is_null() {
        return INVALID_POINTER;
    }
    let Some((view_codes, places)) =
        (unsafe { view_codes_from(pixels, height, width, row_stride, pixel_stride, inverse, out_width, out_height) })
    else {
        return INVALID_ARGUMENT;
    };
    let rect: [f64; 4] = unsafe { slice::from_raw_parts(rect, 4) }.try_into().unwrap();
    match patch_colour(&view_codes, &places, rect) {
        Ok((value, pixels)) => {
            unsafe { slice::from_raw_parts_mut(code, 3) }.copy_from_slice(&value);
            unsafe { *count = pixels };
            OK
        }
        Err(status) => status,
    }
}

/// `_chart_view_codes`, for the tests: `codes` (3 values per pixel) and
/// `places` (2 per pixel) for up to `capacity` pixels; `found` the count.
///
/// # Safety
///
/// As `nkcolor_chart_find_patches`; `codes` `3 * capacity` values and
/// `places` `2 * capacity`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_chart_view_codes(
    pixels: *const u16,
    height: usize,
    width: usize,
    row_stride: usize,
    pixel_stride: usize,
    inverse: *const f64,
    out_width: usize,
    out_height: usize,
    codes: *mut f64,
    places: *mut f64,
    capacity: usize,
    found: *mut usize,
) -> i32 {
    if codes.is_null() || places.is_null() || found.is_null() {
        return INVALID_POINTER;
    }
    let Some((view_codes, view_places)) =
        (unsafe { view_codes_from(pixels, height, width, row_stride, pixel_stride, inverse, out_width, out_height) })
    else {
        return INVALID_ARGUMENT;
    };
    unsafe { *found = view_codes.len() };
    if view_codes.len() > capacity {
        return INVALID_ARGUMENT;
    }
    let codes = unsafe { slice::from_raw_parts_mut(codes, 3 * capacity) };
    let places = unsafe { slice::from_raw_parts_mut(places, 2 * capacity) };
    for (index, (code, place)) in view_codes.iter().zip(&view_places).enumerate() {
        codes[3 * index..3 * index + 3].copy_from_slice(code);
        places[2 * index..2 * index + 2].copy_from_slice(place);
    }
    OK
}
