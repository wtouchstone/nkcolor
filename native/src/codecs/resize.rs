//! Area reduction as OpenCV 4.12 `cv::resize(..., INTER_AREA)` computes it.
//!
//! The server reduced its previews and thumbnails with OpenCV. This module
//! repeats OpenCV's arithmetic step by step, so the reduced pictures keep the
//! same bytes:
//!
//! - An integer scale in both directions takes the "fast area" path
//!   (`resizeAreaFast_`). A 2 by 2 block is `(a + b + c + d + 2) >> 2`. Other
//!   blocks add the samples in groups of four integers into a float sum and
//!   multiply the sum by the float `1 / area`.
//! - Any other scale takes the general path (`ResizeArea_Invoker`). Float
//!   weights come from `computeResizeAreaTab`. Each source row is weighted
//!   across, and the weighted rows are added down in float.
//!
//! OpenCV adds the vertical sums with vector instructions in blocks of four
//! floats and does the last one to four values of a row in scalar code. The
//! compiler of the macOS ARM build of OpenCV joins a scalar multiply and add
//! into one fused instruction; the x86-64 build does not. So on ARM this
//! module fuses the same scalar operations (`mul_add`), and on x86-64 it does
//! not. Each result is rounded half to even, as OpenCV's `cvRound` does.
//!
//! Every output row depends only on its own source rows, so the rows can be
//! split over threads without a change in the result.

use rayon::prelude::*;

use crate::parallel;

/// The source and output sample types that the server reduces.
pub trait Sample: Copy + Send + Sync + 'static {
    fn to_f32(self) -> f32;
    fn to_i32(self) -> i32;
    /// `saturate_cast<T>(float)`: round half to even, then clamp.
    fn from_f32(value: f32) -> Self;
    /// The 2 by 2 integer result `(sum + 2) >> 2`.
    fn from_quarter(sum: i32) -> Self;
}

#[inline]
fn round_even(value: f32) -> i32 {
    // cvRound(float): the current rounding mode, which is half to even.
    let rounded = value.round_ties_even();
    if rounded >= i32::MAX as f32 {
        i32::MAX
    } else if rounded <= i32::MIN as f32 {
        i32::MIN
    } else {
        rounded as i32
    }
}

impl Sample for u8 {
    #[inline]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline]
    fn to_i32(self) -> i32 {
        self as i32
    }
    #[inline]
    fn from_f32(value: f32) -> Self {
        round_even(value).clamp(0, 255) as u8
    }
    #[inline]
    fn from_quarter(sum: i32) -> Self {
        ((sum + 2) >> 2) as u8
    }
}

impl Sample for u16 {
    #[inline]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline]
    fn to_i32(self) -> i32 {
        self as i32
    }
    #[inline]
    fn from_f32(value: f32) -> Self {
        round_even(value).clamp(0, 65535) as u16
    }
    #[inline]
    fn from_quarter(sum: i32) -> Self {
        ((sum + 2) >> 2) as u16
    }
}

/// `a + b * c` as the scalar code of OpenCV's build computes it.
#[inline(always)]
fn scalar_madd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        b.mul_add(c, a)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a + b * c
    }
}

/// Number of floats in one OpenCV vector register (128-bit universal
/// intrinsics on both NEON and SSE builds).
const LANES: usize = 4;

#[derive(Clone, Copy)]
struct Alpha {
    source: usize,
    target: usize,
    alpha: f32,
}

/// `computeResizeAreaTab`.
fn area_table(source_size: usize, target_size: usize, channels: usize, scale: f64) -> Vec<Alpha> {
    let mut table = Vec::with_capacity(source_size * 2);
    let ssize = source_size as f64;
    for dx in 0..target_size {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell_width = scale.min(ssize - fsx1);
        let mut sx1 = fsx1.ceil() as i64;
        let mut sx2 = fsx2.floor() as i64;
        sx2 = sx2.min(source_size as i64 - 1);
        sx1 = sx1.min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 {
            table.push(Alpha {
                target: dx * channels,
                source: (sx1 - 1) as usize * channels,
                alpha: ((sx1 as f64 - fsx1) / cell_width) as f32,
            });
        }
        for sx in sx1..sx2 {
            table.push(Alpha {
                target: dx * channels,
                source: sx as usize * channels,
                alpha: (1.0 / cell_width) as f32,
            });
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            table.push(Alpha {
                target: dx * channels,
                source: sx2 as usize * channels,
                alpha: ((fsx2 - sx2 as f64).min(1.0).min(cell_width) / cell_width) as f32,
            });
        }
    }
    table
}

/// A source picture: `height` rows of `width * channels` samples, rows
/// `stride` samples apart.
pub struct Picture<'a, T> {
    pub data: &'a [T],
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub stride: usize,
}

impl<T> Picture<'_, T> {
    #[inline]
    fn row(&self, y: usize) -> &[T] {
        let start = y * self.stride;
        &self.data[start..start + self.width * self.channels]
    }
}

/// Reduce `source` into `output` (`target_height` rows of `target_width *
/// channels` samples, packed). `inverse_scale_x` and `inverse_scale_y` are
/// OpenCV's `inv_scale_x` and `inv_scale_y`: the `fx` and `fy` arguments, or
/// the target size over the source size when the caller gives a size.
pub fn resize_area<T: Sample>(
    source: &Picture<'_, T>,
    output: &mut [T],
    target_width: usize,
    target_height: usize,
    inverse_scale_x: f64,
    inverse_scale_y: f64,
) -> Result<(), &'static str> {
    let channels = source.channels;
    if !(1..=4).contains(&channels) {
        return Err("the picture must have one to four channels");
    }
    if source.width == 0 || source.height == 0 || target_width == 0 || target_height == 0 {
        return Err("the picture and the reduced size must not be empty");
    }
    if output.len() != target_width * target_height * channels {
        return Err("the output buffer has the wrong size");
    }
    if source.stride < source.width * channels
        || source.data.len() < (source.height - 1) * source.stride + source.width * channels
    {
        return Err("the source buffer is too small");
    }
    if !(inverse_scale_x > 0.0 && inverse_scale_y > 0.0) {
        return Err("the scale must be positive");
    }
    if target_width == source.width && target_height == source.height {
        for (y, row) in output.chunks_exact_mut(target_width * channels).enumerate() {
            row.copy_from_slice(source.row(y));
        }
        return Ok(());
    }
    let scale_x = 1.0 / inverse_scale_x;
    let scale_y = 1.0 / inverse_scale_y;
    if scale_x < 1.0 || scale_y < 1.0 {
        return Err("only reductions are supported");
    }
    let iscale_x = scale_x.round_ties_even();
    let iscale_y = scale_y.round_ties_even();
    let fast = (scale_x - iscale_x).abs() < f64::EPSILON && (scale_y - iscale_y).abs() < f64::EPSILON;
    if fast {
        fast_area(source, output, target_width, iscale_x as usize, iscale_y as usize);
    } else {
        general_area(source, output, target_width, target_height, scale_x, scale_y);
    }
    Ok(())
}

fn rows_parallel<T: Sample>(
    output: &mut [T],
    row_len: usize,
    work: usize,
    render: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    if parallel::should_parallel(work) {
        parallel::run(|| {
            output
                .par_chunks_exact_mut(row_len)
                .enumerate()
                .for_each(|(y, row)| render(y, row));
        });
    } else {
        for (y, row) in output.chunks_exact_mut(row_len).enumerate() {
            render(y, row);
        }
    }
}

/// `resizeAreaFast_` with `ResizeAreaFastVec`.
fn fast_area<T: Sample>(
    source: &Picture<'_, T>,
    output: &mut [T],
    target_width: usize,
    scale_x: usize,
    scale_y: usize,
) {
    let channels = source.channels;
    let area = scale_x * scale_y;
    let scale = 1.0f32 / area as f32;
    let source_width = source.width * channels;
    let dwidth1 = (source.width / scale_x) * channels;
    let row_len = target_width * channels;
    // OpenCV's 2 by 2 integer path covers one, three and four channels.
    let quarter = scale_x == 2 && scale_y == 2 && channels != 2;
    let render = |dy: usize, row: &mut [T]| {
        let sy0 = dy * scale_y;
        if sy0 >= source.height {
            row.iter_mut().for_each(|value| *value = T::from_f32(0.0));
            return;
        }
        let w = if sy0 + scale_y <= source.height { dwidth1 } else { 0 };
        let mut dx = 0;
        if quarter && w > 0 {
            let top = source.row(sy0);
            let bottom = source.row(sy0 + 1);
            while dx < w {
                let pixel = dx / channels;
                let channel = dx % channels;
                let index = pixel * 2 * channels + channel;
                let sum = top[index].to_i32()
                    + top[index + channels].to_i32()
                    + bottom[index].to_i32()
                    + bottom[index + channels].to_i32();
                row[dx] = T::from_quarter(sum);
                dx += 1;
            }
        } else {
            while dx < w {
                let pixel = dx / channels;
                let channel = dx % channels;
                let x0 = pixel * scale_x * channels + channel;
                // The offsets run row by row, then across (`ofs`).
                let mut sum = 0.0f32;
                let mut k = 0;
                let value = |k: usize| -> i32 {
                    let sy = k / scale_x;
                    let sx = k % scale_x;
                    source.row(sy0 + sy)[x0 + sx * channels].to_i32()
                };
                while k + 4 <= area {
                    let group = value(k) + value(k + 1) + value(k + 2) + value(k + 3);
                    sum = add_group::<T>(sum, group);
                    k += 4;
                }
                while k < area {
                    sum = add_group::<T>(sum, value(k));
                    k += 1;
                }
                row[dx] = T::from_f32(sum * scale);
                dx += 1;
            }
        }
        // The partial blocks at the right and bottom edges.
        while dx < row_len {
            let pixel = dx / channels;
            let channel = dx % channels;
            let sx0 = pixel * scale_x * channels + channel;
            let mut sum = 0i64;
            let mut count = 0i64;
            if sx0 < source_width {
                for sy in 0..scale_y {
                    if sy0 + sy >= source.height {
                        break;
                    }
                    let line = source.row(sy0 + sy);
                    let mut sx = 0;
                    while sx < scale_x * channels {
                        if sx0 + sx >= source_width {
                            break;
                        }
                        sum += line[sx0 + sx].to_i32() as i64;
                        count += 1;
                        sx += channels;
                    }
                }
            }
            row[dx] = if count == 0 {
                T::from_f32(0.0)
            } else {
                partial_mean::<T>(sum, count)
            };
            dx += 1;
        }
    };
    rows_parallel(output, row_len, output.len() * area, render);
}

/// One step of the fast-path sum. OpenCV keeps the sum as `int` for 8-bit
/// samples and as `float` for 16-bit samples. A float holds an 8-bit sum
/// exactly below 65,793 samples per block, so one float sum serves both.
#[inline]
fn add_group<T: Sample>(sum: f32, group: i32) -> f32 {
    sum + group as f32
}

/// `saturate_cast<T>((float)sum / count)` for a partial edge block.
#[inline]
fn partial_mean<T: Sample>(sum: i64, count: i64) -> T {
    // For 16-bit samples the sum is a float (WT); for 8-bit it is an int.
    let total = sum as f32;
    T::from_f32(total / count as f32)
}

/// `ResizeArea_Invoker`.
fn general_area<T: Sample>(
    source: &Picture<'_, T>,
    output: &mut [T],
    target_width: usize,
    target_height: usize,
    scale_x: f64,
    scale_y: f64,
) {
    let channels = source.channels;
    let xtab = area_table(source.width, target_width, channels, scale_x);
    let ytab = area_table(source.height, target_height, 1, scale_y);
    // The first table entry of each output row.
    let mut starts = vec![0usize; target_height + 1];
    let mut dy = 0;
    for (k, entry) in ytab.iter().enumerate() {
        if k == 0 || entry.target != ytab[k - 1].target {
            starts[dy] = k;
            dy += 1;
        }
    }
    starts[dy] = ytab.len();
    let row_len = target_width * channels;
    // The vector blocks run while `dx + LANES < width`; the scalar tail does
    // the rest.
    let vector_end = if row_len > LANES { (row_len - 1) / LANES * LANES } else { 0 };
    let render = |dy: usize, row: &mut [T]| {
        let mut buffer = vec![0.0f32; row_len];
        let mut sum = vec![0.0f32; row_len];
        for entry in &ytab[starts[dy]..starts[dy + 1]] {
            let beta = entry.alpha;
            let line = source.row(entry.source);
            buffer.iter_mut().for_each(|value| *value = 0.0);
            for cell in &xtab {
                for c in 0..channels {
                    let target = cell.target + c;
                    buffer[target] =
                        scalar_madd(buffer[target], line[cell.source + c].to_f32(), cell.alpha);
                }
            }
            // OpenCV's first entry of a row multiplies (`mul`); a later one
            // adds (`muladd`). The first entry of the first row of a thread
            // adds to zero, which gives the same value.
            for dx in 0..vector_end {
                sum[dx] += beta * buffer[dx];
            }
            for dx in vector_end..row_len {
                sum[dx] = scalar_madd(sum[dx], beta, buffer[dx]);
            }
        }
        for (target, value) in row.iter_mut().zip(&sum) {
            *target = T::from_f32(*value);
        }
    };
    rows_parallel(output, row_len, source.width * source.height * channels, render);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_weights_add_to_one() {
        let table = area_table(10, 3, 1, 10.0 / 3.0);
        let mut sums = [0.0f64; 3];
        for entry in &table {
            sums[entry.target] += entry.alpha as f64;
        }
        for sum in sums {
            assert!((sum - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn two_by_two_rounds_half_up() {
        let data = [1u16, 2, 2, 2];
        let picture = Picture { data: &data, width: 2, height: 2, channels: 1, stride: 2 };
        let mut output = [0u16; 1];
        resize_area(&picture, &mut output, 1, 1, 0.5, 0.5).unwrap();
        assert_eq!(output[0], 2);
    }
}

/// Block averages with any channel count (`nkcolor_block_average_u16`).
pub fn block_average(
    data: &[u16],
    stride: usize,
    channels: usize,
    step: usize,
    output: &mut [u16],
    out_w: usize,
    out_h: usize,
) {
    let count = (step * step) as u64;
    let row_len = out_w * channels;
    let render = |oy: usize, row: &mut [u16]| {
        let mut sums = vec![0u64; row_len];
        for y in oy * step..oy * step + step {
            let line = &data[y * stride..];
            for ox in 0..out_w {
                for x in ox * step..ox * step + step {
                    for c in 0..channels {
                        sums[ox * channels + c] += line[x * channels + c] as u64;
                    }
                }
            }
        }
        for (value, sum) in row.iter_mut().zip(&sums) {
            *value = round_ratio_ties_even(*sum, count);
        }
    };
    rows_parallel(output, row_len, out_w * out_h * count as usize, render);
    let _ = out_h;
}

/// `sum / count` rounded half to even.
fn round_ratio_ties_even(sum: u64, count: u64) -> u16 {
    let quotient = sum / count;
    let remainder = sum % count;
    let twice = remainder * 2;
    let rounded = if twice > count || (twice == count && quotient % 2 == 1) {
        quotient + 1
    } else {
        quotient
    };
    rounded.min(u16::MAX as u64) as u16
}
