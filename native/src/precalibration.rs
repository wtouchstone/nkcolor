//! Per-pixel steps before Nikon's tables (2026-11-03): the scan put at Nikon
//! Scan's exposures (`capture.to_nikon_exposures`), the pre-calibration
//! density curves and crosstalk matrix (`precalibration.correct_linear`), and
//! the scan-code conversion around it (`inversion.NikonRenderer
//! .corrected_codes`). Every value is computed in the precision and order of
//! the Python reference, which works in float32 here (float64 for the
//! exposure scale).

use crate::edit::{curve_slopes, evaluate_curve};
use crate::parallel;
pub use crate::rolloff::Rolloff;
use rayon::prelude::*;

/// A strided RGB view, strides in samples.
#[derive(Clone, Copy)]
pub struct Pixels {
    pub data: *const u16,
    pub width: usize,
    pub row_stride: usize,
    pub pixel_stride: usize,
}

unsafe impl Send for Pixels {}
unsafe impl Sync for Pixels {}

/// Rows of the scan read for each block of `scale_exposures`.
const SCALE_BLOCK_ROWS: usize = 256;

/// `to_nikon_exposures`: each channel times its factor in float64, rounded
/// half to even and clipped. `output` is contiguous height * width * 3.
///
/// The source is often the scan file mapped into memory, so reading it is
/// reading the disk. The calling thread copies each block of rows in file
/// order; only then do the worker threads scale the copy. Until 2026-11-05
/// the worker threads read rows from far-apart places in the file at once:
/// on a Windows hard disk each 375 MB scan took about 40 s, and every other
/// native step waited behind it for the same worker threads.
pub fn scale_exposures(source: Pixels, factors: [f64; 3], output: &mut [u16]) {
    let line = source.width * 3;
    if line == 0 {
        return;
    }
    // Every input sample is a u16 (0..=65535), so a 65536-entry table per
    // channel reproduces `(v as f64 * factor).round_ties_even().clamp(...)`
    // bit for bit with zero per-pixel floating-point work.
    let mut luts = [[0u16; 65536]; 3];
    for c in 0..3 {
        let factor = factors[c];
        let table = &mut luts[c];
        for (value, slot) in table.iter_mut().enumerate() {
            *slot = (value as f64 * factor).round_ties_even().clamp(0.0, 65535.0) as u16;
        }
    }
    let (lut0, lut1, lut2) = (&luts[0], &luts[1], &luts[2]);
    let apply = |(values, out): (&[u16], &mut [u16])| {
        for (src, dst) in values.chunks_exact(3).zip(out.chunks_exact_mut(3)) {
            dst[0] = lut0[src[0] as usize];
            dst[1] = lut1[src[1] as usize];
            dst[2] = lut2[src[2] as usize];
        }
    };
    let contiguous_rows = source.pixel_stride == 3 && source.row_stride >= line;
    let mut staged: Vec<u16> = vec![0u16; line * SCALE_BLOCK_ROWS];
    for (block, lines) in output.chunks_mut(line * SCALE_BLOCK_ROWS).enumerate() {
        let first = block * SCALE_BLOCK_ROWS;
        let rows = lines.len() / line;
        let active = &mut staged[..rows * line];
        // Copy in file order on the calling thread so memmapped files do
        // sequential disk I/O rather than multi-thread random seeks.
        if contiguous_rows && source.row_stride == line {
            // SAFETY: caller validated source covers height * width * 3.
            let slice = unsafe {
                std::slice::from_raw_parts(source.data.add(first * source.row_stride), rows * line)
            };
            active.copy_from_slice(slice);
        } else if contiguous_rows {
            for r in 0..rows {
                let row_slice = unsafe {
                    std::slice::from_raw_parts(
                        source.data.add((first + r) * source.row_stride),
                        line,
                    )
                };
                active[r * line..(r + 1) * line].copy_from_slice(row_slice);
            }
        } else {
            let pstride = source.pixel_stride;
            for r in 0..rows {
                let row_ptr = unsafe { source.data.add((first + r) * source.row_stride) };
                let dst_row = &mut active[r * line..(r + 1) * line];
                for (col, dst) in dst_row.chunks_exact_mut(3).enumerate() {
                    let px = unsafe { row_ptr.add(col * pstride) };
                    dst[0] = unsafe { *px };
                    dst[1] = unsafe { *px.add(1) };
                    dst[2] = unsafe { *px.add(2) };
                }
            }
        }
        if parallel::should_parallel(active.len()) {
            parallel::run(|| active.par_chunks(line).zip(lines.par_chunks_mut(line)).for_each(apply));
        } else {
            active.chunks(line).zip(lines.chunks_mut(line)).for_each(apply);
        }
    }
}

/// The pre-calibration controls for one render.
pub struct Correction {
    pub floor: f32,
    pub reference: [f32; 3],
    pub span: [f32; 3],
    pub bounds: Option<[[f32; 2]; 3]>,
    pub matrix: [[f32; 3]; 3],
    pub curves: [Option<(Vec<[f32; 2]>, Vec<f32>)>; 3],
    /// The shadow colour roll-off (`rolloff.rs`), or None when it is off.
    pub rolloff: Option<Rolloff>,
}

impl Correction {
    pub fn new(
        bits: u32,
        reference: [f32; 3],
        span: [f32; 3],
        bounds: Option<[[f32; 2]; 3]>,
        matrix: [[f32; 3]; 3],
        curves: [Option<Vec<[f32; 2]>>; 3],
        rolloff: Option<Rolloff>,
    ) -> Self {
        let curves = curves.map(|points| {
            points.map(|points| {
                let slopes = curve_slopes(&points);
                (points, slopes)
            })
        });
        Correction {
            floor: (1.0f64 / ((1u64 << bits) - 1) as f64) as f32,
            reference,
            span,
            bounds,
            matrix,
            curves,
            rolloff,
        }
    }

    #[inline]
    fn curve(&self, channel: usize, value: f32) -> f32 {
        match &self.curves[channel] {
            Some((points, slopes)) => evaluate_curve(value, points, slopes),
            None => value,
        }
    }

    /// `correct_linear` for one pixel of linear values.
    #[inline]
    pub fn pixel(&self, linear: [f32; 3]) -> [f32; 3] {
        let mut relative = [0.0f32; 3];
        for c in 0..3 {
            let density = -(linear[c].max(self.floor).min(1.0)).log10();
            relative[c] = match self.bounds {
                None => {
                    let normalized = (density - self.reference[c]) / self.span[c];
                    self.curve(c, normalized) * self.span[c]
                }
                Some(bounds) => {
                    let low = bounds[c][0];
                    let width = bounds[c][1] - bounds[c][0];
                    let normalized = ((density - self.reference[c]) - low) / width;
                    low + self.curve(c, normalized) * width
                }
            };
        }
        let mut mixed = [0.0f32; 3];
        for o in 0..3 {
            let m = self.matrix[o];
            mixed[o] = m[0] * relative[0] + m[1] * relative[1] + m[2] * relative[2];
        }
        if let Some(rolloff) = &self.rolloff {
            mixed = rolloff.apply(mixed);
        }
        let mut out = [0.0f32; 3];
        for o in 0..3 {
            let corrected = mixed[o] + self.reference[o];
            out[o] = 10.0f32.powf(-corrected).clamp(0.0, 1.0);
        }
        out
    }
}

/// Each pixel costs a log and a power per channel, so a sample of a few
/// thousand pixels already gains from threads (the shared rule waits for a
/// million values).
const PARALLEL_PIXELS: usize = 16_384;

#[inline]
fn split(pixels: usize) -> bool {
    pixels >= PARALLEL_PIXELS && parallel::threads() > 1
}

/// `correct_linear` over contiguous float32 RGB values.
pub fn correct_linear(correction: &Correction, values: &[f32], output: &mut [f32]) {
    let work = |(source, target): (&[f32], &mut [f32])| {
        let fixed = correction.pixel([source[0], source[1], source[2]]);
        target.copy_from_slice(&fixed);
    };
    if split(values.len() / 3) {
        parallel::run(|| values.par_chunks(3).zip(output.par_chunks_mut(3)).for_each(work));
    } else {
        values.chunks(3).zip(output.chunks_mut(3)).for_each(work);
    }
}

/// `corrected_codes` with pre-calibration controls: scan codes scaled to the
/// scanner's sample depth, corrected, and scaled back.
pub fn corrected_codes(
    correction: &Correction,
    source: &[u16],
    output: &mut [u16],
    source_scale: f32,
    exposure_ratio: [f32; 3],
    native_max: u32,
) {
    let maximum = native_max as f32;
    let work = |(pixel, target): (&[u16], &mut [u16])| {
        let mut linear = [0.0f32; 3];
        for c in 0..3 {
            let native = (pixel[c] as f32 * source_scale) * exposure_ratio[c];
            let code = native.floor().clamp(0.0, maximum);
            linear[c] = code / maximum;
        }
        let fixed = correction.pixel(linear);
        for c in 0..3 {
            target[c] = (fixed[c] * maximum).round_ties_even() as u16;
        }
    };
    if split(source.len() / 3) {
        parallel::run(|| source.par_chunks(3).zip(output.par_chunks_mut(3)).for_each(work));
    } else {
        source.chunks(3).zip(output.chunks_mut(3)).for_each(work);
    }
}

/// The percentiles behind `frame_context.density_reference` (0.1) and
/// `density_span` (99.9): per channel, of the density inside the analysis
/// rectangle of one meter image. NumPy 2 interpolates a float32 percentile in
/// float32, NumPy 1 in float64; `float64` picks NumPy 1's way, so each Python
/// keeps its own values. Each value is returned exactly, as float64.
pub fn meter_percentiles(
    linear: &[f32],
    width: usize,
    rect: [usize; 4],
    float64: bool,
) -> ([f64; 3], [f64; 3]) {
    let [row0, column0, row1, column1] = rect;
    let floor = (1.0f64 / 65535.0) as f32;
    let mut low = [0.0f64; 3];
    let mut high = [0.0f64; 3];
    for channel in 0..3 {
        let mut density: Vec<f32> = Vec::with_capacity((row1 - row0 + 1) * (column1 - column0 + 1));
        for row in row0..=row1 {
            for column in column0..=column1 {
                let value = linear[(row * width + column) * 3 + channel];
                density.push(-(value.max(floor).min(1.0)).log10());
            }
        }
        low[channel] = percentile_f32(&mut density, 0.1, float64);
        high[channel] = percentile_f32(&mut density, 99.9, float64);
    }
    (low, high)
}

/// `np.percentile` (linear) of float32 values, interpolated in float32
/// (NumPy 2) or float64 (NumPy 1). The slice is reordered.
fn percentile_f32(values: &mut [f32], q: f64, float64: bool) -> f64 {
    let n = values.len();
    // NumPy 2 divides q by a float32 100 for float32 data, so the position
    // and its fraction are float32 too; NumPy 1 used float64.
    let (virtual_index, gamma32) = if float64 {
        ((n as f64 - 1.0) * (q / 100.0), 0.0f32)
    } else {
        let position = (n - 1) as f32 * (q as f32 / 100.0f32);
        (position as f64, position - position.floor())
    };
    let previous = (virtual_index.floor() as isize).clamp(0, n as isize - 1) as usize;
    let next = (previous + 1).min(n - 1);
    let gamma = virtual_index - previous as f64;
    let (_, a, _) = values.select_nth_unstable_by(previous, f32::total_cmp);
    let a = *a;
    let b = if next == previous {
        a
    } else {
        values[previous + 1..].iter().copied().fold(f32::INFINITY, f32::min)
    };
    if float64 {
        let (a, b) = (a as f64, b as f64);
        let difference = b - a;
        if gamma >= 0.5 { b - difference * (1.0 - gamma) } else { a + difference * gamma }
    } else {
        let t = gamma32;
        let difference = b - a;
        (if t >= 0.5 { b - difference * (1.0 - t) } else { a + difference * t }) as f64
    }
}
