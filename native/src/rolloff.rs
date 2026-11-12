//! The shadow colour roll-off (user direction, 2026-11-12). The reference is
//! `nkcolor.nikon.precalibration.shadow_rolloff`; this file has no crate
//! dependencies, so the browser module compiles the same source.
//!
//! Each channel's pre-calibration density goes to Nikon's exposure above
//! film base on Nikon's fixed curve; the three move toward their mean m by
//! w = 1 - 1 / (1 + x + x^2/2 + x^3/6), x = max(m, 0) / `SCALE`; then back
//! to density. Plain float64 steps in the reference's order give the same
//! bits.

/// Nikon's exposure scale of the roll-off (`SHADOW_ROLLOFF_SCALE`).
pub const SCALE: f64 = 0.5;

/// One frame's roll-off: per channel Nikon's curve from its corner up
/// (density knots, exposure knots), its straight end slope, and the film
/// base in the builder's density scale.
pub struct Rolloff {
    pub density: [Vec<f64>; 3],
    pub exposure: [Vec<f64>; 3],
    pub slopes: [f64; 3],
    pub base: [f64; 3],
    pub starts: [f64; 3],
}

/// The reference's `_interpolate`: piecewise linear from `xs` to `ys`,
/// straight past both ends. `ys_per_x` gives the end slope as y per x;
/// otherwise `xs_per_y` gives it as x per y.
fn interpolate(value: f64, xs: &[f64], ys: &[f64], ys_per_x: Option<f64>, xs_per_y: f64) -> f64 {
    let n = xs.len();
    if value < xs[0] {
        return match ys_per_x {
            Some(slope) => ys[0] + slope * (value - xs[0]),
            None => ys[0] + (value - xs[0]) / xs_per_y,
        };
    }
    if value > xs[n - 1] {
        return match ys_per_x {
            Some(slope) => ys[n - 1] + slope * (value - xs[n - 1]),
            None => ys[n - 1] + (value - xs[n - 1]) / xs_per_y,
        };
    }
    let right = xs.partition_point(|&x| x <= value);
    let j = right.saturating_sub(1).min(n - 2);
    ys[j] + (value - xs[j]) * (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j])
}

impl Rolloff {
    /// Read the packed values: counts (3), slopes (3), base (3), then each
    /// channel's knots as (density, exposure) pairs. None when they do not
    /// fit.
    pub fn from_packed(values: &[f64]) -> Option<Rolloff> {
        if values.len() < 9 {
            return None;
        }
        let counts = [values[0] as usize, values[1] as usize, values[2] as usize];
        if counts.iter().any(|&n| n < 2) || values.len() != 9 + 2 * (counts[0] + counts[1] + counts[2]) {
            return None;
        }
        let slopes = [values[3], values[4], values[5]];
        let base = [values[6], values[7], values[8]];
        let mut density: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut exposure: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut start = 9usize;
        for c in 0..3 {
            for k in 0..counts[c] {
                density[c].push(values[start + 2 * k]);
                exposure[c].push(values[start + 2 * k + 1]);
            }
            start += 2 * counts[c];
        }
        let mut starts = [0.0f64; 3];
        for c in 0..3 {
            starts[c] = interpolate(base[c], &density[c], &exposure[c], None, slopes[c]);
        }
        Some(Rolloff { density, exposure, slopes, base, starts })
    }

    /// The roll-off of one pixel's float32 density above the reference.
    pub fn apply(&self, density: [f32; 3]) -> [f32; 3] {
        let mut exposures = [0.0f64; 3];
        for c in 0..3 {
            let reading = interpolate(
                self.base[c] + density[c] as f64,
                &self.density[c],
                &self.exposure[c],
                None,
                self.slopes[c],
            );
            exposures[c] = reading - self.starts[c];
        }
        let mean = (exposures[0] + exposures[1] + exposures[2]) / 3.0;
        let t = mean.max(0.0) / SCALE;
        let weight = 1.0 - 1.0 / (1.0 + t + t * t / 2.0 + t * t * t / 6.0);
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let moved = mean + (exposures[c] - mean) * weight;
            let value = interpolate(
                self.starts[c] + moved,
                &self.exposure[c],
                &self.density[c],
                Some(self.slopes[c]),
                0.0,
            );
            out[c] = (value - self.base[c]) as f32;
        }
        out
    }
}
