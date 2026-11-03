//! NumPy's own arithmetic order for the operations the roll analysis and the
//! banding measurement use (2026-11-03), so the Rust ports give the values
//! the Python reference gives with NumPy 2. Each function says which NumPy
//! operation it reproduces.

/// `np.add.reduce` of a contiguous float64 array: NumPy sums blocks of 8192
/// values by pairwise summation and adds the block sums in order to 0.
pub fn sum(values: &[f64]) -> f64 {
    let mut total = 0.0;
    for chunk in values.chunks(8192) {
        total += pairwise(chunk);
    }
    total
}

/// NumPy's `pairwise_sum` for one block.
fn pairwise(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        let mut result = -0.0;
        for value in values {
            result += value;
        }
        result
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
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
        pairwise(&values[..half]) + pairwise(&values[half..])
    }
}

/// `np.mean` of a contiguous float64 array.
pub fn mean(values: &[f64]) -> f64 {
    sum(values) / values.len() as f64
}

/// `np.var` (ddof 0) of a contiguous float64 array.
pub fn var(values: &[f64]) -> f64 {
    let centre = mean(values);
    let squares: Vec<f64> = values
        .iter()
        .map(|value| {
            let x = value - centre;
            x * x
        })
        .collect();
    sum(&squares) / values.len() as f64
}

/// `np.median` of float64 values: the middle value, or the mean of the two
/// middle values (NumPy adds them, then divides by 2). The slice is reordered.
pub fn median(values: &mut [f64]) -> f64 {
    let n = values.len();
    let half = n / 2;
    let (_, high, _) = values.select_nth_unstable_by(half, f64::total_cmp);
    let high = *high;
    if n % 2 == 1 {
        return high;
    }
    let low = values[..half].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (low + high) / 2.0
}

/// `np.percentile(values, q)` with the default linear method (NumPy 1.22 and
/// later). The slice is reordered.
pub fn percentile(values: &mut [f64], q: f64) -> f64 {
    let n = values.len();
    let quantile = q / 100.0;
    let virtual_index = (n as f64 - 1.0) * quantile;
    let previous = (virtual_index.floor() as isize).clamp(0, n as isize - 1) as usize;
    let next = (previous + 1).min(n - 1);
    let gamma = virtual_index - previous as f64;
    let (_, a, _) = values.select_nth_unstable_by(previous, f64::total_cmp);
    let a = *a;
    let b = if next == previous {
        a
    } else {
        values[previous + 1..]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    };
    lerp(a, b, gamma)
}

/// NumPy's `_lerp`, which counts from the nearer end.
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let difference = b - a;
    if t >= 0.5 {
        b - difference * (1.0 - t)
    } else {
        a + difference * t
    }
}

/// `np.linspace(start, stop, count)` with the end point.
pub fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    let div = (count - 1) as f64;
    let delta = stop - start;
    let step = delta / div;
    let mut values: Vec<f64> = (0..count)
        .map(|i| {
            if step == 0.0 {
                (i as f64) / div * delta + start
            } else {
                (i as f64) * step + start
            }
        })
        .collect();
    if count > 1 {
        values[count - 1] = stop;
    }
    values
}

/// `np.searchsorted(edges, value, side="right")`.
pub fn search_right(edges: &[f64], value: f64) -> usize {
    edges.partition_point(|edge| *edge <= value)
}

/// `np.searchsorted(edges, value, side="left")`.
pub fn search_left(edges: &[f64], value: f64) -> usize {
    edges.partition_point(|edge| *edge < value)
}

/// `np.interp(x, xp, fp)` for increasing `xp`. NumPy's C loop computes
/// `slope * (x - xp[j]) + fp[j]` in one expression; its arm64 build fuses
/// that into one multiply-add, its x86-64 build does not.
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if n == 1 {
        return fp[0];
    }
    if x.is_nan() {
        return x;
    }
    if x < xp[0] {
        return fp[0];
    }
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    let j = search_right(xp, x) - 1;
    if j == n - 1 || xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let mut value = multiply_add(slope, x - xp[j], fp[j]);
    if value.is_nan() {
        value = multiply_add(slope, x - xp[j + 1], fp[j + 1]);
        if value.is_nan() && fp[j] == fp[j + 1] {
            value = fp[j];
        }
    }
    value
}

#[inline]
fn multiply_add(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a * b + c
    }
}

/// `np.round` (half to even) of a float64.
#[inline]
pub fn round_even(value: f64) -> f64 {
    value.round_ties_even()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_and_percentile_follow_numpy() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
        let mut values: Vec<f64> = (0..11).map(f64::from).collect();
        assert_eq!(percentile(&mut values, 50.0), 5.0);
        assert_eq!(percentile(&mut values, 2.0), 0.2);
    }

    #[test]
    fn linspace_ends_on_stop() {
        let values = linspace(-1.2, 1.2, 241);
        assert_eq!(values[0], -1.2);
        assert_eq!(values[240], 1.2);
    }

    #[test]
    fn interp_holds_the_ends() {
        let xp = [0.0, 2.0, 5.0];
        let fp = [1.0, 3.0, -1.0];
        assert_eq!(interp(-1.0, &xp, &fp), 1.0);
        assert_eq!(interp(1.0, &xp, &fp), 2.0);
        assert_eq!(interp(5.0, &xp, &fp), -1.0);
        assert_eq!(interp(9.0, &xp, &fp), -1.0);
    }
}
