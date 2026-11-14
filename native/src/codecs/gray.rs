//! Nikon Scan's Grayscale picture (2026-11-13).
//!
//! User request, 2026-11-13: "build the output for grayscale. that is useful
//! for smaller tiffs for bw instead of 3 channel waste". Nikon Scan scans RGB
//! and makes gray on the host with CMS off: `StdFilters2.dll`, "No-CMS
//! ColorSpace Filter", `CStratoFilterColorSpace::ProcessTile` (`0x1001a9a0`,
//! the RGB to gray case at `0x1001ae91`) computes `(2 R + 5 G + B) >> 3` in
//! integers. The sum fits in 19 bits, so it cannot overflow.
//! `docs/research/37-grayscale-output.md` has the evidence.

/// A sample type the conversion takes: 8 or 16 bits.
pub trait Sample: Copy + Send + Sync {
    fn wide(self) -> u32;
    fn narrow(value: u32) -> Self;
}

impl Sample for u8 {
    fn wide(self) -> u32 {
        self as u32
    }
    fn narrow(value: u32) -> Self {
        value as u8
    }
}

impl Sample for u16 {
    fn wide(self) -> u32 {
        self as u32
    }
    fn narrow(value: u32) -> Self {
        value as u16
    }
}

/// One gray sample per RGB pixel of `rgb` (red, green, blue in memory).
pub fn from_rgb<T: Sample>(rgb: &[T]) -> Vec<T> {
    rgb.chunks_exact(3)
        .map(|pixel| T::narrow((2 * pixel[0].wide() + 5 * pixel[1].wide() + pixel[2].wide()) >> 3))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_weights_are_two_five_one_eighths_rounded_down() {
        assert_eq!(from_rgb(&[8u8, 0, 0, 0, 8, 0, 0, 0, 8]), vec![2, 5, 1]);
        assert_eq!(from_rgb(&[255u8, 255, 255, 1, 1, 1]), vec![255, 1]);
        assert_eq!(from_rgb(&[65535u16, 65535, 65535, 0, 0, 7]), vec![65535, 0]);
    }
}
