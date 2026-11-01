"""Reading scanner TIFFs without trusting the container's declared bit depth.

The Coolscan V ED (LS-50) has a 14-bit A/D converter but writes a 48-bit
(16-bit-per-channel) TIFF; the spare 6 bits are unused. The LS-8000 is likewise
14-bit. So the container depth tells you nothing useful about the real data, and
hardcoding 65535 would silently mis-scale everything.

Two ways a 14-bit value can land in a 16-bit word:

  left-aligned   value = raw << 2   -> every value is a multiple of 4, max 65532
  right-aligned  value = raw        -> values are 0..16383, no common factor

We detect which by taking the GCD of the sample values. This is exact for the
left-aligned case. For the right-aligned case we can only infer the depth from
the largest value actually present, which is a heuristic: a scan that never gets
near full scale looks like a lower bit depth than it is. `BitLayout.confident`
records the difference, and `read_scan(effective_bits=...)` lets you override.

Note on why this matters less than it looks: a global scale factor on all
channels is a *constant* in log density, and the model in docs/research/02-density-model.md
is invariant to per-channel constants. So getting the scale wrong does not bias
the fitted correction. It matters for two other things:

  1. clipping detection - we need the true full-scale value to know if a channel
     railed, and clipped data is not recoverable;
  2. reporting densities as numbers a human can compare to published figures.
"""

from dataclasses import dataclass
from functools import reduce
from math import gcd
from typing import Optional, Tuple

import numpy as np
import tifffile


@dataclass(frozen=True)
class BitLayout:
    """How the meaningful bits sit inside the container word."""

    container_bits: int
    effective_bits: int
    shift: int  # left-shift applied by the writer; 0 for right-aligned data
    confident: bool  # False when effective_bits was inferred from observed max
    observed_max: int

    @property
    def full_scale(self) -> int:
        """The integer value corresponding to full transmission."""
        return ((1 << self.effective_bits) - 1) << self.shift

    def __str__(self) -> str:
        align = f"left-aligned <<{self.shift}" if self.shift else "right-aligned"
        hedge = "" if self.confident else " (inferred from observed max)"
        return (
            f"{self.effective_bits}-bit in {self.container_bits}-bit container, "
            f"{align}, full scale {self.full_scale}{hedge}"
        )


@dataclass
class ScanData:
    """A scan normalized to linear [0, 1] transmission-proportional floats.

    `linear` is *proportional* to transmitted intensity, not absolute
    transmission - the proportionality constant is unknown per channel (LED
    strength) and deliberately so. See docs/research/02-density-model.md section 1.1.
    """

    linear: np.ndarray  # float64, (H, W, 3), nominally [0, 1]
    layout: BitLayout
    path: Optional[str] = None
    black_level: float = 0.0  # in the same normalized units, already subtracted

    @property
    def shape(self) -> Tuple[int, int, int]:
        return self.linear.shape  # type: ignore[return-value]


def _sample(a: np.ndarray, n: int = 200_000, seed: int = 0) -> np.ndarray:
    """A deterministic flat subsample, for cheap whole-image statistics."""
    flat = a.reshape(-1)
    if flat.size <= n:
        return flat
    step = flat.size // n
    return flat[::step]


def detect_bit_layout(
    a: np.ndarray, effective_bits: Optional[int] = None
) -> BitLayout:
    """Work out the real bit depth and alignment of integer image data."""
    if not np.issubdtype(a.dtype, np.integer):
        raise TypeError(f"expected integer image data, got {a.dtype}")

    container_bits = a.dtype.itemsize * 8
    observed_max = int(a.max())

    sample = _sample(a)
    nonzero = sample[sample != 0]
    if nonzero.size == 0:
        # Entirely black. Nothing to infer; trust the container.
        return BitLayout(container_bits, effective_bits or container_bits, 0, False, 0)

    # GCD over the sample. A left-shifted writer leaves a power-of-two factor.
    common = reduce(gcd, (int(v) for v in nonzero[:4096]), 0)
    shift = 0
    if common > 1 and (common & (common - 1)) == 0:  # power of two
        shift = common.bit_length() - 1
        shift = min(shift, container_bits - 1)

    if effective_bits is not None:
        return BitLayout(container_bits, effective_bits, shift, True, observed_max)

    if shift:
        # Exact: the writer told us by leaving the low bits clear.
        return BitLayout(
            container_bits, container_bits - shift, shift, True, observed_max
        )

    # Right-aligned. All we can do is infer from the largest value present.
    inferred = max(1, int(observed_max).bit_length())
    # Snap up to a plausible converter depth rather than reporting e.g. 13 bits.
    for candidate in (8, 10, 12, 14, 16, 32):
        if inferred <= candidate:
            inferred = candidate
            break
    confident = inferred == container_bits
    return BitLayout(container_bits, inferred, 0, confident, observed_max)


def read_scan(
    path: str,
    effective_bits: Optional[int] = None,
    black_level: float = 0.0,
) -> ScanData:
    """Read a scanner TIFF into linear floats.

    Args:
        path: 3-channel TIFF from the scanner, with no tone curve applied.
        effective_bits: override the detected bit depth.
        black_level: sensor dark offset, in raw integer units. Subtracted
            *before* normalization because - unlike LED imbalance - a dark
            offset is additive in intensity and so is NOT absorbed by the
            per-channel density constant. See docs/research/02-density-model.md 1.2.
    """
    arr = tifffile.imread(path)
    arr = np.asarray(arr)

    if arr.ndim == 2:
        raise ValueError(
            f"{path}: single-channel image; this pipeline needs 3-channel RGB"
        )
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"{path}: expected (H, W, 3+), got shape {arr.shape}")
    if arr.shape[2] > 3:
        # Some scanners emit an IR channel alongside RGB. Keep RGB only.
        arr = arr[:, :, :3]

    if np.issubdtype(arr.dtype, np.floating):
        raise TypeError(
            f"{path}: float TIFF. Bit layout detection needs integer data; "
            "pass the scanner's original integer output."
        )

    layout = detect_bit_layout(arr, effective_bits)

    linear = arr.astype(np.float64) - black_level
    denom = float(layout.full_scale) - black_level
    if denom <= 0:
        raise ValueError(
            f"{path}: black_level {black_level} is at or above full scale "
            f"{layout.full_scale}"
        )
    linear /= denom

    return ScanData(
        linear=linear,
        layout=layout,
        path=path,
        black_level=black_level / denom if denom else 0.0,
    )
