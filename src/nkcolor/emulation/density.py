"""Log-density space, and the normalization that makes it scanner-agnostic.

The model (docs/research/02-density-model.md section 1):

    d_k(x) = D_dye,k(x) + c_k        with  c_k = D_base,k - log10(I0_k)

The scanner's per-channel LED strength `I0_k` and the film base density
`D_base,k` collapse into a single unknown additive constant per channel. They
are not separately identifiable - and do not need to be. Anything expressed in
*differences* of density is invariant to `c_k`, which is what delivers the
scan-white-balance and film-base independence the project requires, by
construction rather than by estimation.

`normalize_density` performs that subtraction. Everything downstream must
consume normalized density only; letting an absolute density into the model
reintroduces a dependence on how the LEDs happened to be tuned that day.
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

CHANNEL_NAMES = ("R", "G", "B")


def to_density(
    linear: np.ndarray, floor: Optional[float] = None, effective_bits: int = 14
) -> np.ndarray:
    """Convert linear transmission-proportional values to log10 density.

    D = -log10(I). Values at or below `floor` are clamped, since a scan that
    read zero carries no density information - it only tells you the value fell
    below the noise floor.

    Args:
        linear: array of transmission-proportional values, nominally in [0, 1].
        floor: clamp value. Defaults to one LSB of the converter, which is the
            smallest physically meaningful signal.
        effective_bits: used only to derive the default floor.
    """
    if floor is None:
        floor = 1.0 / float((1 << effective_bits) - 1)
    if floor <= 0:
        raise ValueError("floor must be positive; density of zero is undefined")
    return -np.log10(np.clip(linear, floor, None))


def normalize_density(
    d: np.ndarray,
    reference: Optional[Sequence[float]] = None,
    percentile: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Subtract the per-channel constant `c_k`, giving base-relative density.

    By default the reference is a low percentile of each channel's density -
    the thin end of the negative, which is film base. NegPy's reasoning applies
    here: the thin end is the physically anchored one, because density on real
    film is bounded below by base. (The dense end is scene content and has no
    such anchor, so it is a poor reference.)

    Returns:
        (normalized_density, reference_used). The reference is returned so it
        can be recorded and reused across a roll - see `use_roll_reference`.
    """
    if d.ndim != 3 or d.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) density array, got {d.shape}")

    if reference is None:
        ref = np.array(
            [np.percentile(d[:, :, k], percentile) for k in range(3)], dtype=np.float64
        )
    else:
        ref = np.asarray(reference, dtype=np.float64)
        if ref.shape != (3,):
            raise ValueError(f"reference must have 3 elements, got {ref.shape}")

    return d - ref.reshape(1, 1, 3), ref


def chroma(d_norm: np.ndarray) -> np.ndarray:
    """Per-pixel colour deviation in density space, for neutral gating.

    Defined as the RMS deviation of the three channels from their own mean. A
    perfectly neutral patch has chroma 0 regardless of how dense it is, and -
    because it is built from channel *differences* - it is invariant to `c_k`.
    That invariance is the whole point: it lets us find neutrals without
    knowing the film base or the LED balance.
    """
    mean = d_norm.mean(axis=2, keepdims=True)
    return np.sqrt(((d_norm - mean) ** 2).mean(axis=2))


def luma(d_norm: np.ndarray) -> np.ndarray:
    """Mean density across channels - a density-domain stand-in for lightness.

    Unweighted on purpose. Luminance weights belong to a colorimetric space;
    these are three arbitrary narrowband scanner channels, so an equal-weight
    mean is the honest choice.
    """
    return d_norm.mean(axis=2)


@dataclass
class DensityStats:
    """Per-channel summary of a scan in density space."""

    dmin: np.ndarray  # (3,) thin end, = film base under the normalization
    dmax: np.ndarray  # (3,) dense end
    percentiles: np.ndarray  # (3, len(levels))
    levels: Tuple[float, ...]
    clipped_low: np.ndarray  # (3,) fraction of pixels at or below the floor
    clipped_high: np.ndarray  # (3,) fraction of pixels at full scale

    def range(self) -> np.ndarray:
        return self.dmax - self.dmin


def density_stats(
    linear: np.ndarray,
    effective_bits: int = 14,
    levels: Sequence[float] = (0.01, 0.1, 1, 10, 50, 90, 99, 99.9, 99.99),
) -> DensityStats:
    """Summarize a linear scan in density terms, including clipping."""
    floor = 1.0 / float((1 << effective_bits) - 1)
    d = to_density(linear, floor=floor)

    lv = tuple(float(x) for x in levels)
    pct = np.stack(
        [np.percentile(d[:, :, k], lv) for k in range(3)], axis=0
    )  # (3, len(lv))

    # Clipping is judged on the *linear* data, where full scale is well defined.
    low = np.array([float((linear[:, :, k] <= floor).mean()) for k in range(3)])
    high = np.array([float((linear[:, :, k] >= 1.0).mean()) for k in range(3)])

    return DensityStats(
        dmin=d.min(axis=(0, 1)),
        dmax=d.max(axis=(0, 1)),
        percentiles=pct,
        levels=lv,
        clipped_low=low,
        clipped_high=high,
    )
