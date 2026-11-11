"""Convert a tungsten-balanced negative shot in sunlight (a virtual 85 filter).

The conversion runs on the raw negative, before the explicit pre-calibration
curves and matrix and before Nikon's meter analysis and table builder.

Sunlight gives a 3200K-balanced stock less red and more blue exposure than
the light it was designed for. The shift per layer, relative to green, comes
from Kodak Vision3 500T layer sensitivity under D55 daylight against a 3200K
blackbody (``tools/compute_light_shift.py`` reproduces it). The toggle removes
that shift, so 500T shot in sun matches 250D shot in sun.

An 85 filter acts on exposure. The negative records exposure through the
film's own grey-scale curve, so the conversion slides each channel's density
along that curve: ``new = base + C(C^-1(d - base) + shift)``. ``C`` is Kodak's
500T grey curve above its minimum density, traced from the 2022 data sheet
(``assets/film/kodak-vision3-500t-grey.json``). This module assumes that
scanner density above film base equals Kodak's density above minimum (scale
1). Film base comes from the frame itself. Film base and anything thinner stay
unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Tuple

import numpy as np

from nkcolor.native_core import get_native_core

LIGHT_STATES = ("tungsten", "sunlight")

# log10 exposure added to red, green, blue in the sunlight state. Kodak
# Vision3 500T in D55 daylight gets red -0.213 and blue +0.291 relative to
# green, compared with 3200K. These undo that (+0.71 and -0.97 stop).
SUNLIGHT_SHIFT = np.array([0.213, 0.0, -0.291], dtype=np.float64)

GREY_CURVE_ASSET = (
    Path(__file__).resolve().parents[1] / "assets" / "film" / "kodak-vision3-500t-grey.json"
)

# Below this density above minimum, the traced curve is lost in the flat toe.
# The curve continues below it as a smooth approach to film base.
TOE_DENSITY = 0.01
FS16 = 65535

# Film base finder constants (ported from ecn2.filmbase).
BLOCK_DIVISOR = 400
MIN_BLOCK = 4
TOP_FRACTION = 0.3
RAILED_BLOCK = 0.25


def normalize_light(value: object) -> str:
    text = str(value if value is not None else "tungsten").strip().lower()
    if text not in LIGHT_STATES:
        raise ValueError("the light state must be tungsten or sunlight")
    return text


def shift_for(light: str) -> np.ndarray:
    light = normalize_light(light)
    if light == "tungsten":
        return np.zeros(3, dtype=np.float64)
    return SUNLIGHT_SHIFT.copy()


@dataclass(frozen=True)
class FilmCurve:
    """One channel's density above minimum as a function of log exposure."""

    log_exposure: np.ndarray
    density: np.ndarray
    toe_log_exposure: float
    toe_density: float
    toe_rate: float
    top_slope: float

    @classmethod
    def from_samples(cls, log_exposure, density) -> "FilmCurve":
        x = np.asarray(log_exposure, dtype=np.float64)
        d = np.asarray(density, dtype=np.float64)
        d = d - d.min()
        d = np.maximum.accumulate(d)
        # A tiny ramp keeps the curve strictly rising, so it inverts cleanly.
        d = d + np.arange(d.size) * 1e-9
        start = int(np.flatnonzero(d >= TOE_DENSITY)[0])
        x, d = x[start:], d[start:]
        slope = (d[1] - d[0]) / (x[1] - x[0])
        # Continue below the toe as d = d0 * 10^(k (L - L0)), matched in value
        # and slope. Film base is reached only at zero exposure.
        rate = slope / (d[0] * np.log(10.0))
        tail = max(3, d.size // 10)
        top = np.polyfit(x[-tail:], d[-tail:], 1)[0]
        return cls(x, d, float(x[0]), float(d[0]), float(rate), float(max(top, 1e-3)))

    def forward(self, log_exposure: np.ndarray) -> np.ndarray:
        L = np.asarray(log_exposure, dtype=np.float64)
        out = np.interp(L, self.log_exposure, self.density)
        low = L < self.toe_log_exposure
        out = np.where(
            low,
            self.toe_density * 10.0 ** (self.toe_rate * (L - self.toe_log_exposure)),
            out,
        )
        high = L > self.log_exposure[-1]
        return np.where(high, self.density[-1] + self.top_slope * (L - self.log_exposure[-1]), out)

    def inverse(self, density: np.ndarray) -> np.ndarray:
        d = np.asarray(density, dtype=np.float64)
        safe = np.maximum(d, 1e-300)
        out = np.interp(d, self.density, self.log_exposure)
        low = d < self.toe_density
        out = np.where(
            low,
            self.toe_log_exposure + np.log10(safe / self.toe_density) / self.toe_rate,
            out,
        )
        high = d > self.density[-1]
        return np.where(high, self.log_exposure[-1] + (d - self.density[-1]) / self.top_slope, out)

    def slide(self, density_above_base: np.ndarray, shift: float) -> np.ndarray:
        """Move densities above film base along the curve by ``shift``."""
        d = np.asarray(density_above_base, dtype=np.float64)
        if shift == 0.0:
            return d
        moved = self.forward(self.inverse(np.maximum(d, 0.0)) + shift)
        return np.where(d > 0.0, moved, d)


@lru_cache(maxsize=1)
def grey_curves() -> Tuple[FilmCurve, FilmCurve, FilmCurve]:
    record = json.loads(GREY_CURVE_ASSET.read_text())
    grid = record["log_exposure"]
    return tuple(
        FilmCurve.from_samples(grid, record["density"][name]) for name in ("r", "g", "b")
    )


def code_lut(base_density, shift, curves=None) -> np.ndarray:
    """Return three 65,536-entry tables that convert 16-bit linear codes.

    ``base_density`` is each channel's film base as -log10(code / 65535) in
    the same coordinate as the codes. Code 0 stays 0.
    """
    curves = grey_curves() if curves is None else curves
    base = np.asarray(base_density, dtype=np.float64).reshape(3)
    shift = np.asarray(shift, dtype=np.float64).reshape(3)
    codes = np.arange(FS16 + 1, dtype=np.float64)
    density = -np.log10(np.maximum(codes, 1.0) / FS16)
    tables = np.empty((3, FS16 + 1), dtype=np.uint16)
    for channel in range(3):
        if shift[channel] == 0.0:
            tables[channel] = np.arange(FS16 + 1, dtype=np.uint16)
            continue
        above = density - base[channel]
        moved = curves[channel].slide(above, float(shift[channel]))
        values = np.rint(FS16 * 10.0 ** (-(base[channel] + moved)))
        table = np.clip(values, 0, FS16).astype(np.uint16)
        table[0] = 0
        tables[channel] = table
    return tables


def apply_lut_python(pixels: np.ndarray, tables: np.ndarray) -> np.ndarray:
    """The Python reference of ``apply_lut``, for the tests."""
    image = np.asarray(pixels)
    out = np.empty(image.shape[:-1] + (3,), dtype=np.uint16)
    for channel in range(3):
        out[..., channel] = tables[channel][image[..., channel]]
    return out


def apply_lut(pixels: np.ndarray, tables: np.ndarray) -> np.ndarray:
    """Apply per-channel 16-bit tables to the first three channels of a uint16 image.

    The native library runs it with ``rgb16_lut`` (user direction,
    2026-11-11). The output is the same as ``apply_lut_python``, byte for
    byte. ``tables`` holds three rows of uint16 values, one row per channel.
    """
    native = get_native_core("light_conversion")
    if native is None:
        return apply_lut_python(pixels, tables)
    image = np.asarray(pixels)
    lookup = np.asarray(tables)
    if image.dtype.kind != "u" or image.dtype.itemsize != 2 or image.ndim < 1 or image.shape[-1] < 3:
        raise TypeError("the light conversion needs a uint16 image with three or more channels")
    if lookup.dtype.kind != "u" or lookup.dtype.itemsize != 2:
        raise TypeError("the light conversion tables must be uint16")
    return native.optimized_rgb16_lut(image[..., :3], lookup)


def find_film_base(linear: np.ndarray) -> np.ndarray:
    """Return each channel's film base as a linear value in [0, 1].

    Ported from ``ecn2.filmbase.find``. No pixel can be less dense than film
    base in any channel, so blocks are ranked by their weakest channel against
    that channel's own headroom. The image must be the uncropped scan, which
    holds the unexposed strip at the frame edge. Saturated blocks (holes,
    bare light) are dropped before ranking.
    """
    a = np.asarray(linear, dtype=np.float64)[..., :3]
    h, w = a.shape[:2]
    n = max(MIN_BLOCK, int(round(min(h, w) / BLOCK_DIVISOR)))
    a = a[: h // n * n, : w // n * n]
    ceiling = a.reshape(-1, 3).max(axis=0)
    blocks = a.reshape(h // n, n, w // n, n, 3)
    means = blocks.mean(axis=(1, 3)).reshape(-1, 3)
    railed = (blocks >= ceiling.reshape(1, 1, 1, 1, 3) - 1e-12).any(-1).mean(axis=(1, 3)).reshape(-1)
    if means.shape[0] < 20:
        return ceiling
    ref = np.percentile(means, 99.9, axis=0)
    rank = (means / np.maximum(ref, 1e-9)).min(axis=1)
    usable = railed <= RAILED_BLOCK
    if usable.sum() >= 50:
        keep = usable & (rank >= np.percentile(rank[usable], 100 - TOP_FRACTION))
    else:
        keep = rank >= np.percentile(rank, 100 - TOP_FRACTION)
    return np.median(means[keep], axis=0)


def film_base_density(source16: np.ndarray) -> np.ndarray:
    """Film base density, -log10(linear), of a 16-bit uncropped scan."""
    linear = np.asarray(source16, dtype=np.float64)[..., :3] / FS16
    base = find_film_base(linear)
    return -np.log10(np.clip(base, 1.0 / FS16, 1.0))


__all__ = [
    "LIGHT_STATES",
    "SUNLIGHT_SHIFT",
    "FilmCurve",
    "apply_lut",
    "apply_lut_python",
    "code_lut",
    "film_base_density",
    "find_film_base",
    "grey_curves",
    "normalize_light",
    "shift_for",
]
