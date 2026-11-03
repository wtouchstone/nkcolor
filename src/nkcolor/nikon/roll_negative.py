"""Roll film base and roll-measured slope match for the raw negative.

Both run on the raw negative, before the explicit pre-calibration curves and
matrix and before Nikon's meter analysis and table builder.

Film base. Each frame's base is found in its uncropped scan (``find_film_base``,
ported from ``ecn2.filmbase.find`` with its quality checks). It is stored as an
exposure-normalized density, ``-log10(linear) + log10(scan exposure)``, so
frames scanned at different exposures are comparable. A channel of a frame
counts when the finder's population is uniform and less than half of that
channel's base region sits at full scale. The roll base is the per-channel
median over the frames that count. A channel with no counting frame has no
roll value; callers then use the frame's own reading and flag it.

Slope match. Nikon's fixed curves assume a slope for each channel (the
scanner's characteristic table). A channel whose density range is short for
that slope cannot reach both the shared black and white points. The roll
measurement pools picture pixels of every frame per channel, takes each
channel's own 99.9th percentile as its high point, and divides the range from
film base by Nikon's slope. The factor that makes every channel span as many
stops as green stretches density above film base. Green stays at 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import light_conversion
from .grey_line import GreyPath

FS16 = 65535
SLOPE_MODES = ("off", "roll")

# Film base finder constants (from ecn2.filmbase).
MIN_BLOCK = 4
BLOCK_DIVISOR = 400
TOP_FRACTION = 0.3
CLIP_MARGIN = 0.995
RAILED_LIMIT = 0.10
RAILED_BLOCK = 0.25
SPREAD_LIMIT = 0.15
# A channel counts for the roll base when less than this share of its base
# region sits at full scale. Below one half, the median is still exact.
COUNT_CLIPPED_LIMIT = 0.5
FULL_SCALE = 0.999

# Slope match.
HIGH_PERCENTILE = 99.9
PICTURE_ROWS = (0.06, 0.94)
PICTURE_COLUMNS = (0.02, 0.97)


def normalize_slope_mode(value: object) -> str:
    text = str(value if value is not None else "off").strip().lower()
    if text not in SLOPE_MODES:
        raise ValueError("the slope match mode must be off or roll")
    return text


@dataclass(frozen=True)
class FilmBaseReading:
    """One frame's film base: linear value, quality, and per-channel clipping."""

    value: np.ndarray
    ok: bool
    reason: str
    structural_failure: bool
    clipped: np.ndarray

    def counts(self) -> np.ndarray:
        """Return which channels may enter the roll base."""
        if self.structural_failure:
            return np.zeros(3, dtype=bool)
        return np.asarray(self.clipped, dtype=np.float64) < COUNT_CLIPPED_LIMIT


def find_film_base(linear: np.ndarray) -> FilmBaseReading:
    """Measure the film base of an uncropped linear RGB scan in [0, 1].

    Ported from ``ecn2.filmbase.find``. No pixel can be less dense than film
    base in any channel, so blocks are ranked by their weakest channel against
    that channel's own headroom. Saturated blocks (holes, bare light) are
    dropped before ranking. ``ok`` is False when the base is clipped or the
    population is not uniform. A non-uniform population means the finder
    selected scene content, which ``structural_failure`` records.
    """
    a = np.asarray(linear, dtype=np.float64)[..., :3]
    h, w = a.shape[:2]
    n = max(MIN_BLOCK, int(round(min(h, w) / BLOCK_DIVISOR)))
    ceiling = a.reshape(-1, 3).max(axis=0)
    a = a[: h // n * n, : w // n * n]
    if a.shape[0] < n or a.shape[1] < n:
        return FilmBaseReading(ceiling, False, "scan too small to block", True, np.ones(3))
    blocks = a.reshape(a.shape[0] // n, n, a.shape[1] // n, n, 3)
    means = blocks.mean(axis=(1, 3)).reshape(-1, 3)
    railed = (blocks >= ceiling.reshape(1, 1, 1, 1, 3) - 1e-12).any(-1).mean(axis=(1, 3)).reshape(-1)
    full = (blocks >= FULL_SCALE).mean(axis=(1, 3)).reshape(-1, 3)
    if means.shape[0] < 20:
        return FilmBaseReading(ceiling, False, "scan too small to block", True, np.ones(3))
    ref = np.percentile(means, 99.9, axis=0)
    rank = (means / np.maximum(ref, 1e-9)).min(axis=1)
    usable = railed <= RAILED_BLOCK
    if usable.sum() >= 50:
        keep = usable & (rank >= np.percentile(rank[usable], 100 - TOP_FRACTION))
    else:
        keep = rank >= np.percentile(rank, 100 - TOP_FRACTION)
    selected = means[keep]
    base = np.median(selected, axis=0)
    spread = selected.std(axis=0) / np.maximum(selected.mean(axis=0), 1e-9)
    clipped = full[keep].mean(axis=0)
    on_wall = float(railed[keep].mean())
    reason = ""
    structural = False
    if (base >= CLIP_MARGIN * ceiling).any():
        reason = "clipped: base is on the sensor rail, so this is a lower bound"
    elif on_wall > RAILED_LIMIT:
        reason = f"clipped: {on_wall * 100:.0f}% of the base region is on the sensor rail"
    elif float(spread.max()) > SPREAD_LIMIT:
        reason = f"population not uniform (spread {spread.max():.2f})"
        structural = True
    return FilmBaseReading(base, not reason, reason or "ok", structural, clipped)


def normalized_density(linear: np.ndarray, exposures: Sequence[float]) -> np.ndarray:
    """``-log10(linear) + log10(exposure)`` per channel."""
    value = np.maximum(np.asarray(linear, dtype=np.float64), 1e-9)
    return -np.log10(value) + np.log10(np.asarray(exposures, dtype=np.float64).reshape(3))


@dataclass(frozen=True)
class RollFrame:
    """The inputs one frame contributes to a roll measurement."""

    name: str
    source16: np.ndarray            # uncropped RGB, uint16 full range (may be subsampled)
    scan_exposures: np.ndarray      # (3,)
    nikon_slopes: np.ndarray        # (3,) the scanner's fixed-curve slopes


def nikon_slopes(master: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Median slope of each fixed curve after its flat run."""
    master = np.asarray(master, dtype=np.float64)
    templates = np.asarray(templates, dtype=np.float64).reshape(3, -1)
    return np.array([
        float(np.median(np.diff(templates[c])[10:] / np.diff(master)[10:]))
        for c in range(3)
    ])


def slope_lut(base_density: Sequence[float], factors: Sequence[float]) -> np.ndarray:
    """Tables that stretch density above film base by ``factors``.

    ``base_density`` is each channel's film base as -log10(code / 65535) in the
    same coordinate as the codes. Film base stays at film base. Code 0 stays 0.
    """
    base = np.asarray(base_density, dtype=np.float64).reshape(3)
    k = np.asarray(factors, dtype=np.float64).reshape(3)
    codes = np.arange(FS16 + 1, dtype=np.float64)
    density = -np.log10(np.maximum(codes, 1.0) / FS16)
    tables = np.empty((3, FS16 + 1), dtype=np.uint16)
    for channel in range(3):
        if k[channel] == 1.0:
            tables[channel] = np.arange(FS16 + 1, dtype=np.uint16)
            continue
        moved = base[channel] + k[channel] * (density - base[channel])
        table = np.clip(np.rint(FS16 * 10.0 ** (-moved)), 0, FS16).astype(np.uint16)
        table[0] = 0
        tables[channel] = table
    return tables


def compose_tables(first: Optional[np.ndarray], second: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Apply ``first`` then ``second``. None means identity."""
    if first is None:
        return second
    if second is None:
        return first
    return np.stack([second[c][first[c]] for c in range(3)])


def picture(source: np.ndarray) -> np.ndarray:
    """Picture area: drop holder bands, the left edge, and the right-edge strip."""
    h, w = source.shape[:2]
    return source[
        int(h * PICTURE_ROWS[0]):int(h * PICTURE_ROWS[1]),
        int(w * PICTURE_COLUMNS[0]):int(w * PICTURE_COLUMNS[1]),
    ]


@dataclass(frozen=True)
class RollCalibration:
    """A roll's measured film base and slope-match factors."""

    base: Tuple[Optional[float], Optional[float], Optional[float]]
    base_frames: Tuple[int, int, int]
    frame_count: int
    factors: Mapping[str, Tuple[float, float, float]]
    ranges: Mapping[str, Tuple[float, float, float]]
    nikon_slopes: Tuple[float, float, float]
    frames: Tuple[Mapping[str, object], ...] = field(default_factory=tuple)

    def base_array(self) -> np.ndarray:
        return np.array([np.nan if v is None else float(v) for v in self.base])

    def to_mapping(self) -> dict:
        return {
            "base": [None if v is None else float(v) for v in self.base],
            "base_frames": [int(v) for v in self.base_frames],
            "frame_count": int(self.frame_count),
            "factors": {k: [float(x) for x in v] for k, v in self.factors.items()},
            "ranges": {k: [float(x) for x in v] for k, v in self.ranges.items()},
            "nikon_slopes": [float(v) for v in self.nikon_slopes],
            "frames": [dict(f) for f in self.frames],
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "RollCalibration":
        base = tuple(None if v is None else float(v) for v in value["base"])
        if len(base) != 3:
            raise ValueError("the roll base needs three channels")
        factors = {
            light_conversion.normalize_light(k): tuple(float(x) for x in v)
            for k, v in dict(value["factors"]).items()
        }
        ranges = {
            light_conversion.normalize_light(k): tuple(float(x) for x in v)
            for k, v in dict(value.get("ranges", {})).items()
        }
        for v in factors.values():
            if len(v) != 3 or not all(np.isfinite(v)) or min(v) <= 0.0:
                raise ValueError("slope factors must be three positive numbers")
        return cls(
            base=base,
            base_frames=tuple(int(v) for v in value["base_frames"]),
            frame_count=int(value["frame_count"]),
            factors=factors,
            ranges=ranges,
            nikon_slopes=tuple(float(v) for v in value["nikon_slopes"]),
            frames=tuple(dict(f) for f in value.get("frames", ())),
        )


def roll_base(readings: Iterable[Tuple[FilmBaseReading, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    """Median normalized base per channel over counting frames.

    ``readings`` holds (reading, scan exposures) pairs. Returns the base
    (NaN where no frame counts) and the count of frames used per channel.
    """
    values = [[], [], []]
    for reading, exposures in readings:
        norm = normalized_density(reading.value, exposures)
        counts = reading.counts()
        for c in range(3):
            if counts[c]:
                values[c].append(float(norm[c]))
    base = np.array([np.median(v) if v else np.nan for v in values])
    return base, np.array([len(v) for v in values])


def pooled_high(frames: Sequence[RollFrame], base: np.ndarray, light: str) -> np.ndarray:
    """Each channel's own high percentile over the roll, normalized density."""
    shift = light_conversion.shift_for(light)
    samples = []
    for frame in frames:
        source = np.asarray(frame.source16)[..., :3]
        if np.any(shift != 0.0):
            base_scan = base - np.log10(frame.scan_exposures)
            source = light_conversion.apply_lut(
                np.ascontiguousarray(source), light_conversion.code_lut(base_scan, shift)
            )
        pixels = picture(source).reshape(-1, 3).astype(np.float64)
        pixels = pixels[np.all(pixels > 0, axis=1)]
        if pixels.size:
            samples.append(normalized_density(pixels / FS16, frame.scan_exposures))
    if not samples:
        raise ValueError("the roll has no picture pixels to measure")
    return np.percentile(np.concatenate(samples), HIGH_PERCENTILE, axis=0)


def slope_factors(high: np.ndarray, base: np.ndarray, slopes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (factors, ranges): factor = green span / channel span."""
    ranges = np.asarray(high, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    if not np.all(np.isfinite(ranges)) or np.any(ranges <= 0.0):
        raise ValueError("the roll has no usable density range")
    span = ranges / np.asarray(slopes, dtype=np.float64)
    return span[1] / span, ranges


def measure_roll(
    frames: Sequence[RollFrame],
    base_readings: Sequence[FilmBaseReading],
) -> RollCalibration:
    """Measure a roll's film base and slope factors for both light states."""
    if not frames:
        raise ValueError("the roll has no frames to measure")
    slopes = np.asarray(frames[0].nikon_slopes, dtype=np.float64)
    pairs = list(zip(base_readings, [f.scan_exposures for f in frames]))
    base, used = roll_base(pairs)
    working = base.copy()
    if np.any(~np.isfinite(working)):
        # A channel with no counting frame: measure its range from the
        # median of the frames' own readings, and flag it in base_frames.
        fallback = np.median(
            [normalized_density(r.value, e) for r, e in pairs], axis=0
        )
        working = np.where(np.isfinite(working), working, fallback)
    factors, ranges = {}, {}
    for light in light_conversion.LIGHT_STATES:
        high = pooled_high(frames, working, light)
        f, rng = slope_factors(high, working, slopes)
        factors[light] = tuple(float(v) for v in f)
        ranges[light] = tuple(float(v) for v in rng)
    detail = tuple(
        {
            "name": frame.name,
            "base_normalized": [float(v) for v in normalized_density(r.value, frame.scan_exposures)],
            "counts": [bool(v) for v in r.counts()],
            "status": r.reason,
        }
        for frame, r in zip(frames, base_readings)
    )
    return RollCalibration(
        base=tuple(None if not np.isfinite(v) else float(v) for v in base),
        base_frames=tuple(int(v) for v in used),
        frame_count=len(frames),
        factors=factors,
        ranges=ranges,
        nikon_slopes=tuple(float(v) for v in slopes),
        frames=detail,
    )


@dataclass(frozen=True)
class RollConversion:
    """What an edit session needs: roll base, slope factors, and grey line.

    ``grey_line`` is the roll's test chart grey path (``grey_line``); None
    when it is off. ``roll_balance`` gives every frame the roll's film base as
    its black point; it needs the grey line. Nikon's per-frame colour balance
    still runs (user direction, 2026-11-02).
    """

    base: np.ndarray                                  # (3,) normalized; NaN = none
    factors: Optional[Mapping[str, Tuple[float, float, float]]]  # None when the mode is off
    grey_line: Optional[GreyPath] = None
    roll_balance: bool = False

    def factors_for(self, light: str) -> Optional[np.ndarray]:
        if self.factors is None:
            return None
        value = self.factors.get(light_conversion.normalize_light(light))
        return None if value is None else np.asarray(value, dtype=np.float64)

    def fingerprint(self) -> str:
        value = {
            "base": [None if not np.isfinite(v) else round(float(v), 9) for v in self.base],
            "factors": None if self.factors is None else {
                k: [round(float(x), 9) for x in v] for k, v in sorted(self.factors.items())
            },
        }
        if self.grey_line is not None:
            value["grey_line"] = self.grey_line.to_mapping()
        if self.roll_balance:
            value["roll_balance"] = True
        packed = json.dumps(value, sort_keys=True).encode()
        return hashlib.sha256(packed).hexdigest()[:16]


__all__ = [
    "SLOPE_MODES",
    "FilmBaseReading",
    "RollCalibration",
    "RollConversion",
    "RollFrame",
    "compose_tables",
    "find_film_base",
    "measure_roll",
    "nikon_slopes",
    "normalize_slope_mode",
    "normalized_density",
    "picture",
    "pooled_high",
    "roll_base",
    "slope_factors",
    "slope_lut",
]
