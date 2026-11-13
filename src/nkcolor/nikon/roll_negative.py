"""Roll film base for the raw negative.

It is used on the raw negative, before the explicit pre-calibration curves
and matrix and before Nikon's meter analysis and table builder. The app
measures it as the first step of a roll analysis run, never on open (user
direction, 2026-11-04). A roll with no analysis renders as plain Nikon.

Film base. Each frame's base is found in its uncropped scan (``find_film_base``,
ported from ``ecn2.filmbase.find`` with its quality checks). It is stored as an
exposure-normalized density, ``-log10(linear) + log10(scan exposure)``, so
frames scanned at different exposures are comparable. A channel of a frame
counts when the finder's population is uniform and less than half of that
channel's base region sits at full scale. The roll base is the per-channel
median over the frames that count. A channel with no counting frame has no
roll value; callers then use the frame's own reading and flag it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from .. import native_prepare
from ..native_core import get_native_core
from .grey_line import GreyPath
from .process_correction import ProcessCorrection

FS16 = 65535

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

# The picture area inside the holder (``picture``).
PICTURE_ROWS = (0.06, 0.94)
PICTURE_COLUMNS = (0.02, 0.97)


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


def find_film_base_codes(source16: np.ndarray) -> FilmBaseReading:
    """``find_film_base`` of an uncropped 16-bit scan read as ``code / 65535``.

    The native library runs it (port step 5, 2026-11-13: step
    ``film_base``); ``find_film_base`` is its Python reference. The scan may
    be a strided view of a mapped file: the library reads it in place.
    """
    native = get_native_core(native_prepare.FILM_BASE)
    if native is None:
        return find_film_base(np.asarray(source16, dtype=np.float64)[..., :3] / FS16)
    value, clipped, on_wall, spread, state = native_prepare.film_base(native, source16, float(FS16))
    if state == native_prepare.FILM_BASE_TOO_SMALL:
        return FilmBaseReading(value, False, "scan too small to block", True, np.ones(3))
    reason = ""
    structural = False
    if state == native_prepare.FILM_BASE_ON_RAIL:
        reason = "clipped: base is on the sensor rail, so this is a lower bound"
    elif state == native_prepare.FILM_BASE_WALL:
        reason = f"clipped: {on_wall * 100:.0f}% of the base region is on the sensor rail"
    elif state == native_prepare.FILM_BASE_SPREAD:
        reason = f"population not uniform (spread {spread:.2f})"
        structural = True
    return FilmBaseReading(value, not reason, reason or "ok", structural, clipped)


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
    """A roll's measured film base."""

    base: Tuple[Optional[float], Optional[float], Optional[float]]
    base_frames: Tuple[int, int, int]
    frame_count: int
    frames: Tuple[Mapping[str, object], ...] = field(default_factory=tuple)

    def base_array(self) -> np.ndarray:
        return np.array([np.nan if v is None else float(v) for v in self.base])

    def to_mapping(self) -> dict:
        return {
            "base": [None if v is None else float(v) for v in self.base],
            "base_frames": [int(v) for v in self.base_frames],
            "frame_count": int(self.frame_count),
            "frames": [dict(f) for f in self.frames],
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "RollCalibration":
        base = tuple(None if v is None else float(v) for v in value["base"])
        if len(base) != 3:
            raise ValueError("the roll base needs three channels")
        return cls(
            base=base,
            base_frames=tuple(int(v) for v in value["base_frames"]),
            frame_count=int(value["frame_count"]),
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


def measure_roll(
    names: Sequence[str],
    base_readings: Sequence[FilmBaseReading],
    scan_exposures: Sequence[np.ndarray],
) -> RollCalibration:
    """Measure a roll's film base from each frame's reading."""
    if not base_readings:
        raise ValueError("the roll has no frames to measure")
    pairs = list(zip(base_readings, scan_exposures))
    base, used = roll_base(pairs)
    detail = tuple(
        {
            "name": str(name),
            "base_normalized": [float(v) for v in normalized_density(r.value, e)],
            "counts": [bool(v) for v in r.counts()],
            "status": r.reason,
        }
        for name, r, e in zip(names, base_readings, scan_exposures)
    )
    return RollCalibration(
        base=tuple(None if not np.isfinite(v) else float(v) for v in base),
        base_frames=tuple(int(v) for v in used),
        frame_count=len(pairs),
        frames=detail,
    )


@dataclass(frozen=True)
class RollConversion:
    """What an edit session needs: roll base, grey line, process correction.

    ``grey_line`` is the roll's test chart grey path (``grey_line``); None
    when it is off. ``roll_balance`` gives every frame the roll's film base as
    its black point; it needs the grey line. Nikon's per-frame colour balance
    still runs (user direction, 2026-11-02). ``process`` is this frame's film
    process correction (``process_correction``): film base, slopes and light
    (2026-11-05). The grey line, when on, replaces it.
    """

    base: np.ndarray                                  # (3,) normalized; NaN = none
    grey_line: Optional[GreyPath] = None
    roll_balance: bool = False
    process: Optional[ProcessCorrection] = None

    def fingerprint(self) -> str:
        value = {
            "base": [None if not np.isfinite(v) else round(float(v), 9) for v in self.base],
            # Kept from the removed slope match, so saved caches keep their keys
            "factors": None,
        }
        if self.grey_line is not None:
            value["grey_line"] = self.grey_line.to_mapping()
        if self.roll_balance:
            value["roll_balance"] = True
        if self.process is not None and self.process.active:
            value["process"] = self.process.to_mapping()
        packed = json.dumps(value, sort_keys=True).encode()
        return hashlib.sha256(packed).hexdigest()[:16]


__all__ = [
    "FilmBaseReading",
    "RollCalibration",
    "RollConversion",
    "compose_tables",
    "find_film_base",
    "find_film_base_codes",
    "measure_roll",
    "normalized_density",
    "picture",
    "roll_base",
]
