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
from .process_correction import ProcessCorrection

FS16 = 65535

# Direct per-channel film base measurement constants.
# Pixels at or above SATURATED_LIMIT are bare light, sprocket holes, or sensor-railed.
SATURATED_LIMIT = 0.99
# A channel is clipped when its 99.5th percentile sits on the rail or more than
# CLIP_FRACTION_LIMIT of all pixels in that channel are saturated.
CLIP_RAIL = 0.985
CLIP_FRACTION_LIMIT = 0.02
BASE_PERCENTILE = 99.5
# A channel counts for the roll base when less than half of it is clipped.
COUNT_CLIPPED_LIMIT = 0.5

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
    """Measure the film base of an uncropped linear RGB image in [0, 1].

    Each channel is measured independently: ignore saturated pixels (>= 0.99,
    such as bare light or sprocket holes) and take the 99.5th percentile of the
    remaining pixels. A channel is marked clipped if its 99.5th percentile sits
    on the rail (>= 0.985) or more than 2% of all pixels in that channel are
    saturated.
    """
    a = np.asarray(linear, dtype=np.float64)[..., :3]
    h, w = a.shape[:2]
    total = h * w
    if total == 0:
        return FilmBaseReading(np.ones(3), False, "scan too small to block", True, np.ones(3))
    base = np.empty(3, dtype=np.float64)
    clipped = np.zeros(3, dtype=np.float64)
    for c in range(3):
        ch = a[..., c].reshape(-1)
        unsat = ch[ch < SATURATED_LIMIT]
        sat_frac = (total - unsat.size) / total
        if unsat.size == 0:
            base[c] = 1.0
            clipped[c] = 1.0
        else:
            value = float(np.percentile(unsat, BASE_PERCENTILE))
            base[c] = value
            if value >= CLIP_RAIL or sat_frac > CLIP_FRACTION_LIMIT:
                clipped[c] = 1.0
    if (clipped >= COUNT_CLIPPED_LIMIT).any():
        return FilmBaseReading(
            base, False, "clipped: base is on the sensor rail, so this is a lower bound", False, clipped
        )
    return FilmBaseReading(base, True, "ok", False, clipped)


@dataclass(frozen=True)
class FilmDmaxReading:
    """One frame's macroscopic negative Dmax transmittance per channel."""

    value: np.ndarray
    ok: bool
    reason: str


def _morph_close_u16_python(plane: np.ndarray, rad: int) -> np.ndarray:
    """Separable morphological closing (dilate then erode) with clamp-to-edge."""
    h, w = plane.shape
    padded = np.pad(plane, rad, mode="edge")
    # Separable max (dilate)
    win_h = np.lib.stride_tricks.sliding_window_view(padded, 2 * rad + 1, axis=1)
    tmp = win_h.max(axis=2)
    win_v = np.lib.stride_tricks.sliding_window_view(tmp, 2 * rad + 1, axis=0)
    dil = win_v.max(axis=2)
    # Separable min (erode)
    padded_d = np.pad(dil, rad, mode="edge")
    win_h2 = np.lib.stride_tricks.sliding_window_view(padded_d, 2 * rad + 1, axis=1)
    tmp2 = win_h2.min(axis=2)
    win_v2 = np.lib.stride_tricks.sliding_window_view(tmp2, 2 * rad + 1, axis=0)
    return win_v2.min(axis=2)


def find_film_dmax_codes(source16: np.ndarray) -> FilmDmaxReading:
    """Measure per-channel Dmax linear transmittance of a 16-bit scan read as ``code / 65535``."""
    native = get_native_core(native_prepare.FILM_DMAX)
    if native is None:
        return find_film_dmax(np.asarray(source16, dtype=np.float64)[..., :3] / FS16)
    value, state = native_prepare.film_dmax(native, source16, float(FS16))
    if state == native_prepare.FILM_BASE_TOO_SMALL:
        return FilmDmaxReading(value, False, "scan too small to measure dmax")
    return FilmDmaxReading(value, True, "ok")


def find_film_dmax(linear: np.ndarray) -> FilmDmaxReading:
    """Reference Python Dmax finder matching Rust ``prepare.rs:find_film_dmax``."""
    a = np.asarray(linear, dtype=np.float64)[..., :3]
    h, w = a.shape[:2]
    r0 = int(np.floor(0.10 * h))
    r1 = int(np.ceil(0.90 * h))
    c0 = int(np.floor(0.08 * w))
    c1 = int(np.ceil(0.92 * w))
    if r1 <= r0 or c1 <= c0 or (r1 - r0) < 9 or (c1 - c0) < 9:
        return FilmDmaxReading(np.ones(3), False, "scan too small to measure dmax")
    interior = np.rint(np.clip(a[r0:r1, c0:c1], 0.0, 1.0) * FS16).astype(np.uint16)
    ph, pw = interior.shape[:2]
    rad = 1 if max(ph, pw) < 600 else 2
    values = np.empty(3, dtype=np.float64)
    for c in range(3):
        closed = _morph_close_u16_python(interior[..., c], rad)
        nz = closed[closed >= 1]
        if nz.size == 0:
            values[c] = 1.0 / FS16
        else:
            values[c] = float(np.percentile(nz, 0.1)) / FS16
    return FilmDmaxReading(values, True, "ok")


def roll_dmax(
    readings: Iterable[Tuple[FilmDmaxReading, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-channel maximum exposure-normalized Dmax density across usable frames."""
    values = [[], [], []]
    for reading, exposures in readings:
        if not reading.ok:
            continue
        norm = normalized_density(reading.value, exposures)
        for c in range(3):
            if np.isfinite(norm[c]):
                values[c].append(float(norm[c]))
    dmax = np.array([max(v) if v else np.nan for v in values], dtype=np.float64)
    return dmax, np.array([len(v) for v in values], dtype=np.int64)


def frame_dmax_density(
    roll_dmax_norm: Optional[np.ndarray],
    scan_exposures: Sequence[float],
) -> Optional[float]:
    """Convert exposure-normalized roll Dmax into a frame's mean optical density ceiling."""
    if roll_dmax_norm is None:
        return None
    norm = np.asarray(roll_dmax_norm, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(norm)):
        return None
    exp = np.maximum(np.asarray(scan_exposures, dtype=np.float64).reshape(3), 1.0)
    lin = np.clip(10.0 ** -(norm - np.log10(exp)), 1e-4, 1.0)
    return float(-np.log10(np.clip(np.mean(lin), 1e-4, 1.0)))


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


def picture(
    source: np.ndarray,
    analysis_rect: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Picture area from normalized ``analysis_rect`` ``(left, top, right, bottom)``.

    Falls back to ``PICTURE_ROWS`` / ``PICTURE_COLUMNS`` only when no
    ``analysis_rect`` is supplied.
    """
    h, w = source.shape[:2]
    if analysis_rect is not None:
        left, top, right, bottom = (float(v) for v in analysis_rect)
        r0 = max(0, min(h - 1, int(np.floor(top * h))))
        r1 = max(r0 + 1, min(h, int(np.ceil(bottom * h))))
        c0 = max(0, min(w - 1, int(np.floor(left * w))))
        c1 = max(c0 + 1, min(w, int(np.ceil(right * w))))
        return source[r0:r1, c0:c1]
    return source[
        int(h * PICTURE_ROWS[0]):int(h * PICTURE_ROWS[1]),
        int(w * PICTURE_COLUMNS[0]):int(w * PICTURE_COLUMNS[1]),
    ]


@dataclass(frozen=True)
class RollCalibration:
    """A roll's measured film base and optional macroscopic Dmax."""

    base: Tuple[Optional[float], Optional[float], Optional[float]]
    base_frames: Tuple[int, int, int]
    frame_count: int
    frames: Tuple[Mapping[str, object], ...] = field(default_factory=tuple)
    dmax: Optional[Tuple[Optional[float], Optional[float], Optional[float]]] = None
    dmax_frames: Tuple[int, int, int] = (0, 0, 0)

    def base_array(self) -> np.ndarray:
        return np.array([np.nan if v is None else float(v) for v in self.base])

    def dmax_array(self) -> Optional[np.ndarray]:
        if self.dmax is None:
            return None
        arr = np.array([np.nan if v is None else float(v) for v in self.dmax], dtype=np.float64)
        return arr if np.all(np.isfinite(arr)) else None

    def to_mapping(self) -> dict:
        data = {
            "base": [None if v is None else float(v) for v in self.base],
            "base_frames": [int(v) for v in self.base_frames],
            "frame_count": int(self.frame_count),
            "frames": [dict(f) for f in self.frames],
        }
        if self.dmax is not None:
            data["dmax"] = [None if v is None else float(v) for v in self.dmax]
            data["dmax_frames"] = [int(v) for v in self.dmax_frames]
        return data

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "RollCalibration":
        base = tuple(None if v is None else float(v) for v in value["base"])
        if len(base) != 3:
            raise ValueError("the roll base needs three channels")
        raw_dmax = value.get("dmax")
        dmax = None
        dmax_frames = (0, 0, 0)
        if raw_dmax is not None:
            dmax = tuple(None if v is None else float(v) for v in raw_dmax)
            if len(dmax) != 3:
                raise ValueError("the roll dmax needs three channels")
            raw_df = value.get("dmax_frames")
            if raw_df is not None:
                dmax_frames = tuple(int(v) for v in raw_df)
        return cls(
            base=base,
            base_frames=tuple(int(v) for v in value["base_frames"]),
            frame_count=int(value["frame_count"]),
            frames=tuple(dict(f) for f in value.get("frames", ())),
            dmax=dmax,
            dmax_frames=dmax_frames,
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
    dmax_readings: Optional[Sequence[Tuple[FilmDmaxReading, np.ndarray]]] = None,
) -> RollCalibration:
    """Measure a roll's film base (and optional Dmax) from each frame's reading."""
    if not base_readings:
        raise ValueError("the roll has no frames to measure")
    pairs = list(zip(base_readings, scan_exposures))
    base, used = roll_base(pairs)
    dmax_tuple = None
    dmax_frames = (0, 0, 0)
    if dmax_readings is not None:
        dm, dm_used = roll_dmax(dmax_readings)
        dmax_tuple = tuple(None if not np.isfinite(v) else float(v) for v in dm)
        dmax_frames = tuple(int(v) for v in dm_used)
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
        dmax=dmax_tuple,
        dmax_frames=dmax_frames,
    )


@dataclass(frozen=True)
class RollConversion:
    """What an edit session needs: roll base and process correction.

    ``process`` is this frame's film process correction
    (``process_correction``): film base, slopes and light (2026-11-05).
    The test chart greys no longer move the negative in a step of their own;
    they go into the pre-calibration density curves (``grey_line``,
    2026-11-18).
    """

    base: np.ndarray                                  # (3,) normalized; NaN = none
    process: Optional[ProcessCorrection] = None
    dmax: Optional[np.ndarray] = None                 # (3,) normalized; optional

    def fingerprint(self) -> str:
        value = {
            "base": [None if not np.isfinite(v) else round(float(v), 9) for v in self.base],
            # Kept from the removed slope match, so saved caches keep their keys
            "factors": None,
        }
        if self.dmax is not None and np.all(np.isfinite(self.dmax)):
            value["dmax"] = [round(float(v), 9) for v in self.dmax]
        if self.process is not None and self.process.active:
            value["process"] = self.process.to_mapping()
        packed = json.dumps(value, sort_keys=True).encode()
        return hashlib.sha256(packed).hexdigest()[:16]


__all__ = [
    "FilmBaseReading",
    "FilmDmaxReading",
    "RollCalibration",
    "RollConversion",
    "compose_tables",
    "find_film_base",
    "find_film_base_codes",
    "find_film_dmax",
    "find_film_dmax_codes",
    "frame_dmax_density",
    "measure_roll",
    "normalized_density",
    "picture",
    "roll_base",
    "roll_dmax",
]
