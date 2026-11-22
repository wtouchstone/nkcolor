"""Multi-line banding measured from one scan's own pixels (2026-11-03).

The LS-8000 reads a multi-line scan with three CCD rows, each 12 of every 36
scan lines (columns of the stored scan). Each row reads a little brighter or
darker than the others, by an amount that changes with the signal level and
from scan to scan. A Super Fine calibration made on one scan therefore does
not fit the next one (measured 2026-11-02 on three frames from two
sessions). Film has no picture detail that repeats every 36 scan lines, so
each scan holds its own pattern:

- Picture: the log image averaged over 36 consecutive scan lines. A pattern
  that repeats every 36 lines cancels exactly in that average.
- Stripe: log value minus picture. Near-black and clipped samples, stripes
  over 30% (dust, edges) and places where the picture changes by more than
  3% over 36 lines are left out.
- The median stripe of each line (36), per colour, half-stop level of the
  picture, and grid cell, less the mean over the lines, is that line's
  correction.
- A level a cell could not measure takes the value of the quarter of the
  height that holds the cell's centre (``COARSE_BANDS``, measured the same
  way over the whole width). A quarter fills its own missing levels from its
  nearest measured level, and a quarter without samples takes the nearest
  measured quarter. The pattern can change strongly with the level (500T
  Canon Beach roll 2 frame 014: about 5% at raw 1200, 0.2% at raw 27000), and
  a small cell often holds only a few levels.
- Grid: bands of the scan height and segments of its width, about
  ``BAND_ROWS`` by ``SEGMENT_COLUMNS`` pixels each. The pattern keeps one
  shape but its size changes along the sensor and from the first scan line
  to the last (2026-11-21, North Cascades frame 005: about 4 times from the
  left edge to the right edge in the top of the frame; one value per quarter
  of the height left the top right corner;
  ``diagnostics/banding-north-cascades-005``).
- Correction: subtract the value at each pixel's picture level, blended
  linearly between levels, bands and segments.

The Rust core (``native/src/banding.rs``) runs the same steps in the same
precision when the native library is present; this module is the reference
and the fallback. Level positions are computed in float64 on purpose: NumPy 2
does that for a float32 picture less a float64 edge, NumPy 1 did not.

Scored against Super Fine without using it (2026-11-02, three frames), this
matched or beat a Super Fine calibration fitted on the same scan, and it
works on a scan already corrected with an older calibration. The pattern
repeats every 36 lines at 4000 dpi; a shorter repeat that divides 36 is
covered too.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .native_core import get_native_core

FORMAT = "nkcolor-banding-frame-v2"
PERIOD = 36
#: Target size of one grid cell, in stored scan pixels (height, width).
BAND_ROWS = 560
SEGMENT_COLUMNS = 744
#: Bands of the height of the whole-width measurement that fills the levels a
#: cell could not measure.
COARSE_BANDS = 4
#: Half-stop levels of the picture value, raw counts 128 to 65536.
EDGES = np.log(128.0) + np.log(2.0) / 2.0 * np.arange(19)
LEVELS = len(EDGES) - 1
CENTRES = np.exp(0.5 * (EDGES[:-1] + EDGES[1:]))
ROW_STEP = 2
LEAST = 200
STRIP = 256
_CHANNELS = 3
_LOW, _HIGH = 150, 64000
_STRIPE_LIMIT = 0.3
_SLOPE_LIMIT = 0.03


@dataclass(frozen=True)
class FrameBanding:
    """One scan's measured correction.

    ``table``: colour, band, segment, line (0-35), level, as natural log of
    the factor each line reads high. ``counts``: colour, band, segment,
    level, the fewest samples behind a line in that cell (0: filled from the
    quarter of the height).
    """

    table: np.ndarray
    counts: np.ndarray
    shape: tuple

    def to_mapping(self) -> Dict[str, object]:
        return {
            "format": FORMAT,
            "period": PERIOD,
            "bands": int(self.table.shape[1]),
            "segments": int(self.table.shape[2]),
            "level_centres": [round(float(v), 1) for v in CENTRES],
            "shape": [int(v) for v in self.shape],
            "table": np.round(self.table, 6).tolist(),
            "counts": self.counts.astype(int).tolist(),
        }

    @classmethod
    def from_mapping(cls, value: Dict[str, object]) -> "FrameBanding":
        if value.get("format") != FORMAT:
            raise ValueError("this is not a frame banding measurement")
        table = np.asarray(value["table"], dtype=np.float64)
        counts = np.asarray(value["counts"], dtype=np.int64)
        if table.ndim != 5 or table.shape[0] != _CHANNELS or table.shape[3] != PERIOD:
            raise ValueError("the frame banding table has the wrong shape")
        if table.shape[4] != LEVELS or counts.shape != table.shape[:3] + (LEVELS,):
            raise ValueError("the frame banding table has the wrong levels")
        return cls(table, counts, tuple(int(v) for v in value["shape"]))

    def summary(self) -> Dict[str, object]:
        """Per colour and measured level: the pattern's size and CCD row means, in %."""
        rows = []
        for c in range(_CHANNELS):
            for level in range(LEVELS):
                weights = self.counts[c, :, :, level].astype(np.float64)
                if weights.sum() <= 0:
                    continue
                lines = (self.table[c, :, :, :, level] * weights[..., None]).sum(axis=(0, 1)) / weights.sum()
                row_means = lines.reshape(3, PERIOD // 3).mean(axis=1)
                rows.append({
                    "colour": "rgb"[c],
                    "level": round(float(CENTRES[level]), 1),
                    "samples": int(weights.sum()),
                    "rms_percent": round(float(np.sqrt((lines ** 2).mean())) * 100, 4),
                    "row_means_percent": [round(float(v) * 100, 4) for v in row_means],
                })
        return {"levels": rows}


def _picture(values: np.ndarray) -> np.ndarray:
    """Mean over 36 consecutive scan lines (axis 1), mirrored at the ends."""
    half = PERIOD // 2
    padded = np.concatenate(
        [values[:, half:0:-1], values, values[:, -2:-half - 2:-1]], axis=1
    ).astype(np.float64)
    total = np.cumsum(padded, axis=1)
    total = np.concatenate([np.zeros((values.shape[0], 1)), total], axis=1)
    window = total[:, PERIOD:] - total[:, :-PERIOD]
    return (window[:, : values.shape[1]] / PERIOD).astype(np.float32)


def _level(picture: np.ndarray) -> np.ndarray:
    return np.floor((picture.astype(np.float64) - EDGES[0]) / (EDGES[1] - EDGES[0])).astype(np.int64)


def _native():
    native = get_native_core("banding")
    return native if native is not None and native.analysis else None


def _grouped_median(keys: np.ndarray, values: np.ndarray, count: int):
    """Median of ``values`` (all within +-0.5) for each key.

    Key and value are packed into one number, key + value + 0.5, so a single
    sort orders the samples by key and then by value.
    """
    counts = np.bincount(keys, minlength=count)
    packed = np.sort(keys.astype(np.float64) + (values + 0.5))
    starts = np.cumsum(counts) - counts
    medians = np.full(count, np.nan)
    have = np.flatnonzero(counts > 0)
    low = packed[starts[have] + (counts[have] - 1) // 2]
    high = packed[starts[have] + counts[have] // 2]
    medians[have] = 0.5 * (low + high) - have - 0.5
    return medians, counts


def grid_size(height: int, width: int) -> tuple:
    """Bands of the height and segments of the width for a scan of this size."""
    return max(1, int(round(height / BAND_ROWS))), max(1, int(round(width / SEGMENT_COLUMNS)))


def measure(image: np.ndarray, bands: Optional[int] = None, segments: Optional[int] = None) -> FrameBanding:
    """Measure the 36-line pattern of one stored scan (H by W by 3 or more, uint16)."""
    if image.ndim != 3 or image.shape[2] < _CHANNELS:
        raise TypeError("the scan must be an H by W by 3 or 4 image")
    height, width = image.shape[:2]
    if width <= 2 * PERIOD:
        raise ValueError("the scan is too narrow for a banding measurement")
    default_bands, default_segments = grid_size(height, width)
    bands = default_bands if bands is None else int(bands)
    segments = default_segments if segments is None else int(segments)
    native = _native()
    if native is not None and image.dtype == np.uint16:
        table, counts = native.banding_measure(image, bands, segments, LEVELS, PERIOD)
        return FrameBanding(table, counts, (int(height), int(width)))
    return _measure_python(image, bands, segments)


def _cell_statistics(medians, cell_counts):
    """Per cell (cells, levels, lines): which levels have enough samples on
    every line, those levels' lines less their mean (cells, lines, levels),
    and the fewest samples behind a line (cells, levels)."""
    enough = (cell_counts >= LEAST).all(axis=-1)
    mean = np.where(enough, np.where(enough[..., None], medians, 0.0).mean(axis=-1), 0.0)[..., None]
    relative = np.where(enough[..., None], medians - mean, 0.0).transpose(0, 2, 1)
    return enough, relative, np.where(enough, cell_counts.min(axis=-1), 0)


def _coarse_table(enough, relative):
    """The quarters' table (bands, lines, levels): missing levels from the
    nearest measured level, a quarter without samples from the nearest
    measured quarter (the first of two at the same distance)."""
    bands = enough.shape[0]
    axis = np.arange(LEVELS)
    table = np.zeros((bands, PERIOD, LEVELS))
    measured = [b for b in range(bands) if enough[b].any()]
    for b in range(bands):
        if not measured:
            break
        source = b if b in measured else min(measured, key=lambda other: abs(other - b))
        good = enough[source]
        for item in range(PERIOD):
            table[b, item] = np.interp(axis, axis[good], relative[source, item, good])
    return table


def _measure_python(image: np.ndarray, bands: int, segments: int) -> FrameBanding:
    height, width = image.shape[:2]
    rows = np.arange(0, height, ROW_STEP)
    columns = np.arange(width)
    line = (columns % PERIOD)[None, :]
    band = np.minimum(rows * bands // height, bands - 1)[:, None]
    coarse_band = np.minimum(rows * COARSE_BANDS // height, COARSE_BANDS - 1)[:, None]
    segment = np.minimum(columns * segments // width, segments - 1)[None, :]
    cell = band * segments + segment
    cells = bands * segments
    # The quarter of the height that holds each cell's centre row.
    centre = (np.arange(bands) * height + height // 2) // bands
    cell_quarter = np.repeat(np.minimum(centre * COARSE_BANDS // height, COARSE_BANDS - 1), segments)
    half = PERIOD // 2
    table = np.zeros((_CHANNELS, cells, PERIOD, LEVELS))
    counts = np.zeros((_CHANNELS, cells, LEVELS), dtype=np.int64)
    for c in range(_CHANNELS):
        raw = np.asarray(image[rows, :, c])
        values = np.log(np.maximum(raw, 1)).astype(np.float32)
        picture = _picture(values)
        stripe = values - picture
        slope = np.full(picture.shape, np.inf, dtype=np.float32)
        slope[:, half:-half] = np.abs(picture[:, 2 * half:] - picture[:, :-2 * half])
        level = _level(picture)
        valid = (
            (raw > _LOW) & (raw < _HIGH) & (np.abs(stripe) < _STRIPE_LIMIT)
            & (slope < _SLOPE_LIMIT) & (level >= 0) & (level < LEVELS)
        )
        samples = stripe[valid].astype(np.float64)
        coarse_key = ((coarse_band * LEVELS + level) * PERIOD + line)[valid]
        medians, cell_counts = _grouped_median(coarse_key, samples, COARSE_BANDS * LEVELS * PERIOD)
        coarse = _coarse_table(*_cell_statistics(
            medians.reshape(COARSE_BANDS, LEVELS, PERIOD),
            cell_counts.reshape(COARSE_BANDS, LEVELS, PERIOD),
        )[:2])
        key = ((cell * LEVELS + level) * PERIOD + line)[valid]
        medians, cell_counts = _grouped_median(key, samples, cells * LEVELS * PERIOD)
        enough, relative, counts[c] = _cell_statistics(
            medians.reshape(cells, LEVELS, PERIOD), cell_counts.reshape(cells, LEVELS, PERIOD)
        )
        table[c] = np.where(enough[:, None, :], relative, coarse[cell_quarter])
    return FrameBanding(
        table.reshape(_CHANNELS, bands, segments, PERIOD, LEVELS),
        counts.reshape(_CHANNELS, bands, segments, LEVELS),
        (int(height), int(width)),
    )


def _weights(coordinate: np.ndarray, size: int):
    position = np.clip(coordinate, 0, size - 1)
    low = np.minimum(np.floor(position).astype(np.int64), size - 1)
    high = np.minimum(low + 1, size - 1)
    return low, high, (position - low).astype(np.float32)


def apply(image: np.ndarray, banding: FrameBanding, out: Optional[np.ndarray] = None) -> np.ndarray:
    """Correct the first three channels of a stored scan; other channels are copied."""
    if image.ndim != 3 or image.shape[2] < _CHANNELS or image.dtype != np.uint16:
        raise TypeError("the scan must be an H by W by 3 or 4 uint16 image")
    if tuple(image.shape[:2]) != tuple(banding.shape):
        raise ValueError("the banding measurement belongs to a scan of another size")
    height, width = image.shape[:2]
    if out is None:
        out = np.array(image, copy=True)
    elif out is not image:
        out[...] = image
    native = _native()
    if native is not None:
        return native.banding_apply(image, banding.table, out)
    bands, segments = banding.table.shape[1:3]
    line = np.arange(width) % PERIOD
    s0, s1, sw = _weights((np.arange(width) + 0.5) * segments / width - 0.5, segments)
    for first in range(0, height, STRIP):
        rows = np.arange(first, min(height, first + STRIP))
        b0, b1, bw = _weights((rows + 0.5) * bands / height - 0.5, bands)
        for c in range(_CHANNELS):
            raw = np.asarray(image[rows, :, c])
            values = np.log(np.maximum(raw, 1)).astype(np.float32)
            picture = _picture(values)
            l0, l1, lw = _weights(
                (picture.astype(np.float64) - EDGES[0]) / (EDGES[1] - EDGES[0]) - 0.5, LEVELS
            )
            table = banding.table[c].astype(np.float32)  # band, segment, line, level
            offset = np.zeros(values.shape, np.float32)
            for b_index, b_weight in ((b0, 1 - bw), (b1, bw)):
                for s_index, s_weight in ((s0, 1 - sw), (s1, sw)):
                    weight = b_weight[:, None] * s_weight[None, :]
                    for l_index, l_weight in ((l0, 1 - lw), (l1, lw)):
                        offset += weight * l_weight * table[
                            b_index[:, None], s_index[None, :], line[None, :], l_index
                        ]
            corrected = np.exp(values - offset)
            corrected = np.where(raw >= _HIGH, raw, np.clip(np.rint(corrected), 0, 65535))
            out[rows, :, c] = corrected.astype(np.uint16)
    return out


def correct(image: np.ndarray) -> np.ndarray:
    """Measure and correct one scan from its own pixels."""
    return apply(image, measure(image))


__all__ = ("FORMAT", "FrameBanding", "grid_size", "measure", "apply", "correct")
