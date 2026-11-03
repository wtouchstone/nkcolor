"""Banding diagnostics: measure every scale of a multi-line/Super Fine pair.

The correction in :mod:`nkcolor.banding` models the repeat of one CCD block,
which is a short repeat of at most ``SHORT_PERIOD`` lines. This module measures what a multi-line scan keeps at
every scale, from two lines up to the full scan length, so that bands outside
that model show up too. It changes nothing. It only reports.

The scans are registered the same way calibration registers them. Each line of
the overlap then gives one mean natural-log ratio of the multi-line scan over
Super Fine for each color. The ratio is measured for the raw multi-line scan,
for the scan with a saved correction, for the scan with the per-frame
correction (:mod:`nkcolor.banding_frame`, given by the caller), and for the
scan with a fresh fit from this pair. Each line profile is split by period into three bands:

* short: periods up to ``SHORT_PERIOD`` lines (the repeat that calibration fits),
* medium: up to ``4 * SHORT_PERIOD`` lines,
* long: longer periods, up to the full length (calibration never sees these).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from nkcolor import banding as _banding
from nkcolor.banding import (
    BandingCalibration,
    CcdGeometry,
    apply_banding_correction,
    calibrate_banding_pair,
)


FORMAT = "nkcolor-banding-diagnostics-v1"
#: The longest repeat the short band holds, in output lines. The LS-8000's
#: 36-line CCD block at 4000 dpi is inside it.
SHORT_PERIOD = 64
MEDIUM_PERIOD = 4 * SHORT_PERIOD
#: Most points that one stored profile or spectrum keeps.
_MAX_POINTS = 4096
#: Signal levels that the profiles are split into.
_SIGNAL_BINS = 8
#: Strips across each axis, to show gain that changes along a line.
_STRIPS = 4
#: Pixels whose log ratio is this far from the frame median are left out.
#: Picture edges that registration leaves a fraction of a pixel apart give
#: such values. Banding is near one percent, far inside this limit.
_OUTLIER_LOG = 0.2
#: Values that one working chunk holds.
_CHUNK_VALUES = 3_000_000
#: Longest side of the ratio map image.
_MAP_SIZE = 1200
_CHANNEL_NAMES = ("red", "green", "blue")
_AXIS_NAMES = ("rows", "columns")

# Plot colors, RGB. Series slots 1-3 of the validated reference palette on its
# light surface, with its text inks.
_SURFACE = (252, 252, 251)
_INK = (11, 11, 11)
_INK_MUTED = (82, 81, 78)
_GRID = (225, 224, 220)
_SERIES = {
    "multi_line": (42, 120, 214),
    "saved_corrected": (235, 104, 52),
    # The web UI no longer has a saved correction (2026-11-03), so the
    # per-frame correction takes its colour.
    "frame_corrected": (235, 104, 52),
    "fresh_corrected": (27, 175, 122),
}
_LABELS = {
    "multi_line": "multi-line / Super Fine",
    "saved_corrected": "saved correction / Super Fine",
    "frame_corrected": "per-frame correction / Super Fine",
    "fresh_corrected": "fresh fit / Super Fine",
}


def _round(value, digits: int = 6):
    """Round floats for JSON, and turn NaN into None."""
    if isinstance(value, np.ndarray):
        return [_round(item, digits) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_round(item, digits) for item in value]
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return float(f"{value:.{digits}g}")
    if isinstance(value, np.integer):
        return int(value)
    return value


def _fill_gaps(profile: np.ndarray) -> Tuple[np.ndarray, int]:
    """Interpolate lines that had no usable pixel. Return the count filled."""
    finite = np.isfinite(profile)
    missing = int(profile.size - finite.sum())
    if missing == 0:
        return profile.copy(), 0
    if not np.any(finite):
        return np.zeros_like(profile), missing
    index = np.arange(profile.size)
    return np.interp(index, index[finite], profile[finite]), missing


def _spectrum(profile: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the periods, the amplitudes and the power of a zero-mean profile.

    A sine of amplitude ``a`` that fits the length gives amplitude ``a``. The
    power of all bins adds up to the mean square of the profile.
    """
    size = profile.size
    transform = np.fft.rfft(profile)
    frequency = np.arange(transform.size)
    with np.errstate(divide="ignore"):
        period = np.where(frequency > 0, size / np.maximum(frequency, 1), np.inf)
    power = np.abs(transform) ** 2 / float(size) ** 2
    # Every bin other than zero and the Nyquist bin stands for two.
    double = np.ones(transform.size)
    double[1:] = 2.0
    if size % 2 == 0:
        double[-1] = 1.0
    power = power * double
    amplitude = np.sqrt(2.0 * power)
    return period[1:], amplitude[1:], power[1:]


def _band_rms(period: np.ndarray, power: np.ndarray) -> Dict[str, float]:
    short = period <= SHORT_PERIOD
    medium = (period > SHORT_PERIOD) & (period <= MEDIUM_PERIOD)
    long = period > MEDIUM_PERIOD
    return {
        "short": float(np.sqrt(power[short].sum())),
        "medium": float(np.sqrt(power[medium].sum())),
        "long": float(np.sqrt(power[long].sum())),
        "total": float(np.sqrt(power.sum())),
    }


def _block_mean(values: np.ndarray, limit: int) -> Tuple[np.ndarray, int]:
    step = max(1, int(np.ceil(values.size / float(limit))))
    usable = values.size - values.size % step
    if step == 1:
        return values.copy(), 1
    head = values[:usable].reshape(-1, step).mean(axis=1)
    if usable < values.size:
        head = np.append(head, values[usable:].mean())
    return head, step


def _spectrum_points(
    period: np.ndarray, amplitude: np.ndarray, limit: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep the spectrum, or the largest amplitude in log-spaced period bins."""
    if period.size <= limit:
        return period, amplitude
    edges = np.geomspace(period.min(), period.max() * 1.000001, limit + 1)
    index = np.clip(np.searchsorted(edges, period, side="right") - 1, 0, limit - 1)
    best = np.full(limit, -1.0)
    np.maximum.at(best, index, amplitude)
    keep = best >= 0.0
    centers = np.sqrt(edges[:-1] * edges[1:])
    return centers[keep], best[keep]


def _profile_bands(profile: np.ndarray, min_lines: int) -> Optional[Dict[str, float]]:
    """Return the band RMS of a profile that may miss lines, or None."""
    if np.isfinite(profile).sum() < min_lines:
        return None
    filled, _missing = _fill_gaps(profile)
    filled = filled - filled.mean()
    period, _amplitude, power = _spectrum(filled)
    return _band_rms(period, power)


def _profile_report(profile: np.ndarray, first_line: int) -> Dict[str, object]:
    filled, missing = _fill_gaps(profile)
    mean = float(filled.mean())
    centered = filled - mean
    period, amplitude, power = _spectrum(centered)
    bands = _band_rms(period, power)
    index = np.arange(centered.size, dtype=np.float64)
    slope, intercept = np.polyfit(index, centered, 1) if centered.size > 1 else (0.0, 0.0)
    detrended = centered - (slope * index + intercept)
    _p, _a, detrended_power = _spectrum(detrended)
    order = np.argsort(amplitude)[::-1][:10]
    stored, step = _block_mean(centered, _MAX_POINTS)
    spectrum_period, spectrum_amplitude = _spectrum_points(period, amplitude, _MAX_POINTS)
    return {
        "lines": int(centered.size),
        "first_line": int(first_line),
        "missing_lines": missing,
        "mean_log_ratio": mean,
        "band_rms": bands,
        "trend_per_1000_lines": float(slope) * 1000.0,
        "long_rms_without_trend": _band_rms(period, detrended_power)["long"],
        "peak_to_peak": float(np.ptp(centered)) if centered.size else 0.0,
        "top_peaks": [
            {"period": float(period[k]), "amplitude": float(amplitude[k])} for k in order
        ],
        "profile": {"step": step, "values": stored},
        "spectrum": {"period": spectrum_period, "amplitude": spectrum_amplitude},
        "_full": centered,
    }


def _folded(profile: np.ndarray, line_index: np.ndarray, period: int) -> np.ndarray:
    """Mean of a high-passed profile at each position of a repeat."""
    filled, _missing = _fill_gaps(profile)
    width = 4 * SHORT_PERIOD + 1
    if filled.size <= width:
        detrended = filled - filled.mean()
    else:
        detrended = _high_pass(filled, width)
    position = line_index % period
    counts = np.bincount(position, minlength=period).astype(np.float64)
    sums = np.bincount(position, weights=detrended, minlength=period)
    means = sums / np.maximum(counts, 1.0)
    return means - means.mean()


def _match(measured: np.ndarray, expected: np.ndarray) -> Dict[str, object]:
    """Compare a measured repeat with a saved one at every circular shift."""
    period = measured.size

    def correlation(a, b):
        a = a - a.mean()
        b = b - b.mean()
        scale = float(np.sqrt((a * a).sum() * (b * b).sum()))
        return float((a * b).sum() / scale) if scale > 0 else 0.0

    values = [correlation(measured, np.roll(expected, shift)) for shift in range(period)]
    best = int(np.argmax(values))
    spread = float(np.ptp(expected))
    return {
        "correlation_at_zero_shift": values[0],
        "best_shift_lines": best if best <= period // 2 else best - period,
        "correlation_at_best_shift": values[best],
        "measured_peak_to_peak": float(np.ptp(measured)),
        "expected_peak_to_peak": spread,
        "measured_over_expected": float(np.ptp(measured)) / spread if spread > 0 else None,
    }


def _high_pass(profile: np.ndarray, width: int) -> np.ndarray:
    kernel = np.ones(width, dtype=np.float64) / width
    padded = np.pad(profile, width // 2, mode="reflect")
    return profile - np.convolve(padded, kernel, mode="valid")


def _pattern_choices(
    ratio: np.ndarray, valid: np.ndarray, axis: int, line_index: np.ndarray
) -> list:
    """Measure each candidate period of a log ratio along one axis.

    ``line_index`` gives the image line of each value along ``axis``. The
    score is the spread of the folded profile over its noise.
    """

    weights = valid.sum(axis=1 - axis)
    sums = np.where(valid, ratio, 0.0).sum(axis=1 - axis)
    usable = weights > 0
    if usable.sum() < 8 * SHORT_PERIOD:
        return []
    profile = sums[usable] / weights[usable]
    index = line_index[usable]
    detrended = _high_pass(profile, 4 * SHORT_PERIOD + 1)
    trimmed = slice(2 * SHORT_PERIOD, detrended.size - 2 * SHORT_PERIOD)
    detrended = detrended[trimmed]
    index = index[trimmed]
    choices = []
    for period in range(2, SHORT_PERIOD + 1):
        position = index % period
        counts = np.bincount(position, minlength=period)
        if np.any(counts < 2):
            continue
        means = np.bincount(position, weights=detrended, minlength=period) / counts
        residual = detrended - means[position]
        noise = float(residual.std()) / np.sqrt(float(counts.min()))
        amplitude = float(np.ptp(means))
        choices.append({
            "axis": axis,
            "period": period,
            "amplitude": amplitude,
            "score": amplitude / max(noise, 1.0e-9),
        })
    return choices


def _calibration_summary(calibration: Optional[BandingCalibration]):
    if calibration is None:
        return None
    response = calibration.response_array()
    measured = calibration.samples_array() > 0
    peak = []
    for channel in range(3):
        spread = np.ptp(response[channel], axis=0)
        peak.append(float(spread[measured[channel]].max()) if np.any(measured[channel]) else 0.0)
    return {
        "axis": 1,
        "axis_name": _AXIS_NAMES[1],
        "period": calibration.period,
        "ccd_rows": calibration.ccd_rows,
        "lines_per_row": calibration.lines_per_row,
        "row_curves": calibration.row_curves,
        "address_range": [calibration.address_knots[0], calibration.address_knots[-1]],
        "measured_share": float(measured.mean()),
        "registration": list(calibration.registration),
        "peak_to_peak_by_channel": peak,
    }


class _Accumulator:
    """Line sums of one comparison, split by signal level and by strip."""

    def __init__(self, height: int, width: int, map_shape: Tuple[int, int]):
        channels = 3
        self.rows_bin = np.zeros((channels, _SIGNAL_BINS * height))
        self.cols_bin = np.zeros((channels, _SIGNAL_BINS * width))
        self.rows_strip = np.zeros((channels, _STRIPS * height))
        self.cols_strip = np.zeros((channels, _STRIPS * width))
        self.map = np.zeros((channels, map_shape[0] * map_shape[1]))


def analyze_banding_pair(
    multi_line: np.ndarray,
    super_fine: np.ndarray,
    saved: Optional[BandingCalibration] = None,
    *,
    corrected: Optional[np.ndarray] = None,
    frame_corrected: Optional[np.ndarray] = None,
    geometry: Optional[CcdGeometry] = None,
) -> Tuple[dict, Dict[str, np.ndarray]]:
    """Measure the banding of a matched pair at every scale.

    ``saved`` is the calibration in use, if one exists. ``corrected`` is the
    multi-line scan with ``saved`` applied; it is computed when it is not
    given. ``frame_corrected`` is the multi-line scan with the per-frame
    correction, if the caller made one. ``geometry`` is nkscan's CCD record of the multi-line scan. Without
    it there is no fresh fit, and ``saved`` counts only through ``corrected``. The function returns a JSON-compatible analysis and plot images.
    Each plot is an RGB ``uint8`` array.
    """

    _banding._validate_image(multi_line, "multi-line scan")
    _banding._validate_image(super_fine, "Super Fine scan")
    if multi_line.dtype != super_fine.dtype:
        raise ValueError("the two scans must use the same pixel type")
    if corrected is not None and (
        corrected.shape != multi_line.shape or corrected.dtype != multi_line.dtype
    ):
        raise ValueError("the corrected scan must match the multi-line scan")
    if frame_corrected is not None and (
        frame_corrected.shape != multi_line.shape or frame_corrected.dtype != multi_line.dtype
    ):
        raise ValueError("the per-frame corrected scan must match the multi-line scan")

    shift = _banding._registration(multi_line, super_fine)
    rows_m, cols_m, rows_s, cols_s = _banding._overlap(multi_line, super_fine, shift)
    height = rows_m.stop - rows_m.start
    width = cols_m.stop - cols_m.start

    fresh, fresh_error = None, "no CCD record"
    if geometry is not None:
        try:
            fresh = calibrate_banding_pair(multi_line, super_fine, geometry)
            fresh_error = None
        except ValueError as error:
            fresh, fresh_error = None, str(error)

    images = {"multi_line": multi_line}
    if saved is not None and corrected is None and geometry is not None:
        try:
            corrected = apply_banding_correction(multi_line, saved, geometry)
        except ValueError:
            corrected = None
    if saved is not None and corrected is not None:
        images["saved_corrected"] = corrected
    else:
        saved = None
    if frame_corrected is not None:
        images["frame_corrected"] = frame_corrected
    if fresh is not None:
        images["fresh_corrected"] = apply_banding_correction(multi_line, fresh, geometry)

    scale = _banding._signal_scale(multi_line)
    floor = _banding._log_floor(multi_line)
    low = float(_banding._SIGNAL_EDGES[0] * scale)
    high = float(_banding._CLIP_FRACTION * scale)
    signal_edges = np.geomspace(low / scale, high / scale, _SIGNAL_BINS + 1)

    def view(image, rows, cols):
        return image[rows, cols, :3]

    multi_view = view(multi_line, rows_m, cols_m)
    single_view = view(super_fine, rows_s, cols_s)

    # The frame median of the log ratio, from a sparse grid of pixels.
    stride_y = max(1, height // 512)
    stride_x = max(1, width // 512)
    m = multi_view[::stride_y, ::stride_x].astype(np.float64)
    s = single_view[::stride_y, ::stride_x].astype(np.float64)
    sample_valid = (m > low) & (s > low) & (m < high) & (s < high)
    sample_ratio = np.log(np.maximum(m, floor)) - np.log(np.maximum(s, floor))
    median = np.array([
        float(np.median(sample_ratio[..., c][sample_valid[..., c]]))
        if np.any(sample_valid[..., c]) else 0.0
        for c in range(3)
    ])

    map_step = max(1, int(np.ceil(max(height, width) / float(_MAP_SIZE))))
    map_shape = (-(-height // map_step), -(-width // map_step))
    sums = {name: _Accumulator(height, width, map_shape) for name in images}
    counts = _Accumulator(height, width, map_shape)
    clipping = {key: np.zeros(3) for key in (
        "multi_line_high", "super_fine_high", "multi_line_low", "super_fine_low",
        "outlier", "usable",
    )}

    column = np.arange(width)
    strip_of_column = column * _STRIPS // width
    chunk = max(1, _CHUNK_VALUES // max(1, width * 3))
    for top in range(0, height, chunk):
        bottom = min(height, top + chunk)
        row = np.arange(top, bottom)
        strip_of_row = row * _STRIPS // height
        m = multi_view[top:bottom].astype(np.float32)
        s = single_view[top:bottom].astype(np.float32)
        log_s = np.log(np.maximum(s, np.float32(floor)))
        multi_ratio = np.log(np.maximum(m, np.float32(floor))) - log_s
        inside = (m > low) & (s > low) & (m < high) & (s < high)
        outlier = inside & (np.abs(multi_ratio - median.astype(np.float32)) > _OUTLIER_LOG)
        valid = inside & ~outlier
        clipping["multi_line_high"] += (m >= high).sum(axis=(0, 1))
        clipping["super_fine_high"] += (s >= high).sum(axis=(0, 1))
        clipping["multi_line_low"] += (m <= low).sum(axis=(0, 1))
        clipping["super_fine_low"] += (s <= low).sum(axis=(0, 1))
        clipping["outlier"] += outlier.sum(axis=(0, 1))
        clipping["usable"] += valid.sum(axis=(0, 1))
        bins = np.clip(
            np.searchsorted(signal_edges, m / np.float32(scale), side="right") - 1,
            0, _SIGNAL_BINS - 1,
        )
        row_grid = np.broadcast_to(row[:, None], valid.shape[:2])
        col_grid = np.broadcast_to(column[None, :], valid.shape[:2])
        row_strip_grid = np.broadcast_to(strip_of_row[:, None], valid.shape[:2])
        col_strip_grid = np.broadcast_to(strip_of_column[None, :], valid.shape[:2])
        map_key_grid = (row_grid // map_step) * map_shape[1] + col_grid // map_step
        ratios = {"multi_line": multi_ratio}
        for name, image in images.items():
            if name != "multi_line":
                values = view(image, rows_m, cols_m)[top:bottom].astype(np.float32)
                ratios[name] = np.log(np.maximum(values, np.float32(floor))) - log_s
        for channel in range(3):
            keep = valid[..., channel]
            b = bins[..., channel][keep]
            r = row_grid[keep]
            c = col_grid[keep]
            keys = (
                (b * height + r, _SIGNAL_BINS * height, "rows_bin"),
                (b * width + c, _SIGNAL_BINS * width, "cols_bin"),
                (col_strip_grid[keep] * height + r, _STRIPS * height, "rows_strip"),
                (row_strip_grid[keep] * width + c, _STRIPS * width, "cols_strip"),
                (map_key_grid[keep], map_shape[0] * map_shape[1], "map"),
            )
            for key, size, field in keys:
                getattr(counts, field)[channel] += np.bincount(key, minlength=size)
            for name, ratio in ratios.items():
                values = ratio[..., channel][keep].astype(np.float64)
                for key, size, field in keys:
                    getattr(sums[name], field)[channel] += np.bincount(
                        key, weights=values, minlength=size
                    )

    total_pixels = float(height * width)
    starts = (rows_m.start, cols_m.start)
    sizes = (height, width)
    min_lines = 8 * SHORT_PERIOD
    axes = []
    full_profiles = {}
    for axis in (0, 1):
        size = sizes[axis]
        field = "rows" if axis == 0 else "cols"
        line_index = np.arange(size) + starts[axis]
        comparisons = {}
        for name in images:
            channels = []
            for channel in range(3):
                by_bin_sum = getattr(sums[name], f"{field}_bin")[channel].reshape(
                    _SIGNAL_BINS, size
                )
                by_bin_count = getattr(counts, f"{field}_bin")[channel].reshape(
                    _SIGNAL_BINS, size
                )
                with np.errstate(invalid="ignore", divide="ignore"):
                    profile = by_bin_sum.sum(axis=0) / by_bin_count.sum(axis=0)
                report = _profile_report(profile, starts[axis])
                full_profiles[(axis, name, channel)] = report.pop("_full")
                by_signal = []
                for level in range(_SIGNAL_BINS):
                    with np.errstate(invalid="ignore", divide="ignore"):
                        level_profile = by_bin_sum[level] / by_bin_count[level]
                    by_signal.append({
                        "signal_low": float(signal_edges[level]),
                        "signal_high": float(signal_edges[level + 1]),
                        "pixel_share": float(by_bin_count[level].sum()) / total_pixels,
                        "band_rms": _profile_bands(level_profile, min_lines),
                    })
                strip_sum = getattr(sums[name], f"{field}_strip")[channel].reshape(
                    _STRIPS, size
                )
                strip_count = getattr(counts, f"{field}_strip")[channel].reshape(
                    _STRIPS, size
                )
                across = sizes[1 - axis]
                by_strip = []
                for strip in range(_STRIPS):
                    with np.errstate(invalid="ignore", divide="ignore"):
                        strip_profile = strip_sum[strip] / strip_count[strip]
                    first = -(-strip * across // _STRIPS)
                    last = -(-(strip + 1) * across // _STRIPS) - 1
                    by_strip.append({
                        "across_first": int(first + starts[1 - axis]),
                        "across_last": int(last + starts[1 - axis]),
                        "band_rms": _profile_bands(strip_profile, min_lines),
                    })
                report["by_signal"] = by_signal
                report["by_strip"] = by_strip
                channels.append(report)
            # Score every candidate repeat of the green profile, on every
            # line of this scan.
            green = full_profiles[(axis, name, 1)]
            ratio = green[:, None] if axis == 0 else green[None, :]
            choices = _pattern_choices(
                ratio, np.ones_like(ratio, dtype=bool), axis, line_index
            )
            comparisons[name] = {
                "channels": channels,
                "pattern_choices_green": [
                    {key: item[key] for key in ("period", "amplitude", "score")}
                    for item in choices
                ],
            }
        axes.append({
            "axis": axis,
            "name": _AXIS_NAMES[axis],
            "description": (
                "one value per row: the mean over each row"
                if axis == 0 else "one value per column: the mean over each column"
            ),
            "comparisons": comparisons,
        })

    pattern_checks = {}
    for label, calibration in (("saved", saved), ("fresh", fresh)):
        if calibration is None or geometry is None:
            continue
        # The block runs along the feed, which is the columns.
        axis, period = 1, calibration.period
        line_index = np.arange(sizes[axis]) + starts[axis] + geometry.first_block_line
        response = calibration.response_array()
        knots = np.asarray(calibration.signal_knots, dtype=np.float64)
        # The calibration point along the CCD nearest the middle of the overlap.
        middle_row = (rows_m.start + rows_m.stop) // 2
        address = float(geometry.addresses(middle_row, 1)[0])
        place = int(np.argmin(np.abs(np.asarray(calibration.address_knots) - address)))
        check = {
            "axis": axis, "axis_name": _AXIS_NAMES[axis], "period": period,
            "address": address, "channels": [],
        }
        for channel in range(3):
            # The response at the knot nearest the median multi-line signal.
            channel_values = multi_view[::stride_y, ::stride_x, channel]
            middle = float(np.median(channel_values)) / scale
            knot = int(np.argmin(np.abs(np.log(knots) - np.log(max(middle, 1.0e-6)))))
            curve = response[channel, :, place, knot]
            expected = curve - curve.mean()
            entry = {"knot_signal": float(knots[knot]), "expected": expected}
            for name in images:
                measured = _folded(
                    full_profiles[(axis, name, channel)], line_index, period
                )
                entry[name] = {"measured": measured, **_match(measured, expected)}
            check["channels"].append(entry)
        pattern_checks[label] = check

    clip_report = {
        key: [float(value) / total_pixels for value in values]
        for key, values in clipping.items()
    }

    maps = {}
    for name in images:
        with np.errstate(invalid="ignore", divide="ignore"):
            maps[name] = (sums[name].map[1] / counts.map[1]).reshape(map_shape)

    analysis = {
        "format": FORMAT,
        "units": "natural-log ratio; 0.01 is about 1 percent",
        "bands": {
            "short": f"periods of 2 to {SHORT_PERIOD} lines",
            "medium": f"periods of {SHORT_PERIOD + 1} to {MEDIUM_PERIOD} lines",
            "long": f"periods longer than {MEDIUM_PERIOD} lines",
        },
        "multi_line_shape": list(multi_line.shape),
        "super_fine_shape": list(super_fine.shape),
        "dtype": str(multi_line.dtype),
        "registration": list(shift),
        "overlap": {
            "multi_line_rows": [rows_m.start, rows_m.stop],
            "multi_line_columns": [cols_m.start, cols_m.stop],
            "super_fine_rows": [rows_s.start, rows_s.stop],
            "super_fine_columns": [cols_s.start, cols_s.stop],
            "height": height,
            "width": width,
            "share_of_multi_line": total_pixels
            / float(multi_line.shape[0] * multi_line.shape[1]),
        },
        "frame_median_log_ratio": median,
        "outlier_limit_log": _OUTLIER_LOG,
        "signal_edges": signal_edges,
        "pixel_shares": clip_report,
        "saved_calibration": _calibration_summary(saved),
        "fresh_calibration": _calibration_summary(fresh),
        "fresh_calibration_error": fresh_error,
        "fresh_calibration_mapping": None if fresh is None else fresh.to_mapping(),
        "comparisons": list(images),
        "axes": axes,
        "pattern_checks": pattern_checks,
        "ratio_map": {"step": map_step, "shape": list(map_shape), "channel": "green"},
    }
    plots = {
        "profile-rows": _profile_plot(full_profiles, 0, images, starts[0]),
        "profile-columns": _profile_plot(full_profiles, 1, images, starts[1]),
        "spectrum-rows": _spectrum_plot(full_profiles, 0, images),
        "spectrum-columns": _spectrum_plot(full_profiles, 1, images),
        "ratio-map": _ratio_map(maps, analysis),
    }
    return _clean(analysis), plots


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return _round(value)


# Plots ---------------------------------------------------------------------

_PANEL_WIDTH = 1600
_PANEL_HEIGHT = 260
_MARGIN_LEFT = 90
_MARGIN_RIGHT = 20
_MARGIN_TOP = 34
_MARGIN_BOTTOM = 30
_LEGEND_HEIGHT = 34


def _canvas(panels: int) -> np.ndarray:
    height = _LEGEND_HEIGHT + panels * (_PANEL_HEIGHT + _MARGIN_TOP + _MARGIN_BOTTOM)
    image = np.empty((height, _PANEL_WIDTH, 3), dtype=np.uint8)
    image[...] = _SURFACE
    return image


def _text(image, text, origin, color=_INK, scale=0.5):
    import cv2

    cv2.putText(
        image, text, (int(origin[0]), int(origin[1])), cv2.FONT_HERSHEY_SIMPLEX,
        scale, color, 1, cv2.LINE_AA,
    )


def _legend(image, names):
    import cv2

    x = _MARGIN_LEFT
    for name in names:
        cv2.line(image, (x, 18), (x + 28, 18), _SERIES[name], 2, cv2.LINE_AA)
        _text(image, _LABELS[name], (x + 36, 23))
        x += 60 + 9 * len(_LABELS[name])


def _panel_box(index: int) -> Tuple[int, int, int, int]:
    top = _LEGEND_HEIGHT + index * (_PANEL_HEIGHT + _MARGIN_TOP + _MARGIN_BOTTOM) + _MARGIN_TOP
    return _MARGIN_LEFT, top, _PANEL_WIDTH - _MARGIN_RIGHT, top + _PANEL_HEIGHT


def _polyline(image, xs, ys, color):
    import cv2

    finite = np.isfinite(xs) & np.isfinite(ys)
    if finite.sum() < 2:
        return
    points = np.stack([xs[finite], ys[finite]], axis=1).round().astype(np.int32)
    cv2.polylines(image, [points.reshape(-1, 1, 2)], False, color, 2, cv2.LINE_AA)


def _frame(image, box, title, y_label_top, y_label_bottom, midline=True):
    import cv2

    left, top, right, bottom = box
    if midline:
        middle = (top + bottom) // 2
        cv2.line(image, (left, middle), (right, middle), _GRID, 1)
    cv2.rectangle(image, (left, top), (right, bottom), _GRID, 1)
    _text(image, title, (left, top - 10))
    _text(image, y_label_top, (8, top + 12), _INK_MUTED, 0.42)
    _text(image, y_label_bottom, (8, bottom), _INK_MUTED, 0.42)


def _profile_plot(full_profiles, axis, images, first_line) -> np.ndarray:
    image = _canvas(3)
    _legend(image, images)
    for channel in range(3):
        box = _panel_box(channel)
        left, top, right, bottom = box
        width = right - left
        traces = {}
        for name in images:
            values, _step = _block_mean(full_profiles[(axis, name, channel)], width)
            traces[name] = values
        limit = max(
            [float(np.max(np.abs(values))) for values in traces.values()] + [1.0e-4]
        )
        _frame(
            image, box,
            f"{_CHANNEL_NAMES[channel]} - mean log ratio of each "
            f"{'row' if axis == 0 else 'column'}, lines {first_line} to "
            f"{first_line + full_profiles[(axis, 'multi_line', channel)].size - 1}",
            f"+{100 * limit:.2f}%", f"-{100 * limit:.2f}%",
        )
        for name, values in traces.items():
            xs = left + np.arange(values.size) * (width / max(1, values.size - 1))
            ys = (top + bottom) / 2.0 - values / limit * (_PANEL_HEIGHT / 2.0 - 2)
            _polyline(image, xs, ys, _SERIES[name])
    return image


def _spectrum_plot(full_profiles, axis, images) -> np.ndarray:
    import cv2

    image = _canvas(3)
    _legend(image, images)
    for channel in range(3):
        box = _panel_box(channel)
        left, top, right, bottom = box
        width = right - left
        traces = {}
        longest = 2.0
        for name in images:
            period, amplitude, _power = _spectrum(full_profiles[(axis, name, channel)])
            traces[name] = (period, amplitude)
            longest = max(longest, float(period.max()))
        low, high = np.log10(2.0), np.log10(longest)
        span = max(high - low, 1.0e-6)
        limit = max(
            [float(trace[1].max()) for trace in traces.values()] + [1.0e-5]
        )
        _frame(
            image, box,
            f"{_CHANNEL_NAMES[channel]} - amplitude by period of the "
            f"{'row' if axis == 0 else 'column'} profile, 2 to {int(round(longest))} lines",
            f"{100 * limit:.3f}%", "0", midline=False,
        )
        for mark in (SHORT_PERIOD, MEDIUM_PERIOD):
            if 2.0 < mark < longest:
                x = int(round(left + (np.log10(mark) - low) / span * width))
                cv2.line(image, (x, top), (x, bottom), _INK_MUTED, 1)
                _text(image, f"{mark}", (x + 4, bottom - 6), _INK_MUTED, 0.42)
        for tick in (2, 4, 8, 16, 32, 128, 512, 1024, 2048, 4096, 8192):
            if tick < longest and tick not in (SHORT_PERIOD, MEDIUM_PERIOD):
                x = int(round(left + (np.log10(tick) - low) / span * width))
                _text(image, f"{tick}", (x - 6, bottom + 18), _INK_MUTED, 0.42)
        for name, (period, amplitude) in traces.items():
            column = np.clip(
                ((np.log10(period) - low) / span * (width - 1)).round().astype(int),
                0, width - 1,
            )
            best = np.full(width, -1.0)
            np.maximum.at(best, column, amplitude)
            seen = best >= 0.0
            xs = left + np.nonzero(seen)[0].astype(np.float64)
            ys = bottom - best[seen] / limit * (_PANEL_HEIGHT - 2)
            _polyline(image, xs, ys, _SERIES[name])
    return image


def _ratio_map(maps, analysis) -> np.ndarray:
    import cv2

    reference = maps["multi_line"]
    finite = np.isfinite(reference)
    center = float(np.median(reference[finite])) if np.any(finite) else 0.0
    spread = (
        float(np.percentile(np.abs(reference[finite] - center), 99))
        if np.any(finite) else 0.0
    )
    spread = max(spread, 1.0e-4)
    analysis["ratio_map"]["center_log"] = center
    analysis["ratio_map"]["full_scale_log"] = spread
    short = {
        "multi_line": "multi-line",
        "saved_corrected": "saved correction",
        "frame_corrected": "per-frame correction",
        "fresh_corrected": "fresh fit",
    }
    panels = []
    for name, values in maps.items():
        shown = np.where(np.isfinite(values), values, center)
        gray = np.clip(128.0 + 127.0 * (shown - center) / spread, 0, 255).astype(np.uint8)
        panel = np.repeat(gray[..., None], 3, axis=2)
        header = np.empty((30, panel.shape[1], 3), dtype=np.uint8)
        header[...] = _SURFACE
        cv2.putText(
            header, short[name], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _INK, 1, cv2.LINE_AA
        )
        panels.append(np.concatenate([header, panel], axis=0))
    gap = np.empty((panels[0].shape[0], 12, 3), dtype=np.uint8)
    gap[...] = _SURFACE
    joined = [panels[0]]
    for panel in panels[1:]:
        joined.extend([gap, panel])
    body = np.concatenate(joined, axis=1)
    caption = np.empty((30, max(body.shape[1], 620), 3), dtype=np.uint8)
    caption[...] = _SURFACE
    cv2.putText(
        caption,
        f"green log ratio over Super Fine; black -{100 * spread:.2f}%, white +{100 * spread:.2f}%",
        (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _INK, 1, cv2.LINE_AA,
    )
    if body.shape[1] < caption.shape[1]:
        pad = np.empty((body.shape[0], caption.shape[1] - body.shape[1], 3), dtype=np.uint8)
        pad[...] = _SURFACE
        body = np.concatenate([body, pad], axis=1)
    return np.ascontiguousarray(np.concatenate([caption, body], axis=0))


def summary_text(analysis: dict) -> str:
    """Return a short plain-text summary of an analysis."""

    def percent(value):
        return "-" if value is None else f"{100.0 * value:.3f}%"

    lines = [
        "Banding diagnostics",
        "Values are RMS of the line-mean log ratio over Super Fine, in percent.",
        f"Bands: short {analysis['bands']['short']}; medium {analysis['bands']['medium']}; "
        f"long {analysis['bands']['long']}.",
        "",
        f"Multi-line scan: {analysis['multi_line_shape']}  Super Fine scan: "
        f"{analysis['super_fine_shape']}  type {analysis['dtype']}",
        f"Registration (multi-line row, column of Super Fine's first pixel): "
        f"{analysis['registration']}",
        f"Overlap: {analysis['overlap']['height']} x {analysis['overlap']['width']} "
        f"({100 * analysis['overlap']['share_of_multi_line']:.1f}% of the multi-line scan)",
    ]
    shares = analysis["pixel_shares"]
    for key in ("multi_line_high", "super_fine_high", "multi_line_low", "super_fine_low",
                "outlier", "usable"):
        lines.append(
            f"  {key.replace('_', ' ')} share R/G/B: "
            + " / ".join(f"{100 * value:.2f}%" for value in shares[key])
        )
    lines.append("")
    for label in ("saved", "fresh"):
        value = analysis[f"{label}_calibration"]
        if value is None:
            reason = analysis.get("fresh_calibration_error") if label == "fresh" else None
            lines.append(f"{label.title()} calibration: none{f' ({reason})' if reason else ''}")
        else:
            lines.append(
                f"{label.title()} calibration: {value['ccd_rows']} CCD rows of "
                f"{value['lines_per_row']} lines (period {value['period']}), row curves "
                f"{'applied' if value['row_curves'] else 'none'}, addresses "
                f"{value['address_range'][0]}-{value['address_range'][1]}, measured "
                f"{100 * value['measured_share']:.0f}% of cells, registration "
                f"{value['registration']}, peak-to-peak R/G/B "
                + " / ".join(percent(item) for item in value["peak_to_peak_by_channel"])
            )
    for label, check in analysis["pattern_checks"].items():
        for channel, entry in zip(_CHANNEL_NAMES, check["channels"]):
            measured = entry["multi_line"]
            lines.append(
                f"  {label} repeat vs this scan, {channel}: correlation "
                f"{measured['correlation_at_zero_shift']:.2f} at zero shift, best "
                f"{measured['correlation_at_best_shift']:.2f} at "
                f"{measured['best_shift_lines']} lines; measured/{label} size "
                f"{'-' if measured['measured_over_expected'] is None else round(measured['measured_over_expected'], 2)}"
            )
    for axis in analysis["axes"]:
        lines.append("")
        lines.append(f"Profile along {axis['name']} ({axis['description']})")
        lines.append(
            f"  {'comparison':<18} {'color':<6} {'short':>9} {'medium':>9} {'long':>9} "
            f"{'total':>9} {'long-trend':>10}  top periods"
        )
        for name, comparison in axis["comparisons"].items():
            for channel, report in zip(_CHANNEL_NAMES, comparison["channels"]):
                bands = report["band_rms"]
                peaks = ", ".join(
                    f"{peak['period']:.0f}" if peak["period"] >= 10 else f"{peak['period']:.2f}"
                    for peak in report["top_peaks"][:4]
                )
                lines.append(
                    f"  {name:<18} {channel:<6} {percent(bands['short']):>9} "
                    f"{percent(bands['medium']):>9} {percent(bands['long']):>9} "
                    f"{percent(bands['total']):>9} "
                    f"{percent(report['long_rms_without_trend']):>10}  {peaks}"
                )
    lines.append("")
    return "\n".join(lines)


__all__ = (
    "FORMAT",
    "MEDIUM_PERIOD",
    "SHORT_PERIOD",
    "analyze_banding_pair",
    "summary_text",
)
