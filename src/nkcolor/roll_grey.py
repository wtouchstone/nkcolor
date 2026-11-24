"""Find a roll's grey scale from its negatives' pixels.

User request (2026-10-29): on cross-processed film the color layers do not
track each other, so a grey does not have equal densities. This module finds,
from the pixels of every frame on a roll, the red and blue densities that a
grey has at each green density. The difference from green is the adjustment
each channel needs to make that grey neutral.

Method. Every frame's picture pixels are read as exposure-normalized density
above the roll's film base (``roll_negative``), so film base is 0 in every
channel and frames scanned at different exposures are comparable. Pixels are
grouped by green density. In each group, the red and blue offsets from green
(``red - green``, ``blue - green``) form a two-dimensional histogram, with
each frame given equal weight. Grey and near-grey surfaces are the largest
population that shares one color across the densities of a roll. A grey scale
is also continuous, so the search picks one path through the groups: the path
with the most pixels, where each step moves at most ``STEP_CELLS`` cells in
each offset. One group's own peak can be a sky or foliage; the path keeps to
the population that runs through every density. Each point is refined to the
weighted mean of the cells near it. Groups with too few pixels are not
reported.

Which pixels are grey (user direction, 2026-11-03: "there has to be a more
efficient way of finding neutral greys than running nikon's inversion
MULTIPLE TIMES ... what does nkscan do to find neutrals do that"). Nikon
Scan's negative analyzer (``LS5000.md3:0x100100d0``, transcribed in
``nikon.builder._analyze_prescan_python``) finds its neutral pixels in one
pass and renders nothing: it scales each pixel by the analyzer exposure,
divides the channels by Nikon's fixed characteristic offsets, and keeps a
pixel whose channel ratios all lie between 1/3 and 3 (1/8 and 8 on the
LS-8000). ``nikon_neutral_mask`` is that gate, with the binary's own
constants and reject rule. The search below runs once over the pixels the
gate keeps. Until 2026-11-03 each pixel was weighted by how grey Nikon's
inversion rendered it (``neutral_weights``), over four render passes.

Inputs are pixels only. The method has no film type, stock, or metadata.

The Rust core (``native/src/roll.rs``) runs the weights and the search when
the native library is present (2026-11-03); this module is the reference and
the fallback. The native search smooths in a fixed order; NumPy hands that sum
to the platform's BLAS, so the two agree to about 1e-15, not to the last bit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from . import native_prepare
from .native_core import get_native_core
from .nikon import builder, roll_negative


FS16 = 65535
#: Pixels at or above this code are film base, holes, or clipped.
HIGH_CODE = 0.98 * FS16
#: Pixels at or below this code are too dense to read.
LOW_CODE = 0.002 * FS16
GROUPS = 32
#: Green density range: from this low percentile to this high percentile.
GREEN_PERCENTILES = (0.5, 99.5)
OFFSET_LIMIT = 1.2
OFFSET_STEP = 0.01
SMOOTH_CELLS = 2.0
REFINE_RADIUS = 0.04
#: A group is reported when it holds this share of the roll's pixels.
MIN_GROUP_SHARE = 0.002
#: The largest move of the path, in offset cells, from one group to the next.
STEP_CELLS = 3


#: How far from neutral a rendered pixel may be, as log2 of red over green
#: and of blue over green, before its weight falls to 0.61.
NEUTRAL_SIGMA = 0.2
#: Rendered pixels outside this range are clipped or too dark to judge.
RENDER_RANGE = (0.03, 0.97)


def _native():
    native = get_native_core("roll_grey")
    return native if native is not None and native.analysis else None


def nikon_neutral_mask(
    codes16: np.ndarray,
    exposure: Sequence[float],
    variant: builder.BuilderVariant = builder.SMALL_SCANNER_BUILDER,
    densities: Sequence[float] = builder.DEFAULT_DENSITIES,
    per_channel: bool = False,
) -> np.ndarray:
    """Nikon Scan's neutral gate for one frame's pixel rows, one pass.

    ``codes16`` holds one RGB row per pixel, in raster order. ``exposure``
    puts them in the analyzer's scale: Nikon multiplies its meter codes by
    the analyzer exposure (``ScannerPipeline.analyzer_exposure``); scan
    codes first need the meter over the scan exposure. The test is the
    binary's, from ``builder._analyze_prescan_python``: the three channel
    ratios against Nikon's characteristic offsets, the variant's ratio
    limits, and the rule that accepts every later pixel once 90% of the
    frame is rejected (``builder._balanced_mask``). Nikon gates each channel
    on its own (``per_channel`` returns those three masks); a grey here
    passes the gate in all three channels.

    The native library runs it (port step 5, 2026-11-13: step
    ``roll_pixels``); ``_nikon_neutral_mask_python`` is the reference.
    """
    native = get_native_core(native_prepare.ROLL_PIXELS)
    if native is None:
        return _nikon_neutral_mask_python(codes16, exposure, variant, densities, per_channel)
    masks = native_prepare.neutral_mask(
        native, np.asarray(codes16).reshape(-1, 3), exposure, densities,
        float(variant.ratio_low), float(variant.ratio_high), float(builder.REJECT_LIMIT),
        bool(variant.require_both_ratios),
    )
    return masks if per_channel else np.all(masks, axis=1)


def _nikon_neutral_mask_python(codes16, exposure, variant, densities, per_channel) -> np.ndarray:
    rows = np.asarray(codes16).reshape(-1, 3)
    values = rows.astype(np.float64) * np.asarray(exposure, dtype=np.float64).reshape(3)
    density = np.asarray(densities, dtype=np.float64).reshape(3)
    balance = 10.0 ** np.array([
        density[1] - density[0],
        density[2] - density[0],
        density[2] - density[1],
    ])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.column_stack([
            values[:, 0] / (balance[0] * values[:, 1]),
            values[:, 0] / (balance[1] * values[:, 2]),
            values[:, 1] / (balance[2] * values[:, 2]),
        ])
    valid = (ratios > variant.ratio_low) & (ratios < variant.ratio_high)
    masks = np.column_stack([
        builder._balanced_mask(
            valid[:, first], valid[:, second], rows.shape[0],
            require_both=variant.require_both_ratios,
        )
        for first, second in ((0, 1), (0, 2), (1, 2))
    ])
    return masks if per_channel else np.all(masks, axis=1)


def readable_rows(rows: np.ndarray) -> np.ndarray:
    """Which 16-bit pixel rows are neither clipped, film base, nor too dense.

    The native library runs it (step ``roll_pixels``).
    """
    native = get_native_core(native_prepare.ROLL_PIXELS)
    if native is None:
        return _readable_rows_python(rows)
    keep, _density = native_prepare.roll_densities(native, np.asarray(rows).reshape(-1, 3))
    return keep


def _readable_rows_python(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows)
    return np.all((rows > LOW_CODE) & (rows < HIGH_CODE), axis=1)


def readable_densities(
    rows: np.ndarray, subtract, exposures=None
) -> Tuple[np.ndarray, np.ndarray]:
    """The readable 16-bit rows (``readable_rows``) and their densities.

    The density of a readable row is ``-log10(code / FS16) - subtract``, or
    ``(-log10(code / FS16) + log10(exposures)) - subtract`` with
    ``exposures``: the exposure-normalized density of the roll analysis.
    The native library runs it (step ``roll_pixels``).
    """
    native = get_native_core(native_prepare.ROLL_PIXELS)
    if native is None:
        return _readable_densities_python(rows, subtract, exposures)
    return native_prepare.roll_densities(
        native, np.asarray(rows).reshape(-1, 3), subtract=subtract, exposures=exposures
    )


def _readable_densities_python(rows, subtract, exposures=None):
    rows = np.asarray(rows, dtype=np.uint16).reshape(-1, 3)
    keep = _readable_rows_python(rows)
    subtract = np.asarray(subtract, dtype=np.float64).reshape(3)
    if exposures is None:
        density = -np.log10(rows[keep] / FS16) - subtract
    else:
        exposures = np.asarray(exposures, dtype=np.float64).reshape(3)
        density = -np.log10(rows[keep].astype(np.float64) / FS16) + np.log10(exposures)
        density = density - subtract
    return keep, density


def nikon_gate_exposure(captured, meter, startup, profile) -> np.ndarray:
    """The scale that puts scan codes where Nikon's analyzer reads its meter."""
    captured = np.maximum(np.asarray(captured, dtype=np.float64), 1.0)
    meter = np.maximum(np.asarray(meter, dtype=np.float64), 1.0)
    startup = np.asarray(startup, dtype=np.float64)
    return meter / captured * np.asarray(profile.analyzer_exposure(startup, meter), dtype=np.float64)


def neutral_weights_codes(rendered16: np.ndarray) -> np.ndarray:
    """``neutral_weights`` of rendered 16-bit rows (``rendered16 / FS16``)."""
    native = _native()
    if native is not None:
        return native.roll_neutral_weights(rendered16)
    return neutral_weights(np.asarray(rendered16) / FS16)


def neutral_weights(rendered: np.ndarray) -> np.ndarray:
    """How grey each rendered pixel is: 1 at neutral, falling with color.

    ``rendered`` holds one RGB row per pixel, from 0 to 1, after the inversion.
    """
    rgb = np.asarray(rendered, dtype=np.float64).reshape(-1, 3)
    usable = np.all((rgb > RENDER_RANGE[0]) & (rgb < RENDER_RANGE[1]), axis=1)
    safe = np.maximum(rgb, 1e-4)
    red = np.log2(safe[:, 0] / safe[:, 1])
    blue = np.log2(safe[:, 2] / safe[:, 1])
    return np.where(usable, np.exp(-(red ** 2 + blue ** 2) / (2 * NEUTRAL_SIGMA ** 2)), 0.0)


@dataclass(frozen=True)
class GreyScale:
    """The grey scale of one roll, as density above film base."""

    green: Tuple[float, ...]
    red: Tuple[float, ...]
    blue: Tuple[float, ...]
    share: Tuple[float, ...]
    frame_count: int
    base: Tuple[float, float, float]
    base_frames: Tuple[int, int, int]

    def adjustments(self) -> Mapping[str, Tuple[float, ...]]:
        """Density to add to each channel at each point so it matches green."""
        green = np.asarray(self.green)
        return {
            "red": tuple(float(v) for v in green - np.asarray(self.red)),
            "green": tuple(0.0 for _ in self.green),
            "blue": tuple(float(v) for v in green - np.asarray(self.blue)),
        }

    def straight_lines(self) -> Mapping[str, Tuple[float, float, float]]:
        """A weighted straight line through each channel against green.

        Returns (slope, offset, largest distance from the line) per channel.
        A slope of 1 and offset 0 is already neutral. A large distance means
        the channel bends against green, so one slope cannot fix it.
        """
        green = np.asarray(self.green)
        weight = np.sqrt(np.asarray(self.share))
        result = {}
        for name, values in (("red", self.red), ("blue", self.blue)):
            values = np.asarray(values)
            slope, offset = np.polyfit(green, values, 1, w=weight)
            distance = float(np.max(np.abs(values - (slope * green + offset))))
            result[name] = (float(slope), float(offset), distance)
        return result

    def to_mapping(self) -> dict:
        lines = self.straight_lines() if len(self.green) >= 2 else {}
        return {
            "green": list(self.green),
            "red": list(self.red),
            "blue": list(self.blue),
            "share": list(self.share),
            "adjustments": {k: list(v) for k, v in self.adjustments().items()},
            "lines": {k: list(v) for k, v in lines.items()},
            "frame_count": self.frame_count,
            "base": list(self.base),
            "base_frames": list(self.base_frames),
        }


def picture_density(
    source16: np.ndarray, exposures: Sequence[float], base: np.ndarray
) -> np.ndarray:
    """Picture pixels as density above film base, one row per pixel."""
    pixels, keep = picture_rows(source16)
    return roll_negative.normalized_density(pixels[keep] / FS16, exposures) - base.reshape(1, 3)


def picture_rows(source16: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The picture's pixels, one row each, and which of them can be read."""
    pixels = roll_negative.picture(np.asarray(source16)[..., :3]).reshape(-1, 3)
    pixels = pixels.astype(np.float64)
    keep = np.all((pixels > LOW_CODE) & (pixels < HIGH_CODE), axis=1)
    return pixels, keep


def _smooth(histogram: np.ndarray, sigma: float) -> np.ndarray:
    radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    out = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 0, histogram)
    return np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, out)


def _best_path(scores: Sequence[np.ndarray]):
    """The cell in each score map on the path with the largest total.

    Each step moves at most ``STEP_CELLS`` cells in each direction.
    """
    size = scores[0].shape
    total = scores[0].copy()
    moves = []
    for score in scores[1:]:
        best = np.full(size, -np.inf)
        choice = np.zeros(size + (2,), dtype=np.int64)
        padded = np.pad(total, STEP_CELLS, constant_values=-np.inf)
        for di in range(-STEP_CELLS, STEP_CELLS + 1):
            for dj in range(-STEP_CELLS, STEP_CELLS + 1):
                # The previous cell (i + di, j + dj) for each cell (i, j).
                shifted = padded[
                    STEP_CELLS + di:STEP_CELLS + di + size[0],
                    STEP_CELLS + dj:STEP_CELLS + dj + size[1],
                ]
                better = shifted > best
                best = np.where(better, shifted, best)
                choice[better] = (di, dj)
        moves.append(choice)
        total = best + score
    i, j = np.unravel_index(int(np.argmax(total)), size)
    path = [(int(i), int(j))]
    for choice in reversed(moves):
        di, dj = choice[i, j]
        i, j = i + di, j + dj
        path.append((int(i), int(j)))
    return list(reversed(path))


def grey_scale(
    densities: Sequence[np.ndarray],
    *,
    weights: Optional[Sequence[np.ndarray]] = None,
    base: Sequence[float] = (0.0, 0.0, 0.0),
    base_frames: Sequence[int] = (0, 0, 0),
) -> GreyScale:
    """Find the grey scale from each frame's density rows (``picture_density``).

    ``weights``, one array per frame and one value per row, says how likely
    each pixel is to be grey. Without it every pixel counts the same.
    """
    native = _native()
    if native is not None:
        frames = [np.asarray(d, dtype=np.float64).reshape(-1, 3) for d in densities]
        if weights is None:
            weights = [np.ones(len(d)) for d in frames]
        pixel_weights = [np.asarray(w, dtype=np.float64).reshape(-1) for w in weights]
        if [len(w) for w in pixel_weights] != [len(d) for d in frames]:
            raise ValueError("each frame needs one weight per pixel")
        points, used = native.roll_grey_scale(frames, pixel_weights)
        return GreyScale(
            green=tuple(float(v) for v in points[0]), red=tuple(float(v) for v in points[1]),
            blue=tuple(float(v) for v in points[2]), share=tuple(float(v) for v in points[3]),
            frame_count=used,
            base=tuple(float(v) for v in base),
            base_frames=tuple(int(v) for v in base_frames),
        )
    return _grey_scale_python(densities, weights, base, base_frames)


def _grey_scale_python(densities, weights, base, base_frames) -> GreyScale:
    frames = [np.asarray(d, dtype=np.float64).reshape(-1, 3) for d in densities]
    if weights is None:
        weights = [np.ones(len(d)) for d in frames]
    pixel_weights = [np.asarray(w, dtype=np.float64).reshape(-1) for w in weights]
    if [len(w) for w in pixel_weights] != [len(d) for d in frames]:
        raise ValueError("each frame needs one weight per pixel")
    kept = [(d, w) for d, w in zip(frames, pixel_weights) if len(d) and w.sum() > 0]
    frames = [d for d, _w in kept]
    pixel_weights = [w for _d, w in kept]
    if not frames:
        raise ValueError("the roll has no picture pixels to analyze")
    green_all = np.concatenate([d[:, 1] for d in frames])
    low, high = np.percentile(green_all, GREEN_PERCENTILES)
    low = max(0.0, float(low))
    if not high > low:
        raise ValueError("the roll has no usable density range")
    edges = np.linspace(low, float(high), GROUPS + 1)
    cells = int(round(2 * OFFSET_LIMIT / OFFSET_STEP))
    offset_edges = np.linspace(-OFFSET_LIMIT, OFFSET_LIMIT, cells + 1)
    centres = (offset_edges[:-1] + offset_edges[1:]) / 2
    histograms = np.zeros((GROUPS, cells, cells))
    for d, w in zip(frames, pixel_weights):
        group = np.clip(np.searchsorted(edges, d[:, 1], side="right") - 1, 0, GROUPS - 1)
        inside = (d[:, 1] >= low) & (d[:, 1] <= high)
        # Each frame counts the same, whatever its size or weight
        w = w / w.sum()
        for index in range(GROUPS):
            take = inside & (group == index)
            rows = d[take]
            if not len(rows):
                continue
            h, _, _ = np.histogram2d(
                rows[:, 0] - rows[:, 1], rows[:, 2] - rows[:, 1],
                bins=(offset_edges, offset_edges), weights=w[take],
            )
            histograms[index] += h
    total = histograms.sum() or 1.0
    groups = [index for index in range(GROUPS) if histograms[index].sum() / total >= MIN_GROUP_SHARE]
    if not groups:
        raise ValueError("the roll has too few pixels to find a grey scale")
    smoothed = [_smooth(histograms[index], SMOOTH_CELLS) for index in groups]
    path = _best_path([value / max(float(value.max()), 1e-12) for value in smoothed])
    green, red, blue, share = [], [], [], []
    near = int(np.ceil(REFINE_RADIUS / OFFSET_STEP))
    for index, smooth, (i, j) in zip(groups, smoothed, path):
        mass = histograms[index].sum() / total
        a0, a1 = max(0, i - near), min(cells, i + near + 1)
        b0, b1 = max(0, j - near), min(cells, j + near + 1)
        window = smooth[a0:a1, b0:b1]
        red_offset = float((window.sum(axis=1) * centres[a0:a1]).sum() / window.sum())
        blue_offset = float((window.sum(axis=0) * centres[b0:b1]).sum() / window.sum())
        g = float((edges[index] + edges[index + 1]) / 2)
        green.append(g)
        red.append(g + red_offset)
        blue.append(g + blue_offset)
        share.append(float(mass))
    if not green:
        raise ValueError("the roll has too few pixels to find a grey scale")
    red, blue = smooth_above_toe(green, red, blue, share)
    return GreyScale(
        green=tuple(green), red=tuple(red), blue=tuple(blue), share=tuple(share),
        frame_count=len(frames),
        base=tuple(float(v) for v in base),
        base_frames=tuple(int(v) for v in base_frames),
    )


#: Above this green density (above film base) the grey scale is one smooth
#: curve per channel (``smooth_above_toe``).
TOE_KNEE = 0.30
#: Above the knee the search result blends into the curve over this range;
#: below the knee it stays as found.
TOE_BLEND = 0.15
#: The fewest grey scale points above the knee for the curve.
TOE_FIT_POINTS = 5


def _solve3(m, v):
    """Cramer's rule for a 3 by 3 system; None when it is singular."""
    def det(a):
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    d = det(m)
    if not abs(d) > 1e-18:
        return None
    out = []
    for column in range(3):
        a = [[v[row] if col == column else m[row][col] for col in range(3)] for row in range(3)]
        out.append(det(a) / d)
    return out


def smooth_above_toe(green, red, blue, share):
    """Make each channel one smooth curve against green above the toe.

    User direction, 2026-11-12 ("4. yes": make the grey search harder to
    fool). The search follows the largest population that runs through the
    densities, so a large coloured surface can bend it: blue sky gave the
    London 250D frames 02-18 a blue bump of +0.10 at green 1.0-1.3. True
    greys above green 0.3 follow one quadratic in each channel's offset from
    green within 0.006-0.015 rms on every chart roll; a straight line misses
    Pro Image's blue by up to 0.074 (``diagnostics/grey-scale-smoothing``).

    Each channel's offset from green, at the points from ``TOE_KNEE`` up,
    gets a share-weighted quadratic. The search result blends into it from
    the knee over ``TOE_BLEND``; below the knee it stays as found, so the
    toe keeps its own shape. On the XA
    250D roll the grey scale's distance from the chart greys fell from
    0.023 / 0.049 (red / blue rms) to 0.019 / 0.038, and the London sky bump
    from +0.10 to +0.05. Plain sums in point order, so the Rust core gives
    the same bits. With fewer than ``TOE_FIT_POINTS`` points above the knee
    the grey scale stays as found.
    """
    green = [float(v) for v in green]
    keep = [i for i, g in enumerate(green) if g >= TOE_KNEE]
    if len(keep) < TOE_FIT_POINTS:
        return list(red), list(blue)
    out = []
    for values in (red, blue):
        offsets = [float(values[i]) - green[i] for i in range(len(green))]
        s = [0.0] * 5
        t = [0.0] * 3
        for i in keep:
            g, w, o = green[i], float(share[i]), offsets[i]
            power = 1.0
            for k in range(5):
                s[k] += w * power
                if k < 3:
                    t[k] += w * power * o
                power *= g
        c = _solve3([[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]], t)
        if c is None:
            out.append(list(values))
            continue
        smoothed = []
        for i, g in enumerate(green):
            fit = c[0] + c[1] * g + c[2] * g * g
            blend = min(1.0, max(0.0, (g - TOE_KNEE) / TOE_BLEND))
            smoothed.append(g + (1.0 - blend) * offsets[i] + blend * fit)
        out.append(smoothed)
    return out[0], out[1]


#: Points in each neutralizing curve between its two end points.
CURVE_POINTS = 9


def neutralizing_curves(
    scale, low: Sequence[float], high: Sequence[float], target=None, goal=None, knots=None, clip=True,
) -> Mapping[str, list]:
    """Pre-calibration curve points that make the grey scale neutral.

    ``scale`` must be measured in the pre-calibration density domain: each
    image's density minus that image's reference density. ``low`` and
    ``high`` are the global dmin and dmax of that domain, per channel. A
    curve maps a channel's normalized density to the density a grey must
    leave with. ``target(green)`` gives that density for each channel as a
    (3, n) array, from green's density on the grey scale; the web UI passes
    Nikon's grey line (``nikon.grey_line.line_above_base``, user direction
    2026-11-07). ``goal``, a (3, n) array, gives those densities directly,
    one column per grey scale point (``nikon.grey_line.neutral_points``).
    ``scale`` needs ``green``, ``red`` and ``blue``. Without either a grey
    leaves with equal densities. Green stays
    straight. Each curve runs from input 0 to input 1. Film base (density 0)
    stays where it is in every channel, because it is every frame's black
    point; below it the curve is straight, and from it the curve runs
    straight to the first measured point (user report, 2026-11-07: purple-blue
    shadows; the curves moved film base by red +0.028 and blue -0.039). Past
    the top of the measured range it follows the slope of the top part.
    ``knots``, a (3, k) array of input densities (the picked greys, user
    direction 2026-11-23), adds a curve point at each, so the curve passes
    each picked grey exactly. With ``clip`` False, outputs above 1 stay
    (2026-11-23: a curve clipped at the top of its axis flattened 014's
    clouds); the caller gives the render room for them
    (``density_curves.room_for_curves``).
    """
    low = np.asarray(low, dtype=np.float64).reshape(3)
    high = np.asarray(high, dtype=np.float64).reshape(3)
    span = np.maximum(high - low, 1e-9)
    def part(name):
        return scale[name] if isinstance(scale, Mapping) else getattr(scale, name)

    green = np.asarray(part("green"), dtype=np.float64)
    if goal is not None:
        goal = np.asarray(goal, dtype=np.float64).reshape(3, green.size)
    elif target is not None:
        goal = np.asarray(target(green), dtype=np.float64)
    else:
        goal = np.stack([green] * 3)
    curves = {"green": [[0.0, 0.0], [1.0, 1.0]]}
    for channel, name in ((0, "red"), (2, "blue")):
        x = np.maximum.accumulate(np.asarray(part(name), dtype=np.float64))
        keep = np.r_[True, np.diff(x) > 1e-6]
        x, y = x[keep], goal[channel][keep]
        if len(x) < 2:
            curves[name] = [[0.0, 0.0], [1.0, 1.0]]
            continue
        nx = (x - low[channel]) / span[channel]
        # The channel's output density is the goal: low + y * span = goal.
        ny = (y - low[channel]) / span[channel]
        samples = np.linspace(nx[0], nx[-1], CURVE_POINTS)
        if knots is not None:
            extra = (np.asarray(knots, dtype=np.float64).reshape(3, -1)[channel] - low[channel]) / span[channel]
            extra = extra[(extra > nx[0]) & (extra < nx[-1])]
            samples = np.union1d(samples, extra)
        values = np.interp(samples, nx, ny)
        tail = max(1, len(nx) // 4)
        end_slope = (ny[-1] - ny[-1 - tail]) / max(nx[-1] - nx[-1 - tail], 1e-9)
        base = float(np.clip(-low[channel] / span[channel], 0.0, 1.0))
        points = [(0.0, 0.0)] + ([(base, base)] if base > 0.0 else [])
        points += [(float(a), float(b)) for a, b in zip(samples, values) if base < a < 1.0]
        points.append((1.0, values[-1] + (1.0 - samples[-1]) * end_slope))
        result = []
        for a, b in points:
            b = float(np.clip(b, 0.0, 1.0)) if clip else float(max(b, 0.0))
            if result and (a <= result[-1][0]):
                continue
            if result:
                b = max(b, result[-1][1])
            result.append([round(float(a), 6), round(b, 6)])
        curves[name] = result
    return {name: curves[name] for name in ("red", "green", "blue")}


__all__ = [
    "CURVE_POINTS", "GreyScale", "grey_scale", "neutral_weights", "neutral_weights_codes",
    "nikon_gate_exposure", "nikon_neutral_mask",
    "neutralizing_curves", "picture_density", "picture_rows", "readable_densities",
    "readable_rows",
]
