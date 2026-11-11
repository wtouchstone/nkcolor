"""Colour fringe correction measured from each picture (user request, 2026-11-11).

A camera lens can leave red and blue a little softer than green, or a little
larger or smaller. Thin dark detail against a bright sky then turns magenta
or green. The size of the fault changes from lens to lens and across the
frame, so this module measures it from the picture itself and corrects only
what it measured. The same pixels always give the same result.

Input: a rendered picture (H x W x 3, uint16, sRGB-encoded), before the
user's tone edits. All work is in linear light.

Measure (``measure``), on a grid of areas, where green has strong fine detail
and the wide-area colour is close to the picture's grey:

- Shift: how far red and blue sit from green (phase correlation of the fine
  detail). One scale about the picture centre per channel is fitted to all
  areas, because this fault grows from the centre out.
- Softness: after the shift, how much of green's fine contrast red and blue
  keep (``loss`` = 1 - kept share), and how much blur makes green match.

Correct (``apply``):

- Scale red and blue about the centre by the measured amount.
- Give red and blue green's fine detail, in proportion to the measured loss
  in each area (``LOSS_FULL`` or more: all of it). The detail size follows
  the measured blur.
- Remove the colour that is left beside strong edges, again in proportion to
  the measured loss.

Where red and blue are as sharp as green and in the same place, nothing
changes. Constants are in pixels at 4000 dpi; ``apply`` and ``measure`` take
the picture's scale against that.

The Rust core (``native/src/fringe.rs``) runs the same steps when the native
library is present, and ``measure`` and ``apply`` then call it; this module
is the reference. The two agree closely but not to the bit
(``tests/test_lens_fringe_native.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .native_core import get_native_core, register_step

try:  # The reference needs OpenCV; the native path does not.
    import cv2
except ImportError:  # pragma: no cover - only when OpenCV is absent
    cv2 = None

FORMAT = "nkcolor-lens-fringe-v1"
#: Areas along the long and the short side.
GRID_LONG, GRID_SHORT = 8, 6
#: Fine detail: green less a blur of this size (px at 4000 dpi).
DETAIL_SIGMA = 3.0
#: Wide-area colour and level: a blur of this size.
WIDE_SIGMA = 25.0
#: A pixel is strong detail when its fine detail is this share of the level.
DETAIL_LEAST = 0.04
#: Wide-area colour within this log distance of the picture's grey.
NEUTRAL_LOG = 0.25
#: An area needs this many detail pixels to count.
LEAST_PIXELS = 1500
#: Phase correlation below this response is not used for the shift.
LEAST_RESPONSE = 0.15
#: Loss at or above this share gets all of green's detail.
LOSS_FULL = 0.25
#: Detail size for the correction: this many times the measured blur.
DETAIL_FACTOR = 5.0
DETAIL_MIN, DETAIL_MAX = 2.0, 16.0
BLURS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
_CHANNELS = (0, 2)


@dataclass(frozen=True)
class FringeMeasurement:
    """One picture's measured colour fringe.

    ``scale``: red and blue size against green (1.0: same). ``loss``: red and
    blue, grid rows x grid columns, the share of green's fine contrast that
    the channel lacks (0 where not measured). ``blur``: red and blue, the
    blur that makes green match, px at 4000 dpi. ``counts``: detail pixels
    per area. ``shape``: the measured picture's height and width. ``grey``:
    the picture's grey as log red/green and blue/green.
    """

    scale: tuple
    loss: np.ndarray
    blur: tuple
    counts: np.ndarray
    shape: tuple
    grey: tuple = (0.0, 0.0)

    @property
    def active(self) -> bool:
        return bool(np.any(self.loss > 0.02) or any(abs(s - 1.0) > 1e-5 for s in self.scale))

    def to_mapping(self) -> Dict[str, object]:
        return {
            "format": FORMAT,
            "scale": [round(float(v), 7) for v in self.scale],
            "loss": np.round(self.loss, 4).tolist(),
            "blur": [round(float(v), 3) for v in self.blur],
            "counts": self.counts.astype(int).tolist(),
            "shape": [int(v) for v in self.shape],
            "grey": [round(float(v), 5) for v in self.grey],
        }

    @classmethod
    def from_mapping(cls, value: Dict[str, object]) -> "FringeMeasurement":
        if value.get("format") != FORMAT:
            raise ValueError("this is not a colour fringe measurement")
        loss = np.asarray(value["loss"], dtype=np.float64)
        counts = np.asarray(value["counts"], dtype=np.int64)
        if loss.ndim != 3 or loss.shape[0] != 2 or counts.shape != loss.shape[1:]:
            raise ValueError("the colour fringe measurement has the wrong shape")
        scale = tuple(float(v) for v in value["scale"])
        blur = tuple(float(v) for v in value["blur"])
        if len(scale) != 2 or len(blur) != 2 or not all(np.isfinite(scale + blur)):
            raise ValueError("the colour fringe measurement has bad values")
        grey = tuple(float(v) for v in value.get("grey", (0.0, 0.0)))
        return cls(scale, loss, blur, counts, tuple(int(v) for v in value["shape"]), grey)

    def summary(self) -> Dict[str, object]:
        measured = self.counts > 0
        return {
            "scale_ppm": [round((s - 1.0) * 1e6, 1) for s in self.scale],
            "blur_px": [round(b, 2) for b in self.blur],
            "loss_median": [round(float(np.median(self.loss[i][measured])), 3) if measured.any() else 0.0
                            for i in range(2)],
            "loss_max": [round(float(self.loss[i].max()), 3) for i in range(2)],
            "areas_measured": int(measured.sum()),
            "areas": int(measured.size),
        }


def to_linear(image: np.ndarray) -> np.ndarray:
    v = image.astype(np.float32) / 65535.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def from_linear(lin: np.ndarray) -> np.ndarray:
    v = np.clip(lin, 0.0, 1.0)
    v = np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1 / 2.4) - 0.055)
    return np.clip(np.rint(v * 65535.0), 0, 65535).astype(np.uint16)


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return x
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


_WIDE_STEP = 4


def _wide_small(lin: np.ndarray, px: float) -> np.ndarray:
    """The wide-area blur of all three channels, on a copy reduced 4 times.

    The wide blur is smooth, so working reduced changes it very little and
    is much faster.
    """
    h, w = lin.shape[:2]
    small = cv2.resize(lin, (max(1, w // _WIDE_STEP), max(1, h // _WIDE_STEP)), interpolation=cv2.INTER_AREA)
    return _blur(small, WIDE_SIGMA * px / _WIDE_STEP)


def _wide_at(small: np.ndarray, full_shape, box) -> np.ndarray:
    """The wide blur for one box (y0, y1, x0, x1) of the full picture."""
    h, w = full_shape
    y0, y1, x0, x1 = box
    sh, sw = small.shape[:2]
    # full pixel p sits at small coordinate (p + 0.5) / step - 0.5
    ys = (np.arange(y0, y1) + 0.5) * sh / h - 0.5
    xs = (np.arange(x0, x1) + 0.5) * sw / w - 0.5
    mx, my = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
    return cv2.remap(small, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _grid(shape) -> tuple:
    h, w = shape
    return (GRID_LONG, GRID_SHORT)[::-1] if w >= h else (GRID_LONG, GRID_SHORT)


def _scale_channel(channel: np.ndarray, factor: float) -> np.ndarray:
    """Undo a channel that is ``factor`` times the size of green, about the centre."""
    if abs(factor - 1.0) < 1e-7:
        return channel
    h, w = channel.shape
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    # output(p) = input(c + (p - c) * factor)
    m = np.float32([[factor, 0, cx - cx * factor], [0, factor, cy - cy * factor]])
    return cv2.warpAffine(channel, m, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)


def _areas(shape, rows, cols, margin):
    h, w = shape
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)
    for i in range(rows):
        for j in range(cols):
            y0, y1, x0, x1 = ys[i], ys[i + 1], xs[j], xs[j + 1]
            yield i, j, (y0, y1, x0, x1), (max(0, y0 - margin), min(h, y1 + margin),
                                           max(0, x0 - margin), min(w, x1 + margin))


def _masks(lin_area, grey, px, wide=None):
    """Strong fine detail in green where the wide-area colour is near grey.

    Detail strength is judged on a smoothed magnitude, so grain that happens
    to be large on one pixel does not choose that pixel. ``wide``: the
    wide-area blur of this area (computed here when not given).
    """
    if wide is None:
        wide = _blur(lin_area, WIDE_SIGMA * px)
    g = lin_area[..., 1]
    level = np.maximum(wide[..., 1], 1e-4)
    fine = g - _blur(g, DETAIL_SIGMA * px)
    strong = _blur(np.abs(fine), 2.0 * px) / level > DETAIL_LEAST
    neutral = np.ones_like(strong)
    ratios = []
    for c, ref in zip(_CHANNELS, grey):
        r = np.maximum(wide[..., c], 1e-5) / level
        ratios.append(r)
        neutral &= np.abs(np.log(r) - ref) < NEUTRAL_LOG
    mask = strong & neutral & (g > 0.002) & (lin_area.max(axis=2) < 0.98)
    return mask, ratios, level


def _grain(fine_rel: np.ndarray, detail: np.ndarray) -> float:
    """Grain variance of relative fine detail, from the pixels away from detail."""
    flat = fine_rel[~detail]
    if flat.size < 1000:
        return 0.0
    return float((1.4826 * np.median(np.abs(flat - np.median(flat)))) ** 2)


#: The Rust code is close to this reference but not bit for bit, so a setting
#: may select the reference (``nkcolor.native_core``, ``exact=False``).
STEP = register_step(
    "lens_fringe",
    "Measures and corrects the colour fringes of a rendered picture.",
    exact=False,
).name


def _native():
    native = get_native_core(STEP)
    return native if native is not None and getattr(native, "fringe", False) else None


def measure(image: np.ndarray, px: float = 1.0) -> FringeMeasurement:
    """Measure one rendered picture (uint16 sRGB). ``px``: pixels per 4000 dpi pixel."""
    if image.ndim != 3 or image.shape[2] < 3:
        raise TypeError("the picture must be an H by W by 3 image")
    native = _native()
    if native is not None and image.dtype == np.uint16 and min(image.shape[:2]) >= 2:
        rows, cols = _grid(image.shape[:2])
        scale, loss, blur, counts, grey = native.fringe_measure(image[..., :3], px, rows, cols)
        return FringeMeasurement(tuple(float(v) for v in scale), loss, tuple(float(v) for v in blur), counts,
                                 tuple(int(v) for v in image.shape[:2]), tuple(float(v) for v in grey))
    return _measure_python(image, px)


def _measure_python(image: np.ndarray, px: float) -> FringeMeasurement:
    lin = to_linear(image[..., :3])
    h, w = lin.shape[:2]
    rows, cols = _grid((h, w))
    margin = int(np.ceil(6 * DETAIL_SIGMA * px)) + 8
    wide_small = _wide_small(lin, px)
    small = lin[::8, ::8]
    grey = [float(np.median(np.log(np.maximum(small[..., c], 1e-5) / np.maximum(small[..., 1], 1e-5))))
            for c in _CHANNELS]

    def ratios_level(sub):
        return np.maximum(_blur(sub[..., 1], WIDE_SIGMA * px / 2), 1e-4)

    # Pass 1: shift of red and blue against green, per area
    spots = []
    counts = np.zeros((rows, cols), np.int64)
    for i, j, (y0, y1, x0, x1), (Y0, Y1, X0, X1) in _areas((h, w), rows, cols, margin):
        area = lin[Y0:Y1, X0:X1]
        mask, ratios, _ = _masks(area, grey, px, _wide_at(wide_small, (h, w), (Y0, Y1, X0, X1)))
        inner = mask[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
        counts[i, j] = int(inner.sum())
        if counts[i, j] < LEAST_PIXELS:
            continue
        # Phase correlation on the 512 px square with the most detail
        side = min(512, area.shape[0], area.shape[1])
        dens = cv2.blur(mask.astype(np.float32), (side, side), borderType=cv2.BORDER_CONSTANT)
        half = side // 2
        dens[:half] = dens[dens.shape[0] - half:] = 0
        dens[:, :half] = dens[:, dens.shape[1] - half:] = 0
        sy, sx = np.unravel_index(int(np.argmax(dens)), dens.shape)
        sy, sx = min(max(sy, half), area.shape[0] - half), min(max(sx, half), area.shape[1] - half)
        box = (slice(sy - half, sy - half + side), slice(sx - half, sx - half + side))
        sub = area[box]
        # No detail weight here: a weight taken from green, shared by both
        # images, pulls the correlation peak towards no shift.
        weight = 1.0
        g = sub[..., 1]
        gf = (g - _blur(g, DETAIL_SIGMA * px)) / ratios_level(sub)
        window = cv2.createHanningWindow((side, side), cv2.CV_64F)
        centre = (X0 + sx - (w - 1) / 2.0, Y0 + sy - (h - 1) / 2.0)
        spots.append(((Y0 + sy - half, X0 + sx - half, side), weight, gf.astype(np.float64), window, centre,
                      [r[box] for r in ratios], counts[i, j]))

    def shifts_for(picture):
        found = {c: [] for c in _CHANNELS}
        for (top, left, side), weight, gf, window, centre, ratio_box, n in spots:
            sub = picture[top:top + side, left:left + side]
            for k, c in enumerate(_CHANNELS):
                ch = sub[..., c] / ratio_box[k]
                cf = (ch - _blur(ch, DETAIL_SIGMA * px)) / ratios_level(sub)
                # OpenCV multiplies its inputs by the window in place when the
                # size needs no padding, so green's detail goes in as a copy.
                (dx, dy), response = cv2.phaseCorrelate(gf.copy(), cf.astype(np.float64), window)
                if response >= LEAST_RESPONSE and abs(dx) < 4 * px and abs(dy) < 4 * px:
                    found[c].append((centre, (dx, dy), n))
        result = []
        for c in _CHANNELS:
            num = den = 0.0
            for (cx, cy), (dx, dy), n in found[c]:
                num += n * (dx * cx + dy * cy)
                den += n * (cx * cx + cy * cy)
            result.append(1.0 + num / den if den > 0 else 1.0)
        return result

    # Phase correlation reads small shifts short, so measure again after the
    # first correction and add what is left.
    scale = shifts_for(lin)
    aligned = lin.copy()
    for k, c in enumerate(_CHANNELS):
        aligned[..., c] = _scale_channel(lin[..., c], scale[k])
    rest = shifts_for(aligned)
    scale = [a * b for a, b in zip(scale, rest)]
    for k, c in enumerate(_CHANNELS):
        aligned[..., c] = _scale_channel(lin[..., c], scale[k])
    del lin

    # Pass 2: softness after the shift, per area
    loss = np.zeros((2, rows, cols))
    blur_votes = {c: [] for c in _CHANNELS}
    for i, j, (y0, y1, x0, x1), (Y0, Y1, X0, X1) in _areas((h, w), rows, cols, margin):
        if counts[i, j] < LEAST_PIXELS:
            continue
        area = aligned[Y0:Y1, X0:X1]
        mask, ratios, level = _masks(area, grey, px, _wide_at(wide_small, (h, w), (Y0, Y1, X0, X1)))
        sel = np.zeros_like(mask)
        sel[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = mask[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
        near = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        g = area[..., 1]
        g_rel = (g - _blur(g, DETAIL_SIGMA * px)) / level
        gf = g_rel[sel]
        # Grain is independent in each channel. It adds to green's variance
        # and not to the shared part, so it is taken off the denominator.
        g_signal = max(float((gf * gf).mean()) - _grain(g_rel, near), 0.25 * float((gf * gf).mean()))
        blurred = []
        for b in BLURS:
            gb = _blur(g, b * px)
            blurred.append(((gb - _blur(gb, DETAIL_SIGMA * px)) / level)[sel])
        for k, c in enumerate(_CHANNELS):
            ch = area[..., c] / ratios[k]
            cf = ((ch - _blur(ch, DETAIL_SIGMA * px)) / level)[sel]
            kept = float((cf * gf).mean() / max(g_signal, 1e-12))
            loss[k, i, j] = float(np.clip(1.0 - kept, 0.0, 1.0))
            best = None
            for b, gbf in zip(BLURS, blurred):
                gain = float((gbf * cf).sum() / max((gbf * gbf).sum(), 1e-12))
                err = float(((cf - gain * gbf) ** 2).mean())
                if best is None or err < best[0]:
                    best = (err, b)
            blur_votes[c].append((best[1], counts[i, j]))
    blur = []
    for c in _CHANNELS:
        votes = sorted(blur_votes[c])
        if not votes:
            blur.append(0.0)
            continue
        total = sum(n for _, n in votes)
        run = 0
        for b, n in votes:
            run += n
            if run >= total / 2:
                blur.append(float(b))
                break
    return FringeMeasurement(tuple(scale), loss, tuple(blur), counts, (h, w), tuple(grey))


def _fill(grid: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Areas without a measurement take the count-weighted mean of measured neighbours."""
    have = counts >= LEAST_PIXELS
    if have.all() or not have.any():
        return np.where(have, grid, 0.0)
    out = grid.copy()
    rows, cols = grid.shape
    for i in range(rows):
        for j in range(cols):
            if have[i, j]:
                continue
            num = den = 0.0
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = i + di, j + dj
                    if 0 <= a < rows and 0 <= b < cols and have[a, b]:
                        num += grid[a, b] * counts[a, b]
                        den += counts[a, b]
            out[i, j] = num / den if den > 0 else 0.0
    return out


def _weight_map(grid: np.ndarray, counts: np.ndarray, shape) -> np.ndarray:
    filled = np.clip(_fill(grid, counts) / LOSS_FULL, 0.0, 1.0).astype(np.float32)
    h, w = shape
    return cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)


def apply(image: np.ndarray, measurement: FringeMeasurement, px: float = 1.0) -> np.ndarray:
    """Correct a rendered picture (uint16 sRGB) of the measured picture's framing.

    The picture may be a reduced copy: ``px`` is its pixels per 4000 dpi pixel
    (the measured picture's ``px`` times the reduction).
    """
    if not measurement.active:
        return image
    native = _native()
    if native is not None and image.dtype == np.uint16 and min(image.shape[:2]) >= 2:
        out = image.copy()
        return native.fringe_apply(image[..., :3], px, measurement.scale, measurement.loss, measurement.blur,
                                   measurement.counts, measurement.grey, out)
    lin = to_linear(image[..., :3])
    h, w = lin.shape[:2]
    for k, c in enumerate(_CHANNELS):
        lin[..., c] = _scale_channel(lin[..., c], measurement.scale[k])
    g = lin[..., 1].copy()
    wide = _wide_at(_wide_small(lin, px), (h, w), (0, h, 0, w))
    wide_g = np.maximum(wide[..., 1], 1e-5)
    ratios = [wide[..., c] / wide_g for c in _CHANNELS]
    del wide
    # Work only near strong detail where the wide-area colour is near grey,
    # the places the measurement used. Grain in flat areas keeps its colour.
    fine = g - _blur(g, DETAIL_SIGMA * px)
    detail = np.clip(_blur(np.abs(fine), 2.0 * px) / wide_g / DETAIL_LEAST * 2.0 - 1.0, 0.0, 1.0)
    detail = _blur(cv2.dilate(detail, np.ones((5, 5), np.uint8)), 2.0 * px)
    neutral = np.ones_like(g)
    for r, ref in zip(ratios, measurement.grey):
        off = np.abs(np.log(np.maximum(r, 1e-5)) - ref)
        neutral *= np.clip(2.0 - off / NEUTRAL_LOG, 0.0, 1.0)
    where = detail * neutral
    del fine, detail
    weights = []
    for k, c in enumerate(_CHANNELS):
        wmap = _weight_map(measurement.loss[k], measurement.counts, (h, w)) * where
        weights.append(wmap)
        sigma = float(np.clip(DETAIL_FACTOR * measurement.blur[k], DETAIL_MIN, DETAIL_MAX)) * px
        if sigma < 0.7 or not wmap.any():
            continue
        g_fine = g - _blur(g, sigma)
        own_fine = lin[..., c] - _blur(lin[..., c], sigma)
        lin[..., c] += wmap * (g_fine * ratios[k] - own_fine)
    # Colour left beside strong edges, removed in proportion to the loss
    strength = 0.5 * np.maximum(weights[0], weights[1])
    if strength.any() and px >= 0.35:
        for k, c in enumerate(_CHANNELS):
            lin[..., c] -= strength * (lin[..., c] - g * ratios[k])
    out = image.copy()
    out[..., :3] = from_linear(lin)
    return out


def correct(image: np.ndarray, px: float = 1.0) -> np.ndarray:
    """Measure and correct one rendered picture."""
    return apply(image, measure(image, px), px)


__all__ = ("FORMAT", "FringeMeasurement", "measure", "apply", "correct", "to_linear", "from_linear")
