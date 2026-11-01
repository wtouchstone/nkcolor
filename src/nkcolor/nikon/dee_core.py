"""Digital DEE: an exact port of Nikon's revelation processor.

This module reproduces the DEE processor in `DRAGNKL1.dll` (Nikon Scan 4,
core type 0x0F). Every step follows the DLL code and keeps its 32-bit float
stores and 53-bit x87 intermediates, so the result matches the DLL pixel for
pixel. `nkcolor/tools/enhancement_ab.py` and `tests/test_enhancement_ab.py`
check that match.

Addresses below are in `DRAGNKL1.dll`.

Phase 0 (statistics), `0x1000fa62`..`0x1000fc7a`:
  luminance `sqrt(max(R^2, 0.7 G^2 + 0.3 B^2))` (`0x10050940`) in 16-pixel
  blocks (`0x10015030`), a block-local [1/4 1/2 1/4] reduction by two
  (`0x100149c0`) that adds block edges in raster order (`0x10014ad0`), top row
  and left column times 1.3333 (`FixupTopAndLeftEdges`), then a min/max
  normalisation to 16 bits.

Phase 1 (revelation mask and LUT), `0x1000fc7b`..`0x1001048d`:
  the 16-bit statistics are decoded back to luminance. Highlight (DH) builds
  a histogram LUT (`0x10050880`, `0x10051530`, `0x10051730`). Shadow (SB)
  runs an edge-preserving mask pyramid twice (`0x10051280`, `0x10052c00`,
  `0x10051c30`, `0x10051800`) and maps it with Threshold (GT). Each output
  pixel is `floor(max * channel / mask)` (`0x10014ee0`, `0x10016690`,
  `0x10014f90`, `0x100189a0`). The DLL then writes the complement; this
  module returns the value before that complement (see `apply_dll` for the
  DLL's own sense).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

F = np.float32
D = np.float64

#: The DLL's mask-pyramid depth (`0x1006db08`).
MAX_LEVELS = 5
#: The DLL samples the mask at (source-region origin + pixel) * ratio
#: (`0x10014c30` reads the origin from 0x1032aea8/ac). Nikon Scan's source
#: region starts at 0 (`NikonScan4.ds` 0x10019a6a..0x10019b9a); only its
#: result buffer has the 24-pixel border.
BORDER = 0
_EPSILON = F(1.1920928955078125e-07)  # 0x10059c34
_HIST_BINS = 1024  # 0x1032ae88


# ---------------------------------------------------------------------------
# Small exact helpers


def _f(x) -> np.ndarray:
    return np.asarray(x, dtype=D).astype(F)


def _floor(x) -> np.ndarray:
    """`0x10050ab0`: the (x + 2^20) double trick; equals floor for f32 input."""
    return np.floor(np.asarray(x, dtype=D)).astype(np.int64)


def visible_to_bytes(shadow: int, highlight: int, threshold: int) -> Tuple[int, int, int]:
    """Nikon Scan's dialog conversion to the three DLL bytes (SB, GT, DH).

    `NikonScan4.ds` `0x100df37a`..`0x100df3b5`: shadow and highlight (1-100)
    become `round(value * 2.55)`; threshold (0-255) passes unchanged. The
    command copies them to SB, DH, and GT (`0x100c0f0f`..`0x100c0f2f`,
    `0x100c114c`..`0x100c1163`, `0x10018d40`, `0x10016f90`).
    """
    def scaled(value: int) -> int:
        return int(np.floor(D(value) * 2.55 + 0.5))

    return scaled(shadow) & 0xFF, int(threshold) & 0xFF, scaled(highlight) & 0xFF


def _sb_stored(level: int) -> F:
    from .enhancement_reference import sb_curve

    return F(sb_curve()[level & 0xFF])


# ---------------------------------------------------------------------------
# Phase 0


def luminance(rgb: np.ndarray) -> np.ndarray:
    r = rgb[..., 0].astype(F)
    g = rgb[..., 1].astype(D)
    b = rgb[..., 2].astype(D)
    a1 = r * r
    t = _f(g * g * 0.7)
    a3 = _f(b * b * 0.3)
    s = _f(a3.astype(D) + t.astype(D))
    v = np.where(a1 > s, a1, s)
    return _f(np.sqrt(v.astype(D)))


def _reduce_axis_last(x: np.ndarray) -> np.ndarray:
    """Reduce the last axis (16) to 9 with Nikon's block-local filter."""
    x = x.astype(D)
    out = np.empty(x.shape[:-1] + (9,), D)
    out[..., 0] = 0.25 * x[..., 1] + 0.5 * x[..., 0]
    for i in range(2, 16, 2):
        out[..., i // 2] = (0.25 * x[..., i - 1] + 0.25 * x[..., i + 1]) + 0.5 * x[..., i]
    out[..., 8] = 0.25 * x[..., 15]
    return out.astype(F)


def statistics(rgb: np.ndarray) -> np.ndarray:
    """Phase 0 up to the float image before normalisation (after fix-up)."""
    h, w = rgb.shape[:2]
    rh, rw = h // 2, w // 2
    nby, nbx = -(-h // 16), -(-w // 16)
    lum = np.zeros((nby * 16, nbx * 16), F)
    lum[:h, :w] = luminance(rgb)
    blocks = lum.reshape(nby, 16, nbx, 16).transpose(0, 2, 1, 3)  # by, bx, r, c
    red = _reduce_axis_last(blocks)                                 # by, bx, 16, 9
    red = _reduce_axis_last(red.transpose(0, 1, 3, 2)).transpose(0, 1, 3, 2)  # by, bx, 9, 9
    # Block (by, bx) writes red[j, i] at (8 by + j, 8 bx + i): a copy when
    # j > 0 and i > 0, an addition on its first row or column. Blocks run in
    # raster order, so each shared lattice point is a sequential f32 sum.
    acc = np.zeros((nby * 8 + 9, nbx * 8 + 9), F)
    for j in range(1, 9):
        for i in range(1, 9):
            acc[j:j + nby * 8:8, i:i + nbx * 8:8] = red[:, :, j, i]

    def add(view, values):
        view[...] = _f(view.astype(D) + values.astype(D))

    for i in range(1, 8):
        add(acc[0:nby * 8:8, i:i + nbx * 8:8], red[:, :, 0, i])
    for j in range(1, 8):
        add(acc[j:j + nby * 8:8, 0:nbx * 8:8], red[:, :, j, 0])
    corners = acc[0:nby * 8:8, 0:nbx * 8:8]
    corners[1:, :] = _f(corners[1:, :].astype(D) + red[:-1, :, 8, 0].astype(D))
    corners[:, 1:] = _f(corners[:, 1:].astype(D) + red[:, :-1, 0, 8].astype(D))
    corners[...] = _f(corners.astype(D) + red[:, :, 0, 0].astype(D))
    acc = np.ascontiguousarray(acc[:rh, :rw])
    acc[0, :] = _f(acc[0, :].astype(D) * 1.3333)
    acc[:, 0] = _f(acc[:, 0].astype(D) * 1.3333)
    return acc


@dataclass(frozen=True)
class DeeStatistics:
    """Phase-0 result: the decoded luminance image and its maximum."""

    luminance: np.ndarray
    maximum: F
    source_shape: Tuple[int, int]


def analyze(rgb: np.ndarray) -> DeeStatistics:
    acc = statistics(rgb)
    mn, mx = acc.min(), acc.max()
    rng = _f(D(mx) - D(mn))
    if rng == 0:
        u16 = np.zeros(acc.shape, np.int64)
    else:
        u16 = np.rint(_f((acc.astype(D) - D(mn)) / D(rng) * 65535.0).astype(D)).astype(np.int64)
    decoded = _f(u16.astype(D) * (1.0 / 65535.0) * D(rng) + D(mn))
    return DeeStatistics(decoded, F(decoded.max()), tuple(rgb.shape[:2]))


# ---------------------------------------------------------------------------
# Highlight (DH) LUT


def _histogram(values: np.ndarray) -> np.ndarray:
    scale = _f(D(F(1023)) / D(F(65535)))
    v = _f(D(scale) * values.astype(D) + 0.5)
    v = np.where(v < F(1023), v, F(1023))
    v = np.where(v <= 0, F(0), v)
    counts = np.bincount(_floor(v).ravel(), minlength=_HIST_BINS).astype(np.int64)
    return np.minimum(counts, 1 << 24).astype(F)


def _hazard(hist: np.ndarray, dh: F, g4: F = F(4.0)):
    hist = hist.copy()
    out = np.zeros(_HIST_BINS, F)
    total = F(0)
    for x in hist:
        total = F(D(total) + D(x))
    rem = total
    for i in range(_HIST_BINS - 1, -1, -1):
        out[i] = F(0) if hist[i] == 0 else F(D(hist[i]) / D(rem) * D(F(i + 1)))
        tmp = F(D(rem) / D(total))
        rem = F(D(rem) - D(hist[i]))
        if rem < 0:
            rem = F(0)
        hist[i] = tmp
    c = hist.astype(D)
    s = _f(c * c).astype(D)
    y = _f((1.0 - s) + s * out.astype(D))
    d = _f(c - 0.5).astype(D)
    k = _f((D(g4) - 1.0) * d * d * 4.0 + 1.0)
    out = np.where(hist < 0.5, y, _f(y.astype(D) * k.astype(D)))
    positive = out > 0
    out = np.where(positive, _f(np.power(np.where(positive, out, 1).astype(D), D(dh))), F(0))
    out = np.where(out > 1.0, _f((out.astype(D) + 1.0) * 0.5), out)
    return hist, out


def _cumulate(a: np.ndarray, gt: F) -> np.ndarray:
    a = a.copy()
    k = int(_floor(F(D(F(_HIST_BINS)) * D(gt))))
    a[:k] = F(1.0)
    b = a.copy()
    total = F(0)
    for x in a:
        total = F(D(total) + D(x))
    t = F(D(total) - (D(a[-1]) + D(a[0])) * 0.5)
    out = np.empty(_HIST_BINS, F)
    out[0] = F(0)
    for i in range(1, _HIST_BINS):
        out[i] = F(((D(b[i]) + D(b[i - 1])) * 0.5) / D(t) + D(out[i - 1]))
    return out


def _lut_unit(lut: np.ndarray, x: np.ndarray) -> np.ndarray:
    """`0x10050a00`: interpolate a 1024-entry LUT over 0..1 (f32 result)."""
    x = np.asarray(x, F)
    t = _f((D(F(_HIST_BINS)) - 1.0) * x.astype(D))
    i = np.clip(_floor(t), 0, _HIST_BINS - 2)
    f = _f(t.astype(D) - i.astype(F).astype(D))
    r = _f((lut[i + 1].astype(D) - lut[i].astype(D)) * f.astype(D) + lut[i].astype(D))
    r = np.where(x > 0, r, lut[0])
    return np.where(x < 1.0, r, lut[-1])


def _lut_index(lut: np.ndarray, x: np.ndarray) -> np.ndarray:
    """`0x100506a0`: interpolate over 0..1023; returns doubles."""
    x = np.asarray(x, F)
    i = np.clip(_floor(x), 0, 1022)
    f = _f(x.astype(D) - i.astype(F).astype(D)).astype(D)
    r = (1.0 - f) * lut[i].astype(D) + f * lut[i + 1].astype(D)
    r = np.where(x > 0, r, D(lut[0]) if lut.size else 0.0)
    return np.where(x < F(1023), r, lut[1023].astype(D))


# ---------------------------------------------------------------------------
# Shadow (SB) mask pyramid


_INTERIOR_ORDER = (6, 7, 8, 11, 13, 16, 17, 18, 0, 1, 2, 3, 4, 5, 9, 10, 14, 15, 19, 20, 21, 22, 23, 24)


def _edge_filter(src: np.ndarray, coef: F, g: F) -> np.ndarray:
    """`0x10052c00` with `0x10053a20` (edges) and `0x10051d20` (interior)."""
    h, w = src.shape
    if coef == 0 or h == 0 or w == 0:
        return src.copy()
    inv = _f(1.0 / D(coef))
    neg = D(g) + 1.0
    pos = 1.0 - D(g)
    out = np.empty_like(src)

    def clip(n, size):
        return min(n, 2), min(size - 1 - n, 2)

    row_groups = {}
    for y in range(h):
        row_groups.setdefault(clip(y, h), []).append(y)
    col_groups = {}
    for x in range(w):
        col_groups.setdefault(clip(x, w), []).append(x)
    for (top, bottom), ys in row_groups.items():
        ys = np.asarray(ys)
        for (left, right), xs in col_groups.items():
            xs = np.asarray(xs)
            ww = left + right + 1
            ci = top * ww + left
            offsets = [(dy, dx) for dy in range(-top, bottom + 1) for dx in range(-left, right + 1)]
            if top == bottom == left == right == 2:
                order = _INTERIOR_ORDER
                ysl = slice(int(ys[0]), int(ys[-1]) + 1)
                xsl = slice(int(xs[0]), int(xs[-1]) + 1)

                def at(dy, dx):
                    return src[ysl.start + dy:ysl.stop + dy, xsl.start + dx:xsl.stop + dx]
            else:
                order = [i for i in range(len(offsets)) if i != ci]
                yy = ys[:, None]
                xx = xs[None, :]

                def at(dy, dx, yy=yy, xx=xx):
                    return src[yy + dy, xx + dx]
            c = at(0, 0).astype(D)
            s1 = np.zeros(c.shape, F)
            s2 = np.zeros(c.shape, F)
            m = None
            near = [i for i, (dy, dx) in enumerate(offsets) if i != ci and abs(dy) <= 1 and abs(dx) <= 1]
            for i in order:
                dy, dx = offsets[i]
                v = at(dy, dx).astype(D)
                d = _f((v - c) * D(inv)).astype(D)
                t = np.where(d < 0, _f(-(neg * d)), _f(pos * d))
                wgt = np.where(t < 1.0, _f(1.0 - t.astype(D)), F(0))
                s1 = _f(wgt.astype(D) * v + s1.astype(D))
                s2 = _f(wgt.astype(D) + s2.astype(D))
                if i in near:
                    m = wgt if m is None else np.minimum(m, wgt)
            if m is None:
                m = np.zeros(c.shape, F)
            result = _f((m.astype(D) * s1.astype(D) + c) / (m.astype(D) * s2.astype(D) + 1.0))
            out[np.ix_(ys, xs)] = result
    return out


def _cubic_weights():
    weights = []
    for i in range(9):
        t = F(D(F(i)) * 0.5 - 2.0)
        t = F(D(t) + 2.0)
        cubes = []
        for _ in range(4):
            cubes.append(F(D(t) ** 3) if t > 0 else F(0))
            t = F(D(t) - 1.0)
        p0, p1, p2, p3 = (D(p) for p in cubes)
        weights.append(F((((p0 - p1 * 4.0) + p2 * 6.0) - p3 * 4.0) * D(F(1.0 / 6.0))))
    return np.asarray(weights, F)


_W9 = _cubic_weights()


def _upsample(src: np.ndarray, w: int, h: int) -> np.ndarray:
    """`0x10051800` BicubicUpsample, including its flat-buffer indexing."""
    h2, w2 = src.shape
    wp = w2 + 4
    padded = np.empty((h2 + 4, wp), F)
    padded[2:h2 + 2, 2:w2 + 2] = src
    padded[2:h2 + 2, 0] = src[:, 0]
    padded[2:h2 + 2, 1] = src[:, 0]
    padded[2:h2 + 2, w2 + 2] = src[:, -1]
    padded[2:h2 + 2, w2 + 3] = src[:, -1]
    padded[0] = padded[2]
    padded[1] = padded[2]
    padded[h2 + 2] = padded[h2 + 1]
    padded[h2 + 3] = padded[h2 + 1]
    flat = np.concatenate([padded.ravel(), np.zeros(5 * wp + 8, F)]).astype(D)
    rows = np.arange(h)
    cols = np.arange(w)
    sr, pr = rows >> 1, rows & 1
    sc, pc = cols >> 1, cols & 1
    acc = np.zeros((h, w), F)
    for j in range(4):
        wr = _W9[2 - pr + 2 * j].astype(D)[:, None]
        base = (sr[:, None] + 1 + j) * wp + sc[None, :] + 1
        for k, (tap, order_last) in enumerate(((6, False), (4, False), (2, False), (0, True))):
            wc = _W9[tap + pc].astype(D)[None, :]
            v = flat[base + k]
            if order_last:
                term = (wr * v) * wc
            else:
                term = (v * wc) * wr
            acc = _f(term + acc.astype(D))
    return acc


def _level_coef(p0: F, p1: F, level: int) -> F:
    x = F((D(p1) + 1.0) - D(F(level)))
    if x > 0:
        return F(D(F(np.sqrt(D(F(D(x) / D(p1)))))) * D(p0))
    return F(0)


def _pyramid(a: np.ndarray, p0: F, p1: F, p2: F, level: int = 1) -> np.ndarray:
    h, w = a.shape
    e = _edge_filter(a, _level_coef(p0, p1, level), p2)
    if level >= MAX_LEVELS:
        return _f(e.astype(D) - a.astype(D))
    n = e[: (h >> 1) * 2: 2, : (w >> 1) * 2: 2].copy()
    r = _pyramid(n, p0, p1, p2, level + 1)
    u = _upsample(r, w, h) if r.size else np.zeros((h, w), F)
    if level == 1:
        return _f(u.astype(D) + e.astype(D))
    return _f(_f(e.astype(D) - a.astype(D)).astype(D) + u.astype(D))


def _depth_scale(width: int, height: int, preview: bool = False) -> F:
    """`0x10050740`."""
    g = F(1.0 / (D(F(3000.0)) * D(F(2000.0))) ** 0.5)
    s = F(D(width * height) ** 0.5)
    v = F(D(g) * D(s))
    if not preview:
        v = F(D(v) ** 0.5)
    return F(D(F(5.0)) * D(v))


# ---------------------------------------------------------------------------
# Phase 1


def _sample(mask: np.ndarray, ratio: F, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """`0x10014c30`: bilinear sample at ((x + BORDER) * ratio, (y + BORDER) * ratio)."""
    hr, wr = mask.shape
    fy = _f((rows + BORDER).astype(D) * D(ratio))
    fx = _f((cols + BORDER).astype(D) * D(ratio))
    in_y = fy < hr - 1
    in_x = fx < wr - 1
    iy = np.where(in_y, _floor(fy), hr - 1)
    ix = np.where(in_x, _floor(fx), wr - 1)
    wy = np.where(in_y, _f(fy.astype(D) - iy.astype(F).astype(D)), F(0))
    wx = np.where(in_x, _f(fx.astype(D) - ix.astype(F).astype(D)), F(0))
    iy1 = np.where(wy > 0, iy + 1, iy)
    ix1 = np.where(wx > 0, ix + 1, ix)
    p00 = mask[iy[:, None], ix[None, :]].astype(D)
    p01 = mask[iy[:, None], ix1[None, :]].astype(D)
    p10 = mask[iy1[:, None], ix[None, :]].astype(D)
    p11 = mask[iy1[:, None], ix1[None, :]].astype(D)
    wxd = wx.astype(D)[None, :]
    a = _f((p01 - p00) * wxd + p00).astype(D)
    b = _f((p11 - p10) * wxd + p10).astype(D)
    return _f((b - a) * wy.astype(D)[:, None] + a)


@dataclass(frozen=True)
class DeePlan:
    """Image-wide phase-1 state for one setting."""

    mask: np.ndarray            # divisor image (reduced)
    multiplier: Optional[np.ndarray]  # DH multiplier image (reduced) or None
    lut: Optional[np.ndarray]
    gain: F
    maximum: F
    ratio: F


def plan(stats: DeeStatistics, sb: int, gt: int, dh: int) -> Optional[DeePlan]:
    """Build the image-wide mask for DLL bytes SB, GT, DH. None means identity."""
    sb_value = _sb_stored(sb)
    gt_value = F(D(gt & 0xFF) * D(F(0.003921568859368563)))
    dh_value = F(D(dh & 0xFF) * 0.00392156862745098)
    if sb_value == 0 and dh_value == 0:
        return None
    a = stats.luminance
    lmax = stats.maximum
    height, width = stats.source_shape
    multiplier = None
    lut = None
    gain = F(0)
    if dh_value != 0:
        cdf, curve = _hazard(_histogram(a), dh_value)
        lut = _cumulate(curve, gt_value)
        idx = 0
        if cdf[0] < 0.5:
            while idx < _HIST_BINS:
                idx += 1
                if idx >= _HIST_BINS or not (cdf[idx] < 0.5):
                    break
        gain = F(D(F(idx)) / (D(lut[min(idx, _HIST_BINS - 1)]) * D(F(1023.0))))
        r = _lut_unit(lut, _f(D(F(1.0 / D(F(65535.0)))) * a.astype(D)))
        if sb_value != 0:
            r = r.astype(D) * D(lmax)
            r = np.where(r < 65535.0, r, 65535.0)
        multiplier = _f(r)
        a = multiplier.copy()
    if sb_value != 0:
        p0 = F(D(65535) * 0.25)
        p1 = _depth_scale(width, height)
        p2 = F(0.1)
        a = _pyramid(a, p0, p1, p2)
        a = _pyramid(a, p0, p1, p2)
        hi, lo = F(a.max()), F(a.min())
        k = F(65535)
        if not (hi < k):
            hi = k
        if lo <= 0:
            lo = F(0)
        base = F((1.0 - D(sb_value)) * D(k))
        g = D(k) * D(gt_value) - D(lo)
        scale = (D(hi) - D(base)) / g if g > 1.0 else (D(hi) - D(base))
        v = (a.astype(D) - D(lo)) * scale + D(base)
        v = np.where(v < D(hi), v, D(hi))
        v = np.where(v > D(base), v, D(base))
        a = _f(v)
        if multiplier is not None:
            with np.errstate(divide="ignore"):
                multiplier = np.where(a == 0, F(1.0), _f(_f(1.0 / a.astype(D)).astype(D) * multiplier.astype(D)))
    divisor = stats.luminance if multiplier is not None else a
    ratio = F(D(divisor.shape[1]) / D(width))
    return DeePlan(divisor, multiplier, lut, gain, lmax, ratio)


def apply_rows(rgb: np.ndarray, p: DeePlan, row0: int = 0) -> np.ndarray:
    """Pixel pass for rows `row0..row0+len(rgb)` of the source image."""
    rows = np.arange(row0, row0 + rgb.shape[0])
    cols = np.arange(rgb.shape[1])
    m = _sample(p.mask, p.ratio, rows, cols).astype(D)
    valid = m > _EPSILON
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(valid, 1.0 / np.where(valid, m, 1.0), 0.0)
    if p.multiplier is not None:
        m2 = _sample(p.multiplier, p.ratio, rows, cols)
        k = F(D(F(1023.0)) / D(65535))
        positive = m > 0
        x = _f(D(k) * m)
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = (_lut_index(p.lut, x) * 1023.0) / (D(k) * np.where(positive, m, 1.0)) * D(p.gain)
    out = np.empty(rgb.shape, np.uint16)
    for c in range(rgb.shape[2]):
        v = np.where(valid, _f(inv * rgb[..., c].astype(D)), F(1.0))
        if p.multiplier is not None:
            g2 = np.where(positive & (v > 0), _f((v.astype(D) - 1.0) * gain + 1.0), v)
            v = np.where(m2 > _EPSILON, _f(g2.astype(D) * m2.astype(D)), F(0))
        v = _f(D(p.maximum) * v.astype(D))
        result = np.where(v > 65535, 65535, np.where(v <= 0, 0, _floor(np.clip(v, 0, 65535))))
        out[..., c] = result.astype(np.uint16)
    return out


def apply_dll(rgb: np.ndarray, sb: int, gt: int, dh: int, tile_rows: int = 256) -> np.ndarray:
    """The DLL's own output for DLL bytes SB, GT, DH (complemented, as written)."""
    return (65535 - apply_positive(rgb, sb, gt, dh, tile_rows=tile_rows).astype(np.int64)).astype(np.uint16)


def apply_positive(rgb: np.ndarray, sb: int, gt: int, dh: int, *, stats: Optional[DeeStatistics] = None,
                   tile_rows: int = 256) -> np.ndarray:
    """DEE result before the DLL's final complement. Neutral settings: identity."""
    rgb = np.asarray(rgb)
    stats = stats or analyze(rgb)
    p = plan(stats, sb, gt, dh)
    if p is None:
        return rgb.copy()
    out = np.empty_like(rgb)
    for row in range(0, rgb.shape[0], max(1, int(tile_rows))):
        out[row:row + tile_rows] = apply_rows(rgb[row:row + tile_rows], p, row)
    return out


__all__ = [
    "BORDER",
    "DeePlan",
    "DeeStatistics",
    "MAX_LEVELS",
    "analyze",
    "apply_dll",
    "apply_positive",
    "apply_rows",
    "luminance",
    "plan",
    "visible_to_bytes",
]
