"""Nikon Scan's inversion, recovered from paired scans of a real frame.

WHAT THIS IS
    Nikon Scan does not invert with `65535 - pixel`. It analyses a meter prescan
    and builds three 65,536-entry per-channel LUTs that evaluate a piecewise
    film-characteristic curve. Those LUTs are acquisition-bound and the code
    that generates them is not published.

    But the inversion has NO channel mixing - cool-colors records that as a hard
    invariant, and it is confirmed here on real data: fitting a single 1-D curve
    per channel from a linear positive scan to Nikon's own CMS-off render leaves
    a residual of 0.89 / 0.98 / 1.10 % FS, against a predicted grain floor of
    roughly the same size for two independent acquisitions. The residual IS the
    grain; there is no room left for cross-channel behaviour.

    So the curve can simply be measured, rather than derived from the
    unpublished builder. That is what `calib/*.json` holds.

HOW IT IS REUSED ACROSS FRAMES
    The curve is stored against ABSOLUTE log density above the film base. The
    base is physically anchored and reliable; Dmax is not (it is whatever the
    darkest 0.2% of pixels happened to be, which on these scans sits in the
    noise floor and gave R a bogus range of 3.44 against G's 2.41).

    Each frame is then normalized to its OWN p0.05..p99.5 density before the
    curve is evaluated - a per-frame shift and scale. That beats the
    alternatives by a wide margin (`placement`), and it matches Nikon's own
    builder formula, which carries a per-acquisition shift (g) and contrast (G).

    The Dmax end of that range is levelled on Nikon's fixed analyser rectangle
    rather than the whole frame; the film-base end is not, and neither is the
    per-channel spread. See `placement` and `analysis_region`.

    The anchors MUST be measured on the uncorrected frame and frozen, or this
    per-channel normalization eats the correction being tuned -
    docs/research/05-integration.md section 1.

WHAT IT REPRODUCES
    Nikon Scan 4, negative mode, gamma 2.2, **CMS OFF**. Not the CMS-on path -
    see the note in `docs/research/08-nikon-emulation.md` about why the current scan set
    cannot isolate the colour stage.
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from nkcolor.native_core import get_native_core

CHANNELS = ("R", "G", "B")
# Chosen by scoring the whole pipeline against Nikon's own renders. See
# `placement` for the numbers and the caveat.
#
# RETUNED, `tools/search_rule.py`, docs/12 section 4.7. All six placement
# constants searched together with the curve rebuilt in each configuration's
# own coordinate, on the 18 TRAINING frames only, six restarts, converged
# (five of six land within 0.002 % of each other). Validated at --step 2:
#
#                    train lum / col      holdout lum / col
#     previous         1.19 / 2.31 %        0.61 / 1.07 %
#     these            1.07 / 2.00 %        0.57 / 0.97 %
#
# Better on all four, and the holdout was never fitted. Previous values were
# LO_PCT 0.005, HI_PCT 99.51, LO_BLEND_W 0.425, LO_BASE_OFFSET -0.05,
# NIKON_INSET (50/425, 36/281).
#
# CAVEAT, so nobody reads more into these than is there: LO_BLEND_W and
# LO_BASE_OFFSET are very nearly degenerate - the low anchor depends mostly on
# their product - and the optimiser slid along that direction until
# LO_BASE_OFFSET hit the search bound at -0.40. The pair is right; neither
# number on its own means much. Do not interpret -0.40 as a measured density.
LO_PCT, HI_PCT = 0.00067, 99.54659

# Low anchor: this frame's darkest scene content, blended toward the measured
# film base. See `placement`.
LO_BLEND_W = 0.13264
LO_BASE_OFFSET = -0.40

# TRIED AND REVERTED: shrunken rectangle percentiles.
#
# Nikon's own anchors were recovered by jointly fitting a shared curve and a
# per-frame window against its renders (`tools/recover_nikon_anchors.py`, 63
# pairs) and regressed on 40 pixel features. Fitted on training frames only:
#
#     lo = 0.730 * rect_p0.05  - 0.0007
#     hi = 0.947 * rect_p99.5  + 0.0656
#
# The coefficients are real: they beat a plain percentile at predicting Nikon's
# anchors ON THE UNTOUCHED HOLDOUT, lo 0.0329 against 0.0352 and hi 0.0244
# against 0.0266. Every top predictor was a rectangle percentile, never a
# full-frame one.
#
# And substituting them made the RENDER twice as bad: holdout 1.12% -> 2.05%,
# per-frame curve agreement 1-3%FS -> 9-19%FS.
#
# Why, and it is worth remembering: those anchors were recovered jointly WITH a
# curve family that only fits Nikon to 0.84% rms. Whatever that family cannot
# represent, the anchors absorbed - they are the anchors that make THAT curve
# fit best, not the anchors Nikon used. Regressing them faithfully imports the
# misfit. Predicting recovered anchors better is not the same objective as
# rendering better, and here the two point in opposite directions.
#
# The finding is not dead, but it cannot be used until the curve family fits
# well enough that the anchors are not carrying its errors.

# Nikon Scan's analyser does not measure the whole frame. cool-colors' builder
# harness pins its rectangle at
#     ORACLE_IMAGE_SIZE = (425, 281)          # height, width
#     ORACLE_INSET      = (50, 36, 375, 245)  # inclusive r0, c0, r1, c1
# an inset per side of 50/425 vertically and 36/281 horizontally, of the
# ORIGINAL scan. Not square. See `analysis_region`. Set to None to disable.
# Retuned with the rest of the placement constants (see above). cool-colors'
# fitted inset was (50/425, 36/281) = (0.1176, 0.1281); searching it against the
# render moves it to a wider, less tall rectangle. `tools/find_rect.py` reaches
# the same neighbourhood from a completely different objective - the spread of
# the anchor percentile Nikon's own renders imply - which is the only
# corroboration this constant has.
NIKON_INSET = (0.10554, 0.06607)
# What the caller already cropped off before handing us density. The render
# path trims the film rebate; the analyser rectangle is quoted against the
# untrimmed scan, so the two have to be reconciled.
RENDER_CROP = 0.05
_PACKAGED = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "emulation")
_SEARCH = (_PACKAGED, os.path.expanduser("~/.nkcolor/calib"))


@dataclass
class NikonCurve:
    """A measured, placement-free Nikon inversion curve."""

    name: str
    x: np.ndarray  # (3, n) normalized density knots, ascending
    y: np.ndarray  # (3, n) Nikon CMS-off output, 0..1
    source: str = ""
    target: str = ""
    fb_pct: float = 99.8
    dark_pct: float = 0.2
    # Density at the calibration frame's median, per channel. Placement aligns a
    # new frame's median density to this, which is the crude stand-in for
    # Nikon's analyser: it re-exposes and re-balances the curve per frame.
    lo: Optional[np.ndarray] = None   # calibration mean film-base anchor
    hi: Optional[np.ndarray] = None   # calibration mean Dmax anchor

    def __str__(self) -> str:
        return f"{self.name} ({self.x.shape[1]} knots/ch)"


def load_curve(path: str) -> NikonCurve:
    with open(path) as fh:
        d = json.load(fh)
    ch = d["channels"]
    n = min(len(ch[c]["x"]) for c in CHANNELS)
    x = np.stack([np.asarray(ch[c]["x"][:n], dtype=np.float64) for c in CHANNELS])
    y = np.stack([np.asarray(ch[c]["y"][:n], dtype=np.float64) for c in CHANNELS])
    lo = hi = None
    if all("lo" in ch[c] and "hi" in ch[c] for c in CHANNELS):
        lo = np.array([float(ch[c]["lo"]) for c in CHANNELS])
        hi = np.array([float(ch[c]["hi"]) for c in CHANNELS])
    return NikonCurve(
        name=os.path.basename(path),
        x=x,
        y=y,
        lo=lo,
        hi=hi,
        source=d.get("source", ""),
        target=d.get("target", ""),
        fb_pct=float(d.get("fb_pct", 99.8)),
        dark_pct=float(d.get("dark_pct", 0.2)),
    )


def find_curve(
    name: str = "nikon-ls50-negative-cmsoff.json",
    search: Optional[Sequence[str]] = None,
) -> str:
    tried: List[str] = []
    for d in list(search or ()) + list(_SEARCH):
        p = os.path.join(d, name)
        tried.append(p)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"{name} not found; looked in {tried}")


def analysis_region(a: np.ndarray, applied_crop: float = RENDER_CROP) -> np.ndarray:
    """Nikon's analyser rectangle, as an inset of an ALREADY-CROPPED frame.

    `NIKON_INSET` is quoted against the original scan. The caller has already
    trimmed `applied_crop` per side, so only the remainder is taken here. If the
    caller cropped past the rectangle the frame is returned as-is rather than
    eaten further.
    """
    if NIKON_INSET is None:
        return a
    h, w = a.shape[:2]
    denom = max(1.0 - 2.0 * applied_crop, 1e-6)
    dy = int(round(h * max(NIKON_INSET[0] - applied_crop, 0.0) / denom))
    dx = int(round(w * max(NIKON_INSET[1] - applied_crop, 0.0) / denom))
    dy, dx = min(dy, (h - 1) // 2), min(dx, (w - 1) // 2)
    return a[dy : h - dy, dx : w - dx] if (dy or dx) else a


def placement(d_norm: np.ndarray, curve: Optional[NikonCurve] = None,
              applied_crop: float = RENDER_CROP):
    """Per-channel (lo, hi) density anchors: this frame's own p10 and p90.

    This stands in for Nikon's analyser, which re-places and re-scales the
    curve for every acquisition from a meter prescan we cannot run.

    The rule is parameter-free by design. A regression predicting Nikon's
    anchors from frame statistics was tried and is WORSE than no parameters at
    all (4.27 %FS leave-one-out against 3.08%) - four frames cannot support it.

    The percentiles were chosen by scoring the FULL pipeline against Nikon's
    own CMS-on renders, with the curve BUILT and APPLIED in the same
    coordinate. That last part matters: an earlier search varied only the
    application anchors while the curve stayed calibrated on p10..p90, and
    "won" with p5..p98 purely by compensating for the mismatch. Rebuilding
    consistently, that choice scored 0.279 - four times worse than where it
    started.

Scored leave-one-frame-out by `tools/search_placement.py` over 80 rules:

        rule                    LOO rms   |bright|
        p0.05..p99.5              1.33%      0.011   <- chosen
        p0.1 ..p99.5              1.40%      0.011
        p0.2 ..p99.5              1.47%      0.011
        p1   ..p99                2.18%      0.019   (previous)
        3-point p0.5/p35/p99.5    2.74%      0.050
        p10  ..p85                7.4 %      0.049
        worst of the grid        11.93%

    The optimum is a broad plateau (every lo in p0.05..p0.3 against p99.5 lands
    within 1.33-1.52%), not a spike, so it is not a fitted coincidence. A
    THREE-point piecewise placement was also tried and is clearly worse -
    more per-frame freedom overfits with four frames.

    The extremes anchor the curve far better than interior percentiles, and
    that holds leave-one-out, so it is not memorisation. An "auto-levels"
    variant that solves for anchors hitting a target OUTPUT distribution was
    also tried (output-match) and is worse - Nikon does not target a fixed
    rendering, its output percentiles vary across frames by 0.07 at the median.

    MEASURE ON THE UNCORRECTED FRAME AND FREEZE IT, or this per-channel
    normalization eats the correction being tuned.
    """
    lo = np.array([np.percentile(d_norm[..., k], LO_PCT) for k in range(3)])
    hi = np.array([np.percentile(d_norm[..., k], HI_PCT) for k in range(3)])

    # The WHOLE Dmax anchor comes from Nikon's analyser rectangle - level and
    # per-channel spread both. Nikon's own recovered white anchor ranks
    # 99.4-99.9 inside the rectangle on all 48 measured frame-channels, and the
    # mechanism is visible: parking lot has a blown light leak whose densest
    # pixels sit outside the rectangle entirely, so a full-frame percentile is
    # set by a flare Nikon never sees. Measured, 16 frames, LOO, curve rebuilt:
    # whole anchor from the rectangle 2.53% train / 1.05% holdout, against
    # 3.07% / 1.48% for taking only the level from it.
    if NIKON_INSET is not None:
        a = analysis_region(d_norm, applied_crop)
        if a.shape[0] > 1 and a.shape[1] > 1:
            hi = np.array([np.percentile(a[..., k], HI_PCT) for k in range(3)])

    # The low anchor is this frame's darkest scene content pulled toward the
    # measured film base. Neither alone is right: the scene percentile floats
    # with the subject, and pinning to the base scored worse than either.
    lo = (1.0 - LO_BLEND_W) * lo + LO_BLEND_W * LO_BASE_OFFSET
    return lo, hi


def apply_curve(
    d_norm: np.ndarray,
    curve: NikonCurve,
    anchors=None,
) -> np.ndarray:
    """Normalized log density -> Nikon CMS-off positive, in [0, 1].

    Args:
        d_norm: (H, W, 3) log density above the film base.
        anchors: (lo, hi) per-channel density anchors from `placement()`,
            measured on the UNCORRECTED frame and frozen.

    Beyond the measured range the curve is held flat at its endpoints rather
    than extrapolated - the fit has no evidence out there, and extrapolating a
    film curve invents contrast that was never measured.
    """
    if d_norm.ndim != 3 or d_norm.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3), got {d_norm.shape}")
    if anchors is None:
        lo = curve.lo if curve.lo is not None else np.zeros(3)
        hi = curve.hi if curve.hi is not None else np.ones(3)
    else:
        lo, hi = anchors
    lo = np.asarray(lo, np.float64).reshape(3)
    hi = np.asarray(hi, np.float64).reshape(3)
    out = np.empty_like(d_norm)
    for k in range(3):
        u = (d_norm[..., k] - lo[k]) / max(hi[k] - lo[k], 1e-6)
        out[..., k] = np.interp(u, curve.x[k], curve.y[k])
    return np.clip(out, 0.0, 1.0)


def apply_curve_u16(
    d_norm: np.ndarray,
    curve: NikonCurve,
    anchors=None,
) -> np.ndarray:
    """Apply a placed emulation curve and return 16-bit pixels."""
    if anchors is None:
        low = curve.lo if curve.lo is not None else np.zeros(3)
        high = curve.hi if curve.hi is not None else np.ones(3)
    else:
        low, high = anchors
    native = get_native_core("emulation_curve")
    if native is not None:
        return native.emulation_curve(d_norm, low, high, curve.x, curve.y)
    positive = apply_curve(d_norm, curve, (low, high))
    return np.rint(np.clip(positive, 0.0, 1.0) * 65535.0).astype(np.uint16)


def curve_summary(curve: NikonCurve) -> Dict:
    """A few readable numbers about the curve's shape."""
    out: Dict = {}
    for k, c in enumerate(CHANNELS):
        x, y = curve.x[k], curve.y[k]
        mid = float(np.interp(0.5, x, y))
        # Contrast through the middle, in output units per unit normalized density.
        lo, hi = np.interp([0.25, 0.75], x, y)
        out[c] = {
            "at_base": round(float(y[0]), 4),
            "at_mid": round(mid, 4),
            "at_dmax": round(float(y[-1]), 4),
            "mid_slope": round(float((hi - lo) / 0.5), 4),
        }
    return out
