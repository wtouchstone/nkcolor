"""Film process correction: film base, slopes and light, before Nikon's builder.

User direction (2026-11-05), from the 500T mechanism work. The film process
correction section of ``docs/ECN2-CORRECTION.md`` describes it. Nikon's
fixed curves expect a C-41 negative. An ECN-2 negative differs in two ways,
and a frame shot in a light the film is not balanced for adds a third:

1. Film base. Nikon's builder starts each channel's curve at an assumed C-41
   film base and never moves it up to a denser one. An ECN-2 base is bluer
   and denser, so Nikon reads the bare film base as blue at every tone. The
   correction puts the roll film base on Nikon's grey line at green's
   exposure: each channel keeps the film's own density above its base.
2. Slopes. Vision3's blue density rises more slowly against green than
   Nikon's curves expect. The correction stretches each channel's density
   above film base by a factor (``ECN2_SLOPE_FACTORS``), anchored at the base.
3. Light. Once 1 and 2 hold, a frame shot in a light the film is not
   balanced for is one constant exposure offset per channel. The correction
   applies it in Nikon's exposure reading as a gain on the exposure above
   film base, so film base stays put.

Then one shared exposure step (``lift``) makes sure no channel is thinner
than the scan anywhere: a thinner
density raises codes past full scale and clips. When even the largest step
(``MAX_LIFT``) is not enough, the correction uses the largest step, the tables
keep every thinner code at the scan's own value, and ``fit_warning`` names the
problem (user direction, 2026-11-07: "throw the exclamation but still try to
render it").

The tables run on the raw negative, to the scan and the meter alike, in the
first pre-calibration slot (``NikonEditSession.light_variant``). Inputs are the
pixels (film base), the user's film type and each frame's light; the factors
and shifts are constants of the film process.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from ..native_core import get_native_core
from .grey_line import FS16, MAX_LIFT, POINTS, SPAN, NikonCurves


#: Density-above-base stretch for ECN-2 film, red, green, blue, for a roll
#: with no analysis of its own. A roll's analysis measures its own factors
#: (``measured_factors``) and they take the place of this constant. Measured
#: on the Vision3 250D CT test roll (10 ColorChecker frames, ECN-2 3 min,
#: LS-50) with the roll analysis rule; it gave the smallest grey error on
#: that roll (rms red minus green 0.063 log exposure). User,
#: 2026-11-13: "use the one that fits my current roll. have a dynamic one
#: that can supercede it" and "i have better confidence on the ct dev roll
#: than the xa roll. use CT". Until then it was (1.006, 1.0, 1.544), from
#: the first 500T roll. Measured blue on
#: other rolls: 500T 1.35-1.45, 250D 1.12-1.22.
ECN2_SLOPE_FACTORS = (1.017, 1.0, 1.154)
#: The green range of the roll's grey scale that the slope measurement fits,
#: density above the roll film base. On the London 250D roll the red factor
#: depends on the range (0.84 at 0.10-0.80, 0.99 at 0.15-1.20, 1.10 at
#: 0.30-1.40); blue stays at 1.20-1.22.
SLOPE_FIT_GREEN = (0.15, 1.2)
#: The fewest grey scale points in that range for a measurement.
SLOPE_FIT_POINTS = 4
#: A measured factor outside this range is not used: the roll keeps
#: ``ECN2_SLOPE_FACTORS``.
SLOPE_FACTOR_LIMITS = (0.6, 2.0)
#: The frame warning when the film base needs more than ``MAX_LIFT``.
#: Shown on a frame whose film base is too far from Nikon's grey line for the
#: correction; the frame then renders with Nikon's own inversion (user
#: direction, 2026-11-09).
FAR_FROM_GREY_LINE = "Could not calibrate frame, falling back to Nikon inversion"
#: Daylight on tungsten-balanced film, in log exposure, red, green, blue:
#: Kodak's 500T layer shift, D55 against 3200K, undone. Tungsten light on
#: daylight-balanced film takes the opposite.
DAYLIGHT_ON_TUNGSTEN = (0.213, 0.0, -0.291)
TUNGSTEN_ON_DAYLIGHT = tuple(-v for v in DAYLIGHT_ON_TUNGSTEN)

FILM_TYPES = ("c41", "ecn2")
LIGHTS = ("daylight", "tungsten")
SLOPE_MODES = ("nikon_c41", "ecn2", "measured")
LIGHT_BALANCES = ("off", "daylight", "tungsten")
#: A frame's light (user direction, 2026-11-18: "our 4 settings plus a 5th
#: exclude from neutralize setting"). An excluded frame gets no light shift.
FRAME_LIGHTS = ("daylight", "tungsten", "flash", "overcast")
EXCLUDE = "exclude"
#: The lights a roll's test charts can be shot in (user direction,
#: 2026-11-09: "tungsten, sunlight, flash, overcast").
CHART_LIGHTS = ("tungsten", "sunlight", "flash", "overcast")
#: Each light's exposure change against sunlight, in log exposure, red,
#: green, blue, relative to green: Kodak's 500T layer sensitivities under a
#: 3200K blackbody, D55, and the CIE daylight spectra at 6000K (flash) and
#: 7000K (overcast). ``tools/compute_light_shift.py`` in the workspace
#: reproduces them. Tungsten gives more red and less blue than sunlight, so
#: its change is ``DAYLIGHT_ON_TUNGSTEN`` (the shift that undoes it).
LIGHT_CHANGE = {
    "tungsten": DAYLIGHT_ON_TUNGSTEN,
    "sunlight": (0.0, 0.0, 0.0),
    "flash": (-0.026, 0.0, 0.045),
    "overcast": (-0.064, 0.0, 0.115),
}
#: The light each film balance is made for.
BALANCE_LIGHT = {"daylight": "sunlight", "tungsten": "tungsten"}
#: A frame light's entry in ``LIGHT_CHANGE``.
FRAME_LIGHT_CHANGE = {"daylight": "sunlight", "tungsten": "tungsten", "flash": "flash", "overcast": "overcast"}


def chart_light_change(chart_light: str, balance: str) -> Tuple[float, float, float]:
    """The exposure change the charts' light gave each layer, against the
    light the film is balanced for, in log exposure (red, green, blue).
    ``chart_light`` is a frame light (``FRAME_LIGHTS``) or a ``CHART_LIGHTS``
    name."""
    key = FRAME_LIGHT_CHANGE.get(chart_light, chart_light)
    if key not in CHART_LIGHTS:
        raise ValueError("the test chart light must be daylight, tungsten, flash or overcast")
    if balance not in LIGHTS:
        raise ValueError("the film balance must be daylight or tungsten")
    own = LIGHT_CHANGE[BALANCE_LIGHT[balance]]
    return tuple(float(a - b) for a, b in zip(LIGHT_CHANGE[key], own))


@dataclass(frozen=True)
class ProcessCorrection:
    """One frame's process correction.

    ``film_base``: put the roll film base on Nikon's grey line. ``factors``:
    each channel's density-above-base stretch. ``shift``: each channel's
    exposure shift in Nikon's reading, as a gain above film base.
    """

    film_base: bool = False
    anchor_black: bool = False
    factors: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    shift: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def active(self) -> bool:
        return (
            self.film_base
            or self.anchor_black
            or any(f != 1.0 for f in self.factors)
            or any(s != 0.0 for s in self.shift)
        )

    def to_mapping(self) -> dict:
        value = {
            "film_base": bool(self.film_base),
            "factors": [round(float(v), 9) for v in self.factors],
            "shift": [round(float(v), 9) for v in self.shift],
        }
        if self.anchor_black:
            value["anchor_black"] = True
        return value

    def fingerprint(self) -> str:
        return json.dumps(self.to_mapping(), sort_keys=True)


def for_frame(
    film_type: str, ecn2_development: bool, balance: str, frame_light,
    slope_factors: Optional[Sequence[float]] = None,
) -> ProcessCorrection:
    """The correction for one frame from the roll's film settings.

    ``film_type`` is "c41" or "ecn2". ``ecn2_development``: C-41 film
    developed in ECN-2 (film base correction only, 2026-11-05). ``balance``:
    the light the film is balanced for. ``frame_light``: the frame's light
    (``FRAME_LIGHTS``); None when the roll has no analysis, or ``EXCLUDE``,
    gives no shift. The shift undoes the frame light's change against the
    film's own light. ``slope_factors``: the
    roll's measured ECN-2 factors (``measured_factors``), or None for
    ``ECN2_SLOPE_FACTORS``.
    """
    if film_type not in FILM_TYPES:
        raise ValueError("the film type must be c41 or ecn2")
    if balance not in LIGHTS:
        raise ValueError("the film balance must be daylight or tungsten")
    if frame_light is not None and frame_light != EXCLUDE and frame_light not in FRAME_LIGHTS:
        raise ValueError("the frame light must be daylight, tungsten, flash, overcast or exclude")
    ecn2 = film_type == "ecn2"
    shift = (0.0, 0.0, 0.0)
    if frame_light in FRAME_LIGHTS:
        shift = tuple(-v for v in chart_light_change(frame_light, balance))
    return ProcessCorrection(
        film_base=ecn2 or (film_type == "c41" and bool(ecn2_development)),
        anchor_black=ecn2 or (film_type == "c41" and bool(ecn2_development)),
        factors=(
            (ECN2_SLOPE_FACTORS if slope_factors is None else tuple(float(v) for v in slope_factors))
            if ecn2 else (1.0, 1.0, 1.0)
        ),
        shift=tuple(float(v) for v in shift),
    )


def for_settings(
    align_base: bool,
    anchor_black: bool,
    slopes: str,
    light_balance: str,
    frame_light,
) -> ProcessCorrection:
    """Build one frame's process correction from explicit outcome settings.

    ``align_base`` shifts the roll film base onto Nikon's expected C-41 grey
    line. ``anchor_black`` passes that roll base to Nikon's frame setup as the
    black point. ``slopes`` is one of ``SLOPE_MODES`` ("nikon_c41", "ecn2", or
    "measured"); only "ecn2" applies the fixed linear slope stretch so
    "measured" never double-stacks a linear stretch on top of Neutralize's
    density curves. ``light_balance`` is "off", "daylight", or "tungsten".
    """
    if slopes not in SLOPE_MODES:
        raise ValueError("channel slopes must be nikon_c41, ecn2 or measured")
    if light_balance not in LIGHT_BALANCES:
        raise ValueError("film light balance must be off, daylight or tungsten")
    if frame_light is not None and frame_light != EXCLUDE and frame_light not in FRAME_LIGHTS:
        raise ValueError("the frame light must be daylight, tungsten, flash, overcast or exclude")
    shift = (0.0, 0.0, 0.0)
    if light_balance != "off" and frame_light in FRAME_LIGHTS:
        shift = tuple(-v for v in chart_light_change(frame_light, light_balance))
    return ProcessCorrection(
        film_base=bool(align_base),
        anchor_black=bool(anchor_black),
        factors=ECN2_SLOPE_FACTORS if slopes == "ecn2" else (1.0, 1.0, 1.0),
        shift=tuple(float(v) for v in shift),
    )


def _reading(correction: ProcessCorrection, curves: NikonCurves, builder_base: np.ndarray, channel: int, above):
    """Nikon's exposure reading of density ``above`` film base, one channel."""
    above = correction.factors[channel] * np.maximum(np.asarray(above, dtype=np.float64), 0.0)
    if correction.film_base:
        base_reading = curves.exposure(1, builder_base[1])
        start = curves.density(channel, base_reading)
    else:
        start = builder_base[channel]
        base_reading = curves.exposure(channel, start)
    y = curves.exposure(channel, start + above)
    shift = correction.shift[channel]
    if shift:
        y = base_reading + np.log10(1.0 + (10.0 ** (y - base_reading) - 1.0) * 10.0 ** shift)
    return y


def moves(correction: ProcessCorrection, master, templates, builder_base) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return (above, moved, lift) on the sampled densities above film base.

    ``moved[c]`` is channel c's new density above film base for each sampled
    density above film base. ``builder_base`` is the roll film base in the
    builder's density scale. A lift past ``MAX_LIFT`` stops at ``MAX_LIFT``
    (``fit_warning``); some of ``moved`` is then thinner than the scan.
    """
    curves = NikonCurves(master, templates)
    builder_base = np.asarray(builder_base, dtype=np.float64).reshape(3)
    grid = np.linspace(0.0, SPAN, POINTS)
    readings = [_reading(correction, curves, builder_base, c, grid) for c in range(3)]

    def moved_for(lift: float) -> np.ndarray:
        return np.stack([curves.density(c, readings[c] + lift) - builder_base[c] for c in range(3)])

    def margin(lift: float) -> float:
        return float(np.min(moved_for(lift) - grid))

    lift = 0.0
    if margin(0.0) < 0.0:
        if margin(MAX_LIFT) < 0.0:
            return grid, moved_for(MAX_LIFT), MAX_LIFT
        low, high = 0.0, MAX_LIFT
        for _ in range(40):
            middle = 0.5 * (low + high)
            low, high = (low, middle) if margin(middle) >= 0.0 else (middle, high)
        lift = high
    return grid, moved_for(lift), lift


def fit_warning(correction: ProcessCorrection, master, templates, builder_base):
    """``FAR_FROM_GREY_LINE`` when the lift stops at ``MAX_LIFT``, else None."""
    grid, moved, lift = moves(correction, master, templates, builder_base)
    if lift >= MAX_LIFT and float(np.min(moved - grid)) < 0.0:
        return FAR_FROM_GREY_LINE
    return None


def nikon_slope_ratios(master, templates) -> Tuple[float, float]:
    """Red over green and blue over green slope of Nikon's fixed curves.

    Each channel's slope is the median step of its curve against the master
    exposure from point 10 up, past the flat start.
    """
    m = np.asarray(master, dtype=np.float64).reshape(-1)
    t = np.asarray(templates, dtype=np.float64).reshape(3, -1)
    steps = [float(np.median(np.diff(t[c])[10:] / np.diff(m)[10:])) for c in range(3)]
    return steps[0] / steps[1], steps[2] / steps[1]


def _weighted_slope(x: Sequence[float], y: Sequence[float], w: Sequence[float]) -> Optional[float]:
    """The slope of the weighted least-squares line through the points.

    Plain sums in point order, so the Rust core gives the same bits.
    """
    sw = sx = sy = sxx = sxy = 0.0
    for xi, yi, wi in zip(x, y, w):
        sw += wi
        sx += wi * xi
        sy += wi * yi
        sxx += wi * xi * xi
        sxy += wi * xi * yi
    denominator = sw * sxx - sx * sx
    if not denominator > 0.0:
        return None
    return (sw * sxy - sx * sy) / denominator


def measured_factors_python(green, red, blue, share, master, templates) -> Optional[Tuple[float, float, float]]:
    """The Python reference of ``measured_factors``."""
    g = [float(v) for v in green]
    keep = [i for i, v in enumerate(g) if SLOPE_FIT_GREEN[0] <= v <= SLOPE_FIT_GREEN[1]]
    if len(keep) < SLOPE_FIT_POINTS:
        return None
    x = [g[i] for i in keep]
    w = [float(share[i]) for i in keep]
    red_slope = _weighted_slope(x, [float(red[i]) for i in keep], w)
    blue_slope = _weighted_slope(x, [float(blue[i]) for i in keep], w)
    if red_slope is None or blue_slope is None or not (red_slope > 0.0 and blue_slope > 0.0):
        return None
    nikon_red, nikon_blue = nikon_slope_ratios(master, templates)
    factors = (nikon_red / red_slope, 1.0, nikon_blue / blue_slope)
    low, high = SLOPE_FACTOR_LIMITS
    if not all(low <= v <= high for v in factors):
        return None
    return factors


def measured_factors(green, red, blue, share, master, templates) -> Optional[Tuple[float, float, float]]:
    """A roll's ECN-2 slope factors from its grey scale, or None.

    User direction, 2026-11-12 ("1. yes": measure the slopes, do not assume
    them). ``green``, ``red``, ``blue`` and ``share`` are the roll's grey
    scale on the raw negative, density above the roll film base
    (``RollAnalysisService.population_path``). Each channel's slope against
    green is a straight line weighted by each point's share of the pixels,
    over ``SLOPE_FIT_GREEN``. A factor is Nikon's slope ratio over the
    film's, so the corrected film rises as Nikon's curves expect. On the
    London 250D roll this gave red 0.986, blue 1.218; leaving out one frame
    moved them by 0.03 at most. None
    when the grey scale has too few points in range, or a factor falls
    outside ``SLOPE_FACTOR_LIMITS``.
    """
    native = get_native_core("roll_slopes")
    if native is not None and getattr(native, "analysis", False):
        return native.roll_slope_factors(green, red, blue, share, master, templates)
    return measured_factors_python(green, red, blue, share, master, templates)


def tables(correction: ProcessCorrection, master, templates, base_density, builder_base) -> np.ndarray:
    """Tables that apply the correction to 16-bit codes.

    ``base_density`` is the film base as -log10(code / 65535) in the same
    coordinate as the codes. No code rises: no channel gets thinner. Code 0
    stays 0.
    """
    base = np.asarray(base_density, dtype=np.float64).reshape(3)
    grid, moved, _lift = moves(correction, master, templates, builder_base)
    codes = np.arange(FS16 + 1, dtype=np.float64)
    density = -np.log10(np.maximum(codes, 1.0) / FS16)
    result = np.empty((3, FS16 + 1), dtype=np.uint16)
    for channel in range(3):
        above = density - base[channel]
        y = moved[channel]
        end = (y[-1] - y[-2]) / (grid[-1] - grid[-2])
        new = np.where(
            above <= 0.0, above + y[0],
            np.where(above <= grid[-1], np.interp(above, grid, y), y[-1] + (above - grid[-1]) * end),
        )
        new = np.maximum(new, above)
        table = np.clip(np.rint(FS16 * 10.0 ** (-(base[channel] + new))), 0, FS16).astype(np.uint16)
        table = np.minimum(table, codes.astype(np.uint16))
        table[0] = 0
        result[channel] = table
    return result


def black_point(correction: ProcessCorrection, master, templates, builder_base) -> Tuple[float, float, float]:
    """The moved film base in the builder's density scale: every frame's black."""
    builder_base = np.asarray(builder_base, dtype=np.float64).reshape(3)
    _grid, moved, _lift = moves(correction, master, templates, builder_base)
    # The tables never make film base thinner (``tables``), so neither does black
    return tuple(float(v) for v in builder_base + np.maximum(moved[:, 0], 0.0))


def from_mapping(value: Mapping[str, object]) -> ProcessCorrection:
    return ProcessCorrection(
        film_base=bool(value.get("film_base", False)),
        anchor_black=bool(value.get("anchor_black", False)),
        factors=tuple(float(v) for v in value.get("factors", (1.0, 1.0, 1.0))),
        shift=tuple(float(v) for v in value.get("shift", (0.0, 0.0, 0.0))),
    )


__all__ = [
    "BALANCE_LIGHT",
    "CHART_LIGHTS",
    "EXCLUDE",
    "FRAME_LIGHTS",
    "FRAME_LIGHT_CHANGE",
    "DAYLIGHT_ON_TUNGSTEN",
    "ECN2_SLOPE_FACTORS",
    "SLOPE_FIT_GREEN",
    "SLOPE_FACTOR_LIMITS",
    "measured_factors",
    "measured_factors_python",
    "nikon_slope_ratios",
    "FAR_FROM_GREY_LINE",
    "FILM_TYPES",
    "LIGHT_BALANCES",
    "LIGHTS",
    "LIGHT_CHANGE",
    "ProcessCorrection",
    "SLOPE_MODES",
    "TUNGSTEN_ON_DAYLIGHT",
    "black_point",
    "chart_light_change",
    "fit_warning",
    "for_frame",
    "for_settings",
    "from_mapping",
    "moves",
    "tables",
]
