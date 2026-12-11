"""The custom clipped-highlight recovery, kept separate from DEE.

This recovery is not Nikon Digital DEE. Above Nikon's clip point (`m > 1.0`),
it preserves Nikon highlight colour through `assets.fixed` + `gamma` by
evaluating `output_lut(u / m)` and keeping a per-pixel display-space scale
factor `1 + (min(m, 16) - 1) * s_top`. At the end of the pipeline, a single
conservative ratio-preserving peak-adaptive smooth C1 shoulder (`k_min = 0.80`,
`alpha = 1.5`) maps `[k(P), P] -> [k(P), 1.0]` so shadows and midtones stay
untouched, highlight hue is preserved, and the brightest highlight reaches
full white.

The server runs the Rust port (``nkcolor.native_pixels``, step
``highlight_recovery``, same bytes); this Python is the reference.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from nkcolor import native_pixels
from nkcolor.native_core import get_native_core

from .profiles import FS16

HIGHLIGHT_WHITE_PERCENTILE = 99.95
HIGHLIGHT_BLOCK_SIZE = 4
MAX_HIGHLIGHT_HEADROOM = 16.0
HIGHLIGHT_KNEE_MIN = 0.80
HIGHLIGHT_KNEE_ALPHA = 1.5
_OUTPUT_LUT_SLOPE_STEP = 256


def output_lut_top_slope(output_lut: np.ndarray) -> float:
    """Normalized top slope of Nikon's fixed+gamma output LUT."""
    lut = np.asarray(output_lut, dtype=np.uint16).reshape(-1)
    top = float(lut[-1])
    prev = float(lut[-1 - _OUTPUT_LUT_SLOPE_STEP])
    slope = (top - prev) / float(_OUTPUT_LUT_SLOPE_STEP)
    return slope if slope > 0.0 else 0.0


def adaptive_knee(peak: float) -> float:
    """Conservative adaptive shoulder knee in display space: `1.0` when
    `peak <= 1.0` (exact identity), ramping gently down toward
    `HIGHLIGHT_KNEE_MIN` (0.80) as `peak - 1.0` grows."""
    if peak <= 1.0:
        return 1.0
    span = 1.0 - HIGHLIGHT_KNEE_MIN
    return HIGHLIGHT_KNEE_MIN + span / (1.0 + (HIGHLIGHT_KNEE_ALPHA / span) * (float(peak) - 1.0))


def ratio_c1_shoulder(values: np.ndarray, knee: float, peak: float) -> np.ndarray:
    """Smooth C1-at-both-ends shoulder mapping `[knee, peak] -> [knee, 1.0]`:
    slope 1 at `knee`, value 1 and slope 0 at `peak`."""
    arr = np.asarray(values, dtype=np.float64)
    if peak <= 1.0 or knee >= 1.0:
        return np.clip(arr, 0.0, 1.0)
    span_in = float(peak) - float(knee)
    span_out = 1.0 - float(knee)
    r = span_in / span_out
    u = np.clip((arr - knee) / span_in, 0.0, 1.0)
    rolled = knee + span_out * (1.0 - np.power(1.0 - u, r))
    positive = np.where(arr > 0.0, arr, 0.0)
    return np.where(arr <= knee, positive, np.where(arr >= peak, 1.0, rolled))


def stable_highlight_samples(values: np.ndarray) -> np.ndarray:
    """Keep bright image areas by 4x4 block averaging so isolated dust and
    tiny specular points do not drive the highlight peak."""
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim == 2 and min(samples.shape) >= HIGHLIGHT_BLOCK_SIZE:
        height = samples.shape[0] // HIGHLIGHT_BLOCK_SIZE * HIGHLIGHT_BLOCK_SIZE
        width = samples.shape[1] // HIGHLIGHT_BLOCK_SIZE * HIGHLIGHT_BLOCK_SIZE
        blocks = samples[:height, :width].reshape(
            height // HIGHLIGHT_BLOCK_SIZE,
            HIGHLIGHT_BLOCK_SIZE,
            width // HIGHLIGHT_BLOCK_SIZE,
            HIGHLIGHT_BLOCK_SIZE,
        )
        # Fixed pairwise reduction order so Python and Rust agree bit for bit.
        rows = (blocks[:, :, :, 0] + blocks[:, :, :, 1]) + (
            blocks[:, :, :, 2] + blocks[:, :, :, 3]
        )
        total = (rows[:, 0, :] + rows[:, 1, :]) + (rows[:, 2, :] + rows[:, 3, :])
        samples = total / 16.0
    return samples.reshape(-1)


def robust_highlight_headroom(values: np.ndarray) -> float:
    """Choose a stable highlight peak without letting isolated dust set it."""
    return headroom_from_samples(stable_highlight_samples(values))


def headroom_from_samples(samples: np.ndarray) -> float:
    """The highlight peak from stable samples: their 99.95th percentile, kept
    between 1.0 and ``MAX_HIGHLIGHT_HEADROOM`` (normalized linear pre-output,
    where 1.0 is Nikon's clip point)."""
    native = get_native_core(native_pixels.HIGHLIGHT_RECOVERY)
    if native is not None:
        white = native_pixels.percentile(native, samples, HIGHLIGHT_WHITE_PERCENTILE)
    else:
        white = float(np.percentile(samples, HIGHLIGHT_WHITE_PERCENTILE))
    return min(MAX_HIGHLIGHT_HEADROOM, max(1.0, white))


def _extended_values(codes: np.ndarray, extended_tables: np.ndarray) -> np.ndarray:
    return np.stack(
        [extended_tables[channel, codes[..., channel]] for channel in range(3)],
        axis=-1,
    )


def code_samples(codes: np.ndarray, extended_tables: np.ndarray) -> np.ndarray:
    """``stable_highlight_samples`` of the brightest channel of corrected
    codes in Nikon's normalized unclipped linear pre-output space."""
    native = get_native_core(native_pixels.HIGHLIGHT_RECOVERY)
    if native is not None:
        return native_pixels.highlight_samples(native, codes, extended_tables)
    return stable_highlight_samples(np.max(_extended_values(codes, extended_tables), axis=2))


def codes_headroom(codes: np.ndarray, extended_tables: np.ndarray) -> float:
    """``robust_highlight_headroom`` of corrected codes."""
    return headroom_from_samples(code_samples(codes, extended_tables))


def _default_output_lut() -> np.ndarray:
    return np.arange(FS16 + 1, dtype=np.uint16)


def _default_rendered_tables(extended_tables: np.ndarray, output_lut: np.ndarray) -> np.ndarray:
    clipped = np.clip(extended_tables, 0.0, 1.0)
    indexes = np.rint(clipped * FS16).astype(np.int64)
    return np.ascontiguousarray(output_lut[indexes], dtype=np.uint16)


def recover_unclipped(
    codes: np.ndarray,
    extended_tables: np.ndarray,
    rendered_tables: Optional[np.ndarray] = None,
    output_lut: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render corrected codes into chroma-preserving in-gamut RGB16 plus a
    per-pixel display-space scale (`float32`, `>= 1.0`) for downstream CMS
    and output edits before a single final shoulder.

    Below `m <= 1.0`, output is bit-for-bit exact Nikon (`rendered_tables`)
    with `scale = 1.0`. Above `m > 1.0`, `output_lut` runs on `u / m` and
    `scale = 1.0 + (min(m, MAX_HIGHLIGHT_HEADROOM) - 1.0) * s_top`.
    """
    lut = _default_output_lut() if output_lut is None else np.ascontiguousarray(output_lut, dtype=np.uint16)
    rendered = (
        _default_rendered_tables(extended_tables, lut)
        if rendered_tables is None
        else np.ascontiguousarray(rendered_tables, dtype=np.uint16)
    )
    native = get_native_core(native_pixels.HIGHLIGHT_RECOVERY)
    if native is not None:
        return native_pixels.highlight_unclipped(native, codes, extended_tables, rendered, lut)

    base = np.stack(
        [rendered[channel, codes[..., channel]] for channel in range(3)],
        axis=-1,
    )
    scale = np.ones(codes.shape[:2], dtype=np.float32)
    values = _extended_values(codes, extended_tables)
    brightest = np.max(values, axis=2)
    mask = brightest > 1.0
    if not np.any(mask):
        return base, scale

    s_top = output_lut_top_slope(lut)
    m = brightest[mask]
    norm = np.clip(values[mask] / m[:, None], 0.0, 1.0)
    indexes = np.rint(norm * FS16).astype(np.int64)
    output = base.copy()
    output[mask] = lut[indexes]
    m_cap = np.minimum(m, MAX_HIGHLIGHT_HEADROOM)
    scale[mask] = (1.0 + (m_cap - 1.0) * s_top).astype(np.float32)
    return output, scale


def recover(
    codes: np.ndarray,
    extended_tables: np.ndarray,
    headroom: float,
    rendered_tables: Optional[np.ndarray] = None,
    output_lut: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Standalone highlight recovery: chroma-preserving `output_lut(u / m)`
    scaled by `1 + (m - 1) * s_top`, then ONE conservative ratio-preserving
    peak-adaptive smooth C1 shoulder (`k_min = 0.80`)."""
    lut = _default_output_lut() if output_lut is None else np.ascontiguousarray(output_lut, dtype=np.uint16)
    rendered = (
        _default_rendered_tables(extended_tables, lut)
        if rendered_tables is None
        else np.ascontiguousarray(rendered_tables, dtype=np.uint16)
    )
    peak = float(headroom)
    native = get_native_core(native_pixels.HIGHLIGHT_RECOVERY)
    if native is not None:
        return native_pixels.highlight_render(native, codes, extended_tables, peak, rendered, lut)

    base = np.stack(
        [rendered[channel, codes[..., channel]] for channel in range(3)],
        axis=-1,
    )
    s_top = output_lut_top_slope(lut)
    h_cap = min(peak, MAX_HIGHLIGHT_HEADROOM)
    disp_peak = 1.0 + (h_cap - 1.0) * s_top if (h_cap > 1.0 and s_top > 0.0) else 1.0
    knee = adaptive_knee(disp_peak)
    if disp_peak <= 1.0 + 1e-9 or knee >= 1.0 - 1e-9:
        return base

    values = _extended_values(codes, extended_tables)
    m_lin = np.max(values, axis=2)
    disp = base.astype(np.float64) / FS16
    over = m_lin > 1.0
    if np.any(over):
        m = m_lin[over]
        norm = np.clip(values[over] / m[:, None], 0.0, 1.0)
        idx = np.rint(norm * FS16).astype(np.int64)
        m_cap = np.minimum(m, MAX_HIGHLIGHT_HEADROOM)
        scale = 1.0 + (m_cap - 1.0) * s_top
        disp[over] = (lut[idx].astype(np.float64) / FS16) * scale[:, None]

    m_disp = np.max(disp, axis=2)
    touch = m_disp > knee
    if not np.any(touch):
        return base
    rolled_m = ratio_c1_shoulder(m_disp[touch], knee, disp_peak)
    factor = (rolled_m / m_disp[touch])[:, None]
    output = base.copy()
    output[touch] = np.rint(np.clip(disp[touch] * factor, 0.0, 1.0) * FS16).astype(np.uint16)
    return output


__all__ = [
    "adaptive_knee",
    "code_samples",
    "codes_headroom",
    "headroom_from_samples",
    "output_lut_top_slope",
    "ratio_c1_shoulder",
    "recover",
    "recover_unclipped",
    "HIGHLIGHT_BLOCK_SIZE",
    "HIGHLIGHT_KNEE_ALPHA",
    "HIGHLIGHT_KNEE_MIN",
    "HIGHLIGHT_WHITE_PERCENTILE",
    "MAX_HIGHLIGHT_HEADROOM",
    "robust_highlight_headroom",
    "stable_highlight_samples",
]
