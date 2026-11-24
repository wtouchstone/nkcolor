"""Build an immutable Nikon inversion model from one frame's meter data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from nkcolor.image import Curve, evaluate_curve_exact, is_identity_curve
from nkcolor.native_core import get_native_core

from . import builder
from .assets import DEFAULT_ASSET_CACHE, NikonAssetCache, NikonAssets
from .build_cache import NikonBuildCache, precalibration_key
from .frame_context import NikonFrameContext
from .profiles import FS16


def _readonly(value: np.ndarray, dtype=None) -> np.ndarray:
    output = np.array(value, dtype=dtype, copy=True, order="C")
    output.setflags(write=False)
    return output


@dataclass(frozen=True)
class PrecalibrationSettings:
    curves: Tuple[Curve, Curve, Curve]
    matrix: np.ndarray
    density_bounds: Optional[np.ndarray]
    analysis_rect: Optional[Tuple[float, float, float, float]]
    # Not Nikon's: the editor's manual red and blue balance shifts. None runs
    # Nikon's own per-frame colour balance.
    inversion_balance: Optional[Tuple[float, float]] = None
    # Not Nikon's: the shadow colour roll-off (``shadow_rolloff``).
    shadow_rolloff: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "curves", tuple(tuple(curve) for curve in self.curves))
        object.__setattr__(self, "matrix", _readonly(self.matrix, np.float32).reshape(3, 3))
        if self.density_bounds is not None:
            object.__setattr__(
                self,
                "density_bounds",
                _readonly(self.density_bounds, np.float32).reshape(3, 2),
            )
        if self.analysis_rect is not None:
            object.__setattr__(
                self,
                "analysis_rect",
                tuple(float(value) for value in self.analysis_rect),
            )
        if self.inversion_balance is not None:
            object.__setattr__(
                self,
                "inversion_balance",
                tuple(float(value) for value in self.inversion_balance),
            )

    @classmethod
    def from_value(cls, value: object) -> "PrecalibrationSettings":
        if isinstance(value, cls):
            return value
        return cls(
            curves=tuple(getattr(value, "curves")),
            matrix=np.asarray(getattr(value, "matrix"), dtype=np.float32),
            density_bounds=getattr(value, "density_bounds", None),
            analysis_rect=getattr(value, "analysis_rect", None),
            inversion_balance=getattr(value, "inversion_balance", None),
            shadow_rolloff=bool(getattr(value, "shadow_rolloff", False)),
        )

    @property
    def is_identity(self) -> bool:
        return not self.shadow_rolloff and all(
            is_identity_curve(curve) for curve in self.curves
        ) and np.array_equal(self.matrix, np.eye(3, dtype=np.float32))


#: The shadow colour roll-off's exposure scale, in Nikon's exposure units
#: above film base: the weight is about 1 - exp(-m / SHADOW_ROLLOFF_SCALE).
#: The weight that keeps a colour's look as its exposure drops, from each
#: frame's own Nikon output curve, gave 0.35 to 0.64 (median 0.515) on 36
#: London 250D frames (``diagnostics/250d-london-vignette/weights.py``).
SHADOW_ROLLOFF_SCALE = 0.5


@dataclass(frozen=True)
class ShadowRolloff:
    """What the shadow colour roll-off needs for one frame.

    ``knots`` holds, per channel, Nikon's fixed curve from its corner up as
    rows of (density, exposure); ``slopes`` the straight slope that
    continues each curve past its ends (``grey_line.NikonCurves``). ``base``
    is the film base (the pre-calibration reference) in the builder's
    density scale.
    """

    knots: Tuple[np.ndarray, np.ndarray, np.ndarray]
    slopes: Tuple[float, float, float]
    base: Tuple[float, float, float]

    @classmethod
    def for_frame(cls, master, templates, reference, exposures, startup_exposures) -> "ShadowRolloff":
        """``reference`` is the pre-calibration reference density in the
        coordinate of codes taken at ``exposures``."""
        from .grey_line import NikonCurves

        curves = NikonCurves(master, templates)
        knots = tuple(
            np.ascontiguousarray(np.column_stack((curves.templates[c, curves.corners[c]:],
                                                  curves.master[curves.corners[c]:])), dtype=np.float64)
            for c in range(3)
        )
        base = np.asarray(reference, dtype=np.float64).reshape(3) + np.log10(
            np.maximum(np.asarray(exposures, dtype=np.float64).reshape(3), 1.0)
            / np.maximum(np.asarray(startup_exposures, dtype=np.float64).reshape(3), 1.0)
        )
        return cls(knots, tuple(float(v) for v in curves.slopes), tuple(float(v) for v in base))


def _interpolate(value, xs, ys, slope_ys_per_x: Optional[float] = None, slope_xs_per_y: Optional[float] = None):
    """Piecewise-linear map from ``xs`` to ``ys`` that continues straight past
    both ends. Written out in plain float64 steps so the Rust core and the
    browser give the same bits (no ``np.interp``)."""
    value = np.asarray(value, dtype=np.float64)
    n = len(xs)
    j = np.clip(np.searchsorted(xs, value, side="right") - 1, 0, n - 2)
    inside = ys[j] + (value - xs[j]) * (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j])
    if slope_xs_per_y is not None:
        below = ys[0] + (value - xs[0]) / slope_xs_per_y
        above = ys[-1] + (value - xs[-1]) / slope_xs_per_y
    else:
        below = ys[0] + slope_ys_per_x * (value - xs[0])
        above = ys[-1] + slope_ys_per_x * (value - xs[-1])
    return np.where(value < xs[0], below, np.where(value > xs[-1], above, inside))


def shadow_rolloff(density: np.ndarray, rolloff: ShadowRolloff) -> np.ndarray:
    """Fade each pixel's colour toward its own grey as it nears film base.

    User direction, 2026-11-12 ("3. yes"). With the film correction every
    channel reaches black at film base, and near black Nikon's output curve
    turns a fixed difference between channels into an ever larger colour
    ratio: a darker pixel gets more saturated, and a vignette turned blue
    shade deep blue (``diagnostics/250d-london-vignette/FINDINGS.md``).

    ``density`` is the pre-calibration density above the reference, after
    the curves and the matrix (float32, last axis red, green, blue). Each
    channel goes to Nikon's exposure above film base; the three move toward
    their mean m by w = 1 - 1 / (1 + x + x^2/2 + x^3/6), x = max(m, 0) /
    ``SHADOW_ROLLOFF_SCALE`` (the start of the series for 1 - exp(-x)), and
    go back to density. Greys do not move. At film base a pixel becomes
    grey; from about one exposure unit up the step changes almost nothing.
    """
    values = np.asarray(density, dtype=np.float32)
    flat = values.reshape(-1, 3).astype(np.float64)
    exposures = []
    starts = []
    for c in range(3):
        x, m = rolloff.knots[c][:, 0], rolloff.knots[c][:, 1]
        start = _interpolate(np.float64(rolloff.base[c]), x, m, slope_xs_per_y=rolloff.slopes[c])
        starts.append(start)
        exposures.append(_interpolate(rolloff.base[c] + flat[:, c], x, m, slope_xs_per_y=rolloff.slopes[c]) - start)
    mean = (exposures[0] + exposures[1] + exposures[2]) / 3.0
    t = np.maximum(mean, 0.0) / SHADOW_ROLLOFF_SCALE
    weight = 1.0 - 1.0 / (1.0 + t + t * t / 2.0 + t * t * t / 6.0)
    out = np.empty_like(flat)
    for c in range(3):
        x, m = rolloff.knots[c][:, 0], rolloff.knots[c][:, 1]
        moved = mean + (exposures[c] - mean) * weight
        out[:, c] = _interpolate(starts[c] + moved, m, x, slope_ys_per_x=rolloff.slopes[c]) - rolloff.base[c]
    return out.astype(np.float32).reshape(values.shape)


@dataclass(frozen=True)
class PrecalibrationModel:
    """Complete tables and values required to invert scan pixels."""

    settings: PrecalibrationSettings
    parameters: builder.BuilderParameters
    preoutput: np.ndarray
    tables: np.ndarray
    selected_exposures: np.ndarray
    final_reference: np.ndarray
    rendered_tables: np.ndarray
    # The shadow colour roll-off for codes at ``selected_exposures``, or None
    # when it is off.
    rolloff: Optional[ShadowRolloff] = None

    def __post_init__(self) -> None:
        for name in (
            "preoutput",
            "tables",
            "selected_exposures",
            "final_reference",
            "rendered_tables",
        ):
            object.__setattr__(self, name, _readonly(getattr(self, name)))

    def __iter__(self):
        yield self.parameters
        yield self.preoutput
        yield self.tables

    def __getitem__(self, index: int):
        return (self.parameters, self.preoutput, self.tables)[index]


def mix_density_channels(relative: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    mixed = np.empty_like(relative)
    for output in range(3):
        mixed[..., output] = (
            matrix[output, 0] * relative[..., 0]
            + matrix[output, 1] * relative[..., 1]
            + matrix[output, 2] * relative[..., 2]
        )
    return mixed


# The Rust core runs `correct_linear` with this mixing (2026-11-03); a mixer
# with the same arithmetic says so with this mark.
mix_density_channels.same_as_mix_density_channels = True


def native_precalibration(step: str = "precalibration"):
    """The native core when it runs the pre-calibration pixel steps."""
    native = get_native_core(step)
    return native if native is not None and native.precalibration else None


def correct_linear(
    linear: np.ndarray,
    settings: PrecalibrationSettings,
    reference: np.ndarray,
    span: np.ndarray,
    bits: int,
    mixer=mix_density_channels,
    rolloff: Optional[ShadowRolloff] = None,
) -> np.ndarray:
    """Apply only the explicit density curve and crosstalk controls, and
    the shadow colour roll-off when it is on and ``rolloff`` is given."""
    if settings.is_identity:
        return linear
    if not settings.shadow_rolloff:
        rolloff = None
    native = native_precalibration()
    if (
        native is not None
        and getattr(mixer, "same_as_mix_density_channels", False)
        and np.asarray(linear).dtype == np.float32
        and np.asarray(linear).ndim >= 1 and np.asarray(linear).shape[-1] == 3
    ):
        correction = native.correction_arguments(settings, reference, span, bits, rolloff)
        if correction is not None:
            return native.correct_linear(linear, correction)
    floor = np.float32(1.0 / ((1 << bits) - 1))
    density = -np.log10(np.clip(linear.astype(np.float32, copy=False), floor, 1.0))
    if settings.density_bounds is None:
        normalized = (density - reference.reshape(1, 1, 3)) / span.reshape(1, 1, 3)
        for channel, points in enumerate(settings.curves):
            if not is_identity_curve(points):
                normalized[..., channel] = evaluate_curve_exact(
                    normalized[..., channel], points
                )
        relative = normalized * span.reshape(1, 1, 3)
    else:
        low = settings.density_bounds[:, 0].reshape(1, 1, 3)
        bounds_span = (
            settings.density_bounds[:, 1] - settings.density_bounds[:, 0]
        ).reshape(1, 1, 3)
        relative = density - reference.reshape(1, 1, 3)
        normalized = (relative - low) / bounds_span
        for channel, points in enumerate(settings.curves):
            if not is_identity_curve(points):
                normalized[..., channel] = evaluate_curve_exact(
                    normalized[..., channel], points
                )
        relative = low + normalized * bounds_span
    corrected = mixer(relative, settings.matrix)
    if rolloff is not None:
        corrected = shadow_rolloff(corrected, rolloff)
    corrected += reference.reshape(1, 1, 3)
    return np.power(np.float32(10.0), -corrected).clip(0.0, 1.0)


class PrecalibrationBuilder:
    """Build and cache Nikon tables without retaining scan or preview pixels."""

    def __init__(
        self,
        context: NikonFrameContext,
        asset_cache: NikonAssetCache = DEFAULT_ASSET_CACHE,
        cache: Optional[NikonBuildCache] = None,
    ):
        self.context = context
        self.assets: NikonAssets = asset_cache.get(context.profile)
        self.cache = NikonBuildCache() if cache is None else cache
        self._validate_captured_characteristic()

    def _validate_captured_characteristic(self) -> None:
        captured = self.context.captured_characteristic
        if captured is None:
            return
        actual = np.frombuffer(captured, dtype="<f8")
        expected = np.concatenate((
            self.assets.master,
            self.assets.templates.reshape(-1),
        ))
        if not np.array_equal(actual, expected):
            raise ValueError("Nikon builder capture uses a different characteristic table")

    def build(self, value: object) -> PrecalibrationModel:
        settings = PrecalibrationSettings.from_value(value)
        key = precalibration_key(
            settings.curves,
            settings.matrix,
            settings.density_bounds,
            settings.analysis_rect,
            settings.inversion_balance,
            settings.shadow_rolloff,
        )

        def make_model() -> PrecalibrationModel:
            context = self.context
            meter_linear = context.meter_pixels.astype(np.float32) / FS16
            # Without pre-calibration curves or matrix, no pre-calibration
            # code runs before Nikon's frame setup (user direction, 2026-11-09)
            rolloff = None
            if settings.shadow_rolloff:
                rolloff = ShadowRolloff.for_frame(
                    self.assets.master, self.assets.templates, context.reference,
                    context.meter_exposures, context.startup_exposures,
                )
            corrected = meter_linear if settings.is_identity else correct_linear(
                meter_linear,
                settings,
                context.reference,
                context.span,
                16,
                rolloff=rolloff,
            )
            meter_codes = np.rint(corrected * FS16).astype(np.uint16)
            ranges = builder.analyze_prescan(
                meter_codes,
                exposure=context.profile.analyzer_exposure(
                    context.startup_exposures,
                    context.meter_exposures,
                ),
                densities=builder.DEFAULT_DENSITIES,
                rect=context.analysis_rectangle(settings.analysis_rect),
                variant=context.profile.variant,
            )
            parameters = builder.derive_builder_parameters(
                self.assets.master,
                self.assets.templates,
                builder.DEFAULT_DENSITIES,
                ranges,
                context.startup_exposures,
                context.meter_exposures,
                balance=context.frame_balance,
                variant=context.profile.variant,
                black_densities=context.roll_black,
                balance_shifts=settings.inversion_balance,
                meter_high=None if context.roll_black is None else builder.thinnest_meter_codes(context.meter_pixels),
            )
            preoutput = builder.build_preoutput_tables(parameters)
            tables = builder.finish_builder_tables(
                preoutput,
                self.assets.fixed,
                input_bits=context.native_bits,
                output_bits=context.native_bits,
            )
            if context.captured_tables is not None and settings.is_identity and (
                settings.density_bounds is None
                and settings.analysis_rect is None
                and settings.inversion_balance is None
            ):
                if parameters.final_exposures != context.captured_final_exposures:
                    raise ValueError("rebuilt Nikon scan exposures do not match the capture")
                captured_tables = np.frombuffer(context.captured_tables, dtype="<u2")
                if captured_tables.size != tables.size or not np.array_equal(
                    tables, captured_tables.reshape(tables.shape)
                ):
                    raise ValueError("rebuilt Nikon tables do not match the capture")
            selected = np.asarray(parameters.final_exposures, dtype=np.float32)
            final_reference = context.reference - np.log10(
                selected / context.meter_exposures
            )
            device16 = np.rint(
                tables.astype(np.float32) * (FS16 / context.native_max)
            ).astype(np.uint16)
            rendered_tables = self.assets.gamma[device16]
            scan_rolloff = None
            if settings.shadow_rolloff:
                scan_rolloff = ShadowRolloff.for_frame(
                    self.assets.master, self.assets.templates, final_reference,
                    selected, context.startup_exposures,
                )
            return PrecalibrationModel(
                settings=settings,
                parameters=parameters,
                preoutput=preoutput,
                tables=tables,
                selected_exposures=selected,
                final_reference=final_reference,
                rendered_tables=rendered_tables,
                rolloff=scan_rolloff,
            )

        model, _cached = self.cache.get_or_build(key, make_model)
        return model


__all__ = [
    "PrecalibrationBuilder",
    "PrecalibrationModel",
    "PrecalibrationSettings",
    "correct_linear",
]
