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
        )

    @property
    def is_identity(self) -> bool:
        return all(is_identity_curve(curve) for curve in self.curves) and np.array_equal(
            self.matrix, np.eye(3, dtype=np.float32)
        )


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
) -> np.ndarray:
    """Apply only the explicit density curve and crosstalk controls."""
    if settings.is_identity:
        return linear
    native = native_precalibration()
    if (
        native is not None
        and getattr(mixer, "same_as_mix_density_channels", False)
        and np.asarray(linear).dtype == np.float32
        and np.asarray(linear).ndim >= 1 and np.asarray(linear).shape[-1] == 3
    ):
        correction = native.correction_arguments(settings, reference, span, bits)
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
        )

        def make_model() -> PrecalibrationModel:
            context = self.context
            meter_linear = context.meter_pixels.astype(np.float32) / FS16
            # Without pre-calibration curves or matrix, no pre-calibration
            # code runs before Nikon's frame setup (user direction, 2026-11-09)
            corrected = meter_linear if settings.is_identity else correct_linear(
                meter_linear,
                settings,
                context.reference,
                context.span,
                16,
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
            return PrecalibrationModel(
                settings=settings,
                parameters=parameters,
                preoutput=preoutput,
                tables=tables,
                selected_exposures=selected,
                final_reference=final_reference,
                rendered_tables=rendered_tables,
            )

        model, _cached = self.cache.get_or_build(key, make_model)
        return model


__all__ = [
    "PrecalibrationBuilder",
    "PrecalibrationModel",
    "PrecalibrationSettings",
    "correct_linear",
]
