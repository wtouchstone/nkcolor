"""Apply one immutable Nikon model to scan pixels."""

from __future__ import annotations

import threading

import numpy as np

from nkcolor import native_pixels
from nkcolor.native_core import get_native_core

from . import builder, custom_recovery
from .assets import DEFAULT_ASSET_CACHE, NikonAssetCache
from .cml4 import NikonCML4
from .frame_context import NikonFrameContext
from .lookup import apply_rgb_tables_python
from .precalibration import PrecalibrationModel, correct_linear, native_precalibration
from .profiles import FS16


class NikonRenderer:
    """Render scan pixels without owning image or preview caches."""

    def __init__(
        self,
        context: NikonFrameContext,
        asset_cache: NikonAssetCache = DEFAULT_ASSET_CACHE,
    ):
        self.context = context
        self.assets = asset_cache.get(context.profile)
        self._cms = None
        self._cms_lock = threading.Lock()

    def corrected_codes(
        self,
        source: np.ndarray,
        model: PrecalibrationModel,
    ) -> np.ndarray:
        context = self.context
        source = np.asarray(source)
        if source.dtype != np.uint16 or source.ndim != 3 or source.shape[2] != 3:
            raise TypeError("the source must be an H by W by 3 uint16 image")
        source_scale = np.float32(context.native_max / FS16)
        exposure_ratio = np.asarray(
            model.selected_exposures / context.captured_exposures,
            dtype=np.float32,
        ).reshape(3)
        native_core = get_native_core("scan_codes")
        if native_core is not None and model.settings.is_identity:
            return native_core.scale_scan_codes(
                source,
                source_scale,
                exposure_ratio,
                context.native_max,
            )
        precalibration = native_precalibration()
        if precalibration is not None:
            correction = precalibration.correction_arguments(
                model.settings, model.final_reference, context.span, context.native_bits,
                model.rolloff,
            )
            if correction is not None:
                return precalibration.corrected_codes(
                    source, correction, source_scale, exposure_ratio, context.native_max
                )
        native = source.astype(np.float32) * source_scale
        native *= exposure_ratio.reshape(1, 1, 3)
        codes = np.clip(np.floor(native), 0, context.native_max).astype(np.uint16)
        corrected = correct_linear(
            codes.astype(np.float32) / context.native_max,
            model.settings,
            model.final_reference,
            context.span,
            context.native_bits,
            rolloff=model.rolloff,
        )
        return np.rint(corrected * context.native_max).astype(np.uint16)

    def apply_tables(
        self,
        codes: np.ndarray,
        model: PrecalibrationModel,
    ) -> np.ndarray:
        native = get_native_core("nikon_tables")
        if native is not None:
            return native.optimized_rgb16_lut(codes, model.rendered_tables)
        return apply_rgb_tables_python(codes, model.rendered_tables)

    def extended_tables(self, model: PrecalibrationModel) -> np.ndarray:
        context = self.context
        indexes = np.arange(context.native_max + 1, dtype=np.uint32) << (
            16 - context.native_bits
        )
        unclipped = builder.build_unclipped_preoutput_tables(model.parameters)[:, indexes]
        top_slope = max(
            1.0,
            float(int(self.assets.fixed[-1]) - int(self.assets.fixed[-2])),
        )
        native = get_native_core(native_pixels.HIGHLIGHT_RECOVERY)
        if native is not None:
            return native_pixels.extend_tables(
                native, unclipped, model.rendered_tables, float(self.assets.fixed[-1]), top_slope
            )
        extended = model.rendered_tables.astype(np.float64)
        over = unclipped > FS16
        if np.any(over):
            fixed_extended = float(self.assets.fixed[-1]) + (unclipped - FS16) * top_slope
            continued = FS16 * np.power(
                np.maximum(fixed_extended, 0.0) / FS16,
                1.0 / 2.2,
            )
            extended[over] = continued[over]
        return extended

    def _cms_instance(self) -> NikonCML4:
        if not self.context.cms_supported:
            raise ValueError("Nikon CMS is not available for this scanner")
        with self._cms_lock:
            if self._cms is None:
                self._cms = NikonCML4(profile=self.context.profile.cml4_profile)
            return self._cms

    def apply_cms(self, image: np.ndarray, *, workers=None) -> np.ndarray:
        """Apply Nikon CMS as an explicit optional stage."""
        return self._cms_instance().apply(image, workers=workers)

    def render(
        self,
        source: np.ndarray,
        model: PrecalibrationModel,
        *,
        cms: bool = False,
        highlight_recovery: bool = False,
        highlight_headroom: float = 1.0,
    ) -> np.ndarray:
        codes = self.corrected_codes(source, model)
        if highlight_recovery:
            output = custom_recovery.recover(
                codes, self.extended_tables(model), float(highlight_headroom)
            )
        else:
            output = self.apply_tables(codes, model)
        if cms:
            output = self.apply_cms(output)
        return output


__all__ = ["NikonRenderer"]
