"""Interactive edits around the exact Nikon negative reconstruction.

The edit runs before Nikon's meter analysis and inversion table builder.  A
small preview is used while a control moves.  A larger preview replaces it
when the control stops.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import os
import threading
from pathlib import Path
from time import perf_counter
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import tifffile

from nkcolor.lazy_sources import LazySources
from nkcolor.density_bounds import crop_normalized, shared_relative_density_bounds
from nkcolor.density_curves import unit_curves
from nkcolor.image import (
    Curve,
    build_pyramid,
    identity_curve,
    normalize_curve,
    rgb16_to_rgb8,
)
from nkcolor import native_codecs
from nkcolor import trace_hooks
from nkcolor.native_core import file_backed, get_native_core

from nkcolor.capture import CaptureBundle, to_nikon_exposures
from . import builder, custom_recovery
from .build_cache import NikonBuildCache, precalibration_key
from .custom_recovery import (
    HIGHLIGHT_BLOCK_SIZE,
    HIGHLIGHT_WHITE_PERCENTILE,
    MAX_HIGHLIGHT_HEADROOM,
    robust_highlight_headroom,
    stable_highlight_samples,
)
from .enhancement import (
    EnhancementSettings,
    analyze_dee,
    analyze_drag,
    apply_dee,
    apply_drag,
)
from .frame_context import NikonFrameContext, density_reference, density_span
from .inversion import NikonRenderer
from .lookup import apply_rgb_tables_python
from . import light_conversion
from . import ls5000_black
from . import process_correction
from . import roll_negative

# Aliases for callers that used the previous private location. The
# implementation lives in `custom_recovery.py` now.
_stable_highlight_samples = stable_highlight_samples
_robust_highlight_headroom = robust_highlight_headroom
from .precalibration import (
    PrecalibrationBuilder,
    PrecalibrationModel,
    PrecalibrationSettings,
    ShadowRolloff,
    correct_linear,
    native_precalibration,
)
from .profiles import CHANNELS, FS16, MONOCHROME_NEGATIVE, NEGATIVE

#: One read of a scan file from disk at a time (performance trace,
#: 2026-11-05): several thumbnails read different scans at once and the
#: disk moved between the files. A file already in memory reads at once.
_DISK_READS = trace_hooks.TracedLock("scan-disk-reads")
#: The same lock for other readers of the scan file (the Raw negative view)
DISK_READS = _DISK_READS
#: The highlight headroom reads one grid of about this many full scan pixels,
#: over the whole frame; a crop takes its part of the grid.
HEADROOM_PIXELS = 2_000_000


class _PreviewSources(dict):
    """Preview sources; a size not built yet is built when first read.

    Roll analysis opens frames with no preview built (2026-11-03): Auto
    neutralize needs none and Analyze roll one. ``in`` answers for sizes not
    built yet, so render code that checks a quality still works.
    """

    def __init__(self, built: Mapping[str, np.ndarray], pending: Mapping[str, int], build):
        super().__init__(built)
        self._pending = dict(pending)
        self._build = build

    def __missing__(self, quality: str) -> np.ndarray:
        if quality not in self._pending:
            raise KeyError(quality)
        value = self._build(self._pending.pop(quality))
        self[quality] = value
        return value

    def __contains__(self, quality: object) -> bool:
        return dict.__contains__(self, quality) or quality in self._pending


def _infrared_pyramid(
    image: np.ndarray, targets: Mapping[str, int]
) -> Dict[str, np.ndarray]:
    """Build reduced infrared planes in one sequential pass without full copies."""
    plane = np.asarray(image)
    if plane.dtype != np.uint16 or plane.ndim != 2:
        raise TypeError("the infrared source must be an H by W uint16 image")
    if not targets:
        return {}
    height, width = plane.shape
    names = list(targets.keys())
    steps = [max(1, int(round(max(height, width) / float(targets[name])))) for name in names]
    levels = native_codecs.block_average_pyramid(plane, steps)
    return dict(zip(names, levels))


def cap_long_edge(image: np.ndarray, max_pixels: Optional[int]) -> np.ndarray:
    """Area-reduce a raw image so its longest side is at most ``max_pixels``."""
    if max_pixels is None or max_pixels <= 0:
        return image
    longest = max(image.shape[:2])
    if longest <= max_pixels:
        return image
    scale = float(max_pixels) / float(longest)
    return native_codecs.resize_area(image, fx=scale, fy=scale)


def _cap_pyramid(
    levels: Mapping[str, np.ndarray], targets: Mapping[str, int]
) -> Dict[str, np.ndarray]:
    """Ensure each named pyramid level does not exceed its target long edge."""
    return {name: cap_long_edge(value, targets[name]) for name, value in levels.items()}


def _match_infrared_to_rgb(
    ir_levels: Mapping[str, np.ndarray], rgb_levels: Mapping[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """Match each infrared level's shape to the corresponding RGB level."""
    matched: Dict[str, np.ndarray] = {}
    for name, plane in ir_levels.items():
        rgb = rgb_levels.get(name)
        if rgb is not None and plane.shape[:2] != rgb.shape[:2]:
            matched[name] = native_codecs.resize_area(plane, (rgb.shape[1], rgb.shape[0]))
        else:
            matched[name] = plane
    return matched


def _clean_rgb_ir(
    rgb: np.ndarray,
    infrared: np.ndarray,
    model: str,
    dpi: int,
    quality: str,
) -> Tuple[np.ndarray, int]:
    """Call nkscan's saved-scan cleaner without a scanner connection."""
    try:
        import nkscan
    except ImportError as error:
        raise RuntimeError("nkscan is required for infrared dust removal") from error
    cleaner = getattr(nkscan, "clean_rgb_ir", None)
    if cleaner is None:
        raise RuntimeError("this nkscan build does not include saved-scan dust removal")
    cleaned, rebuilt = cleaner(rgb, infrared, model, int(dpi), quality)
    return np.asarray(cleaned, dtype=np.uint16), int(rebuilt)


def _mix_density_channels(relative: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply the three-channel matrix without the unsafe Windows matrix backend."""
    mixed = np.empty_like(relative)
    for output in range(3):
        mixed[..., output] = (
            matrix[output, 0] * relative[..., 0]
            + matrix[output, 1] * relative[..., 1]
            + matrix[output, 2] * relative[..., 2]
        )
    return mixed


_mix_density_channels.same_as_mix_density_channels = True


def _converted_density(base: np.ndarray, tables: Optional[np.ndarray]) -> np.ndarray:
    """Where film base density lands after per-channel 16-bit code tables."""
    codes = np.clip(np.rint(FS16 * 10.0 ** -np.asarray(base, dtype=np.float64)), 1, FS16).astype(np.int64)
    if tables is not None:
        codes = np.array([tables[channel][codes[channel]] for channel in range(3)], dtype=np.int64)
    return (-np.log10(np.maximum(codes, 1) / FS16)).astype(np.float32)


def _film_base_move(
    source_base: np.ndarray,
    source_tables: Optional[np.ndarray],
    meter_base: np.ndarray,
    meter_tables: Optional[np.ndarray],
) -> np.ndarray:
    """How far the conversion tables move film base, per channel.

    A film base thinner than full scale clips at code 65,535 before its table,
    so ``_converted_density`` reads it too dense. Each channel is read in the
    coordinate (scan or meter) where its base is denser; both tables make the
    same move above base. User report, 2026-11-07 ("shadows still blue
    purple"): the Berlin 500T meter clipped blue film base by up to 0.115, so
    blue's density axis started 0.105 above its black point.
    """
    if source_tables is None or meter_tables is None:
        return np.zeros(3, dtype=np.float64)
    source_base = np.asarray(source_base, dtype=np.float64)
    meter_base = np.asarray(meter_base, dtype=np.float64)
    source_move = _converted_density(source_base, source_tables) - source_base
    meter_move = _converted_density(meter_base, meter_tables) - meter_base
    return np.where(source_base >= meter_base, source_move, meter_move)


def _density_reference(linear: np.ndarray, rect: Sequence[int]) -> np.ndarray:
    return density_reference(linear, rect)


def _density_span(linear: np.ndarray, rect: Sequence[int], reference: np.ndarray) -> np.ndarray:
    return density_span(linear, rect, reference)


@dataclass(frozen=True)
class EditSettings:
    curves: Tuple[Curve, Curve, Curve]
    matrix: np.ndarray
    density_bounds: Optional[np.ndarray] = None
    analysis_rect: Optional[Tuple[float, float, float, float]] = None
    cms: bool = True
    highlight_recovery: bool = False
    enhancement: EnhancementSettings = EnhancementSettings()
    infrared_dust: str = "off"
    # The builder's red and blue balance shifts when the user turns Nikon's
    # colour balance off (user request, 2026-11-02). None runs Nikon's own.
    inversion_balance: Optional[Tuple[float, float]] = None
    # Not Nikon's (user direction, 2026-12-16): optical dust detection plus
    # PatchMatch healing, paintable. ``optical_dust_detect`` runs full-image
    # detection explicitly (off by default); ``dust_strokes`` holds the brush
    # strokes. It stays last: dataclass fields without defaults precede it.
    optical_dust_detect: bool = False
    optical_dust_model: str = "ml"
    dust_strokes: Tuple[Mapping[str, object], ...] = ()
    # Not Nikon's: the LS-5000 black rules on an LS-8000 frame, one of
    # ``ls5000_black.MODES`` (user request, 2026-11-10). "off" runs Nikon's own.
    ls5000_black: str = ls5000_black.OFF
    # Not Nikon's: fade each pixel's colour toward grey as it nears film
    # base, scan and meter alike (user direction, 2026-11-12;
    # ``precalibration.shadow_rolloff``). Off runs the pre-calibration as before.
    shadow_rolloff: bool = False

    @property
    def has_dust_removal(self) -> bool:
        return (
            self.infrared_dust != "off"
            or self.optical_dust_detect
            or bool(self.dust_strokes)
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> "EditSettings":
        matrix = np.asarray(data.get("matrix", np.eye(3)), dtype=np.float32).reshape(3, 3)
        if not np.isfinite(matrix).all():
            raise ValueError("the density matrix must be finite")
        raw_density_bounds = data.get("density_bounds")
        density_bounds = None
        if raw_density_bounds is not None:
            density_bounds = np.asarray(raw_density_bounds, dtype=np.float32).reshape(3, 2)
            if not np.isfinite(density_bounds).all() or np.any(
                density_bounds[:, 1] <= density_bounds[:, 0]
            ):
                raise ValueError("each density bound must have a finite low and high value")
        raw_curves = data.get("curves", {})
        # Curves saved in density above film base (2026-11-18) become the
        # render's 0 to 1 curves over this render's bounds; they win over
        # "curves", which then only serves older readers.
        raw_density_curves = data.get("density_curves")
        if raw_density_curves is not None and density_bounds is not None:
            if not isinstance(raw_density_curves, Mapping):
                raise ValueError("density curves must be an object")
            raw_curves = {**(raw_curves if isinstance(raw_curves, Mapping) else {}),
                          **unit_curves(raw_density_curves, density_bounds)}
        if not isinstance(raw_curves, Mapping):
            raise ValueError("curves must be an object")
        curves = tuple(
            normalize_curve(raw_curves.get(name, identity_curve())) for name in CHANNELS
        )
        raw_analysis_rect = data.get("analysis_rect")
        analysis_rect = None
        if raw_analysis_rect is not None:
            values = np.asarray(raw_analysis_rect, dtype=np.float64).reshape(4)
            left, top, right, bottom = (float(value) for value in values)
            if (
                not np.isfinite(values).all()
                or left < 0.0
                or top < 0.0
                or right > 1.0
                or bottom > 1.0
                or right <= left
                or bottom <= top
            ):
                raise ValueError(
                    "the analysis rectangle must contain finite left, top, right, and bottom values inside the image"
                )
            analysis_rect = (left, top, right, bottom)
        from nkcolor.nikon import optical_heal

        infrared_dust = str(data.get("infrared_dust", "off")).strip().lower()
        optical_dust_detect = bool(data.get("optical_dust_detect", False))
        optical_dust_model = optical_heal.normalize_optical_dust_model(
            data.get("optical_dust_model", optical_heal.DEFAULT_OPTICAL_DUST_MODEL)
        )
        if infrared_dust == "optical":
            infrared_dust = "off"
        if infrared_dust not in ("off", "normal", "fine"):
            raise ValueError("infrared dust removal must be off, normal, or fine")
        dust_strokes = _dust_strokes(data.get("dust_strokes"))
        # "light" in older saved edits selected the removed virtual 85; it is
        # ignored (2026-11-05: the roll's film settings and each frame's light
        # replace it).
        inversion_balance = _inversion_balance(data.get("inversion_balance"))
        return cls(
            curves=curves,
            matrix=matrix,
            density_bounds=density_bounds,
            analysis_rect=analysis_rect,
            cms=bool(data.get("cms", True)),
            highlight_recovery=bool(data.get("highlight_recovery", False)),
            enhancement=EnhancementSettings.from_mapping(data.get("enhancement")),
            infrared_dust=infrared_dust,
            optical_dust_detect=optical_dust_detect,
            optical_dust_model=optical_dust_model,
            dust_strokes=dust_strokes,
            inversion_balance=inversion_balance,
            ls5000_black=ls5000_black.mode_from_mapping(data.get("ls5000_black")),
            shadow_rolloff=bool(data.get("shadow_rolloff", False)),
        )


def _dust_strokes(value: object) -> Tuple[Mapping[str, object], ...]:
    """Read paint strokes as validated mappings.

    A stroke is ``{"points": [[x, y], ...], "size": s, "erase": e}``
    with points normalized 0..1 in uncropped scan coordinates and ``s``
    the brush diameter as a fraction of the long edge. Bad strokes fail
    the edit instead of silently changing the mask.
    """
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("dust strokes must be a list")
    strokes: List[Mapping[str, object]] = []
    for stroke in value:
        if not isinstance(stroke, Mapping):
            raise ValueError("each dust stroke must be an object")
        raw_points = stroke.get("points")
        if not isinstance(raw_points, Sequence) or isinstance(raw_points, (str, bytes)):
            raise ValueError("each dust stroke needs a points list")
        points = []
        for point in raw_points:
            pair = np.asarray(point, dtype=np.float64).reshape(2)
            if not np.isfinite(pair).all() or pair.min() < 0.0 or pair.max() > 1.0:
                raise ValueError("dust stroke points must be finite 0..1 pairs")
            points.append((float(pair[0]), float(pair[1])))
        if len(points) < 1:
            raise ValueError("each dust stroke needs at least one point")
        size = float(stroke.get("size", 0.02))
        if not np.isfinite(size) or size <= 0.0 or size > 1.0:
            raise ValueError("dust stroke size must be a finite 0..1 fraction")
        item = {"points": points, "size": size, "erase": bool(stroke.get("erase", False))}
        if stroke.get("raw"):
            item["raw"] = True
        if stroke.get("polarity") == "dark":
            item["polarity"] = "dark"
        strokes.append(item)
    return tuple(strokes)


#: The largest manual balance value, in the builder's density units. Nikon's
#: own values on the LS-8000 captures: red +0.13 to +0.24, blue -0.02 to +0.06.
INVERSION_BALANCE_LIMIT = 0.5


def _inversion_balance(value: object) -> Optional[Tuple[float, float]]:
    """Read ``{"nikon": bool, "red": value, "blue": value}`` as builder shifts.

    Positive red or blue makes the image more red or more blue (measured on
    the LS-8000 capture, 2026-11-02). The
    builder lowers its red curve by its red shift and raises its blue curve by
    its blue shift, so red changes sign here.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("the inversion balance must be an object")
    if bool(value.get("nikon", True)):
        return None
    shifts = []
    for name in ("red", "blue"):
        shift = float(value.get(name, 0.0))
        if not np.isfinite(shift) or abs(shift) > INVERSION_BALANCE_LIMIT:
            raise ValueError(
                f"the {name} balance shift must be from {-INVERSION_BALANCE_LIMIT} to {INVERSION_BALANCE_LIMIT}"
            )
        shifts.append(shift)
    return -shifts[0], shifts[1]


@dataclass(frozen=True)
class LightVariant:
    """Nikon state for one light conversion of the raw negative."""

    context: NikonFrameContext
    builder: PrecalibrationBuilder
    renderer: NikonRenderer
    source_tables: Optional[np.ndarray]
    meter_tables: Optional[np.ndarray]
    source_base: np.ndarray
    base_status: str = "roll"
    #: A problem the conversion worked around, shown on the frame; None if none.
    warning: Optional[str] = None


@dataclass(frozen=True)
class BrowserRenderModel:
    """What a browser needs to render scan pixels as ``_render_inversion`` does.

    The per-frame work stays here: Nikon's frame setup (``model``, with the
    LS-8000 clip, the manual colour balance and the converted meter of the
    film process correction), the highlight white point. The browser runs
    the pixel steps: ``source_tables`` on the raw scan, the scan codes at
    ``model.selected_exposures``, the pre-calibration controls in ``span``
    with ``rolloff``, then ``model.rendered_tables``, or ``extended`` divided
    by ``headroom`` when highlight recovery is on (user direction,
    2026-11-18: "i have the setting to do it on the client. it should do it
    on the client").
    """

    model: PrecalibrationModel
    span: np.ndarray
    source_tables: Optional[np.ndarray] = None
    rolloff: Optional[ShadowRolloff] = None
    extended: Optional[np.ndarray] = None
    headroom: float = 1.0
    output_lut: Optional[np.ndarray] = None


class NikonEditSession:
    """A cached capture that can render interactive pre-inversion edits."""

    def __init__(
        self,
        capture: Path,
        thumbnail_size: int = 480,
        editor_size: int = 2400,
        source: Optional[np.ndarray] = None,
        preview_sources: Optional[Mapping[str, np.ndarray]] = None,
        density_bounds: Optional[np.ndarray] = None,
        verify: bool = True,
        cache_root: Optional[Path] = None,
        bundle: Optional[CaptureBundle] = None,
        frame_context: Optional[NikonFrameContext] = None,
        preview_infrared_sources: Optional[Mapping[str, np.ndarray]] = None,
        dust_cleaner: Optional[
            Callable[[np.ndarray, np.ndarray, str, int, str], Tuple[np.ndarray, int]]
        ] = None,
        source_transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        source_revision: str = "raw",
        roll_conversion: Optional[roll_negative.RollConversion] = None,
        raw_transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        preview_qualities: Optional[Iterable[str]] = None,
        headroom_source: Optional[np.ndarray] = None,
    ):
        """``preview_qualities`` names the preview sizes built now; the others
        are built when first read. None builds all three. With none built
        and no ``source``, the full scan is read only when a caller needs it.
        ``headroom_source`` is a saved ``headroom_grid`` of this scan, or None.
        """
        self.roll_conversion = roll_conversion
        self._roll_dmax: Optional[np.ndarray] = None
        self.bundle = bundle or CaptureBundle.load(
            capture, verify=verify, cache_root=cache_root
        )
        scan = self.bundle.manifest["scan"]
        self._full_source_path = self.bundle.path(scan["file"])
        self._full_source = None
        self._full_infrared = None
        self._source_lock = threading.RLock()
        self._headroom_grid = None if headroom_source is None else headroom_source
        self.infrared_sources: Dict[str, np.ndarray] = {}
        self._cleaned_sources: Dict[Tuple[str, str], Tuple[np.ndarray, int]] = {}
        self._optical_masks: Dict[Tuple[str, int, Tuple[int, int]], np.ndarray] = {}
        self._optical_cleaned: Dict[Tuple[str, int, str, Tuple[int, int]], np.ndarray] = {}
        self._optical_cond = threading.Condition()
        self._optical_inflight: set = set()
        self._dust_cleaner = dust_cleaner or _clean_rgb_ir
        self._source_transform = source_transform
        # Runs on the stored scan RGB before anything else, such as banding
        # correction. A session with one keeps its full pixels (see
        # release_full_source) because they cost a full correction to rebuild.
        self._raw_transform = raw_transform
        # The stored scan at the editor size, kept when a full read had the
        # stored pixels in memory anyway (``raw_preview``)
        self._raw_preview: Optional[np.ndarray] = None
        self.source_revision = str(source_revision)
        self.scanner_model = str(
            self.bundle.manifest.get("scanner", {}).get("model") or ""
        )
        self.scan_dpi = max(1, int(scan.get("dpi", 4000)))
        self.infrared_available = scan.get("infrared_channel") == 3
        self._prepared_density_bounds = None if density_bounds is None else np.asarray(
            density_bounds, dtype=np.float32
        ).reshape(3, 2)
        self._absolute_density_bounds: Optional[np.ndarray] = None
        raw_shape = tuple(int(value) for value in scan.get("shape", ()))
        if len(raw_shape) == 3 and raw_shape[2] >= 3:
            raw_shape = (*raw_shape[:2], 3)
        if preview_sources is not None:
            if source is not None:
                raise ValueError("source and preview_sources cannot both be set")
            # Preview sources are an earlier session's `sources`, so they are
            # already at Nikon Scan's exposures. `source` is the stored scan.
            def checked_rgb(quality, value):
                prepared = np.asarray(value)[..., :3]
                if prepared.dtype != np.uint16 or prepared.ndim != 3 or prepared.shape[2] != 3:
                    raise TypeError(f"the {quality} source must be an H by W by 3 uint16 image")
                return prepared

            def checked_infrared(quality, value):
                prepared_ir = np.asarray(value)
                if (
                    prepared_ir.dtype != np.uint16
                    or prepared_ir.ndim != 2
                    or prepared_ir.shape != self.sources[quality].shape[:2]
                ):
                    raise TypeError(
                        f"the {quality} infrared source must match the RGB source"
                    )
                return prepared_ir

            if isinstance(preview_sources, LazySources):
                # Saved previews are read when a step first uses them
                self.sources = preview_sources.with_check(checked_rgb)
            else:
                self.sources = {
                    quality: checked_rgb(quality, preview_sources[quality])
                    for quality in ("thumbnail", "editor")
                }
            if isinstance(preview_infrared_sources, LazySources):
                self.infrared_sources = preview_infrared_sources.with_check(checked_infrared)
            elif preview_infrared_sources:
                for quality in ("thumbnail", "editor"):
                    self.infrared_sources[quality] = checked_infrared(
                        quality, preview_infrared_sources[quality]
                    )
            self.full_source_shape = raw_shape or tuple(self.sources["editor"].shape)
        else:
            targets = {
                "thumbnail": thumbnail_size,
                "editor": editor_size,
            }
            eager = targets if preview_qualities is None else {
                name: targets[name] for name in preview_qualities
            }
            if source is None and not eager:
                # Nothing to build now: map the scan only for its size.
                pixels = self._read_full_pixels()
                if pixels.shape[2] == 4:
                    self.infrared_available = True
                self.full_source_shape = (*pixels.shape[:2], 3)
            else:
                if source is None:
                    source = self._read_full_pixels()
                else:
                    source = np.asarray(source)
                if source.dtype != np.uint16 or source.ndim != 3 or source.shape[2] not in (3, 4):
                    raise TypeError("the source must be an H by W by 3 or 4 uint16 image")
                if source.shape[2] == 4:
                    self._full_infrared = source[..., 3]
                    self.infrared_available = True
                self._full_source = self._prepared_rgb(source[..., :3])
                self.full_source_shape = tuple(self._full_source.shape)
            self.sources = _PreviewSources(
                _cap_pyramid(build_pyramid(self._full_source, eager), eager) if eager else {},
                {name: target for name, target in targets.items() if name not in eager},
                lambda target: cap_long_edge(
                    build_pyramid(self.full_source, {"level": target})["level"], target
                ),
            )
            if preview_qualities is None and self._full_infrared is not None:
                self.infrared_sources = _match_infrared_to_rgb(
                    _infrared_pyramid(self._full_infrared, targets),
                    {name: self.sources[name] for name in targets},
                )
        self.frame_context = frame_context or NikonFrameContext.from_capture(self.bundle)
        self.precalibration_builder = PrecalibrationBuilder(self.frame_context)
        self.nikon_renderer = NikonRenderer(self.frame_context)
        context = self.frame_context
        assets = self.precalibration_builder.assets
        # These aliases preserve the public session surface during decomposition.
        self.captured_exposures = context.captured_exposures
        self.native_bits = context.native_bits
        self.native_max = context.native_max
        self.gamma = assets.gamma
        self.builder_profile = context.profile
        self.builder_capture = context.captured_builder_digest
        self.meter_pixels = context.meter_pixels
        self.rect = context.analysis_rect
        self.startup_exposures = context.startup_exposures
        self.meter_exposures = context.meter_exposures
        self.reference = context.reference
        self.span = context.span
        self.master = assets.master
        self.templates = assets.templates
        self.fixed = assets.fixed
        self.cms_supported = context.cms_supported
        # A black and white negative ends in Nikon Scan's Grayscale mix where
        # a colour negative ends in Nikon CMS (user report, 2026-11-17: "these
        # should be monochrome").
        self.monochrome = context.profile.film == MONOCHROME_NEGATIVE
        self.build_cache = self.precalibration_builder.cache
        self.highlight_recovery_cache = NikonBuildCache(capacity=4)
        self._light_variant: Optional[LightVariant] = None
        self._ls5000_builders: Dict[Tuple[int, str], Tuple[PrecalibrationBuilder, PrecalibrationBuilder]] = {}

    @property
    def meter_linear(self) -> np.ndarray:
        """Create the temporary linear meter view only when a caller requests it."""
        return self.meter_pixels.astype(np.float32) / FS16

    def _lock(self) -> threading.RLock:
        lock = getattr(self, "_source_lock", None)
        if lock is None:
            lock = self._source_lock = threading.RLock()
        return lock

    @property
    def full_source(self) -> np.ndarray:
        """Load full scan pixels only when full-detail work needs them."""
        with self._lock():
            source = self._full_source
            if source is None:
                with trace_hooks.span("scan.read-full", transform=self._raw_transform is not None) as traced:
                    source = self._read_full_source()
                    traced["mb"] = round(source.nbytes / 1048576.0, 1)
                self._full_source = source
                self.full_source_shape = tuple(source.shape)
            return source

    @property
    def full_infrared(self) -> Optional[np.ndarray]:
        """Load the packed infrared plane only when dust removal needs it."""
        if not self.infrared_available:
            return None
        with self._lock():
            infrared = self._full_infrared
            if infrared is None:
                pixels = self._read_full_pixels()
                infrared = pixels[..., 3]
                self._full_infrared = infrared
                if self._full_source is None:
                    self._full_source = self._prepared_rgb(pixels[..., :3])
            return infrared

    def _read_full_pixels(self) -> np.ndarray:
        """Map the packed RGB or RGBI image from disk."""
        try:
            source = np.asarray(tifffile.memmap(self._full_source_path, mode="r"))
        except (OSError, ValueError):
            source = np.asarray(tifffile.imread(self._full_source_path))
        if source.dtype != np.uint16 or source.ndim != 3 or source.shape[2] not in (3, 4):
            raise TypeError("the source must be an H by W by 3 or 4 uint16 image")
        return source

    def _read_full_source(self) -> np.ndarray:
        """Map an uncompressed scan from disk and fall back to a normal TIFF read."""
        return self._prepared_rgb(self._read_full_pixels()[..., :3])

    def _prepared_rgb(self, rgb: np.ndarray) -> np.ndarray:
        """Stored scan RGB as the Nikon reconstruction reads it.

        The optional raw transform runs first, on the stored values. The scan is
        then put at Nikon Scan's exposures (the LS-8000 scans each channel at
        its own film base), then the optional source transform runs. Pixels
        mapped from the scan file are read from disk under ``_DISK_READS``.
        """
        if file_backed(rgb):
            with _DISK_READS:
                if self._raw_transform is not None:
                    rgb = np.array(rgb, order="C")
                else:
                    # A scan at Nikon's exposures comes back unchanged and
                    # stays mapped: its pages are read when a step needs them
                    rgb = to_nikon_exposures(rgb, self.bundle.manifest)
            if self._raw_transform is None:
                return rgb if self._source_transform is None else self._source_transform(rgb)
        if self._raw_transform is not None:
            if self._raw_preview is None:
                self._keep_raw_preview(np.asarray(rgb))
            rgb = self._raw_transform(np.asarray(rgb))
        rgb = to_nikon_exposures(rgb, self.bundle.manifest)
        return rgb if self._source_transform is None else self._source_transform(rgb)

    def editor_shape(self) -> Optional[Tuple[int, ...]]:
        """The editor source's shape, without reading its pixels."""
        sources = getattr(self, "sources", None)
        if isinstance(sources, LazySources):
            return tuple(sources.shape("editor")) if "editor" in sources else None
        if isinstance(sources, Mapping) and "editor" in sources:
            return tuple(np.asarray(sources["editor"]).shape)
        return None

    def _keep_raw_preview(self, rgb: np.ndarray) -> None:
        """Keep the stored scan, in memory now, at the editor size. The Raw
        negative view then needs no second read of the scan file (user
        report, 2026-11-23: 40-48 s on the Windows server)."""
        shape = self.editor_shape()
        if shape is None or rgb.ndim != 3:
            return
        self._raw_preview = native_codecs.resize_area(
            np.ascontiguousarray(rgb[..., :3]), (int(shape[1]), int(shape[0]))
        )

    def raw_preview(self) -> Optional[np.ndarray]:
        """The stored scan at the editor size, when a full read kept it."""
        preview = self._raw_preview
        shape = self.editor_shape()
        if preview is None or shape is None or tuple(preview.shape[:2]) != tuple(shape[:2]):
            return None
        return preview

    @full_source.setter
    def full_source(self, source: np.ndarray) -> None:
        with self._lock():
            self._full_source = source
            self.full_source_shape = tuple(source.shape)

    def release_full_source(self, *, transformed: bool = False) -> None:
        """Release full scan pixels after reusable preview sources exist.

        A session with a raw transform keeps them unless ``transformed``:
        its previews are saved, so the next full-detail step reads and
        corrects the scan again (2026-11-21).
        """
        if self._raw_transform is not None and not transformed:
            return
        with self._lock():
            self._full_source = None
            self._full_infrared = None

    def _preview_infrared(self, quality: str) -> np.ndarray:
        infrared = self.infrared_sources.get(quality)
        if infrared is not None:
            return infrared
        full = self.full_infrared
        if full is None:
            raise ValueError("this packed TIFF has no infrared channel")
        targets = {
            name: max(self.sources[name].shape[:2])
            for name in ("thumbnail", "editor")
        }
        self.infrared_sources = _match_infrared_to_rgb(
            _infrared_pyramid(full, targets),
            {name: self.sources[name] for name in ("thumbnail", "editor")},
        )
        return self.infrared_sources[quality]

    def source_for(
        self,
        settings: EditSettings,
        quality: str,
        max_pixels: Optional[int] = None,
    ) -> np.ndarray:
        """Return raw RGB or a dust-cleaned source for one render size."""
        source = self.full_source if quality == "full" else self.sources[quality]
        if quality != "full" and max_pixels is not None:
            source = cap_long_edge(source, max_pixels)
        if settings.infrared_dust != "off":
            if not self.infrared_available:
                raise ValueError("this packed TIFF has no infrared channel")
            key = (quality, source.shape[:2], settings.infrared_dust)
            cleaned = None
            if quality != "full":
                with self._lock():
                    cached = self._cleaned_sources.get(key)
                if cached is not None:
                    cleaned = cached[0]
            if cleaned is None:
                infrared = self.full_infrared if quality == "full" else self._preview_infrared(quality)
                if infrared.shape[:2] != source.shape[:2]:
                    infrared = native_codecs.resize_area(
                        infrared, (source.shape[1], source.shape[0])
                    )
                scale = max(source.shape[:2]) / max(1, max(self.full_source_shape[:2]))
                dpi = max(1, int(round(self.scan_dpi * scale)))
                result = self._dust_cleaner(
                    source,
                    infrared,
                    self.scanner_model,
                    dpi,
                    settings.infrared_dust,
                )
                if quality != "full":
                    with self._lock():
                        self._cleaned_sources[key] = result
                cleaned = result[0]
            source = cleaned
        if settings.optical_dust_detect or settings.dust_strokes:
            return self._optical_source(source, settings, quality)
        return source

    def _optical_single_flight(self, cache: dict, key: object, compute):
        """Run ``compute()`` once per key even when multiple worker threads request it."""
        cond = getattr(self, "_optical_cond", None)
        inflight = getattr(self, "_optical_inflight", None)
        if cond is None or inflight is None:
            with self._lock():
                cached = cache.get(key)
            if cached is not None:
                return cached
            value = compute()
            with self._lock():
                cache[key] = value
            return value
        with cond:
            while True:
                with self._lock():
                    cached = cache.get(key)
                if cached is not None:
                    return cached
                if key not in inflight:
                    inflight.add(key)
                    break
                cond.wait()
        try:
            value = compute()
        finally:
            with cond:
                inflight.discard(key)
                cond.notify_all()
        with self._lock():
            cache[key] = value
        return value

    def _has_readable_full_source(self) -> bool:
        """Whether full-resolution raw pixels exist in memory or on disk."""
        if self._full_source is not None:
            return True
        path = getattr(self, "_full_source_path", None)
        return bool(path) and os.path.exists(path)

    def _read_full_exposure_tile(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Return exposure-scaled uint16 RGB pixels for full-frame region ``[y0:y1, x0:x1]``."""
        with self._lock():
            if self._full_source is not None:
                return np.ascontiguousarray(self._full_source[y0:y1, x0:x1, :3])
            if (
                self._raw_transform is None
                and self._source_transform is None
                and self._has_readable_full_source()
            ):
                from .tile_reader import read_tiff_tile

                with _DISK_READS:
                    raw_tile, _, _ = read_tiff_tile(self._full_source_path, y0, y1, x0, x1)
                    return np.ascontiguousarray(to_nikon_exposures(raw_tile, self.bundle.manifest)[..., :3])
        return np.ascontiguousarray(self.full_source[y0:y1, x0:x1, :3])

    def set_roll_dmax(self, dmax: Optional[np.ndarray]) -> None:
        """Set the roll's exposure-normalized Dmax density for optical dust detection."""
        with self._lock():
            self._roll_dmax = None if dmax is None else np.asarray(dmax, dtype=np.float64).reshape(3)

    def optical_dmax_ceiling(self) -> Optional[float]:
        """Return this frame's mean optical density Dmax ceiling, or None if unavailable."""
        conv = getattr(self, "roll_conversion", None)
        dmax_norm = getattr(conv, "dmax", None) if conv is not None else None
        if dmax_norm is None:
            dmax_norm = getattr(self, "_roll_dmax", None)
        if dmax_norm is None:
            return None
        try:
            scan_exp = self.bundle.manifest["scan"]["exposures"]
            exposures = [float(scan_exp[name]) for name in ("red", "green", "blue")]
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        return roll_negative.frame_dmax_density(dmax_norm, exposures)

    def _dmax_cache_key(self) -> Optional[float]:
        ceiling = self.optical_dmax_ceiling()
        return round(ceiling, 4) if ceiling is not None else None

    def has_cached_full_optical_mask(self, model: str = "ml") -> bool:
        """Whether the whole-frame auto-detect optical dust mask is already cached."""
        from nkcolor.nikon import optical_heal

        selected_model = optical_heal.normalize_optical_dust_model(model)
        dmax_key = self._dmax_cache_key()
        if self._full_source is not None:
            full_shape = tuple(self._full_source.shape[:2])
            key = ("auto_detect", "full", selected_model, full_shape, dmax_key)
        elif self.full_source_shape is not None:
            full_shape = tuple(int(v) for v in self.full_source_shape[:2])
            key = ("auto_detect", "full", selected_model, full_shape, dmax_key)
        else:
            key = ("auto_detect", "editor", selected_model, self.sources["editor"].shape[:2], dmax_key)
        with self._lock():
            return key in self._optical_masks

    def full_optical_mask(self, model: str = "ml") -> np.ndarray:
        """Whole-frame optical auto-detect dust mask at full scan resolution."""
        from nkcolor.nikon import optical_heal

        selected_model = optical_heal.normalize_optical_dust_model(model)
        dmax_ceiling = self.optical_dmax_ceiling()
        dmax_key = round(dmax_ceiling, 4) if dmax_ceiling is not None else None
        if self._full_source is not None:
            full_shape = tuple(self._full_source.shape[:2])
        elif self.full_source_shape is not None:
            full_shape = tuple(int(v) for v in self.full_source_shape[:2])
        else:
            return self.optical_mask(self.sources["editor"], "editor", model=selected_model)

        key = ("auto_detect", "full", selected_model, full_shape, dmax_key)

        def _compute() -> np.ndarray:
            if self._full_source is not None:
                source = self._full_source
            elif self._has_readable_full_source():
                source = self._read_full_source()
            else:
                return self.optical_mask(
                    self.sources["editor"], "editor", model=selected_model
                )
            return optical_heal.detect_mask(
                np.ascontiguousarray(source[..., :3]),
                model=selected_model,
                dmax_ceiling=dmax_ceiling,
            )

        return self._optical_single_flight(self._optical_masks, key, _compute)

    def full_optical_polarity_masks(
        self, settings: EditSettings
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Whole-frame ``(light_mask, dark_mask)`` at full scan resolution.

        Matches Frame Dusting Mode by running edge-snapping refinement on
        exposure-scaled full-resolution pixels (reading only merged stroke ROIs
        from disk when ``full_source`` is not held in memory).
        """
        import hashlib

        from nkcolor.nikon import optical_heal

        if self._full_source is not None:
            full_shape = tuple(self._full_source.shape[:2])
        elif self._has_readable_full_source() and self.full_source_shape is not None:
            full_shape = tuple(int(v) for v in self.full_source_shape[:2])
        else:
            return self.optical_polarity_masks(self.sources["editor"], settings, "editor")

        strokes = settings.dust_strokes
        strokes_hash = hashlib.sha1(repr(strokes).encode()).hexdigest()
        dmax_key = self._dmax_cache_key() if settings.optical_dust_detect else None
        cache_key = (
            "polarity",
            "full",
            settings.optical_dust_detect,
            settings.optical_dust_model,
            dmax_key,
            strokes_hash,
            full_shape,
        )

        def _compute() -> Tuple[np.ndarray, np.ndarray]:
            detected = (
                self.full_optical_mask(model=settings.optical_dust_model)
                if settings.optical_dust_detect
                else np.zeros(full_shape, dtype=bool)
            )
            if self._full_source is not None:
                return optical_heal.combine_polarity_masks(
                    self._full_source, detected, strokes
                )
            if (
                self._raw_transform is None
                and self._source_transform is None
                and self._has_readable_full_source()
            ):
                from .tile_reader import TiffTileReader

                with _DISK_READS, TiffTileReader(self._full_source_path) as reader:
                    def _read_batch(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
                        raw_tile, _, _ = reader.read(y0, y1, x0, x1)
                        return np.ascontiguousarray(
                            to_nikon_exposures(raw_tile, self.bundle.manifest)[..., :3]
                        )

                    return optical_heal.combine_polarity_masks_tiled(
                        full_shape, _read_batch, detected, strokes
                    )
            return optical_heal.combine_polarity_masks_tiled(
                full_shape, self._read_full_exposure_tile, detected, strokes
            )

        result = self._optical_single_flight(self._optical_masks, cache_key, _compute)
        with self._lock():
            for stale_key in [
                k for k in self._optical_masks
                if k != cache_key and k[0] == "polarity" and k[1] == "full"
            ]:
                self._optical_masks.pop(stale_key, None)
        return result

    def optical_mask(
        self, source: np.ndarray, quality: str, model: str = "ml"
    ) -> np.ndarray:
        """The detected dust mask of ``source`` (no strokes), cached in memory.

        Keyed by ``(quality, model, shape)`` rather than array identity so
        toggling ``Auto-detect dust (optical)`` off and back on never recomputes
        the mask.
        """
        from nkcolor.nikon import optical_heal

        selected_model = optical_heal.normalize_optical_dust_model(model)
        dmax_ceiling = self.optical_dmax_ceiling()
        dmax_key = round(dmax_ceiling, 4) if dmax_ceiling is not None else None
        key = ("auto_detect", quality, selected_model, source.shape[:2], dmax_key)
        return self._optical_single_flight(
            self._optical_masks,
            key,
            lambda: optical_heal.detect_mask(
                np.ascontiguousarray(source[..., :3]),
                model=selected_model,
                dmax_ceiling=dmax_ceiling,
            ),
        )

    def optical_polarity_masks(
        self, source: np.ndarray, settings: EditSettings, quality: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Cached ``(light_mask, dark_mask)`` matching full-resolution optical masking."""
        import hashlib

        from nkcolor.nikon import optical_heal

        strokes = settings.dust_strokes
        strokes_hash = hashlib.sha1(repr(strokes).encode()).hexdigest()
        shape = source.shape[:2]
        dmax_key = self._dmax_cache_key() if settings.optical_dust_detect else None
        cache_key = (
            "polarity",
            quality,
            settings.infrared_dust,
            settings.optical_dust_detect,
            settings.optical_dust_model,
            dmax_key,
            strokes_hash,
            shape,
        )
        with self._lock():
            cached = self._optical_masks.get(cache_key)
        if cached is not None:
            return cached

        if settings.infrared_dust == "off" and self._has_readable_full_source():
            full_light, full_dark = self.full_optical_polarity_masks(settings)
            if full_light.shape[:2] == shape:
                light_mask, dark_mask = full_light, full_dark
            else:
                light_mask = optical_heal.downsample_mask(full_light, shape)
                dark_mask = optical_heal.downsample_mask(full_dark, shape)
        else:
            detected = (
                self.optical_mask(source, quality, model=settings.optical_dust_model)
                if settings.optical_dust_detect
                else np.zeros(shape, dtype=bool)
            )
            light_mask, dark_mask = optical_heal.combine_polarity_masks(source, detected, strokes)

        result = (light_mask, dark_mask)
        with self._lock():
            if quality == "full":
                for stale_key in [
                    k for k in self._optical_masks if k[0] == "polarity" and k[1] == "full"
                ]:
                    self._optical_masks.pop(stale_key, None)
            self._optical_masks[cache_key] = result
        return result

    def _heal_preview_from_full(
        self,
        preview: np.ndarray,
        full_mask: np.ndarray,
        native: object,
    ) -> np.ndarray:
        """Heal ``full_mask`` at full resolution in merged ROIs and project into ``preview``."""
        from nkcolor.nikon import optical_heal

        full_shape = tuple(int(v) for v in full_mask.shape[:2])
        if self._full_source is not None:
            return optical_heal.heal_preview_tiled(
                preview,
                full_shape,
                lambda y0, y1, x0, x1: np.ascontiguousarray(
                    self._full_source[y0:y1, x0:x1, :3]
                ),
                full_mask,
                native=native,
            )
        if (
            self._raw_transform is None
            and self._source_transform is None
            and self._has_readable_full_source()
        ):
            from .tile_reader import TiffTileReader

            with _DISK_READS, TiffTileReader(self._full_source_path) as reader:
                def _read_batch(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
                    raw_tile, _, _ = reader.read(y0, y1, x0, x1)
                    return np.ascontiguousarray(
                        to_nikon_exposures(raw_tile, self.bundle.manifest)[..., :3]
                    )

                return optical_heal.heal_preview_tiled(
                    preview, full_shape, _read_batch, full_mask, native=native
                )
        return optical_heal.heal_preview_tiled(
            preview, full_shape, self._read_full_exposure_tile, full_mask, native=native
        )

    def _optical_source(
        self, source: np.ndarray, settings: EditSettings, quality: str
    ) -> np.ndarray:
        """The optical-healed source: optional auto-detected dust plus painted strokes."""
        import hashlib

        from nkcolor.nikon import optical_heal

        strokes = settings.dust_strokes
        strokes_hash = hashlib.sha1(repr(strokes).encode()).hexdigest()
        shape = source.shape[:2]
        dmax_key = self._dmax_cache_key() if settings.optical_dust_detect else None
        key = (
            "healed",
            quality,
            settings.infrared_dust,
            settings.optical_dust_detect,
            settings.optical_dust_model,
            dmax_key,
            strokes_hash,
            shape,
        )
        last_key = (
            "last_healed",
            quality,
            settings.infrared_dust,
            settings.optical_dust_detect,
            settings.optical_dust_model,
            dmax_key,
            shape,
        )
        with self._lock():
            cached = self._optical_cleaned.get(key)
            prev_healed_state = self._optical_cleaned.get(last_key)
        if cached is not None:
            return cached

        use_full_tiled = (
            quality != "full"
            and settings.infrared_dust == "off"
            and self._has_readable_full_source()
        )
        if use_full_tiled:
            full_light, full_dark = self.full_optical_polarity_masks(settings)
            mask = full_light | full_dark
            if mask.shape[:2] == shape:
                use_full_tiled = False
        else:
            light_mask, dark_mask = self.optical_polarity_masks(source, settings, quality)
            mask = light_mask | dark_mask

        if not mask.any():
            healed = np.ascontiguousarray(source)
        elif (
            prev_healed_state is not None
            and prev_healed_state[1] is not None
            and prev_healed_state[1].shape == mask.shape
            and len(strokes) == len(prev_healed_state[0]) + 1
            and strokes[:-1] == prev_healed_state[0]
            and not strokes[-1].get("erase")
            and not (prev_healed_state[1] & ~mask).any()
        ):
            # Incremental single-stroke heal: only PatchMatch the newly added pixels!
            _, prev_mask, prev_healed = prev_healed_state
            diff = mask & ~prev_mask
            if not diff.any():
                healed = prev_healed
            else:
                native = get_native_core(optical_heal.STEP)
                if use_full_tiled:
                    boxes = optical_heal._merged_heal_boxes(diff, native=native)
                    touches_prev = any(
                        bool(prev_mask[y0:y1, x0:x1].any()) for y0, y1, x0, x1 in boxes
                    )
                    if touches_prev:
                        healed = self._heal_preview_from_full(source, mask, native)
                    else:
                        healed = self._heal_preview_from_full(prev_healed, diff, native)
                else:
                    healed = optical_heal.heal(np.ascontiguousarray(prev_healed), diff, native)
        else:
            native = get_native_core(optical_heal.STEP)
            if use_full_tiled:
                healed = self._heal_preview_from_full(source, mask, native)
            else:
                healed = optical_heal.heal(np.ascontiguousarray(source), mask, native)
        with self._lock():
            if quality == "full":
                for stale_key in [
                    k for k in self._optical_cleaned if k[0] == "healed" and k[1] == "full"
                ]:
                    self._optical_cleaned.pop(stale_key, None)
                self._optical_cleaned[key] = healed
            else:
                self._optical_cleaned[key] = healed
                self._optical_cleaned[last_key] = (strokes, mask, healed)
        return healed

    @staticmethod
    def _is_identity(settings: EditSettings) -> bool:
        return PrecalibrationSettings.from_value(settings).is_identity

    def set_roll_conversion(self, conversion: Optional[roll_negative.RollConversion]) -> None:
        """Replace the roll film base and process correction, and drop converted state."""
        with self._lock():
            self.roll_conversion = conversion
            self._light_variant = None
            self._ls5000_builders = {}
            self._absolute_density_bounds = None
            # The highlight white point is measured on the converted pixels
            self.highlight_recovery_cache = NikonBuildCache(capacity=4)

    def _film_base_density(self) -> Tuple[np.ndarray, str]:
        """Film base as -log10(linear) in this scan's exposure coordinate.

        The roll base comes first. A channel with no roll value uses this
        frame's own finder reading, and the status says so.
        """
        exposures = np.maximum(
            np.asarray(self.frame_context.captured_exposures, dtype=np.float64), 1.0
        )
        roll_base = None
        conversion = getattr(self, "roll_conversion", None)
        if conversion is not None:
            roll_base = np.asarray(conversion.base, dtype=np.float64)
        if roll_base is not None and np.all(np.isfinite(roll_base)):
            return roll_base - np.log10(exposures), "roll"
        reading = roll_negative.find_film_base_codes(self.sources["editor"])
        frame_base = -np.log10(np.clip(reading.value, 1.0 / FS16, 1.0))
        if not reading.ok and self.frame_context.meter_pixels is not None:
            meter_reading = roll_negative.find_film_base_codes(self.frame_context.meter_pixels)
            if meter_reading.ok or int(meter_reading.counts().sum()) > int(reading.counts().sum()):
                meter_exposures = np.maximum(
                    np.asarray(self.frame_context.meter_exposures, dtype=np.float64), 1.0
                )
                meter_base = -np.log10(np.clip(meter_reading.value, 1.0 / FS16, 1.0))
                frame_base = meter_base - np.log10(exposures / meter_exposures)
                reading = meter_reading
        if roll_base is None:
            status = "frame" if reading.ok else f"frame ({reading.reason})"
            return frame_base, status
        merged = np.where(np.isfinite(roll_base), roll_base - np.log10(exposures), frame_base)
        return merged, f"roll with frame fallback ({reading.reason})"

    def light_variant(self) -> Optional[LightVariant]:
        """Return the converted Nikon state, or None when nothing changes.

        The roll conversion runs on the raw negative before every other
        pre-calibration control: the frame's film process correction (film
        base, slopes and light, ``process_correction``; 2026-11-05, it
        replaced the virtual 85). Film base comes from the roll measurement when it exists,
        otherwise from this frame's uncropped scan. The meter image gets the
        same conversion in its own exposure coordinate, so Nikon builds its
        tables from it.

        A black and white negative gets no conversion: the film base and
        process tables are built on Nikon's colour negative curve set.
        """
        conversion = getattr(self, "roll_conversion", None)
        process = None if conversion is None else conversion.process
        if process is not None and not process.active:
            process = None
        roll_base = None if conversion is None else np.asarray(conversion.base, dtype=np.float64)
        has_roll_base = roll_base is not None and bool(np.any(np.isfinite(roll_base)))
        if process is None and not has_roll_base:
            return None
        if self.frame_context.profile.film != NEGATIVE:
            return None
        if self._light_variant is not None:
            return self._light_variant
        context = self.frame_context
        source_base, base_status = self._film_base_density()
        meter_base = source_base + np.log10(
            np.maximum(np.asarray(context.captured_exposures, dtype=np.float64), 1.0)
            / np.maximum(np.asarray(context.meter_exposures, dtype=np.float64), 1.0)
        )
        source_tables = meter_tables = None
        roll_black = None
        warning = None
        if process is not None:
            assets = self.precalibration_builder.assets
            # The film base in the builder's density scale: start-up exposure
            builder_base = source_base + np.log10(
                np.maximum(np.asarray(context.captured_exposures, dtype=np.float64), 1.0)
                / np.maximum(np.asarray(context.startup_exposures, dtype=np.float64), 1.0)
            )
            warning = process_correction.fit_warning(
                process, assets.master, assets.templates, builder_base
            )
            if warning is not None:
                # The film base is too far from Nikon's grey line: render with
                # Nikon's own inversion and mark the frame (user direction,
                # 2026-11-09: "could not calibrate frame, falling back to
                # Nikon inversion")
                variant = LightVariant(
                    context=context,
                    builder=self.precalibration_builder,
                    renderer=self.nikon_renderer,
                    source_tables=None,
                    meter_tables=None,
                    source_base=source_base,
                    base_status=base_status,
                    warning=warning,
                )
                self._light_variant = variant
                return variant
            source_tables = process_correction.tables(
                process, assets.master, assets.templates, source_base, builder_base
            )
            meter_tables = process_correction.tables(
                process, assets.master, assets.templates, meter_base, builder_base
            )
            if process.anchor_black:
                # Every frame shares the roll film base, on Nikon's grey line, as its black
                roll_black = process_correction.black_point(
                    process, assets.master, assets.templates, builder_base
                )
        meter = context.meter_pixels if meter_tables is None else light_conversion.apply_lut(
            context.meter_pixels, meter_tables
        )
        linear = meter.astype(np.float32) / FS16
        reference = density_reference(linear, context.analysis_rect)
        if base_status.startswith("roll") or base_status == "frame":
            # Anchor the density axis to the measured film base (roll base, or
            # this frame's unclipped base) instead of scene pixels, after every
            # conversion above. When roll_black is enabled, start at the
            # computed black point so it never clips.
            move = (
                _film_base_move(source_base, source_tables, meter_base, meter_tables)
                if roll_black is None
                else np.asarray(roll_black, dtype=np.float64) - builder_base
            )
            reference = (meter_base + move).astype(np.float32)
        key_parts = (context.key, "converted")
        if conversion is not None:
            key_parts += ("roll", conversion.fingerprint())
        converted = replace(
            context,
            key=key_parts,
            meter_pixels=meter,
            reference=reference,
            span=density_span(linear, context.analysis_rect, reference),
            captured_builder_digest=None,
            captured_tables=None,
            captured_final_exposures=None,
            roll_black=roll_black,
            # Nikon's per-frame colour balance runs after the pre-calibration
            # curves too. They make a sunlit grey neutral on the
            # negative; past that, Nikon takes over, and the Edit toggle can
            # turn it off (user direction, 2026-11-02).
            frame_balance=True,
        )
        variant = LightVariant(
            context=converted,
            builder=PrecalibrationBuilder(converted),
            renderer=NikonRenderer(converted),
            source_tables=source_tables,
            meter_tables=meter_tables,
            source_base=source_base,
            base_status=base_status,
            warning=warning,
        )
        self._light_variant = variant
        return variant

    def conversion_warning(self) -> Optional[str]:
        """The roll conversion's frame warning, or None (``LightVariant``)."""
        variant = self.light_variant()
        return None if variant is None else variant.warning

    def converted_builder_base(self) -> np.ndarray:
        """The film base after the roll conversion, in the builder's density scale.

        Where the density axis starts (``density_view``), moved to the
        start-up exposure. Auto neutralize measures its grey scale above it.
        """
        source_base, _status = self._film_base_density()
        variant = self.light_variant()
        context = self.frame_context
        meter_base = source_base + np.log10(
            np.maximum(np.asarray(context.captured_exposures, dtype=np.float64), 1.0)
            / np.maximum(np.asarray(context.meter_exposures, dtype=np.float64), 1.0)
        )
        if variant is not None and variant.context.roll_black is not None:
            return np.asarray(variant.context.roll_black, dtype=np.float64)
        move = (
            np.zeros(3) if variant is None
            else _film_base_move(source_base, variant.source_tables, meter_base, variant.meter_tables)
        )
        return np.asarray(source_base, dtype=np.float64) + move + np.log10(
            np.maximum(np.asarray(context.captured_exposures, dtype=np.float64), 1.0)
            / np.maximum(np.asarray(context.startup_exposures, dtype=np.float64), 1.0)
        )

    def builder_film_base(self) -> np.ndarray:
        """The film base in the builder's density scale (start-up exposure)."""
        source_base, _status = self._film_base_density()
        context = self.frame_context
        return source_base + np.log10(
            np.maximum(np.asarray(context.captured_exposures, dtype=np.float64), 1.0)
            / np.maximum(np.asarray(context.startup_exposures, dtype=np.float64), 1.0)
        )

    def light_source(self, source: np.ndarray, settings: EditSettings) -> np.ndarray:
        """Apply the light conversion to raw 16-bit scan pixels."""
        variant = self.light_variant()
        if variant is None or variant.source_tables is None:
            return source
        return light_conversion.apply_lut(source, variant.source_tables)

    def renderer_for(self, settings: EditSettings) -> NikonRenderer:
        variant = self.light_variant()
        return self.nikon_renderer if variant is None else variant.renderer

    def precalibration_model(self, settings: EditSettings):
        """Build Nikon's tables for these settings, including the light state."""
        variant = self.light_variant()
        builder_ = self.precalibration_builder if variant is None else variant.builder
        return self._ls5000_black_builder(builder_, settings).build(settings)

    @property
    def ls5000_black_applies(self) -> bool:
        """Whether the LS-5000 black setting changes this frame (LS-8000 only)."""
        return ls5000_black.applies(self.frame_context.profile)

    def _ls5000_black_builder(
        self, base: PrecalibrationBuilder, settings: EditSettings
    ) -> PrecalibrationBuilder:
        """``base``, or a builder with the LS-5000 black rules when they apply.

        The feature builder is made once for each base builder and mode. Off,
        or on a scanner other than the LS-8000, ``base`` builds Nikon's tables.
        """
        mode = ls5000_black.active_mode(
            base.context.profile, getattr(settings, "ls5000_black", ls5000_black.OFF)
        )
        if mode == ls5000_black.OFF:
            return base
        with self._lock():
            builders = getattr(self, "_ls5000_builders", None)
            if builders is None:
                builders = self._ls5000_builders = {}
            key = (id(base), mode)
            cached = builders.get(key)
            if cached is None or cached[0] is not base:
                cached = (base, ls5000_black.precalibration_builder(base.context, mode))
                builders[key] = cached
            return cached[1]

    def analysis_rectangle(self, settings: EditSettings) -> Tuple[int, int, int, int]:
        """Return the selected meter rectangle in Nikon's inclusive coordinates."""
        context = getattr(self, "frame_context", None)
        if context is not None:
            return context.analysis_rectangle(settings.analysis_rect)
        if settings.analysis_rect is None:
            return self.rect
        height, width = self.meter_pixels.shape[:2]
        left, top, right, bottom = settings.analysis_rect
        column0 = min(width - 1, max(0, int(np.floor(left * width))))
        row0 = min(height - 1, max(0, int(np.floor(top * height))))
        column1 = min(width - 1, max(column0, int(np.ceil(right * width)) - 1))
        row1 = min(height - 1, max(row0, int(np.ceil(bottom * height)) - 1))
        return row0, column0, row1, column1

    def default_analysis_rectangle(self) -> Tuple[float, float, float, float]:
        """Return Nikon's captured meter rectangle as normalized image bounds."""
        context = getattr(self, "frame_context", None)
        if context is not None:
            return context.default_analysis_rectangle()
        height, width = self.meter_pixels.shape[:2]
        row0, column0, row1, column1 = self.rect
        return (
            column0 / width,
            row0 / height,
            (column1 + 1) / width,
            (row1 + 1) / height,
        )

    def _apply_nikon_tables(self, codes: np.ndarray, tables: np.ndarray) -> np.ndarray:
        """Apply the completed Nikon tables and gamma to corrected scan codes."""
        device16_tables = np.rint(
            tables.astype(np.float32) * (FS16 / self.native_max)
        ).astype(np.uint16)
        rendered_tables = self.gamma[device16_tables]
        native = get_native_core("nikon_tables")
        if native is not None:
            return native.optimized_rgb16_lut(codes, rendered_tables)
        return apply_rgb_tables_python(codes, rendered_tables)

    def _correct(
        self,
        linear: np.ndarray,
        settings: EditSettings,
        reference: np.ndarray,
        bits: int,
        exposure: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        variant = self.light_variant()
        rolloff = None
        if settings.shadow_rolloff and exposure is not None:
            # The codes are taken at ``exposure``; the meter gets the same
            # step in ``PrecalibrationBuilder.build``
            assets = self.precalibration_builder.assets
            rolloff = ShadowRolloff.for_frame(
                assets.master, assets.templates, reference, exposure,
                self.frame_context.startup_exposures,
            )
        return correct_linear(
            linear,
            PrecalibrationSettings.from_value(settings),
            reference,
            self.span if variant is None else variant.context.span,
            bits,
            mixer=_mix_density_channels,
            rolloff=rolloff,
        )

    def _build(self, settings: EditSettings):
        return self.precalibration_model(settings)

    def browser_render_model(
        self, settings: EditSettings, recovery_bounds=None, *, compute_headroom: bool = True
    ) -> BrowserRenderModel:
        """The frame's model for a browser render (``BrowserRenderModel``).

        ``recovery_bounds`` is the raw-image box the highlight white point is
        measured in, as for a preview render; it must be given when highlight
        recovery is on and ``compute_headroom`` is true.
        """
        model = self._build(settings)
        variant = self.light_variant()
        renderer = self.renderer_for(settings)
        extended = None
        output_lut = None
        headroom = 1.0
        if settings.highlight_recovery:
            if compute_headroom and recovery_bounds is None:
                raise ValueError("a browser render with highlight recovery needs its bounds")
            extended = renderer.extended_tables(model)
            output_lut = renderer.recovery_output_lut()
            if compute_headroom:
                headroom = self._cached_highlight_headroom(
                    settings,
                    model.selected_exposures,
                    model.final_reference,
                    extended,
                    recovery_bounds,
                )
        return BrowserRenderModel(
            model=model,
            span=np.asarray(renderer.context.span),
            source_tables=None if variant is None else variant.source_tables,
            rolloff=model.rolloff if settings.shadow_rolloff else None,
            extended=extended,
            headroom=float(headroom),
            output_lut=output_lut,
        )

    def _extended_gamma_tables(self, model, settings: Optional[EditSettings] = None) -> np.ndarray:
        """Return the optional recovery tables from the active Nikon renderer."""
        renderer = self.nikon_renderer if settings is None else self.renderer_for(settings)
        return renderer.extended_tables(model)

    def _corrected_codes(
        self,
        source: np.ndarray,
        settings: EditSettings,
        selected: np.ndarray,
        final_reference: np.ndarray,
    ) -> np.ndarray:
        source_scale = np.float32(self.native_max / FS16)
        exposure_ratio = np.asarray(
            selected / self.captured_exposures, dtype=np.float32
        ).reshape(3)
        source = self.light_source(source, settings)
        native_core = get_native_core("scan_codes")
        if native_core is not None and self._is_identity(settings):
            return native_core.scale_scan_codes(
                source, source_scale, exposure_ratio, self.native_max
            )
        precalibration = native_precalibration()
        if precalibration is not None:
            variant = self.light_variant() if hasattr(self, "_light_variant") else None
            rolloff = None
            if settings.shadow_rolloff:
                assets = self.precalibration_builder.assets
                rolloff = ShadowRolloff.for_frame(
                    assets.master,
                    assets.templates,
                    final_reference,
                    selected,
                    self.frame_context.startup_exposures,
                )
            span = self.span if variant is None else variant.context.span
            correction = precalibration.correction_arguments(
                PrecalibrationSettings.from_value(settings),
                final_reference,
                span,
                self.native_bits,
                rolloff,
            )
            if correction is not None:
                return precalibration.corrected_codes(
                    source, correction, source_scale, exposure_ratio, self.native_max
                )
        native = source.astype(np.float32) * source_scale
        native *= exposure_ratio.reshape(1, 1, 3)
        codes = np.clip(np.floor(native), 0, self.native_max).astype(np.uint16)
        if self._is_identity(settings):
            # No pre-calibration curves or matrix: no pre-calibration code runs
            return codes
        corrected = self._correct(
            codes.astype(np.float32) / self.native_max,
            settings,
            final_reference,
            self.native_bits,
            selected,
        )
        return np.rint(corrected * self.native_max).astype(np.uint16)

    def _highlight_headroom(
        self,
        settings: EditSettings,
        selected: np.ndarray,
        final_reference: np.ndarray,
        extended_tables: np.ndarray,
        bounds=None,
        source: Optional[np.ndarray] = None,
    ) -> float:
        if source is None:
            source = self._headroom_samples(settings, bounds)
        else:
            source = source[_headroom_window(source.shape, bounds)]
        samples = []
        for row in range(0, source.shape[0], 128):
            corrected_codes = self._corrected_codes(
                source[row : row + 128], settings, selected, final_reference
            )
            samples.append(custom_recovery.code_samples(corrected_codes, extended_tables))
        return custom_recovery.headroom_from_samples(np.concatenate(samples))

    def _headroom_samples(self, settings: EditSettings, bounds) -> np.ndarray:
        """The full scan pixels that the highlight headroom reads.

        The headroom reads one grid of about ``HEADROOM_PIXELS`` full scan
        pixels over the whole frame (``headroom_grid``); a crop takes its
        part. The grid is read once per session, or comes with the prepared
        previews. Until 2026-11-18 each render read its own sample from the
        mapped scan file: on the Windows server the thumbnails queued on the
        disk lock and page-faulted through the 360 MB scans, 30-40 s each
        (trace of the Gold 200 Lakehouse roll).
        """
        if settings.has_dust_removal or self._source_transform is not None:
            source = self.source_for(settings, "full")
            return source[_headroom_window(source.shape, bounds)]
        grid = self.headroom_grid()
        return np.ascontiguousarray(grid[_grid_window(self.full_source_shape, bounds)])

    def headroom_grid(self) -> np.ndarray:
        """The highlight headroom's grid of full scan pixels, at Nikon's
        exposures and after the raw transform: every ``_headroom_step``-th
        row and column of the full scan.

        From the full scan when it is in memory or a raw transform needs it;
        otherwise only the grid's rows are read from the scan file, in file
        order.
        """
        grid = self._headroom_grid
        if grid is not None:
            return grid
        with trace_hooks.span("headroom.grid") as traced:
            step = _headroom_step(self.full_source_shape)
            if self._full_source is not None or self._raw_transform is not None:
                traced["from"] = "full scan"
                grid = np.ascontiguousarray(self.full_source[::step, ::step])
            else:
                traced["from"] = "scan file rows"
                pixels = self._read_full_pixels()[..., :3]
                if file_backed(pixels):
                    with _DISK_READS:
                        rows = np.array(pixels[::step], order="C")
                else:
                    rows = pixels[::step]
                grid = to_nikon_exposures(np.ascontiguousarray(rows[:, ::step]), self.bundle.manifest)
            traced["step"] = step
            traced["pixels"] = int(grid.shape[0] * grid.shape[1])
        self._headroom_grid = grid
        return grid

    def _cached_highlight_headroom(
        self,
        settings: EditSettings,
        selected: np.ndarray,
        final_reference: np.ndarray,
        extended_tables: np.ndarray,
        bounds,
        source: Optional[np.ndarray] = None,
    ) -> float:
        normalized_bounds = None if bounds is None else tuple(float(value) for value in bounds)
        key = (
            precalibration_key(
                settings.curves,
                settings.matrix,
                settings.density_bounds,
                settings.analysis_rect,
                settings.inversion_balance,
                settings.shadow_rolloff,
            ),
            settings.infrared_dust,
            normalized_bounds,
        )
        if settings.ls5000_black != ls5000_black.OFF:
            # Only an active setting extends the key, so older keys stay the same.
            key += (settings.ls5000_black,)
        value, _cached = self.highlight_recovery_cache.get_or_build(
            key,
            lambda: self._highlight_headroom(
                settings,
                selected,
                final_reference,
                extended_tables,
                bounds,
                source,
            ),
        )
        return float(value)

    @property
    def full_pixels_retained(self) -> bool:
        """Whether the full-resolution scan array is currently kept in memory."""
        return self._full_source is not None

    def build_model(self, settings: EditSettings):
        """Return the cached Nikon frame setup model for ``settings``."""
        return self._build(settings)

    def render_inversion_source(
        self,
        source: np.ndarray,
        settings: EditSettings,
        recovery_bounds=None,
    ):
        """Render one scan array through the Nikon inversion stage."""
        return self._render_inversion(source, settings, recovery_bounds=recovery_bounds)

    def _render_inversion_unclipped(
        self,
        source: np.ndarray,
        settings: EditSettings,
    ):
        """Render inversion into chroma-preserving in-gamut RGB16 plus a
        per-pixel display-space highlight scale (`float32`) when
        ``settings.highlight_recovery`` is True (else ``scale`` is None)."""
        model = self._build(settings)
        parameters, preoutput, tables = model
        renderer = self.renderer_for(settings)
        corrected_codes = renderer.corrected_codes(self.light_source(source, settings), model)
        if settings.highlight_recovery:
            extended = renderer.extended_tables(model)
            output, scale = custom_recovery.recover_unclipped(
                corrected_codes,
                extended,
                model.rendered_tables,
                renderer.recovery_output_lut(),
            )
            return output, scale, parameters, preoutput, tables
        output = renderer.apply_tables(corrected_codes, model)
        return output, None, parameters, preoutput, tables

    def _render_inversion(
        self,
        source: np.ndarray,
        settings: EditSettings,
        recovery_bounds=None,
    ):
        model = self._build(settings)
        parameters, preoutput, tables = model
        selected = model.selected_exposures
        final_reference = model.final_reference
        renderer = self.renderer_for(settings)
        corrected_codes = renderer.corrected_codes(self.light_source(source, settings), model)
        if settings.highlight_recovery:
            extended = renderer.extended_tables(model)
            if recovery_bounds is None:
                headroom = custom_recovery.codes_headroom(corrected_codes, extended)
            else:
                headroom = self._cached_highlight_headroom(
                    settings, selected, final_reference, extended, recovery_bounds
                )
            output = custom_recovery.recover(
                corrected_codes,
                extended,
                headroom,
                model.rendered_tables,
                renderer.recovery_output_lut(),
            )
        else:
            output = renderer.apply_tables(corrected_codes, model)
        return output, parameters, preoutput, tables

    @staticmethod
    def apply_drag_stage(
        image: np.ndarray,
        settings: EditSettings,
    ) -> np.ndarray:
        """Return the DRAG result. Never change `image`.

        Preview caches keep the inversion result and pass it here again for
        each new ROC or GEM value. An in-place change would corrupt that
        cached image and add every later change on top of it.
        """
        return apply_drag(image, settings.enhancement, in_place=False)

    @staticmethod
    def apply_dee_stage(
        image: np.ndarray,
        settings: EditSettings,
    ) -> np.ndarray:
        """Return the DEE result. Never change `image` (see `apply_drag_stage`)."""
        return apply_dee(image, settings.enhancement, in_place=False)

    def cms_on(self, settings: EditSettings) -> bool:
        """Whether Nikon CMS runs for these settings on this capture.

        A capture whose pipeline has no Nikon CMS (black and white negatives,
        the LS-4000) renders with CMS off, as a file without Nikon data does.
        The request for CMS is not an error (user report, 2026-11-17).
        """
        return bool(settings.cms and self.cms_supported)

    def apply_cms_stage(
        self,
        image: np.ndarray,
        settings: EditSettings,
    ) -> np.ndarray:
        """The last Nikon stage: Nikon CMS, or the Grayscale mix of a black
        and white negative. Never change ``image``."""
        if self.cms_on(settings):
            return self.nikon_renderer.apply_cms(image)
        if self.monochrome:
            return gray_rgb(image)
        return image

    def _render_source(
        self,
        source: np.ndarray,
        settings: EditSettings,
        recovery_bounds=None,
    ):
        output, parameters, preoutput, tables = self._render_inversion(
            source, settings, recovery_bounds=recovery_bounds
        )
        enhancement_started = perf_counter()
        output = self.apply_drag_stage(output, settings)
        output = self.apply_dee_stage(output, settings)
        enhancement_ms = (perf_counter() - enhancement_started) * 1000.0
        output = self.apply_cms_stage(output, settings)
        return output, parameters, preoutput, tables, enhancement_ms

    def render_preview_inversion_with_scale(
        self,
        settings: EditSettings,
        quality: str = "editor",
        max_pixels: Optional[int] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, object]]:
        """Render through inversion and stop before enhancement, keeping
        unclipped display-space highlight scale (`float32` or None) so the
        caller can apply one single shoulder after output edits."""
        if quality not in self.sources:
            raise ValueError("unknown preview quality")
        started = perf_counter()
        output, scale, parameters, _preoutput, _tables = self._render_inversion_unclipped(
            self.source_for(settings, quality, max_pixels=max_pixels), settings
        )
        return output, scale, {
            "quality": quality,
            "render_ms": (perf_counter() - started) * 1000.0,
            "shape": list(output.shape),
            "final_exposures": [int(value) for value in parameters.final_exposures],
            "cms": False,
            "enhancement": [],
            "enhancement_ms": 0.0,
        }

    def render_post_cms_with_scale(
        self,
        settings: EditSettings,
        quality: str = "thumbnail",
        max_pixels: Optional[int] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, object]]:
        """Render one preview through Nikon CMS, keeping unclipped display-space
        highlight scale (`float32` or None) for single post-output recovery."""
        if quality not in self.sources:
            raise ValueError("unknown preview quality")
        started = perf_counter()
        output, scale, parameters, _preoutput, tables = self._render_inversion_unclipped(
            self.source_for(settings, quality, max_pixels=max_pixels), settings
        )
        enhancement_started = perf_counter()
        output = self.apply_drag_stage(output, settings)
        output = self.apply_dee_stage(output, settings)
        enhancement_ms = (perf_counter() - enhancement_started) * 1000.0
        output = self.apply_cms_stage(output, settings)
        elapsed = (perf_counter() - started) * 1000.0
        return output, scale, {
            "quality": quality,
            "render_ms": elapsed,
            "shape": list(output.shape),
            "final_exposures": [int(value) for value in parameters.final_exposures],
            "table_words_changed": int(np.count_nonzero(tables)),
            "cms": self.cms_on(settings),
            "enhancement": list(settings.enhancement.active_names()),
            "enhancement_ms": enhancement_ms,
        }

    def render_preview_inversion(
        self,
        settings: EditSettings,
        quality: str = "editor",
        recovery_bounds=None,
        max_pixels: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Render through inversion and stop before digital enhancement."""
        if quality not in self.sources:
            raise ValueError("unknown preview quality")
        started = perf_counter()
        output, parameters, _preoutput, _tables = self._render_inversion(
            self.source_for(settings, quality, max_pixels=max_pixels),
            settings,
            recovery_bounds=recovery_bounds,
        )
        return output, {
            "quality": quality,
            "render_ms": (perf_counter() - started) * 1000.0,
            "shape": list(output.shape),
            "final_exposures": [int(value) for value in parameters.final_exposures],
            "cms": False,
            "enhancement": [],
            "enhancement_ms": 0.0,
        }

    def render_preview_base(
        self,
        settings: EditSettings,
        quality: str = "editor",
        recovery_bounds=None,
        max_pixels: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        if quality not in self.sources:
            raise ValueError("unknown preview quality")
        started = perf_counter()
        output, parameters, _preoutput, _tables, enhancement_ms = self._render_source(
            self.source_for(settings, quality, max_pixels=max_pixels),
            settings,
            recovery_bounds=recovery_bounds,
        )
        return output, {
            "quality": quality,
            "render_ms": (perf_counter() - started) * 1000.0,
            "shape": list(output.shape),
            "final_exposures": [int(value) for value in parameters.final_exposures],
            "cms": self.cms_on(settings),
            "enhancement": list(settings.enhancement.active_names()),
            "enhancement_ms": enhancement_ms,
        }

    def render_post_cms(
        self,
        settings: EditSettings,
        quality: str = "thumbnail",
        recovery_bounds=None,
        max_pixels: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Render one preview through Nikon CMS at 16-bit precision.

        This is the last nkcolor stage. The caller applies its own output
        edits (curves, balance, LCH, grading) to this image.
        """
        if quality not in self.sources:
            raise ValueError("unknown preview quality")
        started = perf_counter()
        output, parameters, _preoutput, tables, enhancement_ms = self._render_source(
            self.source_for(settings, quality, max_pixels=max_pixels),
            settings,
            recovery_bounds=recovery_bounds,
        )
        elapsed = (perf_counter() - started) * 1000.0
        return output, {
            "quality": quality,
            "render_ms": elapsed,
            "shape": list(output.shape),
            "final_exposures": [int(value) for value in parameters.final_exposures],
            "table_words_changed": int(np.count_nonzero(tables)),
            "cms": self.cms_on(settings),
            "enhancement": list(settings.enhancement.active_names()),
            "enhancement_ms": enhancement_ms,
        }

    def render_pixels(self, pixels: np.ndarray, settings: EditSettings) -> np.ndarray:
        """Render chosen preview pixels, one RGB row each, through the inversion.

        ``pixels`` are rows of a preview source (``sources``). Each output row
        is the value that pixel has in a preview render with these settings,
        so a caller that needs a sample of a render renders only the sample
        (roll analysis, 2026-11-03). Settings with a stage that reads
        neighbouring pixels or the whole image (enhancement, dust removal,
        highlight recovery) are refused, and so is CMS.
        """
        if (
            self.cms_on(settings)
            or settings.highlight_recovery
            or settings.has_dust_removal
            or settings.enhancement.active_names()
        ):
            raise ValueError("these settings do not render pixel by pixel")
        rows = np.asarray(pixels)
        if rows.dtype != np.uint16 or rows.ndim != 2 or rows.shape[1] != 3:
            raise TypeError("the pixels must be N by 3 uint16 rows")
        output, *_ = self._render_source(rows.reshape(-1, 1, 3), settings)
        return output.reshape(-1, 3)

    def render(
        self,
        settings: EditSettings,
        quality: str = "thumbnail",
        recovery_bounds=None,
        max_pixels: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Render one 8-bit preview of the post-CMS image."""
        output, metadata = self.render_post_cms(
            settings, quality=quality, recovery_bounds=recovery_bounds, max_pixels=max_pixels
        )
        return rgb16_to_rgb8(output), metadata

    def render_full_inversion(
        self,
        settings: EditSettings,
        tile_rows: int = 512,
        recovery_bounds=None,
        progress=None,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Render the Nikon inversion at full resolution; stop before DRAG.

        This is the first Full detail stage. Its result does not depend on
        ROC, GEM, DEE, CMS or output edits, so a caller can keep it and run
        only the later stages again when one of those settings changes.
        """
        started = perf_counter()
        if progress:
            progress("building Nikon tables", 0.0)
        model = self._build(settings)
        parameters, _preoutput, tables = model
        build_ms = (perf_counter() - started) * 1000.0
        selected = model.selected_exposures
        final_reference = model.final_reference
        renderer = self.renderer_for(settings)
        extended = None
        output_lut = None
        headroom = 1.0
        source_started = perf_counter()
        full_source = self.source_for(settings, "full")
        source_ms = (perf_counter() - source_started) * 1000.0
        recovery_started = perf_counter()
        if settings.highlight_recovery:
            if progress:
                progress("finding highlight white point", 0.0)
            extended = renderer.extended_tables(model)
            output_lut = renderer.recovery_output_lut()
            headroom = self._cached_highlight_headroom(
                settings, selected, final_reference, extended, recovery_bounds, full_source
            )
        recovery_ms = (perf_counter() - recovery_started) * 1000.0
        output = np.empty(full_source.shape, dtype=np.uint16)
        inversion_ms = 0.0
        height = full_source.shape[0]
        rows = list(range(0, height, tile_rows))
        if progress:
            progress("inverting pixels", 0.0)
        for row_index, row in enumerate(rows):
            read_start = row
            read_stop = min(height, row + tile_rows)
            source = self.light_source(full_source[read_start:read_stop], settings)
            stage_started = perf_counter()
            corrected_codes = renderer.corrected_codes(source, model)
            if extended is not None:
                rendered = custom_recovery.recover(
                    corrected_codes,
                    extended,
                    headroom,
                    model.rendered_tables,
                    output_lut,
                )
            else:
                rendered = renderer.apply_tables(corrected_codes, model)
            inversion_ms += (perf_counter() - stage_started) * 1000.0
            output[row:read_stop] = rendered
            if progress and (row_index % 4 == 0 or row_index + 1 == len(rows)):
                progress("inverting pixels", (row_index + 1) / len(rows))
        return output, {
            "quality": "full-16-bit",
            "render_ms": (perf_counter() - started) * 1000.0,
            "shape": list(output.shape),
            "final_exposures": [int(value) for value in parameters.final_exposures],
            "highlight_recovery": settings.highlight_recovery,
            "highlight_headroom": headroom,
            "highlight_white_percentile": HIGHLIGHT_WHITE_PERCENTILE,
            "highlight_block_size": HIGHLIGHT_BLOCK_SIZE,
            "highlight_headroom_limit": MAX_HIGHLIGHT_HEADROOM,
            "timings_ms": {
                "builder": build_ms,
                "source": source_ms,
                "highlight_analysis": recovery_ms,
                "inversion": inversion_ms,
            },
        }

    def apply_full_enhancements(
        self,
        image: np.ndarray,
        settings: EditSettings,
        tile_rows: int = 512,
        progress=None,
        in_place: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Run Digital GEM, ROC and DEE on a full-resolution inversion.

        Without `in_place`, `image` stays unchanged (a kept inversion result);
        the first active processor makes the one working copy.
        """
        output = image
        analysis_ms = 0.0
        enhancement_ms = 0.0
        if settings.enhancement.gem or settings.enhancement.roc:
            if progress:
                progress("analyzing Digital GEM and ROC", 0.0)
            stage_started = perf_counter()
            drag_analysis = analyze_drag(output, settings.enhancement)
            analysis_ms += (perf_counter() - stage_started) * 1000.0
            if progress:
                progress("applying Digital GEM and ROC", 0.0)
            stage_started = perf_counter()
            output = apply_drag(
                output,
                settings.enhancement,
                analysis=drag_analysis,
                tile_rows=tile_rows,
                in_place=in_place or output is not image,
            )
            enhancement_ms += (perf_counter() - stage_started) * 1000.0
        if settings.enhancement.dee.enabled:
            if progress:
                progress("analyzing Digital DEE", 0.0)
            stage_started = perf_counter()
            dee_analysis = analyze_dee(output, settings.enhancement)
            analysis_ms += (perf_counter() - stage_started) * 1000.0
            if progress:
                progress("applying Digital DEE", 0.0)
            stage_started = perf_counter()
            output = apply_dee(
                output,
                settings.enhancement,
                analysis=dee_analysis,
                tile_rows=tile_rows,
                in_place=in_place or output is not image,
            )
            enhancement_ms += (perf_counter() - stage_started) * 1000.0
        return output, {"enhancement_analysis": analysis_ms, "enhancement": enhancement_ms}

    def apply_full_cms(
        self,
        image: np.ndarray,
        settings: EditSettings,
        tile_rows: int = 512,
        progress=None,
        in_place: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, float], int]:
        """Run Nikon CMS on a full-resolution image in parallel row tiles.

        Without `in_place`, `image` stays unchanged and the result is one new
        array. Returns the image, its timing, and the worker count.
        """
        if not self.cms_on(settings):
            if not self.monochrome:
                return image, {"cms": 0.0}, 0
            stage_started = perf_counter()
            if in_place:
                image[...] = native_codecs.gray_from_rgb(image)[..., None]
                output = image
            else:
                output = gray_rgb(image)
            if progress:
                progress("applying Grayscale", 1.0)
            return output, {"cms": (perf_counter() - stage_started) * 1000.0}, 0
        stage_started = perf_counter()
        output = image if in_place else np.empty_like(image)
        rows = list(range(0, image.shape[0], tile_rows))
        default_workers = 2 if os.name == "nt" else 4
        requested_workers = int(os.environ.get("NKCOLOR_CMS_WORKERS", default_workers))
        cms_workers = min(max(1, requested_workers), max(1, os.cpu_count() or 1), len(rows))

        def apply_cms(row: int):
            stop = min(row + tile_rows, image.shape[0])
            return row, stop, self.nikon_renderer.apply_cms(
                image[row:stop], workers=1
            )

        if cms_workers == 1:
            for row_index, row in enumerate(rows):
                start, stop, rendered = apply_cms(row)
                output[start:stop] = rendered
                if progress and (row_index % 2 == 0 or row_index + 1 == len(rows)):
                    progress("applying Nikon CMS", (row_index + 1) / len(rows))
        else:
            with ThreadPoolExecutor(max_workers=cms_workers) as pool:
                for row_index, (start, stop, rendered) in enumerate(pool.map(apply_cms, rows)):
                    output[start:stop] = rendered
                    if progress and (row_index % 2 == 0 or row_index + 1 == len(rows)):
                        progress("applying Nikon CMS", (row_index + 1) / len(rows))
        return output, {"cms": (perf_counter() - stage_started) * 1000.0}, cms_workers

    def render_full_inversion_with_scale(
        self,
        settings: EditSettings,
        tile_rows: int = 512,
        progress=None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, object]]:
        """Render full-resolution inversion keeping unclipped highlight scale
        (`float32` or None) for single post-output highlight recovery."""
        started = perf_counter()
        if progress:
            progress("building Nikon tables", 0.0)
        model = self._build(settings)
        parameters, _preoutput, _tables = model
        build_ms = (perf_counter() - started) * 1000.0
        renderer = self.renderer_for(settings)
        extended = renderer.extended_tables(model) if settings.highlight_recovery else None
        output_lut = renderer.recovery_output_lut() if settings.highlight_recovery else None
        source_started = perf_counter()
        full_source = self.source_for(settings, "full")
        source_ms = (perf_counter() - source_started) * 1000.0
        output = np.empty(full_source.shape, dtype=np.uint16)
        scale_map = (
            np.empty(full_source.shape[:2], dtype=np.float32)
            if settings.highlight_recovery
            else None
        )
        inversion_ms = 0.0
        height = full_source.shape[0]
        rows = list(range(0, height, tile_rows))
        if progress:
            progress("inverting pixels", 0.0)
        for row_index, row in enumerate(rows):
            read_stop = min(height, row + tile_rows)
            source = self.light_source(full_source[row:read_stop], settings)
            stage_started = perf_counter()
            corrected_codes = renderer.corrected_codes(source, model)
            if extended is not None:
                rendered, band_scale = custom_recovery.recover_unclipped(
                    corrected_codes,
                    extended,
                    model.rendered_tables,
                    output_lut,
                )
                scale_map[row:read_stop] = band_scale
            else:
                rendered = renderer.apply_tables(corrected_codes, model)
            inversion_ms += (perf_counter() - stage_started) * 1000.0
            output[row:read_stop] = rendered
            if progress and (row_index % 4 == 0 or row_index + 1 == len(rows)):
                progress("inverting pixels", (row_index + 1) / len(rows))
        return output, scale_map, {
            "quality": "full-16-bit",
            "render_ms": (perf_counter() - started) * 1000.0,
            "shape": list(output.shape),
            "final_exposures": [int(value) for value in parameters.final_exposures],
            "highlight_recovery": settings.highlight_recovery,
            "highlight_white_percentile": HIGHLIGHT_WHITE_PERCENTILE,
            "highlight_block_size": HIGHLIGHT_BLOCK_SIZE,
            "highlight_headroom_limit": MAX_HIGHLIGHT_HEADROOM,
            "timings_ms": {
                "builder": build_ms,
                "source": source_ms,
                "inversion": inversion_ms,
            },
        }

    def render_full_base_with_scale(
        self,
        settings: EditSettings,
        tile_rows: int = 512,
        progress=None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, object]]:
        """Render the Nikon pipeline at full resolution, keeping unclipped
        display-space highlight scale (`float32` or None) for single
        post-output highlight recovery."""
        started = perf_counter()
        output, scale_map, metadata = self.render_full_inversion_with_scale(
            settings, tile_rows=tile_rows, progress=progress
        )
        output, enhancement_timings = self.apply_full_enhancements(
            output, settings, tile_rows=tile_rows, progress=progress, in_place=True
        )
        output, cms_timings, cms_workers = self.apply_full_cms(
            output, settings, tile_rows=tile_rows, progress=progress, in_place=True
        )
        if progress:
            progress("complete", 1.0)
        return output, scale_map, full_base_metadata(
            metadata, settings, enhancement_timings, cms_timings, cms_workers,
            render_ms=(perf_counter() - started) * 1000.0,
        )

    def render_full_base(
        self,
        settings: EditSettings,
        tile_rows: int = 512,
        recovery_bounds=None,
        progress=None,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Render the Nikon pipeline at full resolution and keep 16-bit pixels.

        One full-frame array: each stage after the inversion works in place.
        """
        started = perf_counter()
        output, metadata = self.render_full_inversion(
            settings, tile_rows=tile_rows, recovery_bounds=recovery_bounds, progress=progress
        )
        output, enhancement_timings = self.apply_full_enhancements(
            output, settings, tile_rows=tile_rows, progress=progress, in_place=True
        )
        output, cms_timings, cms_workers = self.apply_full_cms(
            output, settings, tile_rows=tile_rows, progress=progress, in_place=True
        )
        if progress:
            progress("complete", 1.0)
        return output, full_base_metadata(
            metadata, settings, enhancement_timings, cms_timings, cms_workers,
            render_ms=(perf_counter() - started) * 1000.0,
        )

    def density_view(self) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """The pixel tables and the reference of the density axis.

        The axis shows the negative as the pre-calibration controls see it:
        after the roll conversion (process correction), measured
        from the same reference the density curves use.
        """
        variant = self.light_variant()
        exposure = np.log10(
            np.maximum(self.captured_exposures, 1.0)
            / np.maximum(self.meter_exposures, 1.0)
        )
        if variant is None:
            return None, self.reference - exposure
        return variant.source_tables, variant.context.reference - exposure

    def _density_source(self, source: np.ndarray, tables: Optional[np.ndarray]) -> np.ndarray:
        return source if tables is None else light_conversion.apply_lut(source, tables)

    def absolute_density_bounds(self) -> np.ndarray:
        cached = self._absolute_density_bounds
        if cached is not None:
            return cached.copy()
        tables, reference = self.density_view()
        bounds, _reference = shared_relative_density_bounds(
            self._density_source(self.sources["thumbnail"], tables),
            source_max=FS16,
            reference=reference,
        )
        self._absolute_density_bounds = bounds
        return bounds.copy()

    def density_bounds_for_crop(self, crop_bounds) -> np.ndarray:
        tables, reference = self.density_view()
        bounds, _reference = shared_relative_density_bounds(
            self._density_source(crop_normalized(self.sources["thumbnail"], crop_bounds), tables),
            source_max=FS16,
            reference=reference,
        )
        return bounds

    def histograms(
        self, bins: int = 128, density_bounds=None, crop_bounds=None
    ) -> Dict[str, object]:
        bounds = self.absolute_density_bounds() if density_bounds is None else np.asarray(density_bounds, dtype=np.float32).reshape(3, 2)
        tables, reference = self.density_view()
        source = self.sources["thumbnail"]
        if crop_bounds is not None:
            source = crop_normalized(source, crop_bounds)
        source = self._density_source(source, tables)
        payload: Dict[str, object] = {"bounds": bounds.tolist()}
        native = get_native_core("histogram")
        if native is not None:
            # A pixel's density depends only on its code: the native core
            # counts the codes, and the same NumPy steps as below bin the
            # 65536 code densities with those counts as weights (2026-11-12).
            # Same counts, without a float copy and a log of every pixel.
            counts = native.code_counts(source)
            codes = np.repeat(np.arange(65536, dtype=np.uint16).reshape(-1, 1), 3, axis=1)
            density = -np.log10(np.clip(codes.astype(np.float32) / FS16, 1.0 / self.native_max, 1.0))
            density -= reference.reshape(1, 3)
            for channel, name in enumerate(CHANNELS):
                low, high = bounds[channel]
                visible, _ = np.histogram(
                    density[:, channel], bins=bins, range=(float(low), float(high)),
                    weights=counts[channel].astype(np.float64),
                )
                payload[name] = (visible / visible.max() if visible.max() else visible).tolist()
            return payload
        density = -np.log10(np.clip(source.astype(np.float32) / FS16, 1.0 / self.native_max, 1.0))
        density -= reference.reshape(1, 1, 3)
        for channel, name in enumerate(CHANNELS):
            low, high = bounds[channel]
            counts, _ = np.histogram(density[..., channel], bins=bins, range=(float(low), float(high)))
            visible = counts.astype(np.float64)
            payload[name] = (visible / visible.max() if visible.max() else visible).tolist()
        return payload

    def density_at(self, x: float, y: float, density_bounds, radius: int = 0) -> list[float]:
        """Return one editor-preview pixel on the shared density axis.

        The density is read after the frame's roll conversion (its light and
        film process correction), where the pre-calibration curves act.
        ``radius`` > 0 gives the median density of the square of
        ``2 * radius + 1`` pixels around the point, per channel (the grey
        dropper, 2026-11-23: one pixel carries grain).
        """
        source = self.sources["editor"]
        height, width = source.shape[:2]
        column = min(width - 1, max(0, int(float(x) * width)))
        row = min(height - 1, max(0, int(float(y) * height)))
        tables, reference = self.density_view()
        size = max(0, int(radius))
        patch = source[max(0, row - size) : row + size + 1, max(0, column - size) : column + size + 1]
        pixels = self._density_source(np.ascontiguousarray(patch), tables).reshape(-1, patch.shape[-1])[:, :3]
        linear = pixels.astype(np.float32) / FS16
        density = np.median(-np.log10(np.clip(linear, 1.0 / self.native_max, 1.0)), axis=0)
        density -= reference
        bounds = np.asarray(density_bounds, dtype=np.float32).reshape(3, 2)
        return ((density - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])).tolist()

    def builder_view(self, settings: EditSettings, channel: int) -> Dict[str, object]:
        parameters, preoutput, tables = self._build(settings)
        sample = np.linspace(0, FS16, 257).astype(np.int64)
        final_sample = np.linspace(0, self.native_max, 257).astype(np.int64)
        return {
            "channel": CHANNELS[channel],
            "characteristic": np.column_stack(
                (parameters.control_x[channel], parameters.control_y[channel])
            ).tolist(),
            "intermediate": np.column_stack(
                (sample / FS16, preoutput[channel, sample].astype(np.float64) / FS16)
            ).tolist(),
            "final": np.column_stack(
                (
                    final_sample / self.native_max,
                    tables[channel, final_sample].astype(np.float64) / self.native_max,
                )
            ).tolist(),
            "exposure": int(parameters.final_exposures[channel]),
            "values": [float(value) for value in parameters.curve_scalars()[channel]],
            "nikon_balance": self.nikon_balance(settings),
        }

    def nikon_balance(self, settings: EditSettings) -> Dict[str, float]:
        """Nikon's own balance for this frame, in the editor's red and blue scale.

        Positive red or blue makes the image more red or more blue. Red is the
        negative of the builder's red shift; blue is its blue shift.
        """
        control_y = self.precalibration_model(replace(settings, inversion_balance=None)).parameters.control_y
        return {
            "red": float(np.median(control_y[0] - control_y[1])),
            "blue": float(np.median(control_y[2] - control_y[1])),
        }


def _headroom_step(shape) -> int:
    """The highlight headroom grid's row and column step for a full scan."""
    return max(1, int(np.ceil(np.sqrt(int(shape[0]) * int(shape[1]) / float(HEADROOM_PIXELS)))))


def _crop_pixels(shape, bounds) -> Tuple[int, int, int, int]:
    height, width = int(shape[0]), int(shape[1])
    y0, y1, x0, x1 = 0, height, 0, width
    if bounds is not None:
        left, top, right, bottom = (float(value) for value in bounds)
        x0 = max(0, min(width - 1, int(np.floor(left * width))))
        x1 = max(x0 + 1, min(width, int(np.ceil(right * width))))
        y0 = max(0, min(height - 1, int(np.floor(top * height))))
        y1 = max(y0 + 1, min(height, int(np.ceil(bottom * height))))
    return y0, y1, x0, x1


def _headroom_window(shape, bounds) -> Tuple[slice, slice]:
    """The rows and columns of a full scan that the highlight headroom reads:
    the headroom grid's pixels inside the recovery bounds."""
    step = _headroom_step(shape)
    y0, y1, x0, x1 = _crop_pixels(shape, bounds)
    return slice(-(-y0 // step) * step, y1, step), slice(-(-x0 // step) * step, x1, step)


def _grid_window(shape, bounds) -> Tuple[slice, slice]:
    """The same pixels as ``_headroom_window``, as indices into the grid."""
    step = _headroom_step(shape)
    y0, y1, x0, x1 = _crop_pixels(shape, bounds)
    return slice(-(-y0 // step), -(-y1 // step)), slice(-(-x0 // step), -(-x1 // step))


def gray_rgb(image: np.ndarray) -> np.ndarray:
    """Nikon Scan's Grayscale mix, ``(2 R + 5 G + B) >> 3`` (Rust,
    ``codecs/gray.rs``), in all three channels of a new RGB image."""
    gray = native_codecs.gray_from_rgb(image)
    return np.repeat(gray[..., None], 3, axis=2)


def full_base_metadata(
    inversion: Dict[str, object],
    settings: "EditSettings",
    enhancement_timings: Dict[str, float],
    cms_timings: Dict[str, float],
    cms_workers: int,
    render_ms: float,
) -> Dict[str, object]:
    """Combine the Full detail stage records into the base-image metadata."""
    metadata = dict(inversion)
    metadata["render_ms"] = render_ms
    metadata["cms"] = settings.cms and cms_workers > 0
    metadata["enhancement"] = list(settings.enhancement.active_names())
    metadata["timings_ms"] = {
        **dict(inversion.get("timings_ms", {})),
        "enhancement_analysis": enhancement_timings["enhancement_analysis"],
        "enhancement": enhancement_timings["enhancement"],
        "cms": cms_timings["cms"],
    }
    metadata["cms_workers"] = cms_workers
    return metadata
