"""Verified Nikon scanner-family profiles used by reconstruction components."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

from . import builder


ASSETS = Path(__file__).resolve().parents[1] / "assets" / "nikon"
FS14 = 16383
FS16 = 65535
CHANNELS = ("red", "green", "blue")
SUPPORTED_SMALL_FILM_SCANNERS = (
    "LS50",
    "LS5000",
    "COOLSCANVED",
    "SUPERCOOLSCAN5000ED",
)
SUPPORTED_LS8000_SCANNERS = (
    "LS8000",
    "SUPERCOOLSCAN8000ED",
)


@dataclass(frozen=True)
class ScannerPipeline:
    """Files and measured builder behavior for one Nikon scanner family."""

    name: str
    aliases: Tuple[str, ...]
    variant: builder.BuilderVariant
    characteristic_file: str
    characteristic_sha256: str
    fixed_output_file: str
    fixed_output_sha256: str
    cml4_profile: str
    cms_supported: bool
    nikon_negative_meter_supported: bool
    analyzer_reference_shape: Tuple[int, int]
    analyzer_reference_rect: Tuple[int, int, int, int]

    def analyzer_exposure(self, startup, meter):
        if self.variant is builder.LS8000_BUILDER:
            return startup / meter
        return startup

    def analyzer_rectangle(self, shape: Sequence[int]) -> Tuple[int, int, int, int]:
        height, width = (int(shape[0]), int(shape[1]))
        ref_height, ref_width = self.analyzer_reference_shape
        row0, column0, row1, column1 = self.analyzer_reference_rect
        return (
            int(round(row0 * (height - 1) / (ref_height - 1))),
            int(round(column0 * (width - 1) / (ref_width - 1))),
            int(round(row1 * (height - 1) / (ref_height - 1))),
            int(round(column1 * (width - 1) / (ref_width - 1))),
        )


SMALL_SCANNER_PIPELINE = ScannerPipeline(
    name="LS-50/LS-5000",
    aliases=SUPPORTED_SMALL_FILM_SCANNERS,
    variant=builder.SMALL_SCANNER_BUILDER,
    characteristic_file="md3-resource-0x100CE578.bin",
    characteristic_sha256=builder.RESOURCE_SHA256,
    fixed_output_file="nikon-negative-fixed-output-u16le.bin",
    fixed_output_sha256=builder.FIXED_OUTPUT_TABLE_SHA256,
    cml4_profile="ls5000",
    cms_supported=True,
    nikon_negative_meter_supported=True,
    analyzer_reference_shape=(413, 281),
    analyzer_reference_rect=(50, 36, 375, 245),
)
LS8000_PIPELINE = ScannerPipeline(
    name="LS-8000",
    aliases=SUPPORTED_LS8000_SCANNERS,
    variant=builder.LS8000_BUILDER,
    characteristic_file="md3-ls8000-characteristic.bin",
    characteristic_sha256=builder.LS8000_RESOURCE_SHA256,
    fixed_output_file="nikon-ls8000-negative-fixed-output-u16le.bin",
    fixed_output_sha256=builder.LS8000_FIXED_OUTPUT_TABLE_SHA256,
    cml4_profile="ls8000",
    cms_supported=True,
    nikon_negative_meter_supported=True,
    analyzer_reference_shape=(558, 1494),
    analyzer_reference_rect=(56, 91, 501, 1402),
)
SCANNER_PIPELINES = (LS8000_PIPELINE, SMALL_SCANNER_PIPELINE)


def scanner_pipeline(model: object) -> Optional[ScannerPipeline]:
    if model is None:
        return SMALL_SCANNER_PIPELINE
    compact = "".join(character for character in str(model).upper() if character.isalnum())
    return next(
        (
            profile
            for profile in SCANNER_PIPELINES
            if any(alias in compact for alias in profile.aliases)
        ),
        None,
    )


def supports_scanner_model(model: object) -> bool:
    return scanner_pipeline(model) is not None


def supports_cms_model(model: object) -> bool:
    profile = scanner_pipeline(model)
    return bool(profile and profile.cms_supported)


def supports_nikon_negative_meter(model: object) -> bool:
    profile = scanner_pipeline(model)
    return bool(profile and profile.nikon_negative_meter_supported)
