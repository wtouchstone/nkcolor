"""Verified Nikon scanner-family profiles used by reconstruction components."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple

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
SUPPORTED_LS9000_SCANNERS = (
    "LS9000",
    "SUPERCOOLSCAN9000ED",
)
SUPPORTED_LS4000_SCANNERS = (
    "LS4000",
    "LS40",
    "COOLSCANIVED",
    "SUPERCOOLSCAN4000ED",
)
# Nikon Scan's two negative film types: colour (0x20) and black and white
# (0x21). Each meter method names the one nkscan metered with.
NEGATIVE = "negative"
MONOCHROME_NEGATIVE = "monochrome-negative"
METER_METHOD_FILMS = {
    "nikon-negative": NEGATIVE,
    "nikon-monochrome-negative": MONOCHROME_NEGATIVE,
}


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
    film: str = NEGATIVE
    # False when the port follows Nikon's code but no Nikon Scan output from
    # this scanner and film has been compared with it (user direction,
    # 2026-11-13: "mark it as not validated")
    validated: bool = True
    # True when the analyzer rectangle comes from the meter record. nkscan
    # records Nikon's crop for the scanner, holder and format of each pass;
    # one scaled reference rectangle is right only for its own format
    recorded_analyzer_rect: bool = False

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
# Film type B&W (0x21) in LS5000.md3: the curve set at 0x100ce978 in place of
# 0x100ce578. The analyzer, balance and tables are the same code. Nikon's CMS
# for B&W uses another profile (NKLS5000_MN.icm), which nkcolor does not have.
SMALL_SCANNER_MONOCHROME_PIPELINE = replace(
    SMALL_SCANNER_PIPELINE,
    name="LS-50/LS-5000 black and white negative",
    characteristic_file="md3-resource-0x100CE978.bin",
    characteristic_sha256=builder.MONOCHROME_RESOURCE_SHA256,
    cms_supported=False,
    film=MONOCHROME_NEGATIVE,
    validated=False,
)
# LS9000.md3 is the LS5000.md3 code with the same characteristic, fixed table
# and pass factors. LS4000.md3 (LS-4000 and LS-40) is the LS8000.md3 code
# with the same data. Under emulation each module gives the captured
# record's tables word for word (2026-11-13,
# ``docs/research/35-ls9000-ls4000-frame-setup.md``). No Nikon Scan output
# from these scanners has been compared.
# NKLS9000_N.icm has the colour tags of NKLS5000_N.icm byte for byte, so the
# LS-5000 CML4 tables apply. The LS-4000 has its own profile and no CML4
# tables yet.
LS9000_PIPELINE = replace(
    SMALL_SCANNER_PIPELINE,
    name="LS-9000",
    aliases=SUPPORTED_LS9000_SCANNERS,
    validated=False,
    recorded_analyzer_rect=True,
)
LS9000_MONOCHROME_PIPELINE = replace(
    SMALL_SCANNER_MONOCHROME_PIPELINE,
    name="LS-9000 black and white negative",
    aliases=SUPPORTED_LS9000_SCANNERS,
    recorded_analyzer_rect=True,
)
# Film type B&W (0x21) in LS8000.md3 and LS4000.md3: both modules test 0x21
# only for the meter pass factors (LS8000.md3:0x1003e4b1, 0x100d2670) and load
# the single colour characteristic curve set unconditionally for Nikon's frame
# setup (LS8000.md3:0x1003b0ef, LS4000.md3:0x10034f6f). Nikon Scan converts the
# finished 3-channel RGB image to gray on the host (StdFilters2.dll:0x1001ae91).
LS8000_MONOCHROME_PIPELINE = replace(
    LS8000_PIPELINE,
    name="LS-8000 black and white negative",
    cms_supported=False,
    film=MONOCHROME_NEGATIVE,
    validated=False,
)
LS4000_PIPELINE = replace(
    LS8000_PIPELINE,
    name="LS-4000/LS-40",
    aliases=SUPPORTED_LS4000_SCANNERS,
    cml4_profile="ls4000",
    cms_supported=False,
    # LS4000.md3:0x10034f84-0x100350b1, the LS-4000 35 mm rectangle
    analyzer_reference_shape=(413, 281),
    analyzer_reference_rect=(50, 36, 375, 245),
    validated=False,
    recorded_analyzer_rect=True,
)
LS4000_MONOCHROME_PIPELINE = replace(
    LS4000_PIPELINE,
    name="LS-4000/LS-40 black and white negative",
    cms_supported=False,
    film=MONOCHROME_NEGATIVE,
    validated=False,
)
SCANNER_PIPELINES = (LS9000_PIPELINE, LS8000_PIPELINE, LS4000_PIPELINE, SMALL_SCANNER_PIPELINE)
MONOCHROME_PIPELINES = {
    SMALL_SCANNER_PIPELINE.name: SMALL_SCANNER_MONOCHROME_PIPELINE,
    LS8000_PIPELINE.name: LS8000_MONOCHROME_PIPELINE,
    LS9000_PIPELINE.name: LS9000_MONOCHROME_PIPELINE,
    LS4000_PIPELINE.name: LS4000_MONOCHROME_PIPELINE,
}


def scanner_pipeline(model: object, film: str = NEGATIVE) -> Optional[ScannerPipeline]:
    """The verified pipeline for a scanner model and Nikon film type, or None."""
    if film not in (NEGATIVE, MONOCHROME_NEGATIVE):
        raise ValueError(f"unsupported film type: {film}")
    if model is None:
        profile: Optional[ScannerPipeline] = SMALL_SCANNER_PIPELINE
    else:
        compact = "".join(character for character in str(model).upper() if character.isalnum())
        profile = next(
            (
                profile
                for profile in SCANNER_PIPELINES
                if any(alias in compact for alias in profile.aliases)
            ),
            None,
        )
    if profile is None or film == NEGATIVE:
        return profile
    return MONOCHROME_PIPELINES.get(profile.name)


def capture_film(manifest: Mapping[str, object]) -> str:
    """The Nikon film type a capture was metered as. Older captures are colour."""
    meter = manifest.get("meter")
    method = meter.get("method") if isinstance(meter, Mapping) else None
    return METER_METHOD_FILMS.get(method, NEGATIVE)


def capture_pipeline(manifest: Mapping[str, object]) -> Optional[ScannerPipeline]:
    """The verified pipeline for one capture: its scanner and its film type."""
    scanner = manifest.get("scanner")
    model = scanner.get("model") if isinstance(scanner, Mapping) else None
    return scanner_pipeline(model, capture_film(manifest))


# Nikon's sRGB profile: the output of Nikon CMS (CML4 converts to it).
NIKON_SRGB_PROFILE = ASSETS / "cml4" / "NksRGB.icm"


@lru_cache(maxsize=1)
def output_icc_profile() -> bytes:
    """The ICC profile that exported files carry (2026-11-13).

    With Nikon CMS on, the pixels are Nikon sRGB. With it off, they are
    Nikon's CMS-off output, which the app shows as sRGB; the profile makes
    other programs show the file as the app does.
    """
    return NIKON_SRGB_PROFILE.read_bytes()


# Nikon's gray gamma 2.2 profile. Nikon Scan embeds it in a Grayscale file
# with CMS on and an sRGB output space (``NikonScan4.ds:0x100489c0``,
# ``GetGrayProfile``; ``docs/research/37-grayscale-output.md``).
NIKON_GRAY_PROFILE = ASSETS / "cml4" / "NKGrayG22.icm"


@lru_cache(maxsize=1)
def output_gray_icc_profile() -> bytes:
    """The ICC profile that Grayscale exports carry (2026-11-13).

    The gray pixels come from the same sRGB-encoded output as the RGB
    exports, so they carry the gray profile with the same gamma 2.2.
    """
    return NIKON_GRAY_PROFILE.read_bytes()


def capture_validated(manifest: Mapping[str, object]) -> bool:
    """Whether Nikon Scan output was compared with this capture's pipeline.

    A capture with no exact pipeline counts as validated: it has nothing to
    mark.
    """
    pipeline = capture_pipeline(manifest)
    return pipeline is None or pipeline.validated


def supports_scanner_model(model: object) -> bool:
    return scanner_pipeline(model) is not None


def supports_cms_model(model: object) -> bool:
    profile = scanner_pipeline(model)
    return bool(profile and profile.cms_supported)


def supports_nikon_negative_meter(model: object, film: str = NEGATIVE) -> bool:
    profile = scanner_pipeline(model, film)
    return bool(profile and profile.nikon_negative_meter_supported)
