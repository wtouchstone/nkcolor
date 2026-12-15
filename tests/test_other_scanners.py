"""Exact Nikon colour on the LS-9000, LS-4000 and LS-40 (2026-11-13).

User direction, 2026-11-13: port the other scanners and mark them "not
technically verified but should def be the same". LS9000.md3 is the
LS5000.md3 code with the same data; LS4000.md3 is the LS8000.md3 code with
the same data. Under emulation each gives the captured record's tables word
for word (``docs/research/35-ls9000-ls4000-frame-setup.md``).
"""

from __future__ import annotations

import pytest

from nkcolor.capture import parse_meter_record
from nkcolor.nikon import builder
from nkcolor.nikon.assets import DEFAULT_ASSET_CACHE
from nkcolor.nikon.profiles import (
    LS4000_MONOCHROME_PIPELINE,
    LS4000_PIPELINE,
    LS8000_MONOCHROME_PIPELINE,
    LS8000_PIPELINE,
    LS9000_MONOCHROME_PIPELINE,
    LS9000_PIPELINE,
    MONOCHROME_NEGATIVE,
    SMALL_SCANNER_PIPELINE,
    capture_validated,
    scanner_pipeline,
)


@pytest.mark.parametrize(
    "model, pipeline",
    [
        ("LS-9000 ED", LS9000_PIPELINE),
        ("Super Coolscan 9000 ED", LS9000_PIPELINE),
        ("LS-4000 ED", LS4000_PIPELINE),
        ("LS-40 ED", LS4000_PIPELINE),
        ("Coolscan IV ED", LS4000_PIPELINE),
        ("LS-8000 ED", LS8000_PIPELINE),
        ("LS-5000 ED", SMALL_SCANNER_PIPELINE),
        ("LS-50 ED", SMALL_SCANNER_PIPELINE),
        ("Coolscan V ED", SMALL_SCANNER_PIPELINE),
    ],
)
def test_each_scanner_finds_its_module(model, pipeline):
    assert scanner_pipeline(model) is pipeline


def test_the_new_scanners_reuse_the_module_data_and_are_not_validated():
    assert LS9000_PIPELINE.variant is builder.SMALL_SCANNER_BUILDER
    assert LS9000_PIPELINE.characteristic_sha256 == SMALL_SCANNER_PIPELINE.characteristic_sha256
    assert LS9000_PIPELINE.fixed_output_sha256 == SMALL_SCANNER_PIPELINE.fixed_output_sha256
    assert LS4000_PIPELINE.variant is builder.LS8000_BUILDER
    assert LS4000_PIPELINE.characteristic_sha256 == LS8000_PIPELINE.characteristic_sha256
    assert LS4000_PIPELINE.fixed_output_sha256 == LS8000_PIPELINE.fixed_output_sha256
    for pipeline in (LS9000_PIPELINE, LS4000_PIPELINE, LS9000_MONOCHROME_PIPELINE):
        assert pipeline.validated is False
        assert pipeline.recorded_analyzer_rect is True
        DEFAULT_ASSET_CACHE.get(pipeline)
    # NKLS9000_N has NKLS5000_N's colour tags; the LS-4000 has no CML4 tables
    assert LS9000_PIPELINE.cms_supported and LS9000_PIPELINE.cml4_profile == "ls5000"
    assert not LS4000_PIPELINE.cms_supported
    assert SMALL_SCANNER_PIPELINE.validated and LS8000_PIPELINE.validated


def test_black_and_white_follows_the_module():
    assert scanner_pipeline("LS-9000 ED", MONOCHROME_NEGATIVE) is LS9000_MONOCHROME_PIPELINE
    assert scanner_pipeline("LS-4000 ED", MONOCHROME_NEGATIVE) is LS4000_MONOCHROME_PIPELINE
    assert scanner_pipeline("LS-40 ED", MONOCHROME_NEGATIVE) is LS4000_MONOCHROME_PIPELINE
    assert scanner_pipeline("LS-8000 ED", MONOCHROME_NEGATIVE) is LS8000_MONOCHROME_PIPELINE
    assert scanner_pipeline("Epson V850", MONOCHROME_NEGATIVE) is None


def test_a_capture_from_a_new_scanner_is_not_validated():
    assert capture_validated({"scanner": {"model": "LS-9000 ED"}, "meter": {"method": "nikon-negative"}}) is False
    assert capture_validated({"scanner": {"model": "LS-50 ED"}, "meter": {"method": "nikon-negative"}}) is True


def test_the_meter_record_keeps_nikons_measured_rectangle(tmp_path):
    record = tmp_path / "meter.txt"
    record.write_text(
        "format=nkscan-meter-v2\nmethod=nikon-negative\n"
        "startup=red:10,green:20,blue:30\n"
        "pass=1 dpi=285 rows=281 cols=413 bits=14 channels=[1, 2, 3] "
        "complete=true exposures=red:16,green:80,blue:161\n"
        "analyzer_rect=1 50,36,375,245\n"
        "selected=red:100,green:200,blue:300\n"
    )
    assert parse_meter_record(record)["analyzer_rects"] == {1: [50, 36, 375, 245]}


def test_a_new_scanner_capture_uses_the_recorded_rectangle(tmp_path):
    import numpy as np
    import tifffile

    from nkcolor.capture import package_nkscan_frame

    staging = tmp_path / "staging"
    staging.mkdir()
    tifffile.imwrite(staging / "scan_1.tiff", np.ones((8, 10, 3), np.uint16), photometric="rgb")
    tifffile.imwrite(staging / "scan_1_meter_1.tiff", np.ones((300, 500, 3), np.uint16), photometric="rgb")
    (staging / "scan_1_meter.txt").write_text(
        "format=nkscan-meter-v2\nmethod=nikon-negative\n"
        "startup=red:10,green:20,blue:30\n"
        "pass=1 dpi=333 rows=300 cols=500 bits=14 channels=[1, 2, 3] "
        "complete=true exposures=red:16,green:80,blue:161\n"
        "analyzer_rect=1 56,91,250,450\n"
        "selected=red:100,green:200,blue:300\n"
    )
    bundle = package_nkscan_frame(staging, tmp_path / "capture", scanner_model="LS-9000 ED")
    assert bundle.manifest["meter"]["nikon_analyzer_rect"] == [56, 91, 250, 450]
