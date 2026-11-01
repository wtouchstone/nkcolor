from pathlib import Path
import hashlib
import json
import struct

import numpy as np
import tifffile

from nkcolor.capture import (
    CaptureBundle,
    nikon_exposure_scale,
    package_nkscan_frame,
    parse_meter_record,
    scanned_exposures,
    to_nikon_exposures,
)
from nkcolor.nikon import builder
from nkcolor.nikon.cml4 import NikonCML4
from nkcolor.nikon.edit import EditSettings, NikonEditSession
from nkcolor.nikon.pipeline import (
    _tables,
    has_complete_nikon_evidence,
    render_capture,
    scanner_pipeline,
)
from nkcolor.packed_tiff import pack_capture_tiff, read_packed_tiff


def _write_nkscan_frame(root: Path) -> None:
    scan = np.arange(8 * 10 * 3, dtype=np.uint16).reshape(8, 10, 3)
    meter = np.arange(281 * 413 * 3, dtype=np.uint16).reshape(281, 413, 3)
    tifffile.imwrite(root / "scan_1.tiff", scan, photometric="rgb")
    tifffile.imwrite(root / "scan_1_meter_1.tiff", meter, photometric="rgb")
    (root / "scan_1_meter.txt").write_text(
        "format=nkscan-meter-v2\n"
        "startup=red:10,green:20,blue:30\n"
        "pass=1 dpi=285 rows=281 cols=413 bits=14 channels=[1, 2, 3] "
        "complete=true exposures=red:16,green:80,blue:161\n"
        "selected=red:100,green:200,blue:300\n"
    )
    (root / "scan_1_scan_windows.bin").write_bytes(b"window")


def test_parse_meter_record(tmp_path):
    _write_nkscan_frame(tmp_path)
    record = parse_meter_record(tmp_path / "scan_1_meter.txt")
    assert record["method"] == "generic"
    assert record["startup_exposures"] == {"red": 10, "green": 20, "blue": 30}
    assert record["selected_exposures"] == {"red": 100, "green": 200, "blue": 300}
    assert record["passes"][0]["native_bits"] == 14


def test_exact_nikon_evidence_rejects_an_unmarked_generic_meter():
    manifest = {
        "scanner": {"model": "LS-8000 ED"},
        "meter": {"method": "generic"},
    }
    assert not has_complete_nikon_evidence(manifest)

    manifest["meter"]["method"] = "nikon-negative"
    assert has_complete_nikon_evidence(manifest)

    manifest["meter"]["method"] = "generic"
    manifest["nikon_builder"] = {"file": "evidence/nikon-builder.bin"}
    assert has_complete_nikon_evidence(manifest)


def test_package_is_self_contained_and_hash_checked(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_nkscan_frame(source)
    bundle = package_nkscan_frame(
        source,
        tmp_path / "capture",
        nkscan_version="0.10.0",
        scanner_model="LS-50 ED",
        source_frame=4,
    )
    assert bundle.path("scan.tiff").is_file()
    assert bundle.path("meter/pass-01.tiff").is_file()
    assert bundle.manifest["scanner"]["model"] == "LS-50 ED"
    assert bundle.manifest["frame"]["number"] == 4
    CaptureBundle.load(bundle.root, verify=True)

    bundle.path("evidence/nkscan-meter.txt").write_text("changed")
    try:
        CaptureBundle.load(bundle.root, verify=True)
    except ValueError as error:
        assert "hash mismatch" in str(error)
    else:
        raise AssertionError("changed capture evidence passed hash validation")


def test_live_pack_reads_the_staged_scan_without_a_temporary_full_scan_copy(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_nkscan_frame(source)
    capture = tmp_path / "capture"

    bundle = package_nkscan_frame(source, capture, copy_scan=False)

    assert not (capture / "scan.tiff").exists()
    assert bundle.path("scan.tiff") == (source / "scan_1.tiff").resolve()
    packed_path = tmp_path / "frame-01.tiff"
    pack_capture_tiff(bundle, packed_path)
    (source / "scan_1.tiff").unlink()
    assert read_packed_tiff(packed_path, verify=True).descriptor["source_scan_name"] == "scan_1.tiff"


def test_package_uses_the_ls8000_builder_rectangle(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    tifffile.imwrite(
        source / "scan_1.tiff",
        np.zeros((8, 10, 3), dtype=np.uint16),
        photometric="rgb",
    )
    tifffile.imwrite(
        source / "scan_1_meter_1.tiff",
        np.zeros((1494, 558, 3), dtype=np.uint16),
        photometric="rgb",
    )
    (source / "scan_1_meter.txt").write_text(
        "format=nkscan-meter-v2\n"
        "startup=red:275778,green:339801,blue:282416\n"
        "pass=1 dpi=666 rows=1494 cols=558 bits=14 channels=[1, 2, 3] "
        "complete=true exposures=red:275778,green:339801,blue:282416\n"
        "selected=red:308554,green:364924,blue:305901\n"
    )

    bundle = package_nkscan_frame(
        source,
        tmp_path / "capture",
        scanner_model="LS-8000 ED",
    )

    assert bundle.manifest["meter"]["nikon_analyzer_rect"] == [56, 91, 501, 1402]


def test_ls8000_builder_rectangle_scales_with_medium_format_frame_shape():
    profile = scanner_pipeline("LS-8000 ED")
    assert profile is not None
    reference = np.asarray((56, 91, 501, 1402), dtype=np.float64)
    reference_scale = np.asarray((557, 1493, 557, 1493), dtype=np.float64)
    expected = reference / reference_scale

    for shape in ((558, 1494), (1494, 1494), (1494, 1743), (1494, 1992), (1494, 2241)):
        rect = np.asarray(profile.analyzer_rectangle(shape), dtype=np.float64)
        scale = np.asarray((shape[0] - 1, shape[1] - 1) * 2, dtype=np.float64)
        assert np.all(np.abs(rect / scale - expected) <= 1.0 / scale)
        assert 0 <= rect[0] < rect[2] < shape[0]
        assert 0 <= rect[1] < rect[3] < shape[1]


def test_package_keeps_infrared_and_dust_driver_evidence(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_nkscan_frame(source)
    tifffile.imwrite(source / "scan_1_IR.tiff", np.ones((8, 10), dtype=np.uint16))
    tifffile.imwrite(source / "scan_1_meter_1_IR.tiff", np.ones((281, 413), dtype=np.uint16))
    tifffile.imwrite(source / "scan_1_unclean.tiff", np.zeros((8, 10, 3), dtype=np.uint16))
    (source / "scan_1_openice.log").write_text("openICE log\n")
    (source / "scan_1_dust.json").write_text(json.dumps({
        "driver": "openice",
        "source_file": "scan_1_unclean.tiff",
        "log_file": "scan_1_openice.log",
    }))

    bundle = package_nkscan_frame(source, tmp_path / "capture")

    assert bundle.path("infrared.tiff").is_file()
    assert bundle.path("meter/pass-01-infrared.tiff").is_file()
    assert bundle.path("evidence/scan_1_unclean.tiff").is_file()
    assert bundle.manifest["scan"]["infrared_file"] == "infrared.tiff"
    assert bundle.manifest["meter"]["passes"][0]["infrared_file"] == "meter/pass-01-infrared.tiff"
    assert bundle.manifest["dust"]["driver"] == "openice"
    CaptureBundle.load(bundle.root, verify=True)


def test_package_keeps_the_banding_correction_record(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_nkscan_frame(source)
    record = {
        "format": "nkcolor-banding-v3",
        "scanner_model": "LS-8000 ED",
        "dpi": 4000,
        "calibration": {"ccd_rows": 3},
    }
    (source / "scan_1_banding.json").write_text(json.dumps(record))
    ccd = "format=nkscan-ccd-v1\nccd_rows=3\n"
    (source / "scan_1_ccd.txt").write_text(ccd)

    bundle = package_nkscan_frame(source, tmp_path / "capture")

    assert bundle.path("evidence/nkscan-ccd.txt").read_text() == ccd

    assert bundle.manifest["banding"]["scanner_model"] == "LS-8000 ED"
    assert bundle.manifest["banding"]["dpi"] == 4000
    assert json.loads(bundle.path(bundle.manifest["banding"]["record"]).read_text()) == record
    CaptureBundle.load(bundle.root, verify=True)
    packed = pack_capture_tiff(bundle, tmp_path / "packed.tiff")
    assert packed is not None


def test_project_capture_uses_the_top_level_scan_without_a_duplicate(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_nkscan_frame(source)
    roll = tmp_path / "roll"
    scan = roll / "frame-01.tiff"
    capture = roll / "metadata" / "frame-01" / "nikon-metadata"
    roll.mkdir()
    scan.write_bytes((source / "scan_1.tiff").read_bytes())

    package_nkscan_frame(source, capture, project_scan_name=scan.name)
    bundle = CaptureBundle.load(capture, verify=True)

    assert bundle.path(scan.name) == scan.resolve()
    assert not (capture / "scan.tiff").exists()
    assert bundle.manifest["scan"]["location"] == "project-root"


def test_full_nikon_replay_uses_the_settled_meter_pass(tmp_path):
    fixture = Path(__file__).with_name("fixtures-nikon-builder-20260902.bin").read_bytes()
    offset = 12

    def take():
        nonlocal offset
        length, = struct.unpack_from("<I", fixture, offset)
        offset += 4
        value = fixture[offset : offset + length]
        offset += length
        return value

    before = take()
    raw_meter = take()
    take()
    offset += 4
    after = take()
    take()
    width, height = struct.unpack_from("<2I", before, 0)
    startup = struct.unpack_from("<3I", before, 0x1C)
    meter_exposures = struct.unpack_from("<3I", before, 0x28)
    selected = struct.unpack_from("<3I", after, 0x34)
    meter = np.frombuffer(raw_meter + b"\0\0", dtype="<u2").reshape(height, width, 4)[
        :, :, :3
    ]
    # nkscan preserves the meter pass's native 14-bit values in its TIFF.
    # Nikon's captured builder record stores the same values expanded to 16 bits.
    nkscan_meter = np.rint(
        np.transpose(meter, (1, 0, 2))[::-1].astype(np.float64) * 16383 / 65535
    ).astype(np.uint16)

    source = tmp_path / "nkscan"
    source.mkdir()
    full = np.random.default_rng(4).integers(100, 65000, (16, 24, 3), dtype=np.uint16)
    tifffile.imwrite(source / "scan_1.tiff", full, photometric="rgb")
    tifffile.imwrite(
        source / "scan_1_meter_1.tiff",
        np.full_like(nkscan_meter, 8192),
        photometric="rgb",
    )
    tifffile.imwrite(source / "scan_1_meter_2.tiff", nkscan_meter, photometric="rgb")
    names = ("red", "green", "blue")
    exposure_text = lambda values: ",".join(
        f"{name}:{value}" for name, value in zip(names, values)
    )
    (source / "scan_1_meter.txt").write_text(
        "format=nkscan-meter-v2\n"
        f"startup={exposure_text(startup)}\n"
        "pass=1 dpi=285 rows=281 cols=413 bits=14 channels=[1, 2, 3] "
        f"complete=false exposures={exposure_text(startup)}\n"
        "pass=2 dpi=285 rows=281 cols=413 bits=14 channels=[1, 2, 3] "
        f"complete=true exposures={exposure_text(meter_exposures)}\n"
        f"selected={exposure_text(selected)}\n"
    )
    bundle = package_nkscan_frame(source, tmp_path / "capture")
    destination = tmp_path / "positive.tiff"
    receipt = render_capture(bundle.root, destination)
    assert receipt["exposures_match"] is True
    assert tifffile.imread(destination).shape == full.shape


def test_ls8000_capture_prefers_verified_builder_evidence_over_bad_meter(tmp_path):
    fixture_path = Path(__file__).with_name(
        "fixtures-nikon-builder-ls8000-20260910.bin"
    )
    fixture = fixture_path.read_bytes()
    offset = 12

    def take():
        nonlocal offset
        length, = struct.unpack_from("<I", fixture, offset)
        offset += 4
        value = fixture[offset : offset + length]
        offset += length
        return value

    before = take()
    raw_meter = take()
    take()
    offset += 4
    after = take()
    take()
    width, height = struct.unpack_from("<2I", before, 0)
    startup = struct.unpack_from("<3I", before, 0x1C)
    meter_exposures = struct.unpack_from("<3I", before, 0x28)
    selected = struct.unpack_from("<3I", after, 0x34)
    meter = np.frombuffer(raw_meter, dtype="<u2").reshape(height, width, 3)
    # This is the bad one-pass meter that caused the reported LS-8000 color
    # difference. The complete Nikon builder record must take precedence.
    nkscan_meter = np.full((width, height, 3), 8192, dtype=np.uint16)

    source = tmp_path / "nkscan"
    source.mkdir()
    full = np.random.default_rng(8000).integers(
        100, 65000, (16, 24, 3), dtype=np.uint16
    )
    tifffile.imwrite(source / "scan_1.tiff", full, photometric="rgb")
    tifffile.imwrite(source / "scan_1_meter_1.tiff", nkscan_meter, photometric="rgb")
    names = ("red", "green", "blue")
    exposure_text = lambda values: ",".join(
        f"{name}:{value}" for name, value in zip(names, values)
    )
    (source / "scan_1_meter.txt").write_text(
        "format=nkscan-meter-v2\n"
        f"startup={exposure_text(startup)}\n"
        f"pass=1 dpi=666 rows={width} cols={height} bits=14 channels=[1, 2, 3] "
        f"complete=true exposures={exposure_text(startup)}\n"
        f"selected={exposure_text(startup)}\n"
    )
    bundle = package_nkscan_frame(
        source,
        tmp_path / "capture",
        scanner_model="LS-8000 ED",
    )
    builder_path = bundle.root / "evidence" / "nikon-builder.bin"
    builder_path.write_bytes(fixture)
    manifest_path = bundle.root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    relative_builder = "evidence/nikon-builder.bin"
    manifest["nikon_builder"] = {"file": relative_builder, "input_bits": 14}
    manifest["evidence"].append(relative_builder)
    manifest["sha256"][relative_builder] = hashlib.sha256(fixture).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    bundle = CaptureBundle.load(bundle.root, verify=True)

    parameters, tables = _tables(bundle, input_bits=14)
    captured = builder.BuilderCapture.from_bytes(fixture)
    expected_tables = np.frombuffer(captured.tables, dtype="<u2").reshape(3, 16384)
    assert parameters.final_exposures == selected
    assert np.array_equal(tables, expected_tables)
    session = NikonEditSession(bundle.root, draft_size=32, display_size=32, editor_size=32)
    edit_parameters, _preoutput, edit_tables = session._build(
        EditSettings.from_mapping({"cms": False})
    )
    assert edit_parameters.final_exposures == selected
    assert np.array_equal(edit_tables, expected_tables)

    off_path = tmp_path / "off.tiff"
    on_path = tmp_path / "on.tiff"

    off_receipt = render_capture(bundle.root, off_path, cms="off")
    on_receipt = render_capture(bundle.root, on_path, cms="nikon-srgb")
    off = tifffile.imread(off_path)
    on = tifffile.imread(on_path)

    assert off_receipt["rebuilt_exposures"] == on_receipt["rebuilt_exposures"]
    assert not np.array_equal(on, off)
    assert np.array_equal(on, NikonCML4(profile="ls8000").apply(off))


# nkcolor: the LS-8000 scans each channel at its own film base. The meter
# record keeps Nikon Scan's exposures beside the scanned ones, and the Nikon
# reconstruction reads the scan as Nikon's exposures would give it.


def _write_replay_frame(source: Path, full: np.ndarray, selected, nikon_final=None) -> None:
    """Write one nkscan frame with the LS-5000 builder record's meter pass."""
    fixture = Path(__file__).with_name("fixtures-nikon-builder-20260902.bin").read_bytes()
    offset = 12

    def take():
        nonlocal offset
        length, = struct.unpack_from("<I", fixture, offset)
        offset += 4
        value = fixture[offset : offset + length]
        offset += length
        return value

    before = take()
    raw_meter = take()
    width, height = struct.unpack_from("<2I", before, 0)
    startup = struct.unpack_from("<3I", before, 0x1C)
    meter_exposures = struct.unpack_from("<3I", before, 0x28)
    meter = np.frombuffer(raw_meter + b"\0\0", dtype="<u2").reshape(height, width, 4)[
        :, :, :3
    ]
    nkscan_meter = np.rint(
        np.transpose(meter, (1, 0, 2))[::-1].astype(np.float64) * 16383 / 65535
    ).astype(np.uint16)
    source.mkdir()
    tifffile.imwrite(source / "scan_1.tiff", full, photometric="rgb")
    tifffile.imwrite(source / "scan_1_meter_1.tiff", nkscan_meter, photometric="rgb")
    names = ("red", "green", "blue")
    text = lambda values: ",".join(
        f"{name}:{int(value)}" for name, value in zip(names, values)
    )
    record = (
        "format=nkscan-meter-v2\n"
        "method=nikon-negative\n"
        f"startup={text(startup)}\n"
        "pass=1 dpi=285 rows=281 cols=413 bits=14 channels=[1, 2, 3] "
        f"complete=true exposures={text(meter_exposures)}\n"
        f"selected={text(selected)}\n"
    )
    if nikon_final is not None:
        record += f"nikon_final={text(nikon_final)}\n"
    (source / "scan_1_meter.txt").write_text(record)


def _nikon_final_exposures():
    fixture = Path(__file__).with_name("fixtures-nikon-builder-20260902.bin").read_bytes()
    offset = 12
    lengths = []
    for _ in range(5):
        length, = struct.unpack_from("<I", fixture, offset)
        lengths.append((offset + 4, length))
        offset += 4 + length
        if len(lengths) == 3:
            offset += 4
    start, _length = lengths[3]
    return struct.unpack_from("<3I", fixture, start + 0x34)


def test_parse_meter_record_keeps_nikons_exposures(tmp_path):
    _write_nkscan_frame(tmp_path)
    record_path = tmp_path / "scan_1_meter.txt"
    assert "nikon_final_exposures" not in parse_meter_record(record_path)
    record_path.write_text(
        record_path.read_text() + "nikon_final=red:80,green:200,blue:150\n"
    )
    record = parse_meter_record(record_path)
    assert record["selected_exposures"] == {"red": 100, "green": 200, "blue": 300}
    assert record["nikon_final_exposures"] == {"red": 80, "green": 200, "blue": 150}


def test_package_treats_the_scan_as_taken_at_nikons_exposures(tmp_path):
    # Without the record line the manifest is as before
    old = tmp_path / "old"
    old.mkdir()
    _write_nkscan_frame(old)
    manifest = package_nkscan_frame(old, tmp_path / "old-capture").manifest
    assert manifest["scan"]["exposures"] == {"red": 100, "green": 200, "blue": 300}
    assert "scanned_exposures" not in manifest["scan"]
    assert nikon_exposure_scale(manifest) is None
    assert scanned_exposures(manifest) == {"red": 100, "green": 200, "blue": 300}

    source = tmp_path / "source"
    source.mkdir()
    _write_nkscan_frame(source)
    record_path = source / "scan_1_meter.txt"
    record_path.write_text(
        record_path.read_text() + "nikon_final=red:80,green:200,blue:150\n"
    )
    bundle = package_nkscan_frame(source, tmp_path / "capture")
    scan = bundle.manifest["scan"]
    assert scan["exposures"] == {"red": 80, "green": 200, "blue": 150}
    assert scan["scanned_exposures"] == {"red": 100, "green": 200, "blue": 300}
    np.testing.assert_allclose(nikon_exposure_scale(bundle.manifest), [0.8, 1.0, 0.5])
    # The values survive a packed TIFF
    packed_path = tmp_path / "frame.tiff"
    pack_capture_tiff(bundle, packed_path)
    packed = CaptureBundle.load(packed_path, verify=True)
    assert packed.manifest["scan"]["exposures"] == scan["exposures"]
    assert packed.manifest["scan"]["scanned_exposures"] == scan["scanned_exposures"]


def test_a_scan_at_nikons_exposures_is_read_unchanged():
    manifest = {"scan": {"exposures": {"red": 1, "green": 2, "blue": 3}}}
    pixels = np.arange(24, dtype=np.uint16).reshape(2, 4, 3)
    assert to_nikon_exposures(pixels, manifest) is pixels
    manifest["scan"]["scanned_exposures"] = {"red": 1, "green": 2, "blue": 3}
    assert to_nikon_exposures(pixels, manifest) is pixels


def test_an_own_base_scan_renders_as_the_nikon_exposed_scan(tmp_path):
    nikon = np.asarray(_nikon_final_exposures(), dtype=np.int64)
    rng = np.random.default_rng(8000)
    at_nikon = rng.integers(100, 16000, (16, 24, 3), dtype=np.uint16)
    # Red and blue get two and four times the light; green keeps Nikon's
    factor = np.asarray([2, 1, 4])
    at_own_base = (at_nikon.astype(np.int64) * factor).astype(np.uint16)

    _write_replay_frame(tmp_path / "nikon", at_nikon, nikon)
    _write_replay_frame(tmp_path / "own", at_own_base, nikon * factor, nikon_final=nikon)
    nikon_capture = package_nkscan_frame(tmp_path / "nikon", tmp_path / "nikon-capture")
    own_capture = package_nkscan_frame(tmp_path / "own", tmp_path / "own-capture")

    nikon_receipt = render_capture(nikon_capture.root, tmp_path / "nikon.tiff")
    own_receipt = render_capture(own_capture.root, tmp_path / "own.tiff")
    assert own_receipt["exposures_match"] is True
    assert own_receipt["captured_exposures"] == nikon_receipt["captured_exposures"]
    assert np.array_equal(
        tifffile.imread(tmp_path / "own.tiff"), tifffile.imread(tmp_path / "nikon.tiff")
    )


def test_an_own_base_scan_edits_as_the_same_pixels_at_nikons_exposures(tmp_path):
    nikon = np.asarray(_nikon_final_exposures(), dtype=np.int64)
    rng = np.random.default_rng(4)
    at_own_base = rng.integers(100, 65000, (48, 64, 3), dtype=np.uint16)
    # The 500T frame's own-base lift: red 1.28, blue 1.77 times Nikon's light
    scanned = np.trunc(nikon * np.asarray([1.28, 1.0, 1.768])).astype(np.int64)
    at_nikon = np.rint(
        at_own_base.astype(np.float64) * (nikon / scanned).reshape(1, 1, 3)
    ).astype(np.uint16)

    _write_replay_frame(tmp_path / "own", at_own_base, scanned, nikon_final=nikon)
    _write_replay_frame(tmp_path / "nikon", at_nikon, nikon)
    own_capture = package_nkscan_frame(tmp_path / "own", tmp_path / "own-capture")
    nikon_capture = package_nkscan_frame(tmp_path / "nikon", tmp_path / "nikon-capture")

    # The stored scan stays as the scanner took it
    assert np.array_equal(tifffile.imread(own_capture.path("scan.tiff")), at_own_base)
    own = NikonEditSession(own_capture.root, editor_size=32, display_size=24, draft_size=16)
    reference = NikonEditSession(
        nikon_capture.root, editor_size=32, display_size=24, draft_size=16
    )
    assert np.array_equal(own.full_source, at_nikon)
    assert np.array_equal(own.captured_exposures, reference.captured_exposures)
    for quality in ("draft", "display", "editor"):
        assert np.array_equal(own.sources[quality], reference.sources[quality])
    settings = EditSettings.from_mapping({"cms": False})
    own_image, _ = own.render(settings, quality="display")
    reference_image, _ = reference.render(settings, quality="display")
    assert np.array_equal(own_image, reference_image)

    # A capture without the record line reads its scan file as stored
    plain = NikonEditSession(nikon_capture.root, editor_size=32, display_size=24, draft_size=16)
    assert np.array_equal(plain.full_source, at_nikon)
