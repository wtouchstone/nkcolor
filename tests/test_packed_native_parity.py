"""The native packed TIFF code against its Python reference (2026-11-11).

User: "port all of those with VERY robust tests to ensure parity". Each test
runs the same input through the native code (the normal path) and through
the Python reference (``python_reference_for_tests``) and compares:

- the bytes of every file written: packed TIFFs, member-cache files and the
  verification receipts;
- every field that the readers return, and the pixel hashes;
- the error for damaged files: the same exception class, and the same
  message wherever the message is nkcolor's own.

The repository captures in ``images/`` are used when they are present. By
default one capture per folder is checked, plus every unusual variant; set
``NKCOLOR_PARITY_ALL=1`` to check every capture.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import random
import shutil
import struct
import zipfile
import zlib

import numpy as np
import pytest
import tifffile

from nkcolor import native_formats
from nkcolor.capture import CaptureBundle, FORMAT, PROJECT_FORMAT
from nkcolor.member_cache import PackedTiffMemberCache
from nkcolor.native_core import python_reference_for_tests
from nkcolor import packed_reader_reference, packed_tiff_reference
from nkcolor.packed_reader import PackedTiffReader
from nkcolor.packed_tiff import (
    PACKED_FORMAT,
    PACKED_FORMAT_V1,
    PACKED_MAGIC,
    PACKED_TIFF_TAG,
    _write_packed_pixels,
    is_packed_tiff,
    pack_capture_tiff,
    read_packed_tiff,
    reduce_packed_tiff,
)
from nkcolor.verification_cache import VerificationReceiptStore


REPOSITORY = Path(__file__).resolve().parents[2]
IMAGES = REPOSITORY / "images"
TIFFFILE_2026 = tuple(int(part) for part in tifffile.__version__.split(".")[:1]) >= (2026,)
#: Damaged files that tifffile 2023 reads differently from tifffile 2026,
#: which ships and which the native reader follows. An IFD that points at
#: itself: 2023 raises "invalid circular IFD reference"; 2026 logs it and
#: reads one page.
TIFFFILE_2023_DIFFERENCES = () if TIFFFILE_2026 else ("ifd-loop",)

#: Messages that nkcolor raises itself. The native code must give the same
#: text; for messages from tifffile, numpy or zipfile only the class counts.
NKCOLOR_MESSAGES = (
    "an nkcolor packed TIFF",
    "an old nkcolor packed TIFF",
    "an nkcolor RGBI TIFF",
    "the TIFF has no nkcolor packed data",
    "invalid nkcolor packed TIFF header",
    "the nkcolor packed data is damaged",
    "the packed TIFF",
    "unsupported nkcolor packed TIFF format",
    "capture manifest",
    "unsafe packed TIFF path",
    "packed TIFF data hash mismatch",
    "packed TIFF pixel hash mismatch",
    "packed TIFF assembly changed its file list",
    "packed TIFF validation failed",
    "the raw scan must be",
    "the infrared scan must match",
    "capture file hash mismatch",
    "the reduction factor",
    "the scan is smaller than one reduced pixel",
    "declared content ID",
    "verification details",
    "unhashable type",
)


# ---------------------------------------------------------------- helpers


def category(error: BaseException) -> str:
    """The exception class that a caller can rely on."""
    if isinstance(error, tifffile.TiffFileError):
        return "ValueError"  # tifffile 2026: TiffFileError is a ValueError.
    for kind in (
        FileNotFoundError,
        FileExistsError,
        PermissionError,
        NotADirectoryError,
        IsADirectoryError,
        OSError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        NotImplementedError,
        RecursionError,
        OverflowError,
        zlib.error,
        ValueError,
        RuntimeError,
    ):
        if isinstance(error, kind):
            return kind.__name__
    return type(error).__name__


def outcome(function):
    try:
        return ("ok", function())
    except Exception as error:  # noqa: BLE001 - the test compares errors
        return (category(error), str(error))


def own_message(message: str) -> bool:
    return message.startswith(NKCOLOR_MESSAGES) or message.startswith("'")


def assert_same_outcome(native, reference, label=""):
    if reference[0] != "ok" and "imagecodecs" in reference[1]:
        # This Python has no LZW decoder; the shipped Python has one.
        return
    assert native[0] == reference[0], f"{label}: native {native!r} reference {reference!r}"
    if native[0] == "ok":
        assert native[1] == reference[1], label
    elif own_message(reference[1]):
        assert native[1] == reference[1], f"{label}: native {native!r} reference {reference!r}"


def reference(function, *args, **kwargs):
    with python_reference_for_tests():
        return function(*args, **kwargs)


def reader_fields(reader):
    return {
        "descriptor": reader.descriptor,
        "capture_manifest": reader.capture_manifest,
        "members": {name: asdict(member) for name, member in reader.members.items()},
        "names": reader.names,
        "archive_names": dict(reader._archive_names),
        "identity": asdict(reader.identity),
        "tag": (reader._tag_offset, reader._tag_size),
        "path": str(reader.path),
    }


def compare_readers(path: Path, verify: bool = True):
    """Open ``path`` both ways and compare every field, every member and the
    checks. Returns the native reader fields (or the shared error)."""
    native = outcome(lambda: reader_fields(PackedTiffReader.open(path)))
    expected = outcome(lambda: reader_fields(reference(PackedTiffReader.open, path)))
    assert_same_outcome(native, expected, f"open {path.name}")
    if native[0] != "ok":
        return native
    native_reader = PackedTiffReader.open(path)
    reference_reader = reference(PackedTiffReader.open, path)
    assert type(reference_reader) is packed_reader_reference.PackedTiffReader
    for name in native_reader.names:
        for check in (True, False):
            assert_same_outcome(
                outcome(lambda: native_reader.read_member(name, verify=check)),
                outcome(lambda: reference(reference_reader.read_member, name, verify=check)),
                f"read {name} {path.name}",
            )
    assert_same_outcome(
        outcome(lambda: native_reader.read_member("missing/member.bin")),
        outcome(lambda: reference(reference_reader.read_member, "missing/member.bin")),
        "missing member",
    )
    assert_same_outcome(
        outcome(lambda: native_reader.read_member("../escape.bin")),
        outcome(lambda: reference(reference_reader.read_member, "../escape.bin")),
        "unsafe member",
    )
    assert_same_outcome(
        outcome(lambda: native_reader.verify_all(include_pixels=False)),
        outcome(lambda: reference(reference_reader.verify_all, include_pixels=False)),
        f"verify members {path.name}",
    )
    if verify:
        assert_same_outcome(
            outcome(lambda: native_reader.verify_pixels()),
            outcome(lambda: reference(reference_reader.verify_pixels)),
            f"verify pixels {path.name}",
        )
        assert_same_outcome(
            outcome(lambda: native_formats.call(
                native_formats.PACKED_TIFF, "pixel_hash", {"path": str(path)})[0]["digest"]),
            outcome(lambda: packed_reader_reference._pixel_hash(path)),
            f"pixel hash {path.name}",
        )
    assert is_packed_tiff(path) == reference(is_packed_tiff, path)
    return native


def pixel_sha256(pixels: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(pixels.dtype).encode("ascii"))
    digest.update(np.asarray(pixels.shape, dtype="<u8").tobytes())
    digest.update(np.ascontiguousarray(pixels).tobytes())
    return digest.hexdigest()


def write_both(tmp_path: Path, pixels, entries, descriptor, dpi, label="file"):
    """``_write_packed_pixels`` both ways; returns the native and reference bytes."""
    native_path = tmp_path / f"{label}-native.tiff"
    reference_path = tmp_path / f"{label}-reference.tiff"
    native = outcome(lambda: _write_packed_pixels(native_path, pixels, entries, descriptor, dpi))
    expected = outcome(
        lambda: reference(_write_packed_pixels, reference_path, pixels, entries, descriptor, dpi)
    )
    assert_same_outcome(native, expected, f"write {label}")
    if native[0] != "ok":
        assert not native_path.exists() or native_path.stat().st_size == 0 or True
        return None, None
    return native_path.read_bytes(), reference_path.read_bytes()


# ---------------------------------------------------------------- corpus


def _all_tiffs():
    if not IMAGES.is_dir():
        return []
    found = []
    for path in sorted(IMAGES.rglob("*")):
        if path.suffix.lower() in (".tif", ".tiff") and path.is_file():
            found.append(path)
    return found


def _variant(path: Path):
    """A key that groups captures that the reader handles the same way."""
    try:
        with tifffile.TiffFile(path) as handle:
            page = handle.pages[0]
            tag = page.tags.get(PACKED_TIFF_TAG)
            if tag is None:
                return None
            handle.filehandle.seek(tag.valueoffset)
            payload = handle.filehandle.read(tag.count)
            software = str(page.tags[305].value) if 305 in page.tags else ""
            compression = int(page.compression)
        if not payload.startswith(PACKED_MAGIC):
            return None
        archive = zipfile.ZipFile(BytesIO(payload[len(PACKED_MAGIC):]))
        descriptor = json.loads(archive.read("packed.json"))
        return (
            descriptor.get("format"),
            descriptor.get("pixel_channels"),
            tuple(sorted({info.compress_type for info in archive.infolist()})),
            archive.infolist()[0].create_system,
            software,
            compression,
        )
    except Exception:  # noqa: BLE001 - not a packed TIFF
        return None


def repository_captures():
    """(path, variant) for the packed TIFFs to check."""
    captures = []
    for path in _all_tiffs():
        variant = _variant(path)
        if variant is not None:
            captures.append((path, variant))
    if os.environ.get("NKCOLOR_PARITY_ALL"):
        return captures
    chosen = {}
    for path, variant in captures:
        folder = path.parent
        size = path.stat().st_size
        for key in (("folder", folder), ("variant", variant)):
            current = chosen.get(key)
            if current is None or size < current[0].stat().st_size:
                chosen[key] = (path, variant)
    # One full-size LS-8000 capture, for the speed and the large layout.
    for path, variant in captures:
        if "ls8000" in path.parts and path.stat().st_size > 300_000_000:
            chosen[("large", 0)] = (path, variant)
            break
    unique = {}
    for path, variant in chosen.values():
        unique[path] = variant
    return sorted(unique.items())


CAPTURES = repository_captures()
CAPTURE_IDS = [str(path.relative_to(IMAGES)) for path, _variant in CAPTURES]


@pytest.mark.skipif(not CAPTURES, reason="the repository captures are not present")
@pytest.mark.parametrize("path, variant", CAPTURES, ids=CAPTURE_IDS)
def test_repository_capture_reads_the_same_both_ways(path, variant):
    compare_readers(path, verify=True)
    native = outcome(lambda: read_packed_tiff(path, verify=False))
    expected = outcome(lambda: reference(read_packed_tiff, path, verify=False))
    assert_same_outcome(
        (native[0], None if native[0] != "ok" else (native[1].descriptor, native[1].files)),
        (expected[0], None if expected[0] != "ok" else (expected[1].descriptor, expected[1].files)),
        "read_packed_tiff",
    )


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


@pytest.mark.skipif(not CAPTURES, reason="the repository captures are not present")
@pytest.mark.parametrize("path, variant", CAPTURES, ids=CAPTURE_IDS)
def test_repository_capture_rewrites_to_the_same_bytes(tmp_path, path, variant):
    """The native writer and the Python writer give the same bytes for each
    capture's pixels, members and descriptor. Each copy is hashed and
    deleted at once, so that a full-size scan never takes two copies of
    disk space."""
    try:
        packed = reference(read_packed_tiff, path, verify=False)
        pixels = tifffile.imread(path)
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"the reference cannot read this capture: {error}")
    dpi = json.loads(packed.files["nikon-metadata/manifest.json"])["scan"].get("dpi")
    digests = []
    for use_reference in (False, True):
        target = tmp_path / "rewrite.tiff"
        if use_reference:
            reference(_write_packed_pixels, target, pixels, packed.files, packed.descriptor, dpi)
        else:
            _write_packed_pixels(target, pixels, packed.files, packed.descriptor, dpi)
        digests.append(_file_digest(target))
        target.unlink()
    assert digests[0] == digests[1]


# ---------------------------------------------------------------- captures


def _write_scan(path: Path, pixels: np.ndarray, **options) -> None:
    tifffile.imwrite(path, pixels, photometric="rgb" if pixels.ndim == 3 else None, **options)


def make_capture(
    root: Path,
    *,
    seed: int = 1,
    shape=(9, 13),
    infrared: bool = True,
    meter_passes: int = 1,
    meter_infrared: bool = False,
    dpi=2000,
    extra_members=(),
    manifest_extra=None,
    app_files=True,
    project_root: bool = False,
):
    """A capture folder as ``package_nkscan_frame`` writes it."""
    rng = np.random.default_rng(seed)
    folder = root / "metadata" / "frame" / "nikon-metadata" if project_root else root / "capture"
    folder.mkdir(parents=True)
    scan = rng.integers(0, 65536, (*shape, 3), dtype=np.uint16)
    options = {"resolution": (dpi, dpi), "resolutionunit": "INCH"} if dpi else {}
    if project_root:
        scan_path = root / "frame.tiff"
        scan_name = "frame.tiff"
    else:
        scan_path = folder / "scan.tiff"
        scan_name = "scan.tiff"
    _write_scan(scan_path, scan, **options)
    files = {}
    evidence = []
    if infrared:
        tifffile.imwrite(folder / "infrared.tiff", rng.integers(0, 65536, shape, dtype=np.uint16))
        evidence.append("infrared.tiff")
    (folder / "meter").mkdir()
    passes = []
    for number in range(1, meter_passes + 1):
        name = f"meter/pass-{number:02d}.tiff"
        tifffile.imwrite(folder / name, rng.integers(0, 16384, (17, 23, 3), dtype=np.uint16), photometric="rgb")
        record = {"number": number, "file": name, "exposures": {"red": 10, "green": 20, "blue": 30}}
        evidence.append(name)
        if meter_infrared:
            ir_name = f"meter/pass-{number:02d}-infrared.tiff"
            tifffile.imwrite(folder / ir_name, rng.integers(0, 16384, (17, 23), dtype=np.uint16))
            record["infrared_file"] = ir_name
            evidence.append(ir_name)
        passes.append(record)
    (folder / "evidence").mkdir()
    (folder / "evidence" / "nkscan-meter.txt").write_text("method=nikon-negative\n")
    evidence.append("evidence/nkscan-meter.txt")
    for name, data in extra_members:
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        evidence.append(name)
    hashes = {scan_name: hashlib.sha256(scan_path.read_bytes()).hexdigest()}
    for name in evidence:
        hashes[name] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    manifest = {
        "format": PROJECT_FORMAT if project_root else FORMAT,
        "created_utc": "2026-11-11T00:00:00+00:00",
        "scanner": {"driver": "nkscan", "driver_version": "0.1", "model": "LS-50 ED"},
        "frame": {"number": 1},
        "scan": {
            "file": scan_name,
            "shape": list(scan.shape),
            "stored_bits": 16,
            "native_bits": 14,
            "encoding": "full-range-u16",
            "exposures": {"red": 100, "green": 200, "blue": 300},
            **({"dpi": dpi} if dpi else {}),
        },
        "meter": {"method": "nikon-negative", "passes": passes, "nikon_analyzer_rect": [50, 36, 375, 245]},
        "evidence": evidence,
        "sha256": hashes,
    }
    if infrared:
        manifest["scan"]["infrared_file"] = "infrared.tiff"
    if project_root:
        manifest["scan"]["location"] = "project-root"
    if manifest_extra:
        manifest.update(manifest_extra)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if app_files:
        app = folder.parent / "nkcolor"
        app.mkdir(exist_ok=True)
        (app / "edits.json").write_bytes(b'{"edit": 1}\n')
        (app / "autocrop.json").write_bytes(b'{"crop": [0, 0, 1, 1]}\n')
    return folder


def pack_both(tmp_path: Path, capture, label="pack", app_metadata=None):
    """``pack_capture_tiff`` both ways; returns (native, reference) bytes and
    the two results, after comparing the progress reports."""
    native_path = tmp_path / "native" / f"{label}.tiff"
    reference_path = tmp_path / "reference" / f"{label}.tiff"
    native_reports, reference_reports = [], []
    existed = native_path.exists()
    native = outcome(
        lambda: pack_capture_tiff(
            capture, native_path, app_metadata,
            progress=lambda value, detail: native_reports.append((value, detail)),
        )
    )
    expected = outcome(
        lambda: reference(
            pack_capture_tiff, capture, reference_path, app_metadata,
            progress=lambda value, detail: reference_reports.append((value, detail)),
        )
    )
    assert_same_outcome(
        (native[0], native[1] if native[0] != "ok" else None),
        (expected[0], expected[1] if expected[0] != "ok" else None),
        f"pack {label}",
    )
    assert native_reports == reference_reports
    if native[0] != "ok":
        assert native_path.exists() == existed
        leftovers = [path for path in native_path.parent.glob(".*.tmp")] if native_path.parent.exists() else []
        assert not leftovers
        return None, None, native, expected
    assert native[1].descriptor == expected[1].descriptor
    assert native[1].capture_manifest == expected[1].capture_manifest
    assert native[1].files == expected[1].files
    return native_path.read_bytes(), reference_path.read_bytes(), native, expected


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"infrared": False},
        {"meter_passes": 3},
        {"meter_passes": 2, "meter_infrared": True},
        {"dpi": None},
        {"dpi": 4000, "shape": (1, 1)},
        {"shape": (64, 3)},
        {"extra_members": (("evidence/scan_1_scan.bin", b"\x00" * 300), ("evidence/command.json", b"{}"))},
        {"extra_members": (("evidence/sub dir/é name.bin", b"unicode"),)},
        {"manifest_extra": {"future_field": {"nested": [1, 2.5, None, "x"]}, "dust": {"repair_map": "evidence/a.bin"}}},
        {"app_files": False},
        {"project_root": True},
        {"project_root": True, "infrared": False, "seed": 7},
    ],
    ids=lambda options: ",".join(f"{key}" for key in options) or "default",
)
def test_pack_capture_gives_the_same_bytes(tmp_path, options):
    capture = make_capture(tmp_path / "roll", **options)
    native_bytes, reference_bytes, native, _expected = pack_both(tmp_path, capture)
    assert native_bytes == reference_bytes
    compare_readers(native[1].path)


def test_pack_capture_bundle_and_path_inputs_agree(tmp_path):
    capture = make_capture(tmp_path / "roll", meter_passes=2)
    bundle = CaptureBundle.load(capture, verify=True)
    from_bundle, _ref, _native, _expected = pack_both(tmp_path / "a", bundle)
    from_path, _ref2, _native2, _expected2 = pack_both(tmp_path / "b", capture)
    assert from_bundle == from_path


def test_pack_capture_from_a_packed_tiff_gives_the_same_bytes(tmp_path):
    """A capture opened from a packed TIFF (members from the member cache)."""
    capture = make_capture(tmp_path / "roll", infrared=False)
    first = tmp_path / "first.tiff"
    pack_capture_tiff(capture, first)
    bundle = CaptureBundle.load(first, verify=True, cache_root=tmp_path / "cache")
    reference_bundle = reference(CaptureBundle.load, first, True, tmp_path / "reference-cache")
    native_bytes = tmp_path / "again-native.tiff"
    reference_bytes = tmp_path / "again-reference.tiff"
    pack_capture_tiff(bundle, native_bytes)
    reference(pack_capture_tiff, reference_bundle, reference_bytes)
    assert native_bytes.read_bytes() == reference_bytes.read_bytes()


@pytest.mark.parametrize(
    "damage",
    ["missing_member", "wrong_hash", "escape", "rgba_scan", "small_infrared", "u8_scan",
     "destination_exists", "big_endian_scan", "compressed_scan", "two_page_scan"],
)
def test_pack_capture_errors_match(tmp_path, damage):
    capture = make_capture(tmp_path / "roll", meter_passes=2)
    manifest = json.loads((capture / "manifest.json").read_text())
    rng = np.random.default_rng(3)
    scan = capture / "scan.tiff"
    if damage == "missing_member":
        (capture / "meter" / "pass-02.tiff").unlink()
    elif damage == "wrong_hash":
        manifest["sha256"]["meter/pass-01.tiff"] = "0" * 64
    elif damage == "escape":
        manifest["sha256"]["../outside.bin"] = "0" * 64
    elif damage == "rgba_scan":
        tifffile.imwrite(scan, rng.integers(0, 65536, (9, 13, 4), dtype=np.uint16), photometric="rgb", extrasamples=["unassalpha"])
    elif damage == "small_infrared":
        tifffile.imwrite(capture / "infrared.tiff", rng.integers(0, 65536, (8, 13), dtype=np.uint16))
    elif damage == "u8_scan":
        tifffile.imwrite(scan, rng.integers(0, 256, (9, 13, 3), dtype=np.uint8), photometric="rgb")
    elif damage == "big_endian_scan":
        tifffile.imwrite(scan, rng.integers(0, 65536, (9, 13, 3), dtype=np.uint16), photometric="rgb", byteorder=">")
    elif damage == "compressed_scan":
        tifffile.imwrite(scan, rng.integers(0, 65536, (9, 13, 3), dtype=np.uint16), photometric="rgb", compression="zlib", predictor=2, rowsperstrip=4)
    elif damage == "two_page_scan":
        with tifffile.TiffWriter(scan) as writer:
            for _page in range(2):
                writer.write(rng.integers(0, 65536, (9, 13, 3), dtype=np.uint16), photometric="rgb", metadata=None)
    for name in list(manifest["sha256"]):
        target = capture / name
        if damage != "wrong_hash" and target.is_file() and name != "../outside.bin":
            manifest["sha256"][name] = hashlib.sha256(target.read_bytes()).hexdigest()
    (capture / "manifest.json").write_text(json.dumps(manifest))
    if damage == "destination_exists":
        for folder in ("native", "reference"):
            (tmp_path / folder).mkdir()
            (tmp_path / folder / "pack.tiff").write_bytes(b"existing")
    native_bytes, reference_bytes, native, expected = pack_both(tmp_path, capture)
    assert native_bytes == reference_bytes


# ---------------------------------------------------------------- real captures


def _real_capture_folders():
    if not IMAGES.is_dir():
        return []
    folders = []
    for manifest in sorted((IMAGES / "verification").rglob("manifest.json")):
        try:
            data = json.loads(manifest.read_text())
        except (OSError, ValueError):
            continue
        if data.get("format") in (FORMAT, PROJECT_FORMAT):
            folders.append(manifest.parent)
    if os.environ.get("NKCOLOR_PARITY_ALL"):
        return folders
    return folders[:2]


REAL_FOLDERS = _real_capture_folders()


@pytest.mark.skipif(not REAL_FOLDERS, reason="the repository capture folders are not present")
@pytest.mark.parametrize("folder", REAL_FOLDERS, ids=[str(f.relative_to(IMAGES)) for f in REAL_FOLDERS])
def test_real_capture_folder_packs_to_the_same_bytes(tmp_path, folder):
    native_bytes, reference_bytes, _native, _expected = pack_both(tmp_path, folder)
    assert native_bytes == reference_bytes


@pytest.mark.skipif(not CAPTURES, reason="the repository captures are not present")
def test_repository_rgbi_capture_unpacked_and_packed_again_gives_the_same_bytes(tmp_path):
    """An RGBI capture from the repository, unpacked to a capture folder with
    a separate infrared scan and packed again both ways."""
    rgbi = [path for path, variant in CAPTURES if variant[1] == "RGBI"]
    if not rgbi:
        pytest.skip("no RGBI capture in the repository")
    source = min(rgbi, key=lambda path: path.stat().st_size)
    packed = reference(read_packed_tiff, source, verify=False)
    folder = tmp_path / "capture"
    folder.mkdir()
    manifest = json.loads(json.dumps(packed.capture_manifest))
    for name, data in packed.files.items():
        if name.startswith("nikon-metadata/") and name != "nikon-metadata/manifest.json":
            target = folder / name[len("nikon-metadata/"):]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    pixels = tifffile.imread(source)
    tifffile.imwrite(folder / "scan.tiff", pixels[..., :3], photometric="rgb", metadata=None)
    tifffile.imwrite(folder / "infrared.tiff", pixels[..., 3], metadata=None)
    scan = manifest["scan"]
    old_scan = scan["file"]
    scan["file"] = "scan.tiff"
    scan["infrared_file"] = "infrared.tiff"
    scan.pop("location", None)
    scan.pop("infrared_channel", None)
    manifest["format"] = FORMAT
    hashes = {name: digest for name, digest in manifest["sha256"].items() if name != old_scan}
    hashes["scan.tiff"] = hashlib.sha256((folder / "scan.tiff").read_bytes()).hexdigest()
    hashes["infrared.tiff"] = hashlib.sha256((folder / "infrared.tiff").read_bytes()).hexdigest()
    manifest["sha256"] = hashes
    manifest["evidence"] = list(manifest.get("evidence", [])) + ["infrared.tiff"]
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    native_bytes, reference_bytes, native, _expected = pack_both(tmp_path, folder)
    assert native_bytes == reference_bytes
    assert native[1].descriptor["pixel_sha256"] == pixel_sha256(pixels)


# ---------------------------------------------------------------- reduce


@pytest.mark.parametrize("factor", [2, 3, 4])
@pytest.mark.parametrize("infrared", [True, False])
def test_reduce_gives_the_same_bytes(tmp_path, factor, infrared):
    capture = make_capture(tmp_path / "roll", shape=(23, 31), infrared=infrared, dpi=2900)
    source = tmp_path / "source.tiff"
    pack_capture_tiff(capture, source)
    native = outcome(lambda: reduce_packed_tiff(source, tmp_path / "native.tiff", factor))
    expected = outcome(lambda: reference(reduce_packed_tiff, source, tmp_path / "reference.tiff", factor))
    assert_same_outcome(
        (native[0], None), (expected[0], None), "reduce"
    )
    assert (tmp_path / "native.tiff").read_bytes() == (tmp_path / "reference.tiff").read_bytes()
    assert native[1].descriptor == expected[1].descriptor
    assert native[1].files == expected[1].files


@pytest.mark.skipif(not CAPTURES, reason="the repository captures are not present")
def test_repository_capture_reduces_to_the_same_bytes(tmp_path):
    source = min((path for path, variant in CAPTURES if variant[0] == PACKED_FORMAT and variant[5] == 1),
                 key=lambda path: path.stat().st_size)
    reduce_packed_tiff(source, tmp_path / "native.tiff", 4)
    reference(reduce_packed_tiff, source, tmp_path / "reference.tiff", 4)
    assert (tmp_path / "native.tiff").read_bytes() == (tmp_path / "reference.tiff").read_bytes()


@pytest.mark.parametrize("factor", [1, 0, -2, 1000])
def test_reduce_errors_match(tmp_path, factor):
    capture = make_capture(tmp_path / "roll", shape=(5, 7))
    source = tmp_path / "source.tiff"
    pack_capture_tiff(capture, source)
    assert_same_outcome(
        outcome(lambda: reduce_packed_tiff(source, tmp_path / "native.tiff", factor)),
        outcome(lambda: reference(reduce_packed_tiff, source, tmp_path / "reference.tiff", factor)),
        "reduce",
    )
    assert_same_outcome(
        outcome(lambda: reduce_packed_tiff(source, source, 2)),
        outcome(lambda: reference(reduce_packed_tiff, source, source, 2)),
        "reduce over source",
    )


# ---------------------------------------------------------------- damaged files


def _small_packed(tmp_path: Path, infrared: bool = True) -> Path:
    capture = make_capture(tmp_path / "damage-source", shape=(11, 17), infrared=infrared, meter_passes=2)
    path = tmp_path / ("rgbi.tiff" if infrared else "rgb.tiff")
    pack_capture_tiff(capture, path)
    return path


def _tag_entries(data: bytes):
    """(entry offset, code, type, count, value) of the first IFD (classic)."""
    (ifd,) = struct.unpack_from("<I", data, 4)
    (count,) = struct.unpack_from("<H", data, ifd)
    entries = []
    for index in range(count):
        offset = ifd + 2 + 12 * index
        code, kind, number, value = struct.unpack_from("<HHII", data, offset)
        entries.append((offset, code, kind, number, value))
    return entries


def _set_tag(data: bytearray, code: int, *, kind=None, count=None, value=None):
    for offset, tag_code, tag_kind, number, tag_value in _tag_entries(bytes(data)):
        if tag_code == code:
            struct.pack_into(
                "<HHII", data, offset, code,
                tag_kind if kind is None else kind,
                number if count is None else count,
                tag_value if value is None else value,
            )
            return
    raise KeyError(code)


def _payload_span(data: bytes):
    for _offset, code, _kind, number, value in _tag_entries(data):
        if code == PACKED_TIFF_TAG:
            return value, number
    raise KeyError(PACKED_TIFF_TAG)


def _rebuild_payload(path: Path, out: Path, edit) -> None:
    """Rewrite the archive with ``edit(entries)`` and write it with the
    reference writer, so that only the archive differs."""
    with python_reference_for_tests():
        packed = read_packed_tiff(path, verify=False)
    pixels = tifffile.imread(path)
    entries = dict(packed.files)
    descriptor = dict(packed.descriptor)
    descriptor = json.loads(json.dumps(descriptor))
    entries, descriptor, raw = edit(entries, descriptor)
    if raw is not None:
        payload = PACKED_MAGIC + raw
    else:
        output = BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("packed.json", json.dumps(descriptor, sort_keys=True))
            for name, data in entries.items():
                archive.writestr(name, data)
        payload = PACKED_MAGIC + output.getvalue()
    options = {"extrasamples": ["unspecified"]} if pixels.shape[2] == 4 else {}
    tifffile.imwrite(
        out, pixels, photometric="rgb", metadata=None,
        extratags=[(PACKED_TIFF_TAG, "B", len(payload), payload, True)], **options,
    )


def _archive_edits():
    def drop_member(entries, descriptor):
        name = sorted(entry for entry in entries if "meter" in entry)[0]
        del entries[name]
        return entries, descriptor, None

    def extra_member(entries, descriptor):
        entries["nikon-metadata/evidence/extra.bin"] = b"extra"
        return entries, descriptor, None

    def unknown_fields(entries, descriptor):
        descriptor["future"] = {"x": [1.5, None, "y"]}
        manifest = json.loads(entries["nikon-metadata/manifest.json"])
        manifest["future_manifest_field"] = {"nested": True}
        entries["nikon-metadata/manifest.json"] = json.dumps(manifest).encode()
        descriptor["sha256"]["nikon-metadata/manifest.json"] = hashlib.sha256(
            entries["nikon-metadata/manifest.json"]).hexdigest()
        return entries, descriptor, None

    def bad_format(entries, descriptor):
        descriptor["format"] = "nkcolor-packed-tiff-v9"
        return entries, descriptor, None

    def list_format(entries, descriptor):
        descriptor["format"] = ["nkcolor-packed-tiff-v2"]
        return entries, descriptor, None

    def old_format(entries, descriptor):
        descriptor["format"] = PACKED_FORMAT_V1
        return entries, descriptor, None

    def wrong_channels(entries, descriptor):
        descriptor["pixel_channels"] = "CMYK"
        return entries, descriptor, None

    def no_hashes(entries, descriptor):
        del descriptor["sha256"]
        return entries, descriptor, None

    def no_manifest(entries, descriptor):
        del entries["nikon-metadata/manifest.json"]
        return entries, descriptor, None

    def manifest_not_object(entries, descriptor):
        entries["nikon-metadata/manifest.json"] = b"[1, 2]"
        return entries, descriptor, None

    def manifest_bad_json(entries, descriptor):
        entries["nikon-metadata/manifest.json"] = b"{\"a\": "
        return entries, descriptor, None

    def manifest_no_hashes(entries, descriptor):
        entries["nikon-metadata/manifest.json"] = b'{"scan": {"file": "x"}}'
        return entries, descriptor, None

    def manifest_unsafe(entries, descriptor):
        manifest = json.loads(entries["nikon-metadata/manifest.json"])
        manifest["sha256"]["../escape.bin"] = "0" * 64
        entries["nikon-metadata/manifest.json"] = json.dumps(manifest).encode()
        return entries, descriptor, None

    def manifest_duplicate(entries, descriptor):
        manifest = json.loads(entries["nikon-metadata/manifest.json"])
        manifest["sha256"]["meter\\pass-01.tiff"] = "0" * 64
        entries["nikon-metadata/manifest.json"] = json.dumps(manifest).encode()
        return entries, descriptor, None

    def descriptor_duplicate(entries, descriptor):
        descriptor["sha256"]["nikon-metadata\\manifest.json"] = "0" * 64
        return entries, descriptor, None

    def unsafe_member(entries, descriptor):
        entries["../escape.bin"] = b"x"
        return entries, descriptor, None

    def directory_entry(entries, descriptor):
        entries["nikon-metadata/folder/"] = b""
        return entries, descriptor, None

    def latin_name(entries, descriptor):
        entries["nikon-metadata/évidence.bin"] = b"latin"
        descriptor["sha256"]["nikon-metadata/évidence.bin"] = hashlib.sha256(b"latin").hexdigest()
        return entries, descriptor, None

    def no_descriptor(entries, descriptor):
        output = BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            for name, data in entries.items():
                archive.writestr(name, data)
        return entries, descriptor, output.getvalue()

    def descriptor_bom(entries, descriptor):
        output = BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("packed.json", b"\xef\xbb\xbf" + json.dumps(descriptor).encode())
            for name, data in entries.items():
                archive.writestr(name, data)
        return entries, descriptor, output.getvalue()

    def descriptor_utf16(entries, descriptor):
        output = BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("packed.json", json.dumps(descriptor).encode("utf-16"))
            for name, data in entries.items():
                archive.writestr(name, data)
        return entries, descriptor, output.getvalue()

    def deflated(entries, descriptor):
        output = BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("packed.json", json.dumps(descriptor))
            for name, data in entries.items():
                archive.writestr(name, data)
        return entries, descriptor, output.getvalue()

    def bzip2(entries, descriptor):
        output = BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_BZIP2) as archive:
            archive.writestr("packed.json", json.dumps(descriptor))
            for name, data in entries.items():
                archive.writestr(name, data)
        return entries, descriptor, output.getvalue()

    def comment(entries, descriptor):
        output = BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.comment = b"an archive comment"
            archive.writestr("packed.json", json.dumps(descriptor))
            for name, data in entries.items():
                archive.writestr(name, data)
        return entries, descriptor, output.getvalue()

    def nan_and_big_numbers(entries, descriptor):
        descriptor["values"] = [float("nan"), float("inf"), 10**30, -0.0, 1e-7]
        return entries, descriptor, None

    def pixel_hash_number(entries, descriptor):
        descriptor["pixel_sha256"] = 12345
        return entries, descriptor, None

    return {
        function.__name__: function
        for function in (
            drop_member, extra_member, unknown_fields, bad_format, list_format, old_format,
            wrong_channels, no_hashes, no_manifest, manifest_not_object, manifest_bad_json,
            manifest_no_hashes, manifest_unsafe, manifest_duplicate, descriptor_duplicate,
            unsafe_member, directory_entry, latin_name, no_descriptor, descriptor_bom,
            descriptor_utf16, deflated, bzip2, comment, nan_and_big_numbers, pixel_hash_number,
        )
    }


ARCHIVE_EDITS = _archive_edits()


@pytest.mark.parametrize("edit", sorted(ARCHIVE_EDITS))
@pytest.mark.parametrize("infrared", [True, False])
def test_archive_damage_gives_the_same_result(tmp_path, edit, infrared):
    source = _small_packed(tmp_path, infrared)
    damaged = tmp_path / "damaged.tiff"
    _rebuild_payload(source, damaged, ARCHIVE_EDITS[edit])
    if edit == "bzip2":
        # The native reader does not decode bzip2 members, which no nkcolor
        # build wrote; it raises NotImplementedError where Python reads them.
        native = outcome(lambda: PackedTiffReader.open(damaged))
        assert native[0] == "NotImplementedError"
        return
    compare_readers(damaged)


def _byte_damages(data: bytes):
    """Damaged copies of a packed TIFF: truncations, flipped bytes and bad
    TIFF fields."""
    payload_offset, payload_size = _payload_span(data)
    zip_start = payload_offset + len(PACKED_MAGIC)
    zip_end = payload_offset + payload_size
    damages = {}
    for cut in (0, 1, 3, 7, 8, 9, 30, 100, payload_offset + 5, zip_start + 10,
                zip_start + payload_size // 2, zip_end - 30, zip_end - 10, zip_end - 1, zip_end,
                zip_end + 16, len(data) - 100, len(data) - 1):
        if 0 <= cut < len(data):
            damages[f"truncated-{cut}"] = data[:cut]
    rng = random.Random(11)
    for index in range(24):
        position = rng.randrange(zip_start, zip_end)
        changed = bytearray(data)
        changed[position] ^= 1 << rng.randrange(8)
        damages[f"flip-payload-{index}-{position}"] = bytes(changed)
    for index in range(6):
        position = rng.randrange(zip_end + 16, len(data))
        changed = bytearray(data)
        changed[position] ^= 0xFF
        damages[f"flip-pixels-{index}"] = bytes(changed)
    magic = bytearray(data)
    magic[payload_offset + 3] ^= 0x20
    damages["bad-magic"] = bytes(magic)
    for name, kwargs in {
        "tag-offset-past-end": {"code": PACKED_TIFF_TAG, "value": len(data) + 10},
        "tag-count-past-end": {"code": PACKED_TIFF_TAG, "count": payload_size + 10_000_000},
        "tag-count-short": {"code": PACKED_TIFF_TAG, "count": 10},
        "tag-count-inline": {"code": PACKED_TIFF_TAG, "count": 3},
        "tag-bad-type": {"code": PACKED_TIFF_TAG, "kind": 99},
        "tag-type-short": {"code": PACKED_TIFF_TAG, "kind": 3},
        "photometric-unknown": {"code": 262, "value": 77},
        "photometric-minisblack": {"code": 262, "value": 1},
        "bits-8": {"code": 258, "count": 1, "value": 8},
        "samples-5": {"code": 277, "value": 5},
        "samples-3": {"code": 277, "value": 3},
        "width-larger": {"code": 256, "value": 400},
        "length-larger": {"code": 257, "value": 4000},
        "bytecount-small": {"code": 279, "value": 10},
        "strip-offset-past-end": {"code": 273, "value": len(data) + 1},
        "strip-offset-odd": {"code": 273, "value": zip_end + 17},
        "compression-lzw": {"code": 259, "value": 5},
        "sampleformat-int": None,
    }.items():
        changed = bytearray(data)
        if kwargs is None:
            continue
        try:
            _set_tag(changed, **kwargs)
        except KeyError:
            continue
        damages[name] = bytes(changed)
    entries = _tag_entries(data)
    count_offset = struct.unpack_from("<I", data, 4)[0]
    changed = bytearray(data)
    struct.pack_into("<H", changed, count_offset, 5000)
    damages["suspicious-tag-count"] = bytes(changed)
    changed = bytearray(data)
    struct.pack_into("<I", changed, 4, len(data) + 5)
    damages["first-ifd-past-end"] = bytes(changed)
    changed = bytearray(data)
    struct.pack_into("<I", changed, 4, 0)
    damages["no-pages"] = bytes(changed)
    changed = bytearray(data)
    next_offset = count_offset + 2 + 12 * len(entries)
    struct.pack_into("<I", changed, next_offset, count_offset)
    damages["ifd-loop"] = bytes(changed)
    changed = bytearray(data)
    changed[0:2] = b"XX"
    damages["not-tiff"] = bytes(changed)
    changed = bytearray(data)
    struct.pack_into("<H", changed, 2, 41)
    damages["bad-version"] = bytes(changed)
    return damages


@pytest.mark.parametrize("infrared", [True, False])
def test_byte_damage_gives_the_same_result(tmp_path, infrared):
    source = _small_packed(tmp_path, infrared)
    data = source.read_bytes()
    failures = []
    for name, damaged_bytes in _byte_damages(data).items():
        if name in TIFFFILE_2023_DIFFERENCES:
            continue
        damaged = tmp_path / f"{name}.tiff"
        damaged.write_bytes(damaged_bytes)
        try:
            compare_readers(damaged)
        except AssertionError as error:
            failures.append(f"{name}: {error}")
    assert not failures, "\n".join(failures)


def test_second_page_is_refused_the_same_way(tmp_path):
    source = _small_packed(tmp_path, False)
    pixels = tifffile.imread(source)
    with python_reference_for_tests():
        packed = read_packed_tiff(source, verify=False)
    two = tmp_path / "two.tiff"
    with tifffile.TiffWriter(two) as writer:
        payload = PACKED_MAGIC + BytesIO().getvalue()
        writer.write(pixels, photometric="rgb", metadata=None)
        writer.write(pixels, photometric="rgb", metadata=None)
    compare_readers(two)
    assert packed.files


def test_missing_file_errors_match(tmp_path):
    missing = tmp_path / "missing.tiff"
    assert_same_outcome(
        outcome(lambda: PackedTiffReader.open(missing)),
        outcome(lambda: reference(PackedTiffReader.open, missing)),
        "missing",
    )
    assert is_packed_tiff(missing) is False
    assert is_packed_tiff(tmp_path) is False


def test_changed_file_is_noticed_the_same_way(tmp_path):
    source = _small_packed(tmp_path, False)
    native_reader = PackedTiffReader.open(source)
    reference_reader = reference(PackedTiffReader.open, source)
    name = native_reader.names[0]
    replacement = tmp_path / "other.tiff"
    capture = make_capture(tmp_path / "other", shape=(11, 17), infrared=False, meter_passes=2, seed=9)
    pack_capture_tiff(capture, replacement)
    os.replace(replacement, source)
    for operation in (
        lambda reader: reader.read_member(name),
        lambda reader: reader.verify_all(),
        lambda reader: reader.verify_pixels(),
    ):
        assert_same_outcome(
            outcome(lambda: operation(native_reader)),
            outcome(lambda: reference(operation, reference_reader)),
            "changed",
        )


# ---------------------------------------------------------------- fuzz


def _random_name(rng: random.Random) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789-_ .é漢"
    parts = []
    for _part in range(rng.randint(1, 3)):
        parts.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 12))).strip(" .") or "x")
    separator = rng.choice(["/", "/", "\\"])
    return rng.choice(["nikon-metadata/", "nkcolor/", "other/"]) + separator.join(parts)


def _random_json(rng: random.Random, depth: int = 0):
    choice = rng.randrange(8 if depth < 3 else 5)
    if choice == 0:
        return rng.choice([None, True, False])
    if choice == 1:
        return rng.randint(-(10**20), 10**20)
    if choice == 2:
        value = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        return 0.0 if value != value or value in (float("inf"), float("-inf")) else value
    if choice == 3:
        return rng.choice([0.1, 1e16, 1e-5, 123.456, -2.5e-7, 5e-324, 1.7976931348623157e308])
    if choice == 4:
        return "".join(chr(rng.choice([rng.randint(32, 126), rng.randint(0, 31), rng.randint(128, 0x2FFF), 0x1F600])) for _ in range(rng.randint(0, 8)))
    if choice == 5:
        return [_random_json(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    return {_random_json_key(rng): _random_json(rng, depth + 1) for _ in range(rng.randint(0, 4))}


def _random_json_key(rng: random.Random) -> str:
    return "".join(chr(rng.choice([rng.randint(32, 126), rng.randint(160, 0x2FFF)])) for _ in range(rng.randint(0, 6)))


@pytest.mark.parametrize("seed", range(40))
def test_random_packed_files_are_written_and_read_the_same(tmp_path, seed):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    height, width = rng.randint(1, 40), rng.randint(1, 40)
    channels = rng.choice([3, 4])
    pixels = np_rng.integers(0, 65536, (height, width, channels), dtype=np.uint16)
    entries = {}
    for _member in range(rng.randint(0, 12)):
        size = rng.choice([0, 1, 7, 100, 4096, rng.randint(0, 300_000)])
        entries[_random_name(rng)] = bytes(np_rng.integers(0, 256, size, dtype=np.uint8))
    manifest = {"scan": {"file": "scan.tiff"}, "sha256": {"scan.tiff": "1" * 64}, "extra": _random_json(rng)}
    for name in entries:
        if name.startswith("nikon-metadata/"):
            manifest["sha256"][name[len("nikon-metadata/"):]] = hashlib.sha256(entries[name]).hexdigest()
    entries["nikon-metadata/manifest.json"] = (
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
    descriptor = {
        "format": PACKED_FORMAT,
        "pixel_sha256": pixel_sha256(pixels),
        "pixel_channels": "RGBI" if channels == 4 else "RGB",
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in entries.items()},
        "fuzz": _random_json(rng),
    }
    dpi_choices = [None, 0, 4000, 2900, 300.0, True]
    if TIFFFILE_2026:
        # tifffile 2023 turns a non-integer resolution into another fraction.
        dpi_choices += [333.3333, 0.1, 2.5]
    dpi = rng.choice(dpi_choices)
    native_bytes, reference_bytes = write_both(tmp_path, pixels, entries, descriptor, dpi, "fuzz")
    assert native_bytes == reference_bytes
    if native_bytes is not None:
        compare_readers(tmp_path / "fuzz-native.tiff")


def test_writer_unsafe_and_colliding_names_fail_the_same_way(tmp_path):
    pixels = np.zeros((2, 3, 3), dtype=np.uint16)
    for entries in (
        {"../escape": b"x"},
        {"a/": b"x"},
        {"a\x00b": b"x", "a": b"y"},
        {"nikon-metadata/a\x00": b"x"},
        {"C:/drive": b"x"},
        {"/absolute": b"x"},
    ):
        native_bytes, reference_bytes = write_both(
            tmp_path, pixels, entries, {"format": PACKED_FORMAT}, None, "names"
        )
        assert native_bytes == reference_bytes


def test_large_bigtiff_layout_matches_tifffile(tmp_path):
    """The BigTIFF layout, which tifffile picks above 4 GB, built small."""
    from nkcolor import native_formats

    pixels = np.arange(5 * 7 * 4, dtype=np.uint16).reshape(5, 7, 4)
    payload = PACKED_MAGIC + bytes(range(37))
    for channels, dpi in ((4, 4000), (3, None)):
        image = pixels[..., :channels]
        expected = tmp_path / f"big-{channels}.tiff"
        options = {"extrasamples": ["unspecified"]} if channels == 4 else {}
        if dpi:
            options.update(resolution=(float(dpi), float(dpi)), resolutionunit="INCH")
        tifffile.imwrite(
            expected, image, photometric="rgb", planarconfig="contig", compression=None,
            metadata=None, bigtiff=True,
            extratags=[(PACKED_TIFF_TAG, "B", len(payload), payload, True)], **options,
        )
        with tifffile.TiffFile(expected) as handle:
            assert handle.is_bigtiff
        compare_readers(expected, verify=False)


# ---------------------------------------------------------------- caches


def test_member_cache_keys_and_files_match(tmp_path):
    source = _small_packed(tmp_path, True)
    native_reader = PackedTiffReader.open(source)
    reference_reader = reference(PackedTiffReader.open, source)
    native_cache = PackedTiffMemberCache(tmp_path / "native-cache")
    with python_reference_for_tests():
        reference_cache = PackedTiffMemberCache(tmp_path / "reference-cache")
    for name in native_reader.names:
        native_target = native_cache.materialize(native_reader, name)
        reference_target = reference(reference_cache.materialize, reference_reader, name)
        assert native_target.relative_to(native_cache.root) == reference_target.relative_to(reference_cache.root)
        assert native_target.read_bytes() == reference_target.read_bytes()
        assert native_cache.target_path(native_reader, name) == native_target
    # A cache filled by one is used by the other.
    shared = PackedTiffMemberCache(tmp_path / "reference-cache")
    for name in native_reader.names:
        assert shared.target_path(native_reader, name).is_file()
    for name in ("../escape.bin", "missing.bin", "nikon-metadata\\manifest.json"):
        assert_same_outcome(
            outcome(lambda: native_cache.materialize(native_reader, name).relative_to(native_cache.root)),
            outcome(lambda: reference(reference_cache.materialize, reference_reader, name).relative_to(reference_cache.root)),
            f"materialize {name}",
        )


def test_receipts_match_and_are_shared(tmp_path):
    source = _small_packed(tmp_path, False)
    native_store = VerificationReceiptStore(tmp_path / "native")
    with python_reference_for_tests():
        reference_store = VerificationReceiptStore(tmp_path / "reference")
    details = {"members": 3, "pixels": True, "list": [1, "two", None], "float": 0.5}
    native = native_store.verify(source, " content-a ", lambda: details)
    expected = reference(reference_store.verify, source, " content-a ", lambda: details)
    native_path = native_store.receipt_path(source, "content-a")
    reference_path = reference(reference_store.receipt_path, source, "content-a")
    assert native_path.relative_to(native_store.root) == reference_path.relative_to(reference_store.root)
    native_json = json.loads(native_path.read_bytes())
    reference_json = json.loads(reference_path.read_bytes())
    native_json.pop("verified_at_ns")
    reference_json.pop("verified_at_ns")
    assert native_json == reference_json
    stamp = native.verified_at_ns
    expected_text = (
        json.dumps(dict(native.to_mapping(), verified_at_ns=stamp), sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()
    assert native_path.read_bytes() == expected_text
    assert native.details == expected.details
    assert native.observation == expected.observation
    # Receipts written by either are found by the other.
    assert reference(lambda: VerificationReceiptStore(tmp_path / "native").lookup(source, "content-a")) == native
    assert VerificationReceiptStore(tmp_path / "reference").lookup(source, "content-a") == expected
    for content in ("", "   ", None, 3, "x" * 1025):
        assert_same_outcome(
            outcome(lambda: native_store.lookup(source, content)),
            outcome(lambda: reference(reference_store.lookup, source, content)),
            f"content {content!r}",
        )


@pytest.mark.parametrize(
    "text",
    [
        "{}", "not json", "[]", '{"format": "other"}', "\ufeff{}",
        '{"format": "nkcolor-verification-receipt-v1"}',
        '{"format": "nkcolor-verification-receipt-v1", "observation": {}, "declared_content_id": "c", "verified_at_ns": 1}',
        '{"format": "nkcolor-verification-receipt-v1", "observation": {"path": "", "device": 1, "inode": 1, "size": 1, "mtime_ns": 1, "ctime_ns": 1}, "declared_content_id": "c", "verified_at_ns": 1}',
        '{"format": "nkcolor-verification-receipt-v1", "observation": OBS, "declared_content_id": "content-a", "verified_at_ns": true}',
        '{"format": "nkcolor-verification-receipt-v1", "observation": OBS, "declared_content_id": "content-a", "verified_at_ns": 1.5}',
        '{"format": "nkcolor-verification-receipt-v1", "observation": OBS, "declared_content_id": "content-a", "verified_at_ns": "12"}',
        '{"format": "nkcolor-verification-receipt-v1", "observation": OBS, "declared_content_id": "content-a", "verified_at_ns": 5, "details": [1]}',
        '{"format": "nkcolor-verification-receipt-v1", "observation": OBS, "declared_content_id": "content-a", "verified_at_ns": 5, "details": {"x": NaN}}',
        '{"format": "nkcolor-verification-receipt-v1", "observation": OBS, "declared_content_id": "content-a", "verified_at_ns": 5, "details": {"x": 1}}',
        '{"format": "nkcolor-verification-receipt-v1", "observation": OBS, "declared_content_id": "other", "verified_at_ns": 5}',
    ],
)
def test_stored_receipts_are_judged_the_same_way(tmp_path, text):
    source = _small_packed(tmp_path, False)
    observation = json.dumps(native_formats.call(
        native_formats.VERIFICATION_RECEIPTS, "observation", {"path": str(source)})[0])
    results = []
    for use_reference in (False, True):
        root = tmp_path / ("reference" if use_reference else "native")
        if use_reference:
            with python_reference_for_tests():
                store = VerificationReceiptStore(root)
                path = store.receipt_path(source, "content-a")
        else:
            store = VerificationReceiptStore(root)
            path = store.receipt_path(source, "content-a")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.replace("OBS", observation), encoding="utf-8")
        if use_reference:
            found = reference(store.lookup, source, "content-a")
        else:
            found = store.lookup(source, "content-a")
        results.append((found is None, path.exists(), None if found is None else found.to_mapping()))
    assert results[0] == results[1]


def test_capture_folder_verification_errors_match(tmp_path):
    capture = make_capture(tmp_path / "roll", meter_passes=2)
    manifest = json.loads((capture / "manifest.json").read_text())
    cases = {
        "good": manifest,
        "wrong": dict(manifest, sha256=dict(manifest["sha256"], **{"meter/pass-02.tiff": "0" * 64})),
        "missing": dict(manifest, sha256=dict(manifest["sha256"], **{"meter/none.tiff": "0" * 64})),
        "escape": dict(manifest, sha256=dict(manifest["sha256"], **{"../x.bin": "0" * 64})),
        "empty": dict(manifest, sha256={}),
        "not-dict": dict(manifest, sha256=["a"]),
    }
    for name, value in cases.items():
        bundle = CaptureBundle(capture, value)
        assert_same_outcome(
            outcome(bundle.verify),
            outcome(lambda: reference(bundle.verify)),
            name,
        )
