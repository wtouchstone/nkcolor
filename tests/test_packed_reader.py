import hashlib
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import tifffile

from nkcolor.native_core import python_reference_for_tests
from nkcolor.packed_reader import PackedTiffReader
from nkcolor.packed_tiff import (
    PACKED_FORMAT,
    PACKED_MAGIC,
    PACKED_TIFF_TAG,
    read_packed_tiff,
)


@pytest.fixture
def python_reference():
    """Run the Python reference. These tests watch its internal calls; the
    native reader gives the same results (``test_packed_native_parity.py``)."""
    with python_reference_for_tests():
        yield


def _pixel_hash(image: np.ndarray) -> str:
    pixels = np.ascontiguousarray(image)
    digest = hashlib.sha256()
    digest.update(str(pixels.dtype).encode("ascii"))
    digest.update(np.asarray(pixels.shape, dtype="<u8").tobytes())
    digest.update(memoryview(pixels).cast("B"))
    return digest.hexdigest()


def _write_fixture(
    path: Path,
    *,
    compression: int = zipfile.ZIP_STORED,
    old_backslashes: bool = False,
    bad_member_hash: bool = False,
    bad_pixel_hash: bool = False,
    extra_entries=(),
):
    pixels = np.arange(20 * 30 * 3, dtype=np.uint16).reshape(20, 30, 3)
    evidence = (b"large evidence block" * 150_000) + b"end"
    small = b'{"edit":true}\n'
    slash = "\\" if old_backslashes else "/"
    manifest_name = f"nikon-metadata{slash}manifest.json"
    evidence_name = f"nikon-metadata{slash}evidence{slash}large.bin"
    app_name = f"nkcolor{slash}edits.json"
    manifest_evidence_name = f"evidence{slash}large.bin"
    manifest = {
        "format": "nkcolor-capture-v1",
        "scan": {"file": "scan.tiff"},
        "evidence": [manifest_evidence_name],
        "sha256": {
            "scan.tiff": "1" * 64,
            manifest_evidence_name: hashlib.sha256(evidence).hexdigest(),
        },
    }
    manifest_bytes = (
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    bodies = {
        manifest_name: manifest_bytes,
        evidence_name: evidence,
        app_name: small,
    }
    descriptor_hashes = {
        name: hashlib.sha256(body).hexdigest() for name, body in bodies.items()
    }
    if bad_member_hash:
        descriptor_hashes[evidence_name] = "0" * 64
    descriptor = {
        "format": PACKED_FORMAT,
        "pixel_sha256": "0" * 64 if bad_pixel_hash else _pixel_hash(pixels),
        "sha256": descriptor_hashes,
    }
    descriptor_bytes = json.dumps(
        descriptor, sort_keys=True, separators=(",", ":")
    ).encode()
    entries = [("packed.json", descriptor_bytes), *bodies.items(), *extra_entries]

    output = BytesIO()
    with zipfile.ZipFile(output, "w", compression=compression, allowZip64=True) as archive:
        for name, body in entries:
            archive.writestr(name, body, compress_type=compression)
    payload = PACKED_MAGIC + output.getvalue()
    tifffile.imwrite(
        path,
        pixels,
        photometric="rgb",
        metadata=None,
        compression=None,
        extratags=[(PACKED_TIFF_TAG, "B", len(payload), payload, True)],
    )
    return pixels, evidence, small


def test_open_reads_only_metadata_and_never_decodes_pixels_or_tag_value(
    tmp_path, monkeypatch, python_reference
):
    path = tmp_path / "lazy.tiff"
    _write_fixture(path)
    opened = []
    original_open = zipfile.ZipFile.open
    original_value = tifffile.TiffTag.value

    def observed_open(self, name, *args, **kwargs):
        opened.append(name.filename if isinstance(name, zipfile.ZipInfo) else name)
        return original_open(self, name, *args, **kwargs)

    def guarded_value(tag):
        if tag.code == PACKED_TIFF_TAG:
            raise AssertionError("the private tag body was materialized")
        return original_value.fget(tag)

    def unexpected_pixels(*_args, **_kwargs):
        raise AssertionError("the visible TIFF pixels were decoded")

    monkeypatch.setattr(zipfile.ZipFile, "open", observed_open)
    monkeypatch.setattr(tifffile.TiffTag, "value", property(guarded_value))
    monkeypatch.setattr(tifffile.TiffPage, "asarray", unexpected_pixels)

    reader = PackedTiffReader.open(path)

    assert set(opened) == {"packed.json", "nikon-metadata/manifest.json"}
    assert "nikon-metadata/evidence/large.bin" in reader.names
    assert reader.members["nikon-metadata/evidence/large.bin"].size > 2_000_000


def test_compatibility_reader_does_not_materialize_the_private_tag(tmp_path, monkeypatch):
    path = tmp_path / "compatibility.tiff"
    _write_fixture(path)
    original_value = tifffile.TiffTag.value

    def guarded_value(tag):
        if tag.code == PACKED_TIFF_TAG:
            raise AssertionError("the private tag body was materialized")
        return original_value.fget(tag)

    monkeypatch.setattr(tifffile.TiffTag, "value", property(guarded_value))

    packed = read_packed_tiff(path, verify=False)

    assert set(packed.files) == set(PackedTiffReader.open(path).names)


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_selective_member_read_supports_stored_and_compressed_archives(
    tmp_path, monkeypatch, compression, python_reference
):
    path = tmp_path / f"packed-{compression}.tiff"
    _pixels, evidence, _small = _write_fixture(path, compression=compression)
    opened = []
    original_open = zipfile.ZipFile.open

    def observed_open(self, name, *args, **kwargs):
        opened.append(name.filename if isinstance(name, zipfile.ZipInfo) else name)
        return original_open(self, name, *args, **kwargs)

    reader = PackedTiffReader.open(path)
    monkeypatch.setattr(zipfile.ZipFile, "open", observed_open)

    assert reader.read_member("nikon-metadata/evidence/large.bin") == evidence
    assert opened == ["nikon-metadata/evidence/large.bin"]
    assert reader.members["nikon-metadata/evidence/large.bin"].compression == compression
    assert reader.identity.path == str(path.resolve())
    assert reader.identity.size == path.stat().st_size


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_native_member_read_supports_stored_and_compressed_archives(tmp_path, compression):
    path = tmp_path / f"packed-{compression}.tiff"
    _pixels, evidence, _small = _write_fixture(path, compression=compression)

    reader = PackedTiffReader.open(path)

    assert reader.read_member("nikon-metadata/evidence/large.bin") == evidence
    assert reader.members["nikon-metadata/evidence/large.bin"].compression == compression
    assert reader.identity.path == str(path.resolve())
    assert reader.identity.size == path.stat().st_size


def test_old_backslash_paths_are_normalized_and_remain_readable(tmp_path):
    path = tmp_path / "old-windows.tiff"
    _pixels, evidence, _small = _write_fixture(path, old_backslashes=True)

    reader = PackedTiffReader.open(path)

    assert "nikon-metadata/evidence/large.bin" in reader.names
    assert "evidence/large.bin" in reader.capture_manifest["sha256"]
    assert (
        reader.read_member("nikon-metadata\\evidence\\large.bin") == evidence
    )


def test_member_verification_finds_hash_corruption_and_can_be_disabled(tmp_path):
    path = tmp_path / "bad-member-hash.tiff"
    _pixels, evidence, _small = _write_fixture(path, bad_member_hash=True)
    reader = PackedTiffReader.open(path)

    assert reader.read_member("nikon-metadata/evidence/large.bin", verify=False) == evidence
    with pytest.raises(
        ValueError,
        match="packed TIFF data hash mismatch: nikon-metadata/evidence/large.bin",
    ):
        reader.read_member("nikon-metadata/evidence/large.bin")
    with pytest.raises(
        ValueError,
        match="packed TIFF data hash mismatch: nikon-metadata/evidence/large.bin",
    ):
        reader.verify_all(include_pixels=False)


def test_verify_all_streams_member_bodies_in_bounded_reads(
    tmp_path, monkeypatch, python_reference
):
    path = tmp_path / "streamed.tiff"
    _write_fixture(path, compression=zipfile.ZIP_DEFLATED)
    reader = PackedTiffReader.open(path)
    requested_sizes = []
    original_read = zipfile.ZipExtFile.read

    def observed_read(self, size=-1):
        requested_sizes.append(size)
        return original_read(self, size)

    monkeypatch.setattr(zipfile.ZipExtFile, "read", observed_read)

    reader.verify_all(include_pixels=False)

    assert requested_sizes
    assert -1 not in requested_sizes
    assert max(requested_sizes) <= 1024 * 1024


def test_verify_all_optionally_verifies_visible_pixels(tmp_path, monkeypatch, python_reference):
    path = tmp_path / "bad-pixel-hash.tiff"
    _write_fixture(path, bad_pixel_hash=True)
    reader = PackedTiffReader.open(path)
    original_asarray = tifffile.TiffPage.asarray
    decoded = []

    def observed_asarray(self, *args, **kwargs):
        decoded.append(self.index)
        return original_asarray(self, *args, **kwargs)

    monkeypatch.setattr(tifffile.TiffPage, "asarray", observed_asarray)
    reader.verify_all(include_pixels=False)
    assert decoded == []
    with pytest.raises(ValueError, match="packed TIFF pixel hash mismatch"):
        reader.verify_all(include_pixels=True)
    assert decoded == [0]


def test_native_verify_all_checks_pixels_only_when_asked(tmp_path):
    path = tmp_path / "bad-pixel-hash.tiff"
    _write_fixture(path, bad_pixel_hash=True)
    reader = PackedTiffReader.open(path)

    reader.verify_all(include_pixels=False)
    with pytest.raises(ValueError, match="packed TIFF pixel hash mismatch"):
        reader.verify_all(include_pixels=True)


@pytest.mark.parametrize(
    "extra_entries, message",
    [
        ((("../escape.bin", b"unsafe"),), "unsafe packed TIFF path"),
        (
            (
                ("nikon-metadata/duplicate.bin", b"one"),
                ("nikon-metadata\\duplicate.bin", b"two"),
            ),
            "the packed TIFF contains duplicate paths",
        ),
    ],
)
def test_open_rejects_unsafe_and_duplicate_archive_paths(
    tmp_path, extra_entries, message
):
    path = tmp_path / "unsafe.tiff"
    _write_fixture(path, extra_entries=extra_entries)

    with pytest.raises(ValueError, match=message):
        PackedTiffReader.open(path)


def test_open_rejects_a_file_list_that_differs_from_the_descriptor(tmp_path):
    path = tmp_path / "unexpected.tiff"
    _write_fixture(path, extra_entries=(("nikon-metadata/unexpected.bin", b"extra"),))

    with pytest.raises(
        ValueError, match="the packed TIFF file list does not match its manifest"
    ):
        PackedTiffReader.open(path)


def test_open_preserves_plain_image_and_missing_tag_errors(tmp_path):
    wrong_pixels = np.zeros((4, 5), dtype=np.uint16)
    wrong = tmp_path / "wrong.tiff"
    tifffile.imwrite(wrong, wrong_pixels)
    with pytest.raises(
        ValueError, match="must contain one 16-bit RGB or RGBI image"
    ):
        PackedTiffReader.open(wrong)

    plain = tmp_path / "plain.tiff"
    tifffile.imwrite(plain, np.zeros((4, 5, 3), dtype=np.uint16), photometric="rgb")
    with pytest.raises(ValueError, match="the TIFF has no nkcolor packed data"):
        PackedTiffReader.open(plain)
