from __future__ import annotations

import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pytest
import tifffile

from nkcolor.capture import CaptureBundle
from nkcolor.native_core import python_reference_for_tests
from nkcolor.packed_reader import PackedTiffReader
from nkcolor.packed_reader_reference import PackedTiffReader as ReferenceReader
from nkcolor.packed_tiff import PACKED_FORMAT, PACKED_MAGIC, PACKED_TIFF_TAG


@pytest.fixture
def python_reference():
    """Run the Python reference: the test watches or replaces its internal
    calls. The native code gives the same files (``test_packed_native_parity.py``)."""
    with python_reference_for_tests():
        yield


FIRST_RELATIVE = "evidence/first.bin"
SECOND_RELATIVE = "evidence/second.bin"
FIRST_MEMBER = f"nikon-metadata/{FIRST_RELATIVE}"
SECOND_MEMBER = f"nikon-metadata/{SECOND_RELATIVE}"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pixel_sha256(image: np.ndarray) -> str:
    pixels = np.ascontiguousarray(image)
    digest = hashlib.sha256()
    digest.update(str(pixels.dtype).encode("ascii"))
    digest.update(np.asarray(pixels.shape, dtype="<u8").tobytes())
    digest.update(memoryview(pixels).cast("B"))
    return digest.hexdigest()


def _write_packed(path: Path) -> tuple[bytes, bytes]:
    pixels = np.arange(12 * 16 * 3, dtype=np.uint16).reshape(12, 16, 3)
    first = b"first selectively loaded member"
    second = b"second member must remain untouched"
    scan_digest = "1" * 64
    manifest = {
        "format": "nkcolor-capture-v1",
        "scan": {"file": "scan.tiff"},
        "evidence": [FIRST_RELATIVE, SECOND_RELATIVE],
        "sha256": {
            "scan.tiff": scan_digest,
            FIRST_RELATIVE: _sha256(first),
            SECOND_RELATIVE: _sha256(second),
        },
    }
    manifest_bytes = (
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    members = {
        "nikon-metadata/manifest.json": manifest_bytes,
        FIRST_MEMBER: first,
        SECOND_MEMBER: second,
    }
    descriptor = {
        "format": PACKED_FORMAT,
        "source_scan_sha256": scan_digest,
        "pixel_sha256": _pixel_sha256(pixels),
        "sha256": {name: _sha256(body) for name, body in members.items()},
    }
    archive_bytes = BytesIO()
    with zipfile.ZipFile(
        archive_bytes, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True
    ) as archive:
        archive.writestr(
            "packed.json",
            json.dumps(descriptor, sort_keys=True, separators=(",", ":")),
        )
        for name, body in members.items():
            archive.writestr(name, body)
    payload = PACKED_MAGIC + archive_bytes.getvalue()
    tifffile.imwrite(
        path,
        pixels,
        photometric="rgb",
        metadata=None,
        compression=None,
        extratags=[(PACKED_TIFF_TAG, "B", len(payload), payload, True)],
    )
    return first, second


def _member_files(cache_root: Path) -> list[Path]:
    return sorted(cache_root.rglob("*.member")) if cache_root.exists() else []


def test_verified_packed_load_does_not_materialize_evidence(tmp_path):
    packed = tmp_path / "frame.tiff"
    _write_packed(packed)
    cache_root = tmp_path / "cache"

    bundle = CaptureBundle.load(packed, verify=True, cache_root=cache_root)

    assert bundle.manifest["evidence"] == [FIRST_RELATIVE, SECOND_RELATIVE]
    assert _member_files(cache_root) == []


def test_native_read_bytes_and_path_cache_only_the_requested_member(tmp_path):
    packed = tmp_path / "frame.tiff"
    first, _second = _write_packed(packed)
    cache_root = tmp_path / "cache"
    bundle = CaptureBundle.load(packed, verify=False, cache_root=cache_root)
    assert _member_files(cache_root) == []

    assert bundle.read_bytes(FIRST_RELATIVE) == first
    assert len(_member_files(cache_root)) == 1
    materialized = bundle.path(FIRST_RELATIVE)
    assert materialized.read_bytes() == first
    assert _member_files(cache_root) == [materialized]


def test_native_receipt_skips_repeat_work_and_file_change_invalidates_it(tmp_path):
    packed = tmp_path / "frame.tiff"
    _write_packed(packed)
    cache_root = tmp_path / "cache"

    CaptureBundle.load(packed, verify=True, cache_root=cache_root)
    receipts = list(cache_root.rglob("*.json"))
    assert len(receipts) == 1
    stamp = json.loads(receipts[0].read_text())["verified_at_ns"]
    CaptureBundle.load(packed, verify=True, cache_root=cache_root)
    assert json.loads(receipts[0].read_text())["verified_at_ns"] == stamp
    assert json.loads(receipts[0].read_text())["details"] == {"members": 3, "pixels": True}

    replacement = tmp_path / "replacement.tiff"
    _write_packed(replacement)
    os.replace(replacement, packed)
    CaptureBundle.load(packed, verify=True, cache_root=cache_root)

    assert len(list(cache_root.rglob("*.json"))) == 2


def test_read_bytes_caches_only_the_requested_packed_member(
    tmp_path, monkeypatch, python_reference
):
    packed = tmp_path / "frame.tiff"
    first, _second = _write_packed(packed)
    cache_root = tmp_path / "cache"
    reads = []
    original_read = ReferenceReader.read_member

    def observed_read(self, name, *args, **kwargs):
        reads.append(name)
        return original_read(self, name, *args, **kwargs)

    monkeypatch.setattr(ReferenceReader, "read_member", observed_read)
    bundle = CaptureBundle.load(packed, verify=False, cache_root=cache_root)
    assert reads == []

    assert bundle.read_bytes(FIRST_RELATIVE) == first
    assert reads == [FIRST_MEMBER]
    assert len(_member_files(cache_root)) == 1


def test_path_materializes_only_the_requested_packed_member(
    tmp_path, monkeypatch, python_reference
):
    packed = tmp_path / "frame.tiff"
    first, _second = _write_packed(packed)
    cache_root = tmp_path / "cache"
    reads = []
    original_read = ReferenceReader.read_member

    def observed_read(self, name, *args, **kwargs):
        reads.append(name)
        return original_read(self, name, *args, **kwargs)

    monkeypatch.setattr(ReferenceReader, "read_member", observed_read)
    bundle = CaptureBundle.load(packed, verify=False, cache_root=cache_root)

    materialized = bundle.path(FIRST_RELATIVE)

    assert materialized.read_bytes() == first
    assert reads == [FIRST_MEMBER]
    assert _member_files(cache_root) == [materialized]
    assert SECOND_MEMBER not in reads


def test_repeated_loads_reuse_a_persistent_materialized_member(
    tmp_path, monkeypatch
):
    packed = tmp_path / "frame.tiff"
    first, _second = _write_packed(packed)
    cache_root = tmp_path / "cache"
    first_bundle = CaptureBundle.load(packed, verify=False, cache_root=cache_root)
    assert first_bundle.read_bytes(FIRST_RELATIVE) == first
    first_path = _member_files(cache_root)[0]

    def unexpected_read(*_args, **_kwargs):
        raise AssertionError("the cached member was read from the packed TIFF again")

    monkeypatch.setattr(PackedTiffReader, "read_member", unexpected_read)
    second_bundle = CaptureBundle.load(packed, verify=False, cache_root=cache_root)
    assert second_bundle.read_bytes(FIRST_RELATIVE) == first
    second_path = _member_files(cache_root)[0]

    assert second_path == first_path
    assert second_path.read_bytes() == first
    assert _member_files(cache_root) == [first_path]


def test_verification_receipt_skips_repeat_work_and_file_change_invalidates_it(
    tmp_path, monkeypatch, python_reference
):
    packed = tmp_path / "frame.tiff"
    _write_packed(packed)
    cache_root = tmp_path / "cache"
    calls = []
    original_verify = ReferenceReader.verify_all

    def observed_verify(self, *args, **kwargs):
        calls.append(self.identity)
        return original_verify(self, *args, **kwargs)

    monkeypatch.setattr(ReferenceReader, "verify_all", observed_verify)

    CaptureBundle.load(packed, verify=True, cache_root=cache_root)
    CaptureBundle.load(packed, verify=True, cache_root=cache_root)
    assert len(calls) == 1

    replacement = tmp_path / "replacement.tiff"
    _write_packed(replacement)
    os.replace(replacement, packed)
    CaptureBundle.load(packed, verify=True, cache_root=cache_root)

    assert len(calls) == 2
    assert calls[0] != calls[1]
    assert len(list(cache_root.rglob("*.json"))) == 2
