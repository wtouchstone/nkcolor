from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import threading
import zipfile

import numpy as np
import pytest
import tifffile

import nkcolor.member_cache_reference as member_cache_reference
from nkcolor.native_core import python_reference_for_tests
from nkcolor.member_cache import PackedTiffMemberCache
from nkcolor.packed_reader import PackedTiffReader
from nkcolor.packed_tiff import PACKED_FORMAT, PACKED_MAGIC, PACKED_TIFF_TAG


MEMBER_NAME = "nikon-metadata/evidence/tiny.bin"


@pytest.fixture
def python_reference():
    """Run the Python reference: the test watches or replaces its internal
    calls. The native code gives the same files (``test_packed_native_parity.py``)."""
    with python_reference_for_tests():
        yield


def _pixel_hash(image: np.ndarray) -> str:
    pixels = np.ascontiguousarray(image)
    digest = hashlib.sha256()
    digest.update(str(pixels.dtype).encode("ascii"))
    digest.update(np.asarray(pixels.shape, dtype="<u8").tobytes())
    digest.update(memoryview(pixels).cast("B"))
    return digest.hexdigest()


def _write_packed(path: Path, body: bytes = b"tiny member body") -> None:
    pixels = np.arange(4 * 5 * 3, dtype=np.uint16).reshape(4, 5, 3)
    manifest = {
        "format": "nkcolor-capture-v1",
        "scan": {"file": "scan.tiff"},
        "evidence": ["evidence/tiny.bin"],
        "sha256": {
            "scan.tiff": "1" * 64,
            "evidence/tiny.bin": hashlib.sha256(body).hexdigest(),
        },
    }
    manifest_bytes = (
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    bodies = {
        "nikon-metadata/manifest.json": manifest_bytes,
        MEMBER_NAME: body,
    }
    descriptor = {
        "format": PACKED_FORMAT,
        "pixel_sha256": _pixel_hash(pixels),
        "sha256": {
            name: hashlib.sha256(contents).hexdigest()
            for name, contents in bodies.items()
        },
    }
    archive_bytes = BytesIO()
    with zipfile.ZipFile(
        archive_bytes, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True
    ) as archive:
        archive.writestr(
            "packed.json",
            json.dumps(descriptor, sort_keys=True, separators=(",", ":")),
        )
        for name, contents in bodies.items():
            archive.writestr(name, contents)
    payload = PACKED_MAGIC + archive_bytes.getvalue()
    tifffile.imwrite(
        path,
        pixels,
        photometric="rgb",
        metadata=None,
        compression=None,
        extratags=[(PACKED_TIFF_TAG, "B", len(payload), payload, True)],
    )


def _reader(tmp_path: Path, body: bytes = b"tiny member body") -> PackedTiffReader:
    packed = tmp_path / "frame.tiff"
    _write_packed(packed, body)
    return PackedTiffReader.open(packed)


def test_materialize_writes_only_the_requested_verified_member(tmp_path):
    body = b"selected evidence"
    reader = _reader(tmp_path, body)
    cache = PackedTiffMemberCache(tmp_path / "cache")

    target = cache.materialize(reader, MEMBER_NAME)

    assert target.read_bytes() == body
    assert target.relative_to((tmp_path / "cache").resolve())
    assert list((tmp_path / "cache").rglob("*.member")) == [target]
    assert not list((tmp_path / "cache").rglob("*.tmp"))


def test_a_complete_member_is_reused_by_new_reader_and_cache_instances(
    tmp_path, monkeypatch
):
    body = b"persistent evidence"
    reader = _reader(tmp_path, body)
    first = PackedTiffMemberCache(tmp_path / "cache").materialize(
        reader, MEMBER_NAME
    )
    reopened = PackedTiffReader.open(reader.path)

    def unexpected_read(*_args, **_kwargs):
        raise AssertionError("the packed member was read again")

    monkeypatch.setattr(reopened, "read_member", unexpected_read)
    second = PackedTiffMemberCache(tmp_path / "cache").materialize(
        reopened, MEMBER_NAME
    )

    assert second == first
    assert second.read_bytes() == body


@pytest.mark.parametrize("cached", [b"short", b"x" * 20])
def test_an_incomplete_or_hash_mismatched_cache_file_is_replaced(tmp_path, cached):
    body = b"verified member body"
    reader = _reader(tmp_path, body)
    cache = PackedTiffMemberCache(tmp_path / "cache")
    target = cache.target_path(reader, MEMBER_NAME)
    target.parent.mkdir(parents=True)
    target.write_bytes(cached)

    assert cache.materialize(reader, MEMBER_NAME) == target
    assert target.read_bytes() == body


def test_reader_rejects_an_unsafe_member_before_cache_creation(tmp_path):
    reader = _reader(tmp_path)
    cache_root = tmp_path / "cache"

    with pytest.raises(ValueError, match="unsafe packed TIFF path"):
        PackedTiffMemberCache(cache_root).materialize(reader, "../outside.bin")

    assert not cache_root.exists()
    assert not (tmp_path / "outside.bin").exists()


def test_reader_hash_failure_does_not_publish_a_member(tmp_path):
    reader = _reader(tmp_path)
    reader.descriptor["sha256"][MEMBER_NAME] = "0" * 64
    cache = PackedTiffMemberCache(tmp_path / "cache")
    expected_target = cache.target_path(reader, MEMBER_NAME)

    with pytest.raises(ValueError, match="packed TIFF data hash mismatch"):
        cache.materialize(reader, MEMBER_NAME)

    assert not expected_target.exists()
    assert not list((tmp_path / "cache").rglob("*.tmp"))


def test_a_changed_packed_tiff_uses_a_different_target(tmp_path):
    packed = tmp_path / "frame.tiff"
    _write_packed(packed, b"same member")
    first_reader = PackedTiffReader.open(packed)
    cache = PackedTiffMemberCache(tmp_path / "cache")
    first_target = cache.target_path(first_reader, MEMBER_NAME)

    replacement = tmp_path / "replacement.tiff"
    _write_packed(replacement, b"same member")
    os.replace(replacement, packed)
    second_reader = PackedTiffReader.open(packed)
    second_target = cache.target_path(second_reader, MEMBER_NAME)

    assert second_reader.identity != first_reader.identity
    assert second_target != first_target


def test_a_changed_member_digest_uses_a_different_target(tmp_path):
    reader = _reader(tmp_path)
    cache = PackedTiffMemberCache(tmp_path / "cache")
    first_target = cache.target_path(reader, MEMBER_NAME)

    reader.descriptor["sha256"][MEMBER_NAME] = "a" * 64
    second_target = cache.target_path(reader, MEMBER_NAME)

    assert second_target != first_target


def test_a_stale_reader_cannot_return_a_cached_member(tmp_path):
    packed = tmp_path / "frame.tiff"
    _write_packed(packed, b"first")
    reader = PackedTiffReader.open(packed)
    cache = PackedTiffMemberCache(tmp_path / "cache")
    cache.materialize(reader, MEMBER_NAME)
    replacement = tmp_path / "replacement.tiff"
    _write_packed(replacement, b"second")
    os.replace(replacement, packed)

    with pytest.raises(ValueError, match="changed after it was opened"):
        cache.materialize(reader, MEMBER_NAME)


def test_concurrent_callers_read_once_and_publish_one_complete_file(
    tmp_path, monkeypatch, python_reference
):
    body = b"concurrent member"
    reader = _reader(tmp_path, body)
    cache = PackedTiffMemberCache(tmp_path / "cache")
    original_read = reader.read_member
    calls = []
    calls_lock = threading.Lock()

    def observed_read(*args, **kwargs):
        with calls_lock:
            calls.append(1)
        return original_read(*args, **kwargs)

    monkeypatch.setattr(reader, "read_member", observed_read)
    with ThreadPoolExecutor(max_workers=12) as executor:
        results = list(
            executor.map(
                lambda _index: cache.materialize(reader, MEMBER_NAME), range(24)
            )
        )

    assert len(calls) == 1
    assert all(result == results[0] for result in results)
    assert results[0].read_bytes() == body
    assert len(list((tmp_path / "cache").rglob("*.member"))) == 1
    assert not list((tmp_path / "cache").rglob("*.tmp"))


def test_native_concurrent_callers_publish_one_complete_file(tmp_path):
    body = b"concurrent member"
    reader = _reader(tmp_path, body)
    cache = PackedTiffMemberCache(tmp_path / "cache")

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda _index: cache.materialize(reader, MEMBER_NAME), range(24)
            )
        )

    assert all(result == results[0] for result in results)
    assert results[0].read_bytes() == body
    assert len(list((tmp_path / "cache").rglob("*.member"))) == 1
    assert not list((tmp_path / "cache").rglob("*.tmp"))


def test_native_failed_publish_leaves_no_partial_target(tmp_path):
    reader = _reader(tmp_path)
    cache = PackedTiffMemberCache(tmp_path / "cache")
    target = cache.target_path(reader, MEMBER_NAME)
    # A folder in the target's place makes the final rename fail.
    (target / "occupied").mkdir(parents=True)

    with pytest.raises(OSError):
        cache.materialize(reader, MEMBER_NAME)

    assert not target.is_file()
    assert not list((tmp_path / "cache").rglob("*.tmp"))


def test_a_failed_atomic_replace_leaves_no_partial_target(
    tmp_path, monkeypatch, python_reference
):
    reader = _reader(tmp_path)
    cache = PackedTiffMemberCache(tmp_path / "cache")
    target = cache.target_path(reader, MEMBER_NAME)

    def fail_replace(*_args):
        raise OSError("replace failed")

    monkeypatch.setattr(member_cache_reference.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        cache.materialize(reader, MEMBER_NAME)

    assert not target.exists()
    assert not list((tmp_path / "cache").rglob("*.tmp"))


def test_invalid_member_digest_is_rejected_before_publication(tmp_path):
    reader = _reader(tmp_path)
    reader.descriptor["sha256"][MEMBER_NAME] = "not-a-digest"

    with pytest.raises(ValueError, match="valid SHA-256"):
        PackedTiffMemberCache(tmp_path / "cache").materialize(reader, MEMBER_NAME)

    assert not (tmp_path / "cache").exists()
