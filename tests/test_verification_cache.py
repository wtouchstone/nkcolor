from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import pytest

import nkcolor.verification_cache as verification_cache
import nkcolor.verification_cache_reference as verification_cache_reference
from nkcolor.native_core import python_reference_for_tests
from nkcolor.verification_cache import (
    FileObservation,
    RECEIPT_FORMAT,
    VerificationReceiptStore,
)


@pytest.fixture
def python_reference():
    """Run the Python reference: the test watches or replaces its internal
    calls. The native code gives the same files (``test_packed_native_parity.py``)."""
    with python_reference_for_tests():
        yield


def _source(tmp_path: Path, contents: bytes = b"packed tiff bytes") -> Path:
    path = tmp_path / "frame-01.tiff"
    path.write_bytes(contents)
    return path


def test_file_observation_records_the_complete_required_identity(tmp_path):
    source = _source(tmp_path)
    observation = FileObservation.capture(source)
    status = source.resolve().stat()

    assert observation.to_mapping() == {
        "path": str(source.resolve()),
        "device": status.st_dev,
        "inode": status.st_ino,
        "size": status.st_size,
        "mtime_ns": status.st_mtime_ns,
        "ctime_ns": status.st_ctime_ns,
    }


def test_lookup_miss_does_not_create_a_receipt(tmp_path):
    source = _source(tmp_path)
    store = VerificationReceiptStore(tmp_path / "receipts")

    assert store.lookup(source, "content-a") is None
    assert not (tmp_path / "receipts").exists()


def test_verify_publishes_only_after_the_callback_succeeds(tmp_path):
    source = _source(tmp_path)
    store = VerificationReceiptStore(tmp_path / "receipts")
    calls = []

    def verify():
        assert store.lookup(source, "content-a") is None
        calls.append("verified")
        return {"members": ["manifest.json"], "pixel_hash": "abc"}

    receipt = store.verify(source, "content-a", verify)

    assert calls == ["verified"]
    assert receipt.declared_content_id == "content-a"
    assert receipt.details["members"] == ("manifest.json",)
    assert store.lookup(source, "content-a") == receipt
    assert json.loads(store.receipt_path(source, "content-a").read_text())["format"] == RECEIPT_FORMAT


def test_a_failed_verifier_publishes_nothing(tmp_path):
    source = _source(tmp_path)
    store = VerificationReceiptStore(tmp_path / "receipts")

    def fail():
        raise ValueError("bad packed data")

    with pytest.raises(ValueError, match="bad packed data"):
        store.verify(source, "content-a", fail)

    assert store.lookup(source, "content-a") is None
    assert not list((tmp_path / "receipts").rglob("*.tmp"))


def test_a_file_change_during_verification_blocks_publication(tmp_path):
    source = _source(tmp_path)
    store = VerificationReceiptStore(tmp_path / "receipts")

    def verify():
        source.write_bytes(b"changed while verification ran")
        return {"verified": True}

    with pytest.raises(RuntimeError, match="changed during verification"):
        store.verify(source, "content-a", verify)

    assert store.lookup(source, "content-a") is None


def test_an_unchanged_lookup_skips_the_verifier(tmp_path):
    source = _source(tmp_path)
    store = VerificationReceiptStore(tmp_path / "receipts")
    first = store.verify(source, "content-a", lambda: {"verified": 1})

    second = store.verify(
        source,
        "content-a",
        lambda: (_ for _ in ()).throw(AssertionError("verifier ran again")),
    )

    assert second == first


def test_declared_content_id_is_part_of_the_cache_key(tmp_path):
    source = _source(tmp_path)
    store = VerificationReceiptStore(tmp_path / "receipts")
    store.verify(source, "content-a", lambda: {"value": "a"})

    assert store.lookup(source, "content-b") is None
    second = store.verify(source, "content-b", lambda: {"value": "b"})
    assert second.details["value"] == "b"
    assert len(list((tmp_path / "receipts").rglob("*.json"))) == 2


def test_atomic_file_replacement_invalidates_the_old_observation(tmp_path):
    source = _source(tmp_path, b"first contents")
    store = VerificationReceiptStore(tmp_path / "receipts")
    first = store.verify(source, "content-a", lambda: {"value": "first"})
    replacement = tmp_path / "replacement.tiff"
    replacement.write_bytes(b"other contents")
    os.replace(replacement, source)

    assert FileObservation.capture(source) != first.observation
    assert store.lookup(source, "content-a") is None
    second = store.verify(source, "content-a", lambda: {"value": "second"})
    assert second.details["value"] == "second"


@pytest.mark.parametrize(
    "replacement",
    [
        b"not json",
        json.dumps({"format": "nkcolor-verification-receipt-v0"}).encode(),
        json.dumps({"format": RECEIPT_FORMAT}).encode(),
    ],
)
def test_corrupt_or_wrong_version_receipt_is_invalidated(tmp_path, replacement):
    source = _source(tmp_path)
    store = VerificationReceiptStore(tmp_path / "receipts")
    store.verify(source, "content-a", lambda: {})
    path = store.receipt_path(source, "content-a")
    path.write_bytes(replacement)

    assert store.lookup(source, "content-a") is None
    assert not path.exists()


def test_oversized_receipt_is_invalidated_without_reading_it(tmp_path, monkeypatch):
    source = _source(tmp_path)
    store = VerificationReceiptStore(tmp_path / "receipts")
    path = store.receipt_path(source, "content-a")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x" * (verification_cache.MAX_RECEIPT_BYTES + 1))

    monkeypatch.setattr(Path, "read_text", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("read oversized receipt")))
    assert store.lookup(source, "content-a") is None
    assert not path.exists()


def test_native_failed_write_keeps_the_prior_receipt_and_leaves_no_temporary_file(tmp_path):
    source = _source(tmp_path)
    store = VerificationReceiptStore(tmp_path / "receipts")
    first = store.verify(source, "content-a", lambda: {"version": 1})
    receipt_path = store.receipt_path(source, "content-a")
    original = receipt_path.read_bytes()
    if os.name == "nt":
        # Windows ignores POSIX directory execute/write bits; a read-only
        # receipt makes the atomic replace fail with PermissionDenied.
        receipt_path.chmod(0o400)
    else:
        receipt_path.parent.chmod(0o500)
    try:
        with pytest.raises(OSError):
            store.verify(source, "content-a", lambda: {"version": 2}, force=True)
    finally:
        if os.name == "nt":
            receipt_path.chmod(0o600)
        else:
            receipt_path.parent.chmod(0o700)

    assert receipt_path.read_bytes() == original
    assert store.lookup(source, "content-a") == first
    assert not list(receipt_path.parent.glob("*.tmp"))


def test_failed_atomic_replace_keeps_the_prior_receipt_and_removes_temporary_file(
    tmp_path, monkeypatch, python_reference
):
    source = _source(tmp_path)
    store = VerificationReceiptStore(tmp_path / "receipts")
    first = store.verify(source, "content-a", lambda: {"version": 1})
    receipt_path = store.receipt_path(source, "content-a")
    original = receipt_path.read_bytes()

    monkeypatch.setattr(verification_cache_reference.os, "replace", lambda *_args: (_ for _ in ()).throw(OSError("replace failed")))
    with pytest.raises(OSError, match="replace failed"):
        store.verify(source, "content-a", lambda: {"version": 2}, force=True)

    assert receipt_path.read_bytes() == original
    assert store.lookup(source, "content-a") == first
    assert not list(receipt_path.parent.glob("*.tmp"))


def test_concurrent_callers_publish_one_complete_receipt(tmp_path):
    source = _source(tmp_path)
    store = VerificationReceiptStore(tmp_path / "receipts")
    calls = []
    calls_lock = __import__("threading").Lock()

    def verify():
        with calls_lock:
            calls.append(1)
        return {"complete": True}

    with ThreadPoolExecutor(max_workers=12) as executor:
        receipts = list(executor.map(lambda _index: store.verify(source, "content-a", verify), range(24)))

    assert len(calls) == 1
    assert all(receipt == receipts[0] for receipt in receipts)
    assert store.lookup(source, "content-a") == receipts[0]
    assert len(list((tmp_path / "receipts").rglob("*.json"))) == 1
    assert not list((tmp_path / "receipts").rglob("*.tmp"))


def test_receipt_details_are_immutable_and_returned_copies_are_independent(tmp_path):
    source = _source(tmp_path)
    store = VerificationReceiptStore(tmp_path / "receipts")
    details = {"members": ["a", "b"], "manifest": {"format": "v1"}}
    receipt = store.verify(source, "content-a", lambda: details)
    details["members"].append("changed")

    assert receipt.details["members"] == ("a", "b")
    with pytest.raises(TypeError):
        receipt.details["manifest"]["format"] = "changed"  # type: ignore[index]
    mapped = receipt.to_mapping()
    mapped["details"]["members"].append("local")
    assert receipt.details["members"] == ("a", "b")


@pytest.mark.parametrize("content_id", ["", "   ", None, 3, "x" * 1025])
def test_declared_content_id_is_validated(tmp_path, content_id):
    source = _source(tmp_path)
    store = VerificationReceiptStore(tmp_path / "receipts")
    with pytest.raises((TypeError, ValueError), match="declared content ID"):
        store.lookup(source, content_id)
