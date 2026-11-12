"""Persistent receipts for completed packed-file verification.

The store runs in the native library (2026-11-11, ``native/src/formats``),
with the same receipt files and JSON bytes as the Python reference in
``verification_cache_reference``. A test can select the reference with
``native_core.python_reference_for_tests()``.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Callable, Dict, Mapping, Optional

from . import native_formats
from .native_formats import VERIFICATION_RECEIPTS
from . import verification_cache_reference as _reference
from .verification_cache_reference import (
    MAX_RECEIPT_BYTES,
    RECEIPT_FORMAT,
    FileObservation,
    VerificationReceipt,
    _freeze,
    _thaw,
)

__all__ = [
    "MAX_RECEIPT_BYTES",
    "RECEIPT_FORMAT",
    "FileObservation",
    "VerificationReceipt",
    "VerificationReceiptStore",
]


def _receipt(mapping: Optional[Mapping[str, object]]) -> Optional[VerificationReceipt]:
    """A receipt from the native answer, which the native code has checked."""
    if mapping is None:
        return None
    observation = dict(mapping["observation"])
    return VerificationReceipt(
        observation=FileObservation(
            path=str(observation["path"]),
            device=int(observation["device"]),
            inode=int(observation["inode"]),
            size=int(observation["size"]),
            mtime_ns=int(observation["mtime_ns"]),
            ctime_ns=int(observation["ctime_ns"]),
        ),
        declared_content_id=str(mapping["declared_content_id"]),
        verified_at_ns=int(mapping["verified_at_ns"]),
        details=_freeze(mapping.get("details", {}), "verification receipt details"),
    )


class VerificationReceiptStore:
    """Store receipts outside packed files after successful verification."""

    _locks_guard = threading.Lock()
    _locks: Dict[str, threading.Lock] = {}

    def __init__(self, root: Path):
        if native_formats.native_for(VERIFICATION_RECEIPTS) is None:
            self._reference = _reference.VerificationReceiptStore(root)
            self.root = self._reference.root
            return
        self._reference = None
        answer, _data = native_formats.call(
            VERIFICATION_RECEIPTS, "cache_root", {"root": native_formats.path_text(root)}
        )
        self.root = Path(answer["path"])

    @classmethod
    def _lock_for(cls, key: str) -> threading.Lock:
        with cls._locks_guard:
            return cls._locks.setdefault(key, threading.Lock())

    def _call(self, op: str, **fields):
        answer, _data = native_formats.call(
            VERIFICATION_RECEIPTS, op, {"root": str(self.root), **fields}
        )
        return answer

    def receipt_path(self, path: Path, declared_content_id: str) -> Path:
        if self._reference is not None:
            return self._reference.receipt_path(path, declared_content_id)
        answer = self._call(
            "receipt_path",
            path=native_formats.path_text(path),
            content_id=declared_content_id,
        )
        return Path(answer["path"])

    def lookup(self, path: Path, declared_content_id: str) -> Optional[VerificationReceipt]:
        if self._reference is not None:
            return self._reference.lookup(path, declared_content_id)
        answer = self._call(
            "receipt_lookup",
            path=native_formats.path_text(path),
            content_id=declared_content_id,
        )
        return _receipt(answer["receipt"])

    def verify(
        self,
        path: Path,
        declared_content_id: str,
        verifier: Callable[[], Optional[Mapping[str, object]]],
        *,
        force: bool = False,
    ) -> VerificationReceipt:
        """Run verifier on a miss and publish only after it returns successfully."""
        if self._reference is not None:
            return self._reference.verify(path, declared_content_id, verifier, force=force)
        located = self._call(
            "receipt_locate",
            path=native_formats.path_text(path),
            content_id=declared_content_id,
        )
        with self._lock_for(located["path"]):
            if not force:
                found = self._call(
                    "receipt_find",
                    observation=located["observation"],
                    content_id=located["content_id"],
                )["receipt"]
                if found is not None:
                    return _receipt(found)
            details = verifier()
            if details is None:
                details = {}
            if not isinstance(details, Mapping):
                raise TypeError("verification details must be an object")
            # The Python values the verifier returned, as JSON values.
            frozen = _freeze(details, "verification details")
            answer = self._call(
                "receipt_finish",
                path=native_formats.path_text(path),
                observation=located["observation"],
                content_id=located["content_id"],
                details=json.loads(json.dumps(_thaw(frozen))),
            )
            return _receipt(answer["receipt"])

    def verify_packed(self, path: Path, declared_content_id: str, reader, *, force: bool = False):
        """``verify`` with ``reader.verify_all()`` as the verifier, in one
        native call when the reader is native (``CaptureBundle.verify``)."""
        state = getattr(reader, "_native_state", None)
        if self._reference is not None or state is None:

            def verify_packed() -> Dict[str, object]:
                reader.verify_all()
                return {"members": len(reader.names), "pixels": True}

            return self.verify(path, declared_content_id, verify_packed, force=force)
        answer = self._call(
            "verify_packed_receipt",
            path=native_formats.path_text(path),
            content_id=declared_content_id,
            state=state,
            force=bool(force),
        )
        return _receipt(answer["receipt"])
