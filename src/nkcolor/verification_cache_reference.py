"""Persistent receipts for completed packed-file verification.

Python reference (2026-11-11) of the native store in
``nkcolor.verification_cache``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from types import MappingProxyType
from typing import Callable, Dict, Mapping, Optional
import uuid


RECEIPT_FORMAT = "nkcolor-verification-receipt-v1"
MAX_RECEIPT_BYTES = 1024 * 1024


def _freeze(value: object, name: str = "receipt value") -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not (float("-inf") < value < float("inf")):
            raise ValueError(f"{name} must contain finite numbers")
        return value
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError(f"{name} keys must be strings")
        return MappingProxyType(
            {key: _freeze(item, f"{name}.{key}") for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item, name) for item in value)
    raise TypeError(f"{name} must contain JSON values")


def _thaw(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError):
        raise TypeError(f"{name} must be an integer") from None
    if isinstance(value, float) and value != result:
        raise TypeError(f"{name} must be an integer")
    if result < 0:
        raise ValueError(f"{name} must not be negative")
    return result


def _content_id(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("declared content ID must be a string")
    result = value.strip()
    if not result:
        raise ValueError("declared content ID must not be empty")
    if len(result) > 1024:
        raise ValueError("declared content ID is too long")
    return result


@dataclass(frozen=True)
class FileObservation:
    path: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def capture(cls, path: Path) -> "FileObservation":
        resolved = Path(path).expanduser().resolve(strict=True)
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        status = resolved.stat()
        return cls(
            path=str(resolved),
            device=int(status.st_dev),
            inode=int(status.st_ino),
            size=int(status.st_size),
            mtime_ns=int(status.st_mtime_ns),
            ctime_ns=int(status.st_ctime_ns),
        )

    @classmethod
    def from_mapping(cls, value: object) -> "FileObservation":
        if not isinstance(value, Mapping):
            raise TypeError("receipt file observation must be an object")
        required = ("path", "device", "inode", "size", "mtime_ns", "ctime_ns")
        if any(name not in value for name in required):
            raise ValueError("receipt file observation is incomplete")
        path = value["path"]
        if not isinstance(path, str) or not path:
            raise ValueError("receipt file observation path must not be empty")
        return cls(
            path=path,
            device=_integer(value["device"], "receipt device"),
            inode=_integer(value["inode"], "receipt inode"),
            size=_integer(value["size"], "receipt size"),
            mtime_ns=_integer(value["mtime_ns"], "receipt modification time"),
            ctime_ns=_integer(value["ctime_ns"], "receipt change time"),
        )

    def to_mapping(self) -> Dict[str, object]:
        return {
            "path": self.path,
            "device": self.device,
            "inode": self.inode,
            "size": self.size,
            "mtime_ns": self.mtime_ns,
            "ctime_ns": self.ctime_ns,
        }


@dataclass(frozen=True)
class VerificationReceipt:
    observation: FileObservation
    declared_content_id: str
    verified_at_ns: int
    details: Mapping[str, object] = field(
        default_factory=lambda: MappingProxyType({})
    )

    @classmethod
    def from_mapping(cls, value: object) -> "VerificationReceipt":
        if not isinstance(value, Mapping):
            raise TypeError("verification receipt must be an object")
        if value.get("format") != RECEIPT_FORMAT:
            raise ValueError("unsupported verification receipt format")
        if "observation" not in value or "declared_content_id" not in value:
            raise ValueError("verification receipt is incomplete")
        verified_at_ns = _integer(value.get("verified_at_ns"), "verification time")
        details = value.get("details", {})
        if not isinstance(details, Mapping):
            raise TypeError("verification receipt details must be an object")
        frozen_details = _freeze(details, "verification receipt details")
        assert isinstance(frozen_details, Mapping)
        return cls(
            observation=FileObservation.from_mapping(value["observation"]),
            declared_content_id=_content_id(value["declared_content_id"]),
            verified_at_ns=verified_at_ns,
            details=frozen_details,
        )

    def to_mapping(self) -> Dict[str, object]:
        return {
            "format": RECEIPT_FORMAT,
            "observation": self.observation.to_mapping(),
            "declared_content_id": self.declared_content_id,
            "verified_at_ns": self.verified_at_ns,
            "details": _thaw(self.details),
        }


class VerificationReceiptStore:
    """Store receipts outside packed files after successful verification."""

    _locks_guard = threading.Lock()
    _locks: Dict[str, threading.Lock] = {}

    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()

    @classmethod
    def _lock_for(cls, key: str) -> threading.Lock:
        with cls._locks_guard:
            return cls._locks.setdefault(key, threading.Lock())

    @staticmethod
    def _key(observation: FileObservation, declared_content_id: str) -> str:
        identity = {
            "observation": observation.to_mapping(),
            "declared_content_id": _content_id(declared_content_id),
        }
        encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()

    def receipt_path(self, path: Path, declared_content_id: str) -> Path:
        observation = FileObservation.capture(path)
        key = self._key(observation, declared_content_id)
        return self.root / key[:2] / f"{key}.json"

    def _path_for(self, observation: FileObservation, declared_content_id: str) -> Path:
        key = self._key(observation, declared_content_id)
        return self.root / key[:2] / f"{key}.json"

    @staticmethod
    def _invalidate(path: Path) -> None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass

    def _lookup_observation(
        self, observation: FileObservation, declared_content_id: str
    ) -> Optional[VerificationReceipt]:
        receipt_path = self._path_for(observation, declared_content_id)
        try:
            if receipt_path.stat().st_size > MAX_RECEIPT_BYTES:
                self._invalidate(receipt_path)
                return None
            payload = json.loads(receipt_path.read_text(encoding="utf-8"))
            receipt = VerificationReceipt.from_mapping(payload)
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
            self._invalidate(receipt_path)
            return None
        if (
            receipt.observation != observation
            or receipt.declared_content_id != declared_content_id
        ):
            self._invalidate(receipt_path)
            return None
        return receipt

    def lookup(self, path: Path, declared_content_id: str) -> Optional[VerificationReceipt]:
        content_id = _content_id(declared_content_id)
        observation = FileObservation.capture(path)
        return self._lookup_observation(observation, content_id)

    def verify(
        self,
        path: Path,
        declared_content_id: str,
        verifier: Callable[[], Optional[Mapping[str, object]]],
        *,
        force: bool = False,
    ) -> VerificationReceipt:
        """Run verifier on a miss and publish only after it returns successfully."""
        content_id = _content_id(declared_content_id)
        observation = FileObservation.capture(path)
        receipt_path = self._path_for(observation, content_id)
        lock = self._lock_for(str(receipt_path))
        with lock:
            if not force:
                found = self._lookup_observation(observation, content_id)
                if found is not None:
                    return found
            details = verifier()
            if details is None:
                details = {}
            if not isinstance(details, Mapping):
                raise TypeError("verification details must be an object")
            frozen_details = _freeze(details, "verification details")
            assert isinstance(frozen_details, Mapping)
            current = FileObservation.capture(path)
            if current != observation:
                raise RuntimeError("the file changed during verification")
            receipt = VerificationReceipt(
                observation=observation,
                declared_content_id=content_id,
                verified_at_ns=time.time_ns(),
                details=frozen_details,
            )
            self._write(receipt_path, receipt)
            return receipt

    def _write(self, path: Path, receipt: VerificationReceipt) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = (
            json.dumps(receipt.to_mapping(), sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")
        if len(encoded) > MAX_RECEIPT_BYTES:
            raise ValueError("verification receipt is too large")
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            descriptor = os.open(
                str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(encoded)
                    stream.flush()
                    os.fsync(stream.fileno())
            except BaseException:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
                raise
            os.replace(str(temporary), str(path))
            try:
                directory = os.open(str(path.parent), getattr(os, "O_DIRECTORY", 0))
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            except OSError:
                pass
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
