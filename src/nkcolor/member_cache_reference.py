"""Persistent, selective materialization of packed TIFF members.

Python reference (2026-11-11) of the native cache in ``nkcolor.member_cache``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Dict, Optional
import uuid

from .packed_reader_reference import PackedTiffReader


_READ_BLOCK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class _MemberSpec:
    name: str
    digest: str
    size: int
    prefetched: Optional[bytes] = None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(_READ_BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _validated_digest(value: object) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError("the packed TIFF member has no valid SHA-256 hash")
    normalized = value.lower()
    if any(character not in "0123456789abcdef" for character in normalized):
        raise ValueError("the packed TIFF member has no valid SHA-256 hash")
    return normalized


class PackedTiffMemberCache:
    """Materialize verified packed members under an external cache root."""

    _locks_guard = threading.Lock()
    _locks: Dict[str, threading.Lock] = {}

    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()

    @classmethod
    def _lock_for(cls, target: Path) -> threading.Lock:
        key = str(target)
        with cls._locks_guard:
            return cls._locks.setdefault(key, threading.Lock())

    @staticmethod
    def _member_spec(reader: PackedTiffReader, name: str) -> _MemberSpec:
        members = reader.members
        prefetched = None
        try:
            member = members[name]
            normalized_name = name
        except (KeyError, TypeError):
            # Let the reader apply its locked path rules. This also supports
            # old packed files whose callers still use backslashes.
            prefetched = reader.read_member(name)
            normalized_name = str(name).replace("\\", "/")
            member = members[normalized_name]
        hashes = reader.descriptor.get("sha256")
        if not isinstance(hashes, dict) or normalized_name not in hashes:
            raise ValueError("the packed TIFF member has no SHA-256 hash")
        digest = _validated_digest(hashes[normalized_name])
        return _MemberSpec(
            name=normalized_name,
            digest=digest,
            size=int(member.size),
            prefetched=prefetched,
        )

    def target_path(self, reader: PackedTiffReader, name: str) -> Path:
        """Return the deterministic target for one packed member."""
        reader._assert_unchanged()
        spec = self._member_spec(reader, name)
        key_data = {
            "file": asdict(reader.identity),
            "member_sha256": spec.digest,
        }
        encoded = json.dumps(
            key_data, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        key = hashlib.sha256(encoded).hexdigest()
        return self.root / key[:2] / f"{key}.member"

    @staticmethod
    def _matches(path: Path, spec: _MemberSpec) -> bool:
        try:
            if path.stat().st_size != spec.size:
                return False
            return _sha256_file(path) == spec.digest
        except (FileNotFoundError, OSError):
            return False

    def materialize(self, reader: PackedTiffReader, name: str) -> Path:
        """Return one complete, hash-matching member as a local file."""
        reader._assert_unchanged()
        spec = self._member_spec(reader, name)
        target = self.target_path(reader, spec.name)
        lock = self._lock_for(target)
        with lock:
            reader._assert_unchanged()
            if self._matches(target, spec):
                reader._assert_unchanged()
                return target

            data = (
                spec.prefetched
                if spec.prefetched is not None
                else reader.read_member(spec.name)
            )
            if len(data) != spec.size or hashlib.sha256(data).hexdigest() != spec.digest:
                raise ValueError(f"packed TIFF data hash mismatch: {spec.name}")
            reader._assert_unchanged()
            self._publish(target, data)
            return target

    @staticmethod
    def _publish(target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            descriptor = os.open(
                str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
            try:
                with os.fdopen(descriptor, "wb") as output:
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
            except BaseException:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
                raise
            os.replace(str(temporary), str(target))
            try:
                directory = os.open(
                    str(target.parent), getattr(os, "O_DIRECTORY", 0)
                )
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
