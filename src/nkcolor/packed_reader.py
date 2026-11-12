"""Lazy, bounded access to the private data in an nkcolor packed TIFF.

The reader runs in the native library (2026-11-11, ``native/src/formats``).
``packed_reader_reference`` keeps the Python reference; a test can select it
with ``native_core.python_reference_for_tests()``.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Dict, Mapping, Tuple

from . import native_formats
from .native_formats import PACKED_TIFF
from .packed_reader_reference import PackedTiffIdentity, PackedTiffMember
from . import packed_reader_reference as _reference

__all__ = ["PackedTiffIdentity", "PackedTiffMember", "PackedTiffReader"]


class PackedTiffReader:
    """Read packed metadata first and embedded files only when requested."""

    def __init__(
        self,
        path: Path,
        *,
        tag_offset: int,
        tag_size: int,
        descriptor: Dict[str, object],
        capture_manifest: Dict[str, object],
        members: Mapping[str, PackedTiffMember],
        archive_names: Mapping[str, str],
        identity: PackedTiffIdentity,
    ) -> None:
        self.path = path
        self._tag_offset = tag_offset
        self._tag_size = tag_size
        self.descriptor = descriptor
        self.capture_manifest = capture_manifest
        self._members = dict(members)
        self._archive_names = dict(archive_names)
        self.identity = identity

    @classmethod
    def open(cls, path: Path):
        """Open the container and read only its two JSON metadata members."""
        path = Path(path)
        if native_formats.native_for(PACKED_TIFF) is None:
            return _reference.PackedTiffReader.open(path)
        answer, _data = native_formats.call(PACKED_TIFF, "open", {"path": str(path)})
        members = {}
        archive_names = {}
        for name, size, compressed_size, compression, crc32, archive_name in answer["members"]:
            members[name] = PackedTiffMember(
                name=name,
                size=int(size),
                compressed_size=int(compressed_size),
                compression=int(compression),
                crc32=int(crc32),
            )
            archive_names[name] = archive_name
        identity = PackedTiffIdentity(**answer["identity"])
        return cls(
            path,
            tag_offset=int(answer["tag_offset"]),
            tag_size=int(answer["tag_size"]),
            descriptor=answer["descriptor"],
            capture_manifest=answer["capture_manifest"],
            members=members,
            archive_names=archive_names,
            identity=identity,
        )

    @property
    def names(self) -> Tuple[str, ...]:
        """Return the portable names of all capture and application members."""
        return tuple(self._members)

    @property
    def members(self) -> Mapping[str, PackedTiffMember]:
        """Return metadata from the ZIP directory without reading member bodies."""
        return dict(self._members)

    @property
    def member_metadata(self) -> Mapping[str, PackedTiffMember]:
        """Return metadata from the ZIP directory without reading member bodies."""
        return self.members

    @property
    def _native_state(self) -> str:
        """What a native call needs, from the reader's attributes as they are
        now (the Python reference reads them live too)."""
        identity = self.identity
        return json.dumps(
            {
                "path": str(self.path),
                "tag_offset": self._tag_offset,
                "tag_size": self._tag_size,
                "observation": {
                    "device": identity.device,
                    "inode": identity.inode,
                    "size": identity.size,
                    "mtime_ns": identity.modified_ns,
                    "ctime_ns": identity.changed_ns,
                },
                "members": [
                    [name, self._archive_names[name], member.size]
                    for name, member in self._members.items()
                ],
                "hashes": self.descriptor.get("sha256"),
                "pixel_sha256": self.descriptor.get("pixel_sha256"),
                "identity": asdict(identity),
            },
            separators=(",", ":"),
        )

    def _call(self, op: str, **fields):
        return native_formats.call(PACKED_TIFF, op, {"state": self._native_state, **fields})

    def _assert_unchanged(self) -> None:
        self._call("assert_unchanged")

    def read_member(self, name: str, verify: bool = True) -> bytes:
        """Read one member and optionally compare its stored SHA-256 hash."""
        _answer, data = self._call("read_member", name=str(name), verify=bool(verify))
        return data

    def read_all(self, verify: bool = True) -> Dict[str, bytes]:
        """Read every member in archive order, then check the pixels when
        ``verify`` is set (``read_packed_tiff``)."""
        answer, data = self._call("read_all", verify=bool(verify))
        return native_formats.files(answer["files"], data)

    def verify_all(self, include_pixels: bool = True) -> None:
        """Verify every member in bounded blocks, then optionally verify pixels."""
        self._call("verify_all", include_pixels=bool(include_pixels))

    def verify_pixels(self) -> None:
        """Verify the visible TIFF page without reading embedded members."""
        self._call("verify_pixels")
