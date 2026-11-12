"""Lazy, bounded access to the private data in an nkcolor packed TIFF.

Python reference (2026-11-11) of the native reader in
``nkcolor.packed_reader``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile
from typing import Dict, Iterator, Mapping, Optional, Tuple

import numpy as np
import tifffile

from .packed_tiff_reference import (
    PACKED_FORMAT,
    PACKED_FORMAT_V1,
    PACKED_MAGIC,
    PACKED_TIFF_TAG,
    SUPPORTED_PACKED_FORMATS,
    _portable_hashes,
    _portable_manifest,
    _safe_name,
)


_READ_BLOCK_SIZE = 1024 * 1024
_DAMAGED_ARCHIVE = "the nkcolor packed data is damaged"


@dataclass(frozen=True)
class PackedTiffMember:
    """ZIP directory information for one embedded capture file."""

    name: str
    size: int
    compressed_size: int
    compression: int
    crc32: int


@dataclass(frozen=True)
class PackedTiffIdentity:
    """Stable file and content fields suitable for a cache key."""

    path: str
    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int
    tag_offset: int
    tag_size: int
    descriptor_sha256: str
    pixel_sha256: Optional[str]


class _BoundedFile(io.RawIOBase):
    """Expose one seekable byte range without copying it into memory."""

    def __init__(self, source: io.BufferedReader, offset: int, size: int) -> None:
        super().__init__()
        if offset < 0 or size < 0:
            raise ValueError("invalid bounded file range")
        self._source = source
        self._offset = offset
        self._size = size
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            position = offset
        elif whence == os.SEEK_CUR:
            position = self._position + offset
        elif whence == os.SEEK_END:
            position = self._size + offset
        else:
            raise ValueError(f"invalid seek mode: {whence}")
        if position < 0:
            raise ValueError("negative seek position")
        self._position = position
        return position

    def read(self, size: int = -1) -> bytes:
        if self._position >= self._size:
            return b""
        available = self._size - self._position
        if size is None or size < 0:
            count = available
        else:
            count = min(size, available)
        self._source.seek(self._offset + self._position)
        data = self._source.read(count)
        self._position += len(data)
        return data

    def readinto(self, buffer: bytearray) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _stat_fields(path: Path) -> Tuple[int, int, int, int, int]:
    status = path.stat()
    return (
        int(status.st_dev),
        int(status.st_ino),
        int(status.st_size),
        int(status.st_mtime_ns),
        int(status.st_ctime_ns),
    )


def _read_entry(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    output = bytearray()
    with archive.open(info, "r") as source:
        for block in iter(lambda: source.read(_READ_BLOCK_SIZE), b""):
            output.extend(block)
    return bytes(output)


def _hash_entry(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> str:
    digest = hashlib.sha256()
    with archive.open(info, "r") as source:
        for block in iter(lambda: source.read(_READ_BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _pixel_hash(path: Path) -> str:
    with tifffile.TiffFile(path) as handle:
        pixels = handle.pages[0].asarray(out="memmap")
    array = np.asarray(pixels)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype="<u8").tobytes())
    if array.flags.c_contiguous:
        raw = memoryview(array).cast("B")
        try:
            for start in range(0, len(raw), _READ_BLOCK_SIZE):
                digest.update(raw[start : start + _READ_BLOCK_SIZE])
        finally:
            raw.release()
    else:
        for row in array:
            digest.update(memoryview(np.ascontiguousarray(row)).cast("B"))
    return digest.hexdigest()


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
    def open(cls, path: Path) -> "PackedTiffReader":
        """Open the container and read only its two JSON metadata members."""
        path = Path(path)
        before = _stat_fields(path)
        with tifffile.TiffFile(path) as handle:
            if len(handle.pages) != 1:
                raise ValueError("an nkcolor packed TIFF must contain exactly one image")
            page = handle.pages[0]
            samples = int(page.samplesperpixel)
            extrasamples = tuple(int(value) for value in page.extrasamples)
            if page.bitspersample != 16 or page.photometric.name != "RGB" or samples not in (3, 4):
                raise ValueError(
                    "an nkcolor packed TIFF must contain one 16-bit RGB or RGBI image"
                )
            tag = page.tags.get(PACKED_TIFF_TAG)
            if tag is None:
                raise ValueError("the TIFF has no nkcolor packed data")
            tag_offset = int(tag.valueoffset)
            tag_size = int(tag.count)
            handle.filehandle.seek(tag_offset)
            if handle.filehandle.read(len(PACKED_MAGIC)) != PACKED_MAGIC:
                raise ValueError("invalid nkcolor packed TIFF header")

        zip_offset = tag_offset + len(PACKED_MAGIC)
        zip_size = tag_size - len(PACKED_MAGIC)
        if zip_size < 0:
            raise ValueError("invalid nkcolor packed TIFF header")

        try:
            with path.open("rb") as source:
                bounded = _BoundedFile(source, zip_offset, zip_size)
                with zipfile.ZipFile(bounded, "r", allowZip64=True) as archive:
                    entries = []
                    for info in archive.infolist():
                        if info.is_dir():
                            continue
                        entries.append((_safe_name(info.filename), info))
                    normalized_names = [name for name, _info in entries]
                    if len(normalized_names) != len(set(normalized_names)):
                        raise ValueError("the packed TIFF contains duplicate paths")
                    by_name = {name: info for name, info in entries}
                    descriptor_bytes = _read_entry(archive, by_name["packed.json"])
                    manifest_bytes = _read_entry(
                        archive, by_name["nikon-metadata/manifest.json"]
                    )
        except KeyError as error:
            raise ValueError("the packed TIFF metadata is incomplete") from error
        except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError) as error:
            raise ValueError(_DAMAGED_ARCHIVE) from error

        try:
            descriptor_raw = json.loads(descriptor_bytes)
            manifest_raw = json.loads(manifest_bytes)
            if not isinstance(descriptor_raw, dict) or not isinstance(manifest_raw, dict):
                raise TypeError("packed metadata must be JSON objects")
        except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("the packed TIFF metadata is incomplete") from error
        packed_format = descriptor_raw.get("format")
        if packed_format not in SUPPORTED_PACKED_FORMATS:
            raise ValueError("unsupported nkcolor packed TIFF format")
        if packed_format == PACKED_FORMAT_V1 and (samples != 3 or extrasamples):
            raise ValueError("an old nkcolor packed TIFF must contain one plain 16-bit RGB image")
        if packed_format == PACKED_FORMAT and (
            (samples == 3 and extrasamples)
            or (samples == 4 and extrasamples != (0,))
        ):
            raise ValueError("an nkcolor RGBI TIFF must mark infrared as an unspecified fourth sample")
        expected_channels = "RGBI" if samples == 4 else "RGB"
        if packed_format == PACKED_FORMAT and descriptor_raw.get("pixel_channels") not in (None, expected_channels):
            raise ValueError("the packed TIFF channel description does not match its pixels")

        capture_manifest, _path_map = _portable_manifest(manifest_raw)
        expected_files = _portable_hashes(descriptor_raw.get("sha256"))
        descriptor = dict(descriptor_raw)
        descriptor["sha256"] = expected_files
        actual_names = set(normalized_names) - {"packed.json"}
        if actual_names != set(expected_files):
            missing = sorted(set(expected_files) - actual_names)
            unexpected = sorted(actual_names - set(expected_files))
            raise ValueError(
                "the packed TIFF file list does not match its manifest; "
                f"missing={missing}; unexpected={unexpected}"
            )

        members = {
            name: PackedTiffMember(
                name=name,
                size=int(info.file_size),
                compressed_size=int(info.compress_size),
                compression=int(info.compress_type),
                crc32=int(info.CRC),
            )
            for name, info in entries
            if name != "packed.json"
        }
        archive_names = {
            name: info.filename for name, info in entries if name != "packed.json"
        }
        after = _stat_fields(path)
        if before != after:
            raise ValueError("the packed TIFF changed while it was opened")
        identity = PackedTiffIdentity(
            path=str(path.resolve()),
            device=after[0],
            inode=after[1],
            size=after[2],
            modified_ns=after[3],
            changed_ns=after[4],
            tag_offset=tag_offset,
            tag_size=tag_size,
            descriptor_sha256=hashlib.sha256(descriptor_bytes).hexdigest(),
            pixel_sha256=(
                str(descriptor.get("pixel_sha256"))
                if descriptor.get("pixel_sha256") is not None
                else None
            ),
        )
        return cls(
            path,
            tag_offset=tag_offset,
            tag_size=tag_size,
            descriptor=descriptor,
            capture_manifest=capture_manifest,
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

    def _assert_unchanged(self) -> None:
        observed = _stat_fields(self.path)
        expected = (
            self.identity.device,
            self.identity.inode,
            self.identity.size,
            self.identity.modified_ns,
            self.identity.changed_ns,
        )
        if observed != expected:
            raise ValueError("the packed TIFF changed after it was opened")

    @contextmanager
    def _archive(self) -> Iterator[zipfile.ZipFile]:
        self._assert_unchanged()
        zip_offset = self._tag_offset + len(PACKED_MAGIC)
        zip_size = self._tag_size - len(PACKED_MAGIC)
        try:
            with self.path.open("rb") as source:
                bounded = _BoundedFile(source, zip_offset, zip_size)
                with zipfile.ZipFile(bounded, "r", allowZip64=True) as archive:
                    yield archive
        except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError) as error:
            raise ValueError(_DAMAGED_ARCHIVE) from error
        self._assert_unchanged()

    def _archive_info(
        self, archive: zipfile.ZipFile, normalized_name: str
    ) -> zipfile.ZipInfo:
        archive_name = self._archive_names[normalized_name]
        try:
            return archive.getinfo(archive_name)
        except KeyError as error:
            raise ValueError("the packed TIFF changed after it was opened") from error

    def read_member(self, name: str, verify: bool = True) -> bytes:
        """Read one member and optionally compare its stored SHA-256 hash."""
        normalized_name = _safe_name(name)
        if normalized_name not in self._members:
            raise KeyError(normalized_name)
        with self._archive() as archive:
            info = self._archive_info(archive, normalized_name)
            data = _read_entry(archive, info)
        if verify:
            expected = self.descriptor["sha256"][normalized_name]
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"packed TIFF data hash mismatch: {normalized_name}")
        return data

    def verify_all(self, include_pixels: bool = True) -> None:
        """Verify every member in bounded blocks, then optionally verify pixels."""
        with self._archive() as archive:
            for name in self.names:
                info = self._archive_info(archive, name)
                expected = self.descriptor["sha256"][name]
                if _hash_entry(archive, info) != expected:
                    raise ValueError(f"packed TIFF data hash mismatch: {name}")
        if include_pixels:
            self.verify_pixels()

    def verify_pixels(self) -> None:
        """Verify the visible TIFF page without reading embedded members."""
        if _pixel_hash(self.path) != self.descriptor.get("pixel_sha256"):
            raise ValueError("packed TIFF pixel hash mismatch")
        self._assert_unchanged()
