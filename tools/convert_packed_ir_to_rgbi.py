#!/usr/bin/env python3
"""Convert an old packed TIFF or two-page RGB+IR TIFF to interleaved RGBI.

Install the only two dependencies, then run the script:

    py -m pip install numpy tifffile
    py convert_packed_ir_to_rgbi.py frame-01.tiff -o frame-01-rgbi.tiff

The source file is never changed. The output path must not exist.
"""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import uuid
import zipfile

try:
    import numpy as np
    import tifffile
except ImportError as error:
    raise SystemExit(
        "This script needs numpy and tifffile. Install them with:\n"
        "  py -m pip install numpy tifffile"
    ) from error


PACKED_TIFF_TAG = 65000
PACKED_MAGIC = b"NKCOLOR-PACKED-TIFF\0\x01"
PACKED_FORMAT = "nkcolor-packed-tiff-v2"


class BoundedFile:
    """Expose one seekable byte range to ZipFile without copying it."""

    def __init__(self, source, offset, size):
        self.source = source
        self.offset = int(offset)
        self.size = int(size)
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_SET:
            position = offset
        elif whence == os.SEEK_CUR:
            position = self.position + offset
        elif whence == os.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError("invalid seek mode")
        if position < 0:
            raise ValueError("negative seek position")
        self.position = position
        return position

    def read(self, size=-1):
        if self.position >= self.size:
            return b""
        count = self.size - self.position if size is None or size < 0 else min(size, self.size - self.position)
        self.source.seek(self.offset + self.position)
        data = self.source.read(count)
        self.position += len(data)
        return data


def safe_name(name):
    path = PurePosixPath(str(name).replace("\\", "/"))
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError("unsafe packed path: " + str(name))
    return str(path)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def pixel_sha256(image):
    digest = hashlib.sha256()
    digest.update(str(image.dtype).encode("ascii"))
    digest.update(np.asarray(image.shape, dtype="<u8").tobytes())
    raw = memoryview(image).cast("B")
    try:
        for start in range(0, len(raw), 1024 * 1024):
            digest.update(raw[start:start + 1024 * 1024])
    finally:
        raw.release()
    return digest.hexdigest()


def interleave(rgb, infrared, path):
    if rgb.dtype != np.uint16 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("the first image must be 16-bit RGB")
    if infrared.dtype != np.uint16 or infrared.shape != rgb.shape[:2]:
        raise ValueError("the infrared image must be 16-bit and match RGB")
    output = np.memmap(path, dtype=np.uint16, mode="w+", shape=(*rgb.shape[:2], 4))
    rows = max(1, (16 * 1024 * 1024) // max(1, rgb.shape[1] * 8))
    for start in range(0, rgb.shape[0], rows):
        stop = min(rgb.shape[0], start + rows)
        output[start:stop, :, :3] = rgb[start:stop]
        output[start:stop, :, 3] = infrared[start:stop]
    output.flush()
    return output


def zip_payload(entries):
    output = BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(safe_name(name), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, entries[name])
    return PACKED_MAGIC + output.getvalue()


def read_packed_parts(source, work):
    with tifffile.TiffFile(source) as handle:
        if len(handle.pages) != 1:
            return None
        page = handle.pages[0]
        tag = page.tags.get(PACKED_TIFF_TAG)
        if tag is None:
            return None
        tag_offset = int(tag.valueoffset)
        tag_size = int(tag.count)
    if tag_size < len(PACKED_MAGIC):
        raise ValueError("invalid nkcolor packed data")
    with source.open("rb") as raw:
        raw.seek(tag_offset)
        if raw.read(len(PACKED_MAGIC)) != PACKED_MAGIC:
            raise ValueError("invalid nkcolor packed data")
        bounded = BoundedFile(raw, tag_offset + len(PACKED_MAGIC), tag_size - len(PACKED_MAGIC))
        with zipfile.ZipFile(bounded, "r", allowZip64=True) as archive:
            names = {safe_name(item.filename): item for item in archive.infolist() if not item.is_dir()}
            descriptor = json.loads(archive.read(names["packed.json"]))
            manifest_name = "nikon-metadata/manifest.json"
            manifest = json.loads(archive.read(names[manifest_name]))
            if descriptor.get("format") == PACKED_FORMAT:
                raise ValueError("the source already uses the RGBI packed format")
            infrared_name = manifest.get("scan", {}).get("infrared_file")
            if not infrared_name:
                raise ValueError("the packed TIFF has no separate infrared image")
            infrared_member = "nikon-metadata/" + safe_name(infrared_name)
            if infrared_member not in names:
                raise ValueError("the packed TIFF infrared image is missing")
            infrared_path = work / "infrared.tiff"
            with archive.open(names[infrared_member]) as incoming, infrared_path.open("wb") as outgoing:
                shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
            entries = {
                name: archive.read(info)
                for name, info in names.items()
                if name not in ("packed.json", infrared_member)
            }
    return descriptor, manifest, entries, infrared_path, infrared_member


def _close_memmap(array):
    if array is None:
        return
    base = array
    while base is not None:
        mapping = getattr(base, "_mmap", None)
        if mapping is not None:
            try:
                mapping.close()
            except Exception:
                pass
            break
        base = getattr(base, "base", None)


def convert(source, destination):
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name("." + destination.name + "." + uuid.uuid4().hex + ".tmp")
    with tempfile.TemporaryDirectory(prefix="nkcolor-rgbi-", dir=destination.parent) as folder:
        work = Path(folder)
        rgb = None
        infrared = None
        pixels = None
        try:
            packed = read_packed_parts(source, work)
            if packed is None:
                with tifffile.TiffFile(source) as handle:
                    if len(handle.pages) != 2:
                        raise ValueError("the TIFF must be an old nkcolor file or have one RGB page and one IR page")
                    rgb = np.asarray(handle.pages[0].asarray(out="memmap"))
                    infrared = np.asarray(handle.pages[1].asarray(out="memmap"))
                pixels = interleave(rgb, infrared, work / "pixels.dat")
                payload = None
            else:
                old_descriptor, manifest, entries, infrared_path, infrared_member = packed
                rgb = np.asarray(tifffile.memmap(source, mode="r"))[..., :3]
                infrared = np.asarray(tifffile.memmap(infrared_path, mode="r"))
                if infrared.ndim == 3 and infrared.shape[2] == 1:
                    infrared = infrared[..., 0]
                pixels = interleave(rgb, infrared, work / "pixels.dat")
                scan = manifest["scan"]
                infrared_name = scan.pop("infrared_file")
                source_infrared_sha256 = manifest.get("sha256", {}).get(infrared_name)
                scan["infrared_channel"] = 3
                scan["channels"] = ["red", "green", "blue", "infrared"]
                scan["shape"] = [int(value) for value in pixels.shape]
                manifest.get("sha256", {}).pop(infrared_name, None)
                manifest["evidence"] = [name for name in manifest.get("evidence", []) if name != infrared_name]
                entries["nikon-metadata/manifest.json"] = (
                    json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
                ).encode("utf-8")
                descriptor = {
                    "format": PACKED_FORMAT,
                    "pixel_sha256": pixel_sha256(pixels),
                    "pixel_shape": [int(value) for value in pixels.shape],
                    "pixel_dtype": str(pixels.dtype),
                    "pixel_channels": "RGBI",
                    "source_scan_name": old_descriptor.get("source_scan_name", source.name),
                    "source_scan_sha256": old_descriptor.get("source_scan_sha256"),
                    "source_infrared_sha256": source_infrared_sha256,
                    "sha256": {name: sha256_bytes(data) for name, data in entries.items()},
                }
                entries["packed.json"] = (
                    json.dumps(descriptor, sort_keys=True, separators=(",", ":")) + "\n"
                ).encode("utf-8")
                payload = zip_payload(entries)
            options = {"extrasamples": ["unspecified"]}
            if payload is not None:
                options["extratags"] = [(PACKED_TIFF_TAG, "B", len(payload), payload, True)]
            tifffile.imwrite(
                temporary,
                pixels,
                photometric="rgb",
                planarconfig="contig",
                compression=None,
                metadata=None,
                bigtiff=pixels.nbytes + (0 if payload is None else len(payload)) > 4_000_000_000,
                **options,
            )
            os.replace(temporary, destination)
        finally:
            _close_memmap(pixels)
            _close_memmap(infrared)
            _close_memmap(rgb)
            pixels = None
            infrared = None
            rgb = None
            temporary.unlink(missing_ok=True)
    with tifffile.TiffFile(destination) as handle:
        page = handle.pages[0]
        if len(handle.pages) != 1 or page.samplesperpixel != 4 or tuple(int(value) for value in page.extrasamples) != (0,):
            raise ValueError("the output RGBI TIFF failed validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        convert(args.source, args.output)
    except Exception as error:
        print("ERROR: " + str(error), file=sys.stderr)
        return 1
    print("Completed: " + str(args.output), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
