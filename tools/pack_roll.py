#!/usr/bin/env python3
"""Create a separate roll of self-contained nkcolor TIFF copies.

This file is standalone. It does not import nkcolor or require its source tree.
Install its two Python packages with:

    py -m pip install numpy tifffile

Then run:

    py pack_roll.py "C:\\path\\to\\roll" -o "C:\\path\\to\\roll-packed"

If that complete source roll already passed validation, add
``--skip-validation`` to avoid repeating the full reads.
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
CAPTURE_FORMATS = {"nkcolor-capture-v1", "nkcolor-capture-v2"}
TIFF_SUFFIXES = {".tif", ".tiff"}
SUPPORTED_SCANNERS = (
    "LS50",
    "LS5000",
    "COOLSCANVED",
    "SUPERCOOLSCAN5000ED",
    "LS8000",
    "SUPERCOOLSCAN8000ED",
)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pixel_sha256(image):
    pixels = np.ascontiguousarray(image)
    digest = hashlib.sha256()
    digest.update(str(pixels.dtype).encode("ascii"))
    digest.update(np.asarray(pixels.shape, dtype="<u8").tobytes())
    digest.update(memoryview(pixels).cast("B"))
    return digest.hexdigest()


def portable_path(name):
    text = str(name).replace("\\", "/")
    path = PurePosixPath(text)
    if (
        path.is_absolute()
        or not path.parts
        or any(part in ("", ".", "..") or part.endswith(":") for part in path.parts)
    ):
        raise ValueError("unsafe capture path: " + str(name))
    return str(path)


def capture_file(capture, manifest, relative):
    relative = str(relative)
    scan = manifest.get("scan", {})
    if (
        manifest.get("format") == "nkcolor-capture-v2"
        and isinstance(scan, dict)
        and scan.get("location") == "project-root"
        and relative == scan.get("file")
    ):
        name = portable_path(relative)
        if "/" in name or capture.name != "nikon-metadata":
            raise ValueError("invalid project scan path: " + relative)
        path = capture.parent.parent.parent / name
    else:
        path = capture.joinpath(*PurePosixPath(portable_path(relative)).parts)
    path = path.resolve()
    if path != capture.resolve() and capture.resolve() not in path.parents:
        scan_is_project_file = (
            isinstance(scan, dict)
            and scan.get("location") == "project-root"
            and relative == scan.get("file")
        )
        if not scan_is_project_file:
            raise ValueError("capture path escapes its folder: " + relative)
    return path


def load_capture(capture, verify=True):
    capture = Path(capture).resolve()
    manifest_path = capture / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("format") not in CAPTURE_FORMATS:
        raise ValueError("unsupported capture format: " + str(manifest_path))
    hashes = manifest.get("sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("capture manifest has no file hashes: " + str(manifest_path))
    for relative, expected in hashes.items():
        path = capture_file(capture, manifest, relative)
        if not path.is_file():
            raise FileNotFoundError(path)
        if verify and sha256_file(path) != expected:
            raise ValueError("capture file hash mismatch: " + str(relative))
    recover_legacy_meter_method(capture, manifest)
    return capture, manifest


def recover_legacy_meter_method(capture, manifest):
    meter = manifest.get("meter")
    if not isinstance(meter, dict) or meter.get("method"):
        return
    hashes = manifest.get("sha256", {})
    command_name = next(
        (
            str(name)
            for name in hashes
            if portable_path(name).casefold() == "evidence/command.json"
        ),
        None,
    )
    if command_name is None:
        return
    command = json.loads(
        capture_file(capture, manifest, command_name).read_text(encoding="utf-8-sig")
    )
    if isinstance(command, list) and all(isinstance(item, str) for item in command):
        if "--nikon-meter" in command:
            meter["method"] = "nikon-negative"


def has_complete_nikon_evidence(manifest):
    scanner = manifest.get("scanner", {})
    model = scanner.get("model") if isinstance(scanner, dict) else None
    compact = "".join(
        character for character in str(model or "LS50").upper() if character.isalnum()
    )
    if not any(alias in compact for alias in SUPPORTED_SCANNERS):
        return False
    if isinstance(manifest.get("nikon_builder"), dict):
        return True
    meter = manifest.get("meter", {})
    return isinstance(meter, dict) and meter.get("method") == "nikon-negative"


def portable_manifest(manifest):
    hashes = manifest["sha256"]
    path_map = {str(name): portable_path(name) for name in hashes}

    def convert(value):
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, str) and value in path_map:
            return path_map[value]
        return value

    result = convert(manifest)
    result["sha256"] = {
        path_map[str(name)]: digest for name, digest in hashes.items()
    }
    return result, path_map


def zip_payload(entries):
    output = BytesIO()
    with zipfile.ZipFile(
        output, "w", compression=zipfile.ZIP_STORED, allowZip64=True
    ) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(
                portable_path(name), date_time=(1980, 1, 1, 0, 0, 0)
            )
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, entries[name])
    return output.getvalue()


def verify_packed_tiff(path):
    with tifffile.TiffFile(path) as handle:
        if len(handle.pages) != 1:
            raise ValueError("packed TIFF must contain exactly one image")
        page = handle.pages[0]
        samples = int(page.samplesperpixel)
        extrasamples = tuple(int(value) for value in page.extrasamples)
        if samples not in (3, 4) or (samples == 3 and extrasamples) or (samples == 4 and extrasamples != (0,)):
            raise ValueError("packed TIFF image must be RGB or RGBI")
        tag = page.tags.get(PACKED_TIFF_TAG)
        if tag is None:
            raise ValueError("packed TIFF data is missing")
        payload = bytes(tag.value)
        image_hash = pixel_sha256(page.asarray())
    if not payload.startswith(PACKED_MAGIC):
        raise ValueError("invalid packed TIFF header")
    try:
        with zipfile.ZipFile(BytesIO(payload[len(PACKED_MAGIC) :])) as archive:
            files = {
                portable_path(info.filename): archive.read(info)
                for info in archive.infolist()
                if not info.is_dir()
            }
    except zipfile.BadZipFile as error:
        raise ValueError("packed TIFF data is damaged") from error
    descriptor = json.loads(files.pop("packed.json"))
    if descriptor.get("format") != PACKED_FORMAT:
        raise ValueError("unsupported packed TIFF format")
    expected = descriptor.get("sha256")
    if not isinstance(expected, dict) or set(expected) != set(files):
        raise ValueError("packed TIFF file list does not match its manifest")
    for name, expected_hash in expected.items():
        if sha256_bytes(files[name]) != expected_hash:
            raise ValueError("packed TIFF data hash mismatch: " + name)
    if descriptor.get("pixel_sha256") != image_hash:
        raise ValueError("packed TIFF pixel hash mismatch")
    expected_channels = "RGBI" if samples == 4 else "RGB"
    if descriptor.get("pixel_channels") != expected_channels:
        raise ValueError("packed TIFF channel description does not match its pixels")


def interleave_rgbi(rgb, infrared, path):
    if infrared.dtype != np.uint16 or infrared.shape != rgb.shape[:2]:
        raise ValueError("infrared scan does not match the 16-bit RGB scan")
    output = np.memmap(path, dtype=np.uint16, mode="w+", shape=(*rgb.shape[:2], 4))
    row_bytes = max(1, rgb.shape[1] * 8)
    rows = max(1, (16 * 1024 * 1024) // row_bytes)
    for start in range(0, rgb.shape[0], rows):
        stop = min(rgb.shape[0], start + rows)
        output[start:stop, :, :3] = rgb[start:stop]
        output[start:stop, :, 3] = infrared[start:stop]
    output.flush()
    return output


def close_memmap(image):
    if not isinstance(image, np.memmap):
        return
    image.flush()
    mapping = getattr(image, "_mmap", None)
    if mapping is not None:
        mapping.close()


def pack_capture(
    image_path, capture_path, destination, verify_source=True, verify_output=True
):
    capture, manifest = load_capture(capture_path, verify=verify_source)
    if not has_complete_nikon_evidence(manifest):
        raise ValueError("incomplete Nikon reconstruction data: " + image_path.name)
    scan = manifest["scan"]
    scan_path = capture_file(capture, manifest, scan["file"])
    if scan_path != image_path.resolve():
        raise ValueError("Nikon metadata points to a different scan: " + image_path.name)

    manifest = json.loads(json.dumps(manifest))
    scan = manifest["scan"]
    infrared_name = scan.get("infrared_file")
    source_infrared_hash = manifest["sha256"].get(str(infrared_name)) if infrared_name else None
    if infrared_name:
        scan.pop("infrared_file", None)
        scan["infrared_channel"] = 3
        scan["channels"] = ["red", "green", "blue", "infrared"]
        manifest["sha256"].pop(str(infrared_name), None)
        manifest["evidence"] = [
            name for name in manifest.get("evidence", []) if name != infrared_name
        ]
    else:
        scan["channels"] = ["red", "green", "blue"]
    stored_manifest, path_map = portable_manifest(manifest)
    entries = {
        "nikon-metadata/manifest.json": (
            json.dumps(stored_manifest, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
    }
    for relative in manifest["sha256"]:
        if relative == scan["file"]:
            continue
        name = path_map[str(relative)]
        entries["nikon-metadata/" + name] = capture_file(
            capture, manifest, relative
        ).read_bytes()

    app_metadata = capture.parent / "nkcolor"
    if app_metadata.is_dir():
        for name in ("edits.json", "autocrop.json"):
            source = app_metadata / name
            if source.is_file():
                entries["nkcolor/" + name] = source.read_bytes()

    try:
        image = tifffile.memmap(scan_path)
    except (OSError, ValueError):
        image = tifffile.imread(scan_path)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint16:
        raise ValueError("raw scan must be one 16-bit RGB image: " + image_path.name)
    infrared = None
    if infrared_name:
        infrared_path = capture_file(capture, manifest, infrared_name)
        try:
            infrared = np.asarray(tifffile.memmap(infrared_path, mode="r"))
        except (OSError, ValueError):
            infrared = np.asarray(tifffile.imread(infrared_path))
        if infrared.ndim == 3 and infrared.shape[2] == 1:
            infrared = infrared[..., 0]
        if infrared.dtype != np.uint16 or infrared.shape != image.shape[:2]:
            raise ValueError("infrared scan does not match RGB scan: " + image_path.name)

    temporary = destination.with_name(
        "." + destination.name + "." + uuid.uuid4().hex + ".tmp"
    )
    with tempfile.TemporaryDirectory(prefix="nkcolor-rgbi-", dir=destination.parent) as work:
        pixels = image if infrared is None else interleave_rgbi(image, infrared, Path(work) / "pixels.dat")
        try:
            stored_manifest["scan"]["shape"] = [int(value) for value in pixels.shape]
            entries["nikon-metadata/manifest.json"] = (
                json.dumps(stored_manifest, sort_keys=True, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            source_hash = manifest["sha256"][scan["file"]]
            descriptor = {
                "format": PACKED_FORMAT,
                "pixel_sha256": pixel_sha256(pixels),
                "pixel_shape": [int(value) for value in pixels.shape],
                "pixel_dtype": str(pixels.dtype),
                "pixel_channels": "RGBI" if pixels.shape[2] == 4 else "RGB",
                "source_scan_name": scan_path.name,
                "source_scan_sha256": source_hash,
                "sha256": {name: sha256_bytes(data) for name, data in entries.items()},
            }
            if source_infrared_hash:
                descriptor["source_infrared_sha256"] = source_infrared_hash
            entries["packed.json"] = (
                json.dumps(descriptor, sort_keys=True, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            payload = PACKED_MAGIC + zip_payload(entries)
            try:
                write_options = {"extrasamples": ["unspecified"]} if pixels.shape[2] == 4 else {}
                tifffile.imwrite(
                    temporary,
                    pixels,
                    photometric="rgb",
                    planarconfig="contig",
                    compression=None,
                    metadata=None,
                    bigtiff=pixels.nbytes + len(payload) > 4_000_000_000,
                    extratags=[(PACKED_TIFF_TAG, "B", len(payload), payload, True)],
                    **write_options,
                )
                os.replace(temporary, destination)
            finally:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
        finally:
            close_memmap(pixels)
    if verify_output:
        verify_packed_tiff(destination)


def pack_roll(source, destination, skip_validation=False):
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    if destination.exists():
        raise FileExistsError(destination)
    if source == destination or source in destination.parents:
        raise ValueError("output folder must be outside the source roll")

    images = sorted(
        path
        for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in TIFF_SUFFIXES
    )
    if not images:
        raise ValueError("roll contains no TIFF images: " + str(source))

    plan = []
    for number, image in enumerate(images, 1):
        capture = source / "metadata" / image.stem / "nikon-metadata"
        if not (capture / "manifest.json").is_file():
            raise FileNotFoundError(
                "missing Nikon metadata for " + image.name + ": " + str(capture)
            )
        if not skip_validation:
            print(f"Verifying {number}/{len(images)}: {image.name}", flush=True)
            _, manifest = load_capture(capture)
            scan = manifest["scan"]
            if capture_file(capture, manifest, scan["file"]) != image.resolve():
                raise ValueError("Nikon metadata points to a different scan: " + image.name)
            if not has_complete_nikon_evidence(manifest):
                raise ValueError("incomplete Nikon reconstruction data: " + image.name)
        plan.append((image, capture))

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        "." + destination.name + "." + uuid.uuid4().hex + ".tmp"
    )
    temporary.mkdir()
    try:
        for number, (image, capture) in enumerate(plan, 1):
            print(f"Packing {number}/{len(plan)}: {image.name}", flush=True)
            pack_capture(
                image,
                capture,
                temporary / image.name,
                verify_source=not skip_validation,
                verify_output=not skip_validation,
            )
        if destination.exists():
            raise FileExistsError(destination)
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print("Completed: " + str(destination), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Create a separate roll of packed TIFF copies."
    )
    parser.add_argument("roll", type=Path, help="source roll folder")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="skip source hashes, full-folder preflight, and final TIFF rereads",
    )
    args = parser.parse_args()
    try:
        pack_roll(args.roll, args.output, skip_validation=args.skip_validation)
    except Exception as error:
        print("ERROR: " + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
