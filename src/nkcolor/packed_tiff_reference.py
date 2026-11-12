"""One-image TIFF container for a scan and its nkcolor sidecar data.

Python reference (2026-11-11). The server runs the native port through
``nkcolor.packed_tiff``; this module stays as the reference that the parity
tests compare it with, and as the Python path that a test can select.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import uuid
import zipfile
from typing import Callable, Dict, Mapping, Optional, Union

import numpy as np
import tifffile

from .capture import CaptureBundle, FORMAT, PROJECT_FORMAT
from .nikon.pipeline import has_complete_nikon_evidence


PACKED_TIFF_TAG = 65000
PACKED_MAGIC = b"NKCOLOR-PACKED-TIFF\0\x01"
PACKED_FORMAT_V1 = "nkcolor-packed-tiff-v1"
PACKED_FORMAT = "nkcolor-packed-tiff-v2"
SUPPORTED_PACKED_FORMATS = frozenset((PACKED_FORMAT_V1, PACKED_FORMAT))
TIFF_SUFFIXES = frozenset((".tif", ".tiff"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pixel_sha256(image: np.ndarray) -> str:
    pixels = np.ascontiguousarray(image)
    digest = hashlib.sha256()
    digest.update(str(pixels.dtype).encode("ascii"))
    digest.update(np.asarray(pixels.shape, dtype="<u8").tobytes())
    digest.update(memoryview(pixels).cast("B"))
    return digest.hexdigest()


def _interleave_rgbi(
    rgb: np.ndarray,
    infrared: np.ndarray,
    path: Path,
) -> np.memmap:
    """Build an RGBI source on disk without a second full image in memory."""
    if infrared.dtype != np.uint16 or infrared.shape != rgb.shape[:2]:
        raise ValueError("the infrared scan must match the 16-bit RGB scan")
    output = np.memmap(path, dtype=np.uint16, mode="w+", shape=(*rgb.shape[:2], 4))
    row_bytes = max(1, rgb.shape[1] * 4 * np.dtype(np.uint16).itemsize)
    rows = max(1, (16 * 1024 * 1024) // row_bytes)
    for start in range(0, rgb.shape[0], rows):
        stop = min(rgb.shape[0], start + rows)
        output[start:stop, :, :3] = rgb[start:stop]
        output[start:stop, :, 3] = infrared[start:stop]
    output.flush()
    return output


def _close_memmap(image: object) -> None:
    """Release a NumPy memory map before its backing file is removed.

    Windows keeps the mapped file open until the mmap handle is closed.  The
    temporary RGBI source is deleted when its temporary-directory context
    exits, so leave no live mapping at that point.
    """
    if not isinstance(image, np.memmap):
        return
    image.flush()
    mapping = getattr(image, "_mmap", None)
    if mapping is not None:
        mapping.close()


def _safe_name(name: str) -> str:
    path = PurePosixPath(str(name).replace("\\", "/"))
    if (
        path.is_absolute()
        or not path.parts
        or any(part in ("", ".", "..") or part.endswith(":") for part in path.parts)
    ):
        raise ValueError(f"unsafe packed TIFF path: {name}")
    return str(path)


def _portable_manifest(manifest: Mapping[str, object]) -> tuple[Dict[str, object], Dict[str, str]]:
    """Use ZIP path separators in a capture manifest on every host OS."""
    hashes = manifest.get("sha256")
    if not isinstance(hashes, dict):
        raise ValueError("capture manifest has no file hashes")
    path_map = {str(name): _safe_name(str(name)) for name in hashes}
    if len(set(path_map.values())) != len(path_map):
        raise ValueError("capture manifest contains duplicate portable paths")

    def convert(value: object) -> object:
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, str) and value in path_map:
            return path_map[value]
        return value

    portable = convert(dict(manifest))
    if not isinstance(portable, dict):
        raise ValueError("invalid capture manifest")
    portable["sha256"] = {
        path_map[str(name)]: digest for name, digest in hashes.items()
    }
    return portable, path_map


def _portable_hashes(value: object) -> Dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("the packed TIFF has no file hashes")
    hashes: Dict[str, object] = {}
    for raw_name, digest in value.items():
        name = _safe_name(str(raw_name))
        if name in hashes:
            raise ValueError(f"the packed TIFF manifest contains a duplicate path: {name}")
        hashes[name] = digest
    return hashes


def _zip_payload(entries: Mapping[str, bytes]) -> bytes:
    output = BytesIO()
    # Most scanner evidence is already image data. Recompressing it here holds
    # publication behind a costly CPU pass and saves little space.
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(_safe_name(name), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, entries[name])
    return output.getvalue()


def _zip_names(payload: bytes) -> list[str]:
    try:
        with zipfile.ZipFile(BytesIO(payload[len(PACKED_MAGIC) :]), "r") as archive:
            return [
                _safe_name(info.filename)
                for info in archive.infolist()
                if not info.is_dir()
            ]
    except zipfile.BadZipFile as error:
        raise ValueError("the nkcolor packed data is damaged") from error


def _write_packed_pixels(
    path: Path,
    pixels: np.ndarray,
    entries: Mapping[str, bytes],
    descriptor: Mapping[str, object],
    scan_dpi: object,
) -> None:
    """Write one packed TIFF: the pixels, and the entries in its private tag."""
    archive = dict(entries)
    archive["packed.json"] = (
        json.dumps(dict(descriptor), sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    payload = PACKED_MAGIC + _zip_payload(archive)
    packed_names = _zip_names(payload)
    if len(packed_names) != len(set(packed_names)) or set(packed_names) != set(archive):
        missing = sorted(set(archive) - set(packed_names))
        unexpected = sorted(set(packed_names) - set(archive))
        raise ValueError(
            "packed TIFF assembly changed its file list; "
            f"missing={missing}; unexpected={unexpected}"
        )

    write_options = {}
    if pixels.shape[2] == 4:
        write_options["extrasamples"] = ["unspecified"]
    if scan_dpi:
        write_options["resolution"] = (float(scan_dpi), float(scan_dpi))
        write_options["resolutionunit"] = "INCH"
    tifffile.imwrite(
        path,
        pixels,
        photometric="rgb",
        planarconfig="contig",
        compression=None,
        metadata=None,
        bigtiff=(pixels.nbytes + len(payload) > 4_000_000_000),
        extratags=[(PACKED_TIFF_TAG, "B", len(payload), payload, True)],
        **write_options,
    )


@dataclass(frozen=True)
class PackedTiff:
    path: Path
    descriptor: Dict[str, object]
    capture_manifest: Dict[str, object]
    files: Dict[str, bytes]


def read_packed_tiff(path: Path, verify: bool = True) -> PackedTiff:
    """Read and verify the private nkcolor data from a one-image TIFF."""
    from .packed_reader_reference import PackedTiffReader

    reader = PackedTiffReader.open(path)
    files = {
        name: reader.read_member(name, verify=verify)
        for name in reader.names
    }
    if verify:
        reader.verify_pixels()
    return PackedTiff(
        reader.path,
        reader.descriptor,
        reader.capture_manifest,
        files,
    )


def is_packed_tiff(path: Path) -> bool:
    try:
        with tifffile.TiffFile(path) as handle:
            tag = handle.pages[0].tags.get(PACKED_TIFF_TAG)
            if tag is None or int(tag.count) < len(PACKED_MAGIC):
                return False
            handle.filehandle.seek(int(tag.valueoffset))
            return handle.filehandle.read(len(PACKED_MAGIC)) == PACKED_MAGIC
    except (OSError, ValueError, TypeError, IndexError, tifffile.TiffFileError):
        return False


def pack_capture_tiff(
    capture: Union[Path, CaptureBundle],
    destination: Path,
    app_metadata: Optional[Path] = None,
    *,
    progress: Optional[Callable[[float, str], None]] = None,
) -> PackedTiff:
    """Copy one verified scanner capture into a one-image TIFF."""
    def report(value: float, detail: str) -> None:
        if progress is not None:
            progress(value, detail)

    if isinstance(capture, CaptureBundle):
        bundle = capture
        bundle.verify()
    else:
        bundle = CaptureBundle.load(capture, verify=True)
    report(0.10, "verified evidence")
    scan = bundle.manifest["scan"]
    source = bundle.path(scan["file"])
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(json.dumps(bundle.manifest))
    stored_scan = manifest["scan"]
    infrared_name = stored_scan.get("infrared_file")
    if infrared_name:
        stored_scan.pop("infrared_file", None)
        stored_scan["infrared_channel"] = 3
        stored_scan["channels"] = ["red", "green", "blue", "infrared"]
        manifest["sha256"].pop(str(infrared_name), None)
        manifest["evidence"] = [
            name for name in manifest.get("evidence", []) if name != infrared_name
        ]
    else:
        stored_scan.pop("infrared_channel", None)
        stored_scan["channels"] = ["red", "green", "blue"]

    stored_manifest, path_map = _portable_manifest(manifest)
    entries: Dict[str, bytes] = {
        "nikon-metadata/manifest.json": (
            json.dumps(stored_manifest, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
    }
    for relative in manifest["sha256"]:
        if relative == scan["file"]:
            continue
        entries[f"nikon-metadata/{path_map[str(relative)]}"] = bundle.path(relative).read_bytes()

    if app_metadata is None and bundle.root.name == "nikon-metadata":
        app_metadata = bundle.root.parent / "nkcolor"
    if app_metadata is not None and Path(app_metadata).is_dir():
        for name in ("edits.json", "autocrop.json"):
            source_metadata = Path(app_metadata) / name
            if source_metadata.is_file():
                entries[f"nkcolor/{name}"] = source_metadata.read_bytes()
    report(0.25, "loaded evidence")

    try:
        image = tifffile.memmap(source)
    except (OSError, ValueError):
        image = tifffile.imread(source)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint16:
        raise ValueError("the raw scan must be one 16-bit RGB image")
    infrared = None
    if infrared_name:
        infrared_path = bundle.path(str(infrared_name))
        try:
            infrared = np.asarray(tifffile.memmap(infrared_path, mode="r"))
        except (OSError, ValueError):
            infrared = np.asarray(tifffile.imread(infrared_path))
        if infrared.ndim == 3 and infrared.shape[2] == 1:
            infrared = infrared[..., 0]
        if infrared.dtype != np.uint16 or infrared.shape != image.shape[:2]:
            raise ValueError("the infrared scan must match the 16-bit RGB scan")
        stored_manifest["scan"]["shape"] = [*image.shape[:2], 4]
    else:
        stored_manifest["scan"]["shape"] = [*image.shape[:2], 3]
    entries["nikon-metadata/manifest.json"] = (
        json.dumps(stored_manifest, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    with tempfile.TemporaryDirectory(prefix="nkcolor-rgbi-", dir=destination.parent) as work:
        packed_pixels = image
        try:
            if infrared is not None:
                report(0.30, "interleaving infrared")
                packed_pixels = _interleave_rgbi(image, infrared, Path(work) / "pixels.dat")
                report(0.45, "interleaved infrared")
            report(0.46, "hashing scan pixels")
            pixel_sha256 = _pixel_sha256(packed_pixels)
            report(0.58, "hashed scan pixels")
            descriptor = {
                "format": PACKED_FORMAT,
                "pixel_sha256": pixel_sha256,
                "pixel_shape": [int(value) for value in packed_pixels.shape],
                "pixel_dtype": str(packed_pixels.dtype),
                "pixel_channels": "RGBI" if packed_pixels.shape[2] == 4 else "RGB",
                "source_scan_name": source.name,
                "source_scan_sha256": bundle.manifest["sha256"][scan["file"]],
                "sha256": {name: _sha256_bytes(data) for name, data in entries.items()},
            }
            if infrared_name:
                descriptor["source_infrared_sha256"] = bundle.manifest["sha256"][str(infrared_name)]
            report(0.65, "assembled evidence")
            report(0.66, "writing packed TIFF")
            _write_packed_pixels(
                temporary,
                packed_pixels,
                entries,
                descriptor,
                stored_manifest["scan"].get("dpi"),
            )
            report(0.95, "wrote packed TIFF")
            report(0.96, "publishing packed TIFF")
            os.replace(temporary, destination)
        finally:
            _close_memmap(packed_pixels)
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    if not is_packed_tiff(destination):
        raise ValueError(f"packed TIFF validation failed: {destination}")
    report(1.0, "published packed TIFF")
    return PackedTiff(destination, descriptor, stored_manifest, dict(entries))


def _block_mean(pixels: np.ndarray, factor: int) -> np.ndarray:
    """Average each ``factor`` by ``factor`` block of 16-bit pixels, rounded."""
    height, width = (int(pixels.shape[0]) // factor, int(pixels.shape[1]) // factor)
    if height < 1 or width < 1:
        raise ValueError("the scan is smaller than one reduced pixel")
    channels = int(pixels.shape[2])
    count = factor * factor
    output = np.empty((height, width, channels), dtype=np.uint16)
    rows = max(1, (16 * 1024 * 1024) // max(1, width * factor * factor * channels * 4))
    for start in range(0, height, rows):
        stop = min(height, start + rows)
        block = np.asarray(
            pixels[start * factor : stop * factor, : width * factor], dtype=np.uint32
        ).reshape(stop - start, factor, width, factor, channels)
        total = block.sum(axis=(1, 3), dtype=np.uint64)
        output[start:stop] = ((total + count // 2) // count).astype(np.uint16)
    return output


def reduce_packed_tiff(source: Path, destination: Path, factor: int) -> PackedTiff:
    """Write a smaller copy of one packed TIFF, for troubleshooting.

    Each copy pixel is the rounded mean of a ``factor`` by ``factor`` block of
    scan pixels. The Nikon evidence (meter scan, Nikon's frame setup capture,
    exposures) is copied unchanged, so Nikon's frame setup reads the same
    meter pixels. The copy gets its own scan identity, so a cache never mixes
    it with the source. ``reduced_from`` in the descriptor names the source.
    """
    factor = int(factor)
    if factor < 2:
        raise ValueError("the reduction factor must be 2 or more")
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    packed = read_packed_tiff(source, verify=True)
    manifest_name = "nikon-metadata/manifest.json"
    stored_manifest = json.loads(packed.files[manifest_name])
    scan = stored_manifest["scan"]
    with tifffile.TiffFile(source) as handle:
        pixels = _block_mean(handle.pages[0].asarray(), factor)
    pixel_sha256 = _pixel_sha256(pixels)
    source_shape = [int(value) for value in scan["shape"]]
    scan["shape"] = [int(value) for value in pixels.shape]
    if scan.get("dpi"):
        scan["dpi"] = max(1, int(round(float(scan["dpi"]) / factor)))
    source_scan_sha256 = str(stored_manifest["sha256"][scan["file"]])
    stored_manifest["sha256"][scan["file"]] = pixel_sha256

    entries = dict(packed.files)
    entries[manifest_name] = (
        json.dumps(stored_manifest, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    descriptor = {
        key: value
        for key, value in packed.descriptor.items()
        if key not in ("sha256", "source_infrared_sha256")
    }
    descriptor.update({
        "pixel_sha256": pixel_sha256,
        "pixel_shape": [int(value) for value in pixels.shape],
        "pixel_dtype": str(pixels.dtype),
        "source_scan_sha256": pixel_sha256,
        "sha256": {name: _sha256_bytes(data) for name, data in entries.items()},
        "reduced_from": {
            "factor": factor,
            "pixel_shape": source_shape,
            "source_scan_sha256": source_scan_sha256,
            "pixel_sha256": str(packed.descriptor.get("pixel_sha256", "")),
        },
    })
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        _write_packed_pixels(temporary, pixels, entries, descriptor, scan.get("dpi"))
        os.replace(temporary, destination)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
    return read_packed_tiff(destination, verify=True)


def pack_roll(source: Path, destination: Path) -> list[Path]:
    """Write verified packed copies of every complete capture in one roll."""
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    if destination.exists():
        raise FileExistsError(destination)
    if source == destination or source in destination.parents:
        raise ValueError("the packed roll must be outside the source roll")

    images = sorted(
        path
        for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in TIFF_SUFFIXES
    )
    if not images:
        raise ValueError(f"the roll contains no TIFF images: {source}")

    plan = []
    for image in images:
        capture = source / "metadata" / image.stem / "nikon-metadata"
        if not (capture / "manifest.json").is_file():
            raise FileNotFoundError(f"missing Nikon metadata for {image.name}: {capture}")
        bundle = CaptureBundle.load(capture, verify=True)
        scan = bundle.manifest["scan"]
        if bundle.path(scan["file"]) != image:
            raise ValueError(f"Nikon metadata points to a different scan: {image.name}")
        if not has_complete_nikon_evidence(bundle.manifest):
            raise ValueError(f"incomplete Nikon reconstruction data: {image.name}")
        plan.append((image, capture))

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    temporary.mkdir()
    try:
        outputs = []
        for image, capture in plan:
            output = temporary / image.name
            pack_capture_tiff(capture, output)
            outputs.append(output)
        if destination.exists():
            raise FileExistsError(destination)
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return [destination / output.name for output in outputs]


def unpack_packed_tiff(
    source: Path,
    destination: Path,
    project_scan_name: Optional[str] = None,
) -> CaptureBundle:
    """Restore a packed TIFF to the normal capture-folder representation."""
    packed = read_packed_tiff(source, verify=True)
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"capture folder is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(json.dumps(packed.capture_manifest))
    scan = dict(manifest["scan"])

    for name, data in packed.files.items():
        if name == "nikon-metadata/manifest.json" or name.startswith("nkcolor/"):
            continue
        prefix = "nikon-metadata/"
        if not name.startswith(prefix):
            raise ValueError(f"unexpected packed TIFF path: {name}")
        target = destination / _safe_name(name[len(prefix) :])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    if project_scan_name is None:
        scan_path = destination / "scan.tiff"
        with tifffile.TiffFile(source) as handle:
            pixels = handle.pages[0].asarray()
            write_options = {}
            if pixels.shape[2] == 4:
                write_options["extrasamples"] = ["unspecified"]
            scan_dpi = scan.get("dpi")
            if scan_dpi:
                write_options["resolution"] = (float(scan_dpi), float(scan_dpi))
                write_options["resolutionunit"] = "INCH"
            tifffile.imwrite(
                scan_path,
                pixels,
                photometric="rgb",
                planarconfig="contig",
                compression=None,
                metadata=None,
                **write_options,
            )
        scan["file"] = scan_path.name
        scan.pop("location", None)
    else:
        if Path(project_scan_name).name != project_scan_name:
            raise ValueError("the project scan name must be a plain filename")
        scan_path = Path(source)
        scan["file"] = project_scan_name
        scan["location"] = "project-root"
    manifest["format"] = PROJECT_FORMAT if project_scan_name else FORMAT
    manifest["scan"] = scan
    hashes = {
        name[len("nikon-metadata/") :]: digest
        for name, digest in packed.descriptor["sha256"].items()
        if name.startswith("nikon-metadata/")
        and name != "nikon-metadata/manifest.json"
    }
    hashes[scan["file"]] = _sha256_file(scan_path)
    manifest["sha256"] = hashes
    manifest["packed_tiff"] = {
        "format": PACKED_FORMAT,
        "pixel_sha256": packed.descriptor["pixel_sha256"],
        "source_scan_sha256": packed.descriptor["source_scan_sha256"],
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    app_files = {
        name[len("nkcolor/") :]: data
        for name, data in packed.files.items()
        if name.startswith("nkcolor/")
    }
    if app_files and destination.name == "nikon-metadata":
        app_root = destination.parent / "nkcolor"
        app_root.mkdir(parents=True, exist_ok=True)
        for name, data in app_files.items():
            target = app_root / _safe_name(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(data)
    return CaptureBundle.load(destination, verify=True)
