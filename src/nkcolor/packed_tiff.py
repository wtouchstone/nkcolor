"""One-image TIFF container for a scan and its nkcolor sidecar data.

The reader, the writer and the reduced copy run in the native library
(2026-11-11, ``native/src/formats``). A packed TIFF that the native writer
writes has the same bytes as one that the Python reference writes.
``packed_tiff_reference`` keeps the Python reference; a test can select it
with ``native_core.python_reference_for_tests()``.

``pack_roll`` and ``unpack_packed_tiff`` are command-line tools. They are
not on a server path and run the Python reference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Union

import numpy as np

from . import native_formats
from .capture import CaptureBundle
from .native_formats import PACKED_TIFF
from . import packed_tiff_reference as _reference
from .packed_tiff_reference import (
    PACKED_FORMAT,
    PACKED_FORMAT_V1,
    PACKED_MAGIC,
    PACKED_TIFF_TAG,
    SUPPORTED_PACKED_FORMATS,
    TIFF_SUFFIXES,
    PackedTiff,
    pack_roll,
    unpack_packed_tiff,
)

__all__ = [
    "PACKED_FORMAT",
    "PACKED_FORMAT_V1",
    "PACKED_MAGIC",
    "PACKED_TIFF_TAG",
    "SUPPORTED_PACKED_FORMATS",
    "TIFF_SUFFIXES",
    "PackedTiff",
    "is_packed_tiff",
    "pack_capture_tiff",
    "pack_roll",
    "read_packed_tiff",
    "reduce_packed_tiff",
    "unpack_packed_tiff",
]


def read_packed_tiff(path: Path, verify: bool = True) -> PackedTiff:
    """Read and verify the private nkcolor data from a one-image TIFF."""
    if native_formats.native_for(PACKED_TIFF) is None:
        return _reference.read_packed_tiff(path, verify=verify)
    from .packed_reader import PackedTiffReader

    reader = PackedTiffReader.open(path)
    files = reader.read_all(verify=verify)
    return PackedTiff(reader.path, reader.descriptor, reader.capture_manifest, files)


def is_packed_tiff(path: Path) -> bool:
    if native_formats.native_for(PACKED_TIFF) is None:
        return _reference.is_packed_tiff(path)
    try:
        text = native_formats.path_text(path)
    except TypeError:
        return False
    answer, _data = native_formats.call(PACKED_TIFF, "is_packed", {"path": text})
    return bool(answer["result"])


def pack_capture_tiff(
    capture: Union[Path, CaptureBundle],
    destination: Path,
    app_metadata: Optional[Path] = None,
    *,
    progress: Optional[Callable[[float, str], None]] = None,
    verified: bool = False,
) -> PackedTiff:
    """Copy one verified scanner capture into a one-image TIFF."""
    if native_formats.native_for(PACKED_TIFF) is None:
        return _reference.pack_capture_tiff(
            capture, destination, app_metadata, progress=progress
        )

    def report(value: float, detail: str) -> None:
        if progress is not None:
            progress(value, detail)

    if isinstance(capture, CaptureBundle):
        bundle = capture
        if not verified:
            bundle.verify()
    else:
        bundle = CaptureBundle.load(capture, verify=True)
    report(0.10, "verified evidence")
    scan = bundle.manifest["scan"]
    source = bundle.path(scan["file"])
    destination = Path(destination)
    # The capture files, as the reference reads them after its checks.
    hashes = bundle.manifest.get("sha256")
    paths: Dict[str, str] = {}
    if isinstance(hashes, dict):
        for relative in hashes:
            if relative == scan["file"]:
                continue
            paths[str(relative)] = str(bundle.path(relative))
    infrared_name = scan.get("infrared_file") if isinstance(scan, dict) else None
    infrared = str(bundle.path(str(infrared_name))) if infrared_name else None
    if app_metadata is None and bundle.root.name == "nikon-metadata":
        app_metadata = bundle.root.parent / "nkcolor"
    request = {
        "destination": str(destination),
        "manifest": bundle.manifest,
        "paths": paths,
        "source": str(source),
        "infrared": infrared,
        "app_metadata": None if app_metadata is None else str(app_metadata),
    }
    answer, data = native_formats.call(PACKED_TIFF, "pack", request, progress=progress)
    return PackedTiff(
        destination,
        answer["descriptor"],
        answer["manifest"],
        native_formats.files(answer["files"], data),
    )


def reduce_packed_tiff(source: Path, destination: Path, factor: int) -> PackedTiff:
    """Write a smaller copy of one packed TIFF, for troubleshooting.

    Each copy pixel is the rounded mean of a ``factor`` by ``factor`` block of
    scan pixels. The Nikon evidence (meter scan, Nikon's frame setup capture,
    exposures) is copied unchanged, so Nikon's frame setup reads the same
    meter pixels. The copy gets its own scan identity, so a cache never mixes
    it with the source. ``reduced_from`` in the descriptor names the source.
    """
    if native_formats.native_for(PACKED_TIFF) is None:
        return _reference.reduce_packed_tiff(source, destination, factor)
    factor = int(factor)
    destination = Path(destination)
    native_formats.call(
        PACKED_TIFF,
        "reduce",
        {"source": str(Path(source)), "destination": str(destination), "factor": factor},
    )
    return read_packed_tiff(destination, verify=True)


def _write_packed_pixels(
    path: Path,
    pixels: np.ndarray,
    entries: Mapping[str, bytes],
    descriptor: Mapping[str, object],
    scan_dpi: object,
) -> None:
    """Write one packed TIFF: the pixels, and the entries in its private tag.

    The native twin of ``packed_tiff_reference._write_packed_pixels``, for
    the parity tests.
    """
    if native_formats.native_for(PACKED_TIFF) is None:
        _reference._write_packed_pixels(path, pixels, entries, descriptor, scan_dpi)
        return
    array = np.ascontiguousarray(pixels, dtype="<u2")
    if array.ndim != 3:
        raise ValueError("the packed pixels must be H by W by C")
    blob = bytearray(array.tobytes())
    listing = []
    for name, data in entries.items():
        listing.append([str(name), [len(blob), len(data)]])
        blob.extend(data)
    pixel_slice = [0, array.nbytes]
    native_formats.call(
        PACKED_TIFF,
        "write_packed",
        {
            "path": str(Path(path)),
            "height": int(array.shape[0]),
            "width": int(array.shape[1]),
            "channels": int(array.shape[2]),
            "pixels": pixel_slice,
            "entries": listing,
            "descriptor": json.loads(json.dumps(dict(descriptor))),
            "scan_dpi": scan_dpi,
        },
        bytes(blob),
    )
