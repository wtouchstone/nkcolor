"""Portable scan-folder format for Nikon reconstruction."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from datetime import datetime, timezone
from typing import Dict, List, Mapping, Optional, TYPE_CHECKING

import numpy as np
import tifffile

from . import native_formats
from .native_core import get_native_core

if TYPE_CHECKING:
    from .member_cache import PackedTiffMemberCache
    from .packed_reader import PackedTiffReader
    from .verification_cache import VerificationReceiptStore


FORMAT = "nkcolor-capture-v1"
PROJECT_FORMAT = "nkcolor-capture-v2"
SUPPORTED_FORMATS = {FORMAT, PROJECT_FORMAT}
CHANNELS = ("red", "green", "blue")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _exposures(text: str) -> Dict[str, int]:
    values: Dict[str, int] = {}
    for item in text.split(","):
        name, value = item.split(":", 1)
        values[name.strip()] = int(value)
    missing = set(CHANNELS) - set(values)
    if missing:
        raise ValueError(f"missing exposure values: {sorted(missing)}")
    return {name: values[name] for name in CHANNELS}


def parse_meter_record(path: Path) -> Dict[str, object]:
    """Parse the text evidence written by the nkcolor nkscan fork."""
    startup = None
    selected = None
    nikon_final = None
    method = "generic"
    passes: List[Dict[str, object]] = []
    # Nikon's measured rectangle of each pass, by pass number
    rects: Dict[int, List[int]] = {}
    for raw_line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if line.startswith("startup="):
            startup = _exposures(line.split("=", 1)[1])
        elif line.startswith("method="):
            method = line.split("=", 1)[1]
        elif line.startswith("selected="):
            selected = _exposures(line.split("=", 1)[1])
        elif line.startswith("nikon_final="):
            nikon_final = _exposures(line.split("=", 1)[1])
        elif line.startswith("analyzer_rect="):
            number, coordinates = line.split("=", 1)[1].split(" ", 1)
            rects[int(number)] = [int(value) for value in coordinates.split(",")]
        elif line.startswith("pass="):
            match = re.match(
                r"pass=(\d+) dpi=(\d+) rows=(\d+) cols=(\d+) bits=(\d+) "
                r"channels=\[.*\] complete=(\w+) exposures=(.*)",
                line,
            )
            if not match:
                raise ValueError(f"unsupported meter pass line: {line}")
            passes.append(
                {
                    "number": int(match.group(1)),
                    "dpi": int(match.group(2)),
                    "rows": int(match.group(3)),
                    "cols": int(match.group(4)),
                    "native_bits": int(match.group(5)),
                    "complete": match.group(6).lower() == "true",
                    "exposures": _exposures(match.group(7)),
                }
            )
    if startup is None or selected is None or not passes:
        raise ValueError(f"incomplete nkscan meter record: {path}")
    # nikon-monochrome-negative: Nikon's rule with its black and white curve set
    if method not in ("generic", "nikon-negative", "nikon-monochrome-negative"):
        raise ValueError(f"unsupported meter method: {method}")
    record: Dict[str, object] = {
        "method": method,
        "startup_exposures": startup,
        "selected_exposures": selected,
        "passes": passes,
    }
    if nikon_final is not None:
        record["nikon_final_exposures"] = nikon_final
    if rects:
        record["analyzer_rects"] = rects
    return record


def scanned_exposures(manifest: Mapping[str, object]) -> Dict[str, int]:
    """The exposures the scanner used for the stored scan pixels.

    ``scan.exposures`` holds Nikon Scan's exposures: the exposures the Nikon
    reconstruction treats the scan as taken at. ``scan.scanned_exposures`` is
    present when the scanner used other exposures. An older capture has only
    ``scan.exposures``, so both are the same.
    """
    scan = manifest["scan"]
    if not isinstance(scan, Mapping):
        raise ValueError("capture manifest has no scan record")
    values = scan.get("scanned_exposures", scan["exposures"])
    return {name: int(values[name]) for name in CHANNELS}


def nikon_exposure_scale(manifest: Mapping[str, object]) -> Optional[np.ndarray]:
    """Per channel, Nikon's exposure over the scanned exposure.

    Return None when the scan was taken at Nikon's exposures.
    """
    scan = manifest["scan"]
    if not isinstance(scan, Mapping) or "scanned_exposures" not in scan:
        return None
    nikon = np.asarray([float(scan["exposures"][name]) for name in CHANNELS])
    scanned = np.asarray(
        [float(value) for value in scanned_exposures(manifest).values()]
    )
    if np.array_equal(nikon, scanned):
        return None
    if np.any(nikon <= 0.0) or np.any(scanned <= 0.0):
        raise ValueError("capture exposures must be positive")
    return nikon / scanned


_SCALE_ROWS = 256


def to_nikon_exposures(rgb: np.ndarray, manifest: Mapping[str, object]) -> np.ndarray:
    """Return 16-bit scan pixels as Nikon Scan's exposures would give them.

    Every reader that feeds the Nikon reconstruction calls this on the stored
    scan pixels, before anything else reads them. The scan stays on disk as
    the scanner took it. A capture taken at Nikon's exposures returns ``rgb``
    unchanged, as the same object. Scan pixels are linear in exposure, so each
    channel is multiplied by Nikon's exposure over the scanned exposure.
    """
    scale = nikon_exposure_scale(manifest)
    if scale is None:
        return rgb
    source = np.asarray(rgb)
    if source.dtype != np.uint16 or source.ndim != 3 or source.shape[2] != 3:
        raise TypeError("the scan must be an H by W by 3 uint16 image")
    native = get_native_core("exposure_scale")
    if native is not None and native.precalibration:
        # The Rust core runs the same float64 scale (2026-11-03).
        return native.scale_exposures(source, scale.astype(np.float64))
    factors = scale.astype(np.float64).reshape(1, 1, 3)
    output = np.empty(source.shape, dtype=np.uint16)
    # Work in row blocks so a full scan does not need a float copy.
    for row in range(0, source.shape[0], _SCALE_ROWS):
        block = source[row : row + _SCALE_ROWS].astype(np.float64) * factors
        np.clip(np.rint(block), 0.0, 65535.0, out=block)
        output[row : row + _SCALE_ROWS] = block
    return output


@dataclass(frozen=True)
class CaptureBundle:
    root: Path
    manifest: Dict[str, object]
    scan_source: Optional[Path] = field(default=None, repr=False, compare=False)
    scan_source_sha256: Optional[str] = field(default=None, repr=False, compare=False)
    infrared_source: Optional[Path] = field(default=None, repr=False, compare=False)
    infrared_source_sha256: Optional[str] = field(default=None, repr=False, compare=False)
    temporary: Optional[object] = field(default=None, repr=False, compare=False)
    packed_reader: Optional["PackedTiffReader"] = field(
        default=None, repr=False, compare=False
    )
    member_cache: Optional["PackedTiffMemberCache"] = field(
        default=None, repr=False, compare=False
    )
    verification_store: Optional["VerificationReceiptStore"] = field(
        default=None, repr=False, compare=False
    )

    @classmethod
    def load(
        cls,
        root: Path,
        verify: bool = True,
        cache_root: Optional[Path] = None,
    ) -> "CaptureBundle":
        root = Path(root)
        if root.is_file():
            from .member_cache import PackedTiffMemberCache
            from .packed_reader import PackedTiffReader
            from .verification_cache import VerificationReceiptStore

            reader = PackedTiffReader.open(root)
            temporary = None
            if cache_root is None:
                temporary = tempfile.TemporaryDirectory(prefix="nkcolor-packed-")
                materialized_root = Path(temporary.name)
                verification_store = None
            else:
                cache_root = Path(cache_root).expanduser().resolve()
                materialized_root = cache_root / "members"
                verification_store = VerificationReceiptStore(
                    cache_root / "verification"
                )
            member_cache = PackedTiffMemberCache(materialized_root)
            bundle = cls(
                root=materialized_root,
                manifest=reader.capture_manifest,
                scan_source=root.resolve(),
                scan_source_sha256=str(
                    reader.descriptor.get("source_scan_sha256", "")
                ),
                temporary=temporary,
                packed_reader=reader,
                member_cache=member_cache,
                verification_store=verification_store,
            )
            if verify:
                bundle.verify()
            return bundle
        manifest_path = root / "manifest.json"
        data = json.loads(manifest_path.read_text())
        if data.get("format") not in SUPPORTED_FORMATS:
            raise ValueError(f"unsupported capture format in {manifest_path}")
        bundle = cls(root=root, manifest=data)
        if verify:
            bundle.verify()
        return bundle

    def path(self, relative: str) -> Path:
        scan = self.manifest.get("scan", {})
        if (
            self.scan_source is not None
            and isinstance(scan, dict)
            and relative == scan.get("file")
        ):
            return self.scan_source
        if (
            self.infrared_source is not None
            and isinstance(scan, dict)
            and relative == scan.get("infrared_file")
        ):
            return self.infrared_source
        if (
            self.manifest.get("format") == PROJECT_FORMAT
            and isinstance(scan, dict)
            and scan.get("location") == "project-root"
            and relative == scan.get("file")
        ):
            name = Path(relative)
            if (
                name.name != relative
                or self.root.name != "nikon-metadata"
                or self.root.parent.parent.name != "metadata"
            ):
                raise ValueError(f"invalid project scan path: {relative}")
            return (self.root.parent.parent.parent / name).resolve()
        if self.packed_reader is not None:
            if self.member_cache is None:
                raise RuntimeError("the packed TIFF has no member cache")
            member = "nikon-metadata/" + str(PurePosixPath(relative))
            return self.member_cache.materialize(self.packed_reader, member)
        path = (self.root / relative).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError(f"capture path escapes its folder: {relative}")
        return path

    def read_bytes(self, relative: str) -> bytes:
        """Read one capture file without materializing other packed members."""
        scan = self.manifest.get("scan", {})
        if (
            self.scan_source is not None
            and isinstance(scan, dict)
            and relative == scan.get("file")
        ):
            return self.scan_source.read_bytes()
        if self.packed_reader is not None:
            if self.member_cache is None:
                raise RuntimeError("the packed TIFF has no member cache")
            member = "nikon-metadata/" + str(PurePosixPath(relative))
            return self.member_cache.materialize(
                self.packed_reader, member
            ).read_bytes()
        return self.path(relative).read_bytes()

    def verify(self) -> None:
        if self.packed_reader is not None:
            reader = self.packed_reader

            def verify_packed() -> Dict[str, object]:
                reader.verify_all()
                return {"members": len(reader.names), "pixels": True}

            if self.verification_store is None:
                verify_packed()
            else:
                if self.scan_source is None:
                    raise RuntimeError("the packed TIFF has no source path")
                # One native call checks the members and the pixels and
                # writes the receipt (2026-11-11).
                self.verification_store.verify_packed(
                    self.scan_source,
                    reader.identity.descriptor_sha256,
                    reader,
                )
            return
        hashes = self.manifest.get("sha256", {})
        if native_formats.native_for(native_formats.CAPTURE_FILES) is not None:
            self._verify_files_native(hashes)
            return
        if not isinstance(hashes, dict) or not hashes:
            raise ValueError("capture manifest has no file hashes")
        for relative, expected in hashes.items():
            scan = self.manifest.get("scan", {})
            if (
                self.scan_source is not None
                and isinstance(scan, dict)
                and str(relative) == scan.get("file")
            ):
                if not self.scan_source.is_file():
                    raise FileNotFoundError(self.scan_source)
                if self.scan_source_sha256 != expected:
                    raise ValueError(f"capture file hash mismatch: {relative}")
                continue
            if (
                self.infrared_source is not None
                and isinstance(scan, dict)
                and str(relative) == scan.get("infrared_file")
            ):
                if not self.infrared_source.is_file():
                    raise FileNotFoundError(self.infrared_source)
                if self.infrared_source_sha256 != expected:
                    raise ValueError(f"capture file hash mismatch: {relative}")
                continue
            path = self.path(str(relative))
            if not path.is_file():
                raise FileNotFoundError(path)
            actual = _sha256(path)
            if actual != expected:
                raise ValueError(f"capture file hash mismatch: {relative}")

    def _verify_files_native(self, hashes: object) -> None:
        """The file-hash loop of ``verify`` in the native library. Each
        ``path`` error is kept and raised when the loop reaches its file, as
        in the Python loop."""
        items: List[Dict[str, object]] = []
        errors: List[Optional[BaseException]] = []
        if isinstance(hashes, dict):
            for relative, expected in hashes.items():
                scan = self.manifest.get("scan", {})
                item: Dict[str, object] = {"relative": relative, "expected": expected}
                error: Optional[BaseException] = None
                if (
                    self.scan_source is not None
                    and isinstance(scan, dict)
                    and str(relative) == scan.get("file")
                ):
                    item["path"] = str(self.scan_source)
                    item["scan_source"] = True
                elif (
                    self.infrared_source is not None
                    and isinstance(scan, dict)
                    and str(relative) == scan.get("infrared_file")
                ):
                    item["path"] = str(self.infrared_source)
                    item["prehashed"] = self.infrared_source_sha256
                else:
                    try:
                        item["path"] = str(self.path(str(relative)))
                    except Exception as raised:  # noqa: BLE001 - raised in order below
                        item["path"] = None
                        error = raised
                items.append(item)
                errors.append(error)
        native_formats.call(
            native_formats.CAPTURE_FILES,
            "verify_folder",
            {"items": items, "scan_source_sha256": self.scan_source_sha256},
            deferred=errors,
        )


def package_nkscan_frame(
    source: Path,
    destination: Path,
    basename: str = "scan",
    frame: int = 1,
    nkscan_version: Optional[str] = None,
    scanner_model: Optional[str] = None,
    source_frame: Optional[int] = None,
    project_scan_name: Optional[str] = None,
    copy_scan: bool = True,
) -> CaptureBundle:
    """Package one nkscan frame and its reconstruction evidence."""
    source = Path(source)
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"capture folder is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    meter_dir = destination / "meter"
    evidence_dir = destination / "evidence"
    meter_dir.mkdir(exist_ok=True)
    evidence_dir.mkdir(exist_ok=True)

    stem = f"{basename}_{frame}"
    full_source = source / f"{stem}.tiff"
    record_source = source / f"{stem}_meter.txt"
    record = parse_meter_record(record_source)
    if project_scan_name is not None and not copy_scan:
        raise ValueError("project_scan_name and copy_scan=False cannot be used together")
    if project_scan_name is not None:
        scan_name = Path(project_scan_name)
        if scan_name.name != project_scan_name:
            raise ValueError("the project scan name must be a plain filename")
        full_destination = full_source
        stored_scan_name = project_scan_name
    elif copy_scan:
        full_destination = destination / "scan.tiff"
        shutil.copy2(full_source, full_destination)
        stored_scan_name = "scan.tiff"
    else:
        # The live scanner path packs this source immediately. Keep the source
        # external so a large scan is not copied into a second temporary file.
        full_destination = full_source
        stored_scan_name = "scan.tiff"
    full_ir_source = source / f"{stem}_IR.tiff"
    full_ir_destination = destination / "infrared.tiff"
    has_ir = full_ir_source.is_file()
    if has_ir and copy_scan:
        shutil.copy2(full_ir_source, full_ir_destination)
    record_destination = evidence_dir / "nkscan-meter.txt"
    shutil.copy2(record_source, record_destination)

    meter_passes = []
    copied = [record_destination]
    if has_ir and copy_scan:
        copied.append(full_ir_destination)
    for pass_record in record["passes"]:
        number = int(pass_record["number"])
        meter_source = source / f"{stem}_meter_{number}.tiff"
        meter_destination = meter_dir / f"pass-{number:02d}.tiff"
        shutil.copy2(meter_source, meter_destination)
        copied.append(meter_destination)
        packaged_pass = {**pass_record, "file": meter_destination.relative_to(destination).as_posix()}
        meter_ir_source = source / f"{stem}_meter_{number}_IR.tiff"
        if meter_ir_source.is_file():
            meter_ir_destination = meter_dir / f"pass-{number:02d}-infrared.tiff"
            shutil.copy2(meter_ir_source, meter_ir_destination)
            copied.append(meter_ir_destination)
            packaged_pass["infrared_file"] = meter_ir_destination.relative_to(destination).as_posix()
        meter_passes.append(packaged_pass)

    for evidence in sorted(source.glob(f"{stem}_*.bin")):
        target = evidence_dir / evidence.name
        shutil.copy2(evidence, target)
        copied.append(target)
    ccd_source = source / f"{stem}_ccd.txt"
    if ccd_source.is_file():
        # Where each pixel came from on the CCD, which banding keys on.
        target = evidence_dir / "nkscan-ccd.txt"
        shutil.copy2(ccd_source, target)
        copied.append(target)
    for name in ("command.json", "nkscan.log"):
        evidence = source / name
        if evidence.is_file():
            target = evidence_dir / name
            shutil.copy2(evidence, target)
            copied.append(target)

    dust = None
    dust_record_source = source / f"{stem}_dust.json"
    if dust_record_source.is_file():
        dust = json.loads(dust_record_source.read_text())
        if not isinstance(dust, dict):
            raise ValueError(f"invalid dust record: {dust_record_source}")
        for key in ("source_file", "log_file", "repair_map"):
            value = dust.get(key)
            if not value:
                continue
            artifact = source / str(value)
            if not artifact.is_file():
                raise FileNotFoundError(artifact)
            target = evidence_dir / artifact.name
            shutil.copy2(artifact, target)
            copied.append(target)
            dust[key] = target.relative_to(destination).as_posix()
        target = evidence_dir / "dust.json"
        target.write_text(json.dumps(dust, indent=2) + "\n")
        copied.append(target)

    banding = None
    banding_record_source = source / f"{stem}_banding.json"
    if banding_record_source.is_file():
        # The scan pixels were corrected for multi-line banding before
        # packaging. Keep the correction that was applied.
        banding = json.loads(banding_record_source.read_text())
        if not isinstance(banding, dict):
            raise ValueError(f"invalid banding record: {banding_record_source}")
        target = evidence_dir / "banding.json"
        target.write_text(json.dumps(banding, indent=2) + "\n")
        copied.append(target)

    with tifffile.TiffFile(full_destination) as handle:
        page = handle.pages[0]
        shape = list(page.shape)
        stored_bits = int(page.dtype.itemsize * 8)
        resolution_tag = page.tags.get("XResolution")
        scan_dpi = None
        if resolution_tag is not None:
            value = resolution_tag.value
            try:
                scan_dpi = int(round(float(value[0]) / float(value[1])))
            except (IndexError, TypeError, ZeroDivisionError):
                try:
                    scan_dpi = int(round(float(value)))
                except (TypeError, ValueError):
                    scan_dpi = None

    # Import here because the Nikon pipeline also reads CaptureBundle.
    from nkcolor.nikon.pipeline import scanner_pipeline

    # Both film types share the analyzer rectangle
    profile = scanner_pipeline(scanner_model)
    if profile is None:
        analyzer_rect = [50, 36, 375, 245]
    else:
        first_pass = meter_passes[0]
        oriented_shape = (int(first_pass["cols"]), int(first_pass["rows"]))
        analyzer_rect = list(profile.analyzer_rectangle(oriented_shape))
        # nkscan records Nikon's crop for the scanner, holder and format;
        # the frame setup reads the last pass (2026-11-13)
        recorded = record.get("analyzer_rects", {}).get(int(meter_passes[-1]["number"]))
        if profile.recorded_analyzer_rect and recorded is not None and len(recorded) == 4:
            analyzer_rect = list(recorded)

    manifest: Dict[str, object] = {
        "format": PROJECT_FORMAT if project_scan_name is not None else FORMAT,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scanner": {
            "driver": "nkscan",
            "driver_version": nkscan_version,
            "model": scanner_model,
        },
        "frame": {"number": int(source_frame if source_frame is not None else frame)},
        "scan": {
            "file": stored_scan_name,
            "shape": shape,
            "stored_bits": stored_bits,
            "native_bits": int(meter_passes[0]["native_bits"]),
            "encoding": "full-range-u16",
            # Nikon Scan's exposures. The Nikon reconstruction treats the scan
            # as taken at these; `to_nikon_exposures` rescales the pixels.
            "exposures": record.get(
                "nikon_final_exposures", record["selected_exposures"]
            ),
            **({"dpi": scan_dpi} if scan_dpi and scan_dpi > 1 else {}),
        },
        "meter": {
            "method": record["method"],
            "startup_exposures": record["startup_exposures"],
            "passes": meter_passes,
            "orientation": "nkscan-sensor-rows",
            "nikon_analyzer_rect": analyzer_rect,
        },
        "evidence": [path.relative_to(destination).as_posix() for path in copied],
    }
    command_source = source / "command.json"
    if command_source.is_file():
        # The film type the scan was made for; a slide renders with Nikon's
        # slide tables (2026-11-13, ``nkcolor.nikon.slides``)
        from nkcolor.nikon.slides import command_film

        film = command_film(json.loads(command_source.read_text()))
        if film is not None:
            manifest["scan"]["film"] = film
    if "nikon_final_exposures" in record:
        # What the scanner used for the stored pixels
        manifest["scan"]["scanned_exposures"] = record["selected_exposures"]
    if project_scan_name is not None:
        manifest["scan"]["location"] = "project-root"
    if has_ir:
        manifest["scan"]["infrared_file"] = "infrared.tiff"
        if not copy_scan:
            manifest["evidence"].insert(1, "infrared.tiff")
    if dust is not None:
        manifest["dust"] = dust
    if banding is not None:
        manifest["banding"] = {
            key: banding[key] for key in ("format", "scanner_model", "dpi") if key in banding
        }
        manifest["banding"]["record"] = (
            evidence_dir / "banding.json"
        ).relative_to(destination).as_posix()
    scan_digest = _sha256(full_source)
    ir_digest = _sha256(full_ir_source) if (has_ir and not copy_scan) else None
    manifest["sha256"] = {stored_scan_name: scan_digest}
    if ir_digest is not None:
        manifest["sha256"]["infrared.tiff"] = ir_digest
    manifest["sha256"].update({
        path.relative_to(destination).as_posix(): _sha256(path) for path in copied
    })
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not copy_scan:
        bundle = CaptureBundle(
            root=destination,
            manifest=manifest,
            scan_source=full_source.resolve(),
            scan_source_sha256=scan_digest,
            infrared_source=full_ir_source.resolve() if has_ir else None,
            infrared_source_sha256=ir_digest,
        )
        bundle.verify()
        return bundle
    return CaptureBundle.load(destination, verify=project_scan_name is None)
