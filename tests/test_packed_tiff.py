import ast
import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import tifffile

from nkcolor.capture import CaptureBundle, package_nkscan_frame
from nkcolor.native_core import python_reference_for_tests
from nkcolor.nikon import NikonEditSession
from nkcolor.packed_tiff import (
    PACKED_MAGIC,
    PACKED_TIFF_TAG,
    is_packed_tiff,
    pack_capture_tiff,
    pack_roll,
    read_packed_tiff,
    reduce_packed_tiff,
    unpack_packed_tiff,
)


@pytest.fixture
def python_reference():
    """Run the Python reference: the test replaces its internal calls."""
    with python_reference_for_tests():
        yield


def _write_packed_payload(source: Path, destination: Path, entries) -> None:
    output = BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, contents in entries.items():
            archive.writestr(name, contents)
    payload = PACKED_MAGIC + output.getvalue()
    pixels = tifffile.imread(source)
    options = {"extrasamples": ["unspecified"]} if pixels.shape[2] == 4 else {}
    tifffile.imwrite(
        destination,
        pixels,
        photometric="rgb",
        metadata=None,
        extratags=[(PACKED_TIFF_TAG, "B", len(payload), payload, True)],
        **options,
    )


def _capture(root: Path) -> CaptureBundle:
    source = root / "source"
    source.mkdir()
    scan = np.arange(8 * 10 * 3, dtype=np.uint16).reshape(8, 10, 3)
    meter = np.arange(281 * 413 * 3, dtype=np.uint16).reshape(281, 413, 3)
    tifffile.imwrite(source / "scan_1.tiff", scan, photometric="rgb")
    tifffile.imwrite(
        source / "scan_1_IR.tiff",
        np.arange(8 * 10, dtype=np.uint16).reshape(8, 10),
    )
    tifffile.imwrite(root / "source.tiff", scan, photometric="rgb")
    tifffile.imwrite(source / "scan_1_meter_1.tiff", meter, photometric="rgb")
    (source / "scan_1_meter.txt").write_text(
        "format=nkscan-meter-v2\n"
        "method=nikon-negative\n"
        "startup=red:10,green:20,blue:30\n"
        "pass=1 dpi=285 rows=281 cols=413 bits=14 channels=[1, 2, 3] "
        "complete=true exposures=red:16,green:80,blue:161\n"
        "selected=red:100,green:200,blue:300\n"
    )
    (source / "scan_1_scan_windows.bin").write_bytes(b"window")
    return package_nkscan_frame(
        source,
        root / "metadata" / "source" / "nikon-metadata",
        scanner_model="LS-50 ED",
        project_scan_name="source.tiff",
    )


def test_packed_tiff_has_one_interleaved_rgbi_image_and_verified_sidecar(tmp_path):
    roll = tmp_path / "source-roll"
    roll.mkdir()
    bundle = _capture(roll)
    source_pixels = tifffile.imread(bundle.path(bundle.manifest["scan"]["file"]))
    app_metadata = bundle.root.parent / "nkcolor"
    app_metadata.mkdir()
    (app_metadata / "edits.json").write_text('{"edit":true}\n')
    packed_path = tmp_path / "packed.tiff"

    packed = pack_capture_tiff(bundle.root, packed_path)

    with tifffile.TiffFile(packed_path) as handle:
        assert len(handle.pages) == 1
        assert handle.pages[0].index == 0
        assert handle.pages[0].bitspersample == 16
        assert handle.pages[0].samplesperpixel == 4
        assert handle.pages[0].photometric.name == "RGB"
        assert handle.pages[0].compression.name == "NONE"
        assert tuple(int(value) for value in handle.pages[0].extrasamples) == (0,)
        assert PACKED_TIFF_TAG in handle.pages[0].tags
        pixels = handle.pages[0].asarray()
        assert np.array_equal(pixels[..., :3], source_pixels)
        assert np.array_equal(pixels[..., 3], np.arange(8 * 10, dtype=np.uint16).reshape(8, 10))
    assert is_packed_tiff(packed_path)
    assert packed.capture_manifest["meter"]["method"] == "nikon-negative"
    assert packed.capture_manifest["scan"]["infrared_channel"] == 3
    assert packed.capture_manifest["scan"]["channels"] == ["red", "green", "blue", "infrared"]
    assert "nikon-metadata/infrared.tiff" not in packed.files
    assert packed.files["nkcolor/edits.json"] == b'{"edit":true}\n'


def test_rgbi_interleave_map_is_closed_before_temporary_directory_cleanup(
    tmp_path, monkeypatch, python_reference
):
    """Windows must release pixels.dat before TemporaryDirectory removes it."""
    import nkcolor.packed_tiff_reference as packed_module

    roll = tmp_path / "source-roll"
    roll.mkdir()
    bundle = _capture(roll)
    packed_path = tmp_path / "packed.tiff"
    real_interleave = packed_module._interleave_rgbi
    real_temporary_directory = packed_module.tempfile.TemporaryDirectory
    state = {}

    def capture_interleave(*args, **kwargs):
        result = real_interleave(*args, **kwargs)
        state["pixels"] = result
        return result

    class TrackingTemporaryDirectory:
        def __init__(self, *args, **kwargs):
            self._inner = real_temporary_directory(*args, **kwargs)

        def __enter__(self):
            return self._inner.__enter__()

        def __exit__(self, *args):
            pixels = state.get("pixels")
            assert pixels is not None
            assert pixels._mmap.closed, "pixels.dat is still mapped during cleanup"
            return self._inner.__exit__(*args)

    monkeypatch.setattr(packed_module, "_interleave_rgbi", capture_interleave)
    monkeypatch.setattr(
        packed_module.tempfile, "TemporaryDirectory", TrackingTemporaryDirectory
    )

    pack_capture_tiff(bundle, packed_path)

    real_pixel_sha256 = packed_module._pixel_sha256

    def fail_after_interleave(pixels):
        if pixels is state.get("pixels"):
            raise RuntimeError("injected assembly failure")
        return real_pixel_sha256(pixels)

    monkeypatch.setattr(packed_module, "_pixel_sha256", fail_after_interleave)
    with pytest.raises(RuntimeError, match="injected assembly failure"):
        pack_capture_tiff(bundle, tmp_path / "failed-packed.tiff")


@pytest.mark.parametrize("implementation", ["native", "reference"])
def test_packing_reports_progress_without_rereading_the_finished_image(
    tmp_path, monkeypatch, implementation
):
    import nkcolor.packed_tiff as packed_module
    import nkcolor.packed_tiff_reference as reference_module

    roll = tmp_path / "source-roll"
    roll.mkdir()
    bundle = _capture(roll)
    packed_path = tmp_path / "packed.tiff"
    reports = []

    def unexpected_read(*_args, **_kwargs):
        raise AssertionError("packing reread the completed image")

    monkeypatch.setattr(packed_module, "read_packed_tiff", unexpected_read)
    monkeypatch.setattr(reference_module, "read_packed_tiff", unexpected_read)
    if implementation == "reference":
        with python_reference_for_tests():
            packed = pack_capture_tiff(
                bundle,
                packed_path,
                progress=lambda value, detail: reports.append((value, detail)),
            )
    else:
        packed = pack_capture_tiff(
            bundle,
            packed_path,
            progress=lambda value, detail: reports.append((value, detail)),
        )

    assert packed.path == packed_path
    assert reports == [
        (0.10, "verified evidence"),
        (0.25, "loaded evidence"),
        (0.30, "interleaving infrared"),
        (0.45, "interleaved infrared"),
        (0.46, "hashing scan pixels"),
        (0.58, "hashed scan pixels"),
        (0.65, "assembled evidence"),
        (0.66, "writing packed TIFF"),
        (0.95, "wrote packed TIFF"),
        (0.96, "publishing packed TIFF"),
        (1.0, "published packed TIFF"),
    ]
    with tifffile.TiffFile(packed_path) as handle:
        payload = bytes(handle.pages[0].tags[PACKED_TIFF_TAG].value)
    with zipfile.ZipFile(BytesIO(payload[len(b"NKCOLOR-PACKED-TIFF\0\x01") :])) as archive:
        assert all(item.compress_type == zipfile.ZIP_STORED for item in archive.infolist())


def test_packing_progress_reports_hash_completion_only_after_hash_returns(
    tmp_path, monkeypatch, python_reference
):
    import nkcolor.packed_tiff_reference as packed_module

    roll = tmp_path / "source-roll"
    roll.mkdir()
    bundle = _capture(roll)
    reports = []

    def fail_hash(_pixels):
        raise RuntimeError("injected hash failure")

    monkeypatch.setattr(packed_module, "_pixel_sha256", fail_hash)

    with pytest.raises(RuntimeError, match="injected hash failure"):
        pack_capture_tiff(
            bundle,
            tmp_path / "failed-packed.tiff",
            progress=lambda value, detail: reports.append((value, detail)),
        )

    assert reports[-1] == (0.46, "hashing scan pixels")
    assert all(detail != "hashed scan pixels" for _value, detail in reports)


def test_native_packing_stops_when_progress_raises(tmp_path):
    """An exception in the progress callback stops the native writer, as it
    stops the reference, and leaves no file."""
    roll = tmp_path / "source-roll"
    roll.mkdir()
    bundle = _capture(roll)
    destination = tmp_path / "out" / "packed.tiff"

    def progress(value, detail):
        if detail == "interleaving infrared":
            raise RuntimeError("stop here")

    with pytest.raises(RuntimeError, match="stop here"):
        pack_capture_tiff(bundle, destination, progress=progress)

    assert not destination.exists()
    assert list(destination.parent.iterdir()) == []


def test_capture_bundle_reads_a_packed_tiff_directly(tmp_path):
    roll = tmp_path / "source-roll"
    roll.mkdir()
    source_bundle = _capture(roll)
    packed_path = tmp_path / "packed.tiff"
    pack_capture_tiff(source_bundle.root, packed_path)

    bundle = CaptureBundle.load(packed_path, verify=True)

    assert bundle.path(bundle.manifest["scan"]["file"]) == packed_path.resolve()
    pixels = tifffile.imread(bundle.path(bundle.manifest["scan"]["file"]))
    assert np.array_equal(pixels[..., :3], tifffile.imread(source_bundle.path(source_bundle.manifest["scan"]["file"])))
    assert np.array_equal(pixels[..., 3], tifffile.imread(source_bundle.path("infrared.tiff")))


def test_nikon_editor_reads_a_packed_tiff_directly(tmp_path):
    roll = tmp_path / "source-roll"
    roll.mkdir()
    source_bundle = _capture(roll)
    packed_path = tmp_path / "packed.tiff"
    pack_capture_tiff(source_bundle.root, packed_path)

    editor = NikonEditSession(
        packed_path,
        draft_size=8,
        display_size=8,
        editor_size=8,
    )

    assert editor.bundle.path(editor.bundle.manifest["scan"]["file"]) == packed_path
    assert editor.full_source_shape == (8, 10, 3)


def test_reduced_packed_tiff_averages_pixels_and_keeps_nikon_evidence(tmp_path):
    roll = tmp_path / "source-roll"
    roll.mkdir()
    source_bundle = _capture(roll)
    packed_path = tmp_path / "packed.tiff"
    source = pack_capture_tiff(source_bundle.root, packed_path)

    reduced = reduce_packed_tiff(packed_path, tmp_path / "reduced.tiff", 2)

    full = tifffile.imread(packed_path).astype(np.uint32)
    blocks = full[:8, :10].reshape(4, 2, 5, 2, 4).sum(axis=(1, 3))
    assert np.array_equal(tifffile.imread(reduced.path), ((blocks + 2) // 4).astype(np.uint16))
    assert reduced.capture_manifest["scan"]["shape"] == [4, 5, 4]
    for name, data in source.files.items():
        if name != "nikon-metadata/manifest.json":
            assert reduced.files[name] == data
    scan_file = reduced.capture_manifest["scan"]["file"]
    assert reduced.capture_manifest["sha256"][scan_file] == reduced.descriptor["pixel_sha256"]
    assert reduced.descriptor["reduced_from"] == {
        "factor": 2,
        "pixel_shape": [8, 10, 4],
        "source_scan_sha256": source.capture_manifest["sha256"][scan_file],
        "pixel_sha256": source.descriptor["pixel_sha256"],
    }
    editor = NikonEditSession(reduced.path, draft_size=4, display_size=4, editor_size=4)
    assert editor.full_source_shape == (4, 5, 3)


def test_reduced_packed_tiff_refuses_factor_one_and_existing_output(tmp_path):
    roll = tmp_path / "source-roll"
    roll.mkdir()
    packed_path = tmp_path / "packed.tiff"
    pack_capture_tiff(_capture(roll).root, packed_path)

    with pytest.raises(ValueError, match="2 or more"):
        reduce_packed_tiff(packed_path, tmp_path / "reduced.tiff", 1)
    with pytest.raises(FileExistsError):
        reduce_packed_tiff(packed_path, packed_path, 2)

def test_packed_tiff_unpacks_as_a_verified_project_capture(tmp_path):
    source_roll = tmp_path / "source-roll"
    source_roll.mkdir()
    bundle = _capture(source_roll)
    packed_roll = tmp_path / "packed-roll"
    packed_roll.mkdir()
    packed_path = packed_roll / "frame-01.tiff"
    pack_capture_tiff(bundle.root, packed_path)
    destination = packed_roll / "metadata" / "frame-01" / "nikon-metadata"

    restored = unpack_packed_tiff(
        packed_path,
        destination,
        project_scan_name=packed_path.name,
    )

    CaptureBundle.load(restored.root, verify=True)
    assert restored.path(restored.manifest["scan"]["file"]) == packed_path.resolve()
    restored_pixels = tifffile.imread(restored.path(restored.manifest["scan"]["file"]))
    assert np.array_equal(restored_pixels[..., :3], tifffile.imread(bundle.path(bundle.manifest["scan"]["file"])))
    assert np.array_equal(restored_pixels[..., 3], tifffile.imread(bundle.path("infrared.tiff")))


def test_packed_tiff_detects_changed_embedded_data(tmp_path):
    roll = tmp_path / "source-roll"
    roll.mkdir()
    bundle = _capture(roll)
    packed_path = tmp_path / "packed.tiff"
    pack_capture_tiff(bundle.root, packed_path)
    with tifffile.TiffFile(packed_path) as handle:
        payload = bytearray(handle.pages[0].tags[PACKED_TIFF_TAG].value)
    payload[-20] ^= 1
    image = tifffile.imread(packed_path)
    changed = tmp_path / "changed.tiff"
    tifffile.imwrite(
        changed,
        image,
        photometric="rgb",
        metadata=None,
        extratags=[(PACKED_TIFF_TAG, "B", len(payload), bytes(payload), True)],
    )

    try:
        read_packed_tiff(changed, verify=True)
    except (ValueError, OSError):
        pass
    else:
        raise AssertionError("changed packed data passed validation")


def test_packed_tiff_reads_windows_paths_written_before_portable_path_fix(tmp_path):
    roll = tmp_path / "source-roll"
    roll.mkdir()
    bundle = _capture(roll)
    packed_path = tmp_path / "packed.tiff"
    pack_capture_tiff(bundle.root, packed_path)
    with tifffile.TiffFile(packed_path) as handle:
        payload = bytes(handle.pages[0].tags[PACKED_TIFF_TAG].value)
    with zipfile.ZipFile(BytesIO(payload[len(PACKED_MAGIC) :])) as archive:
        entries = {
            info.filename: archive.read(info)
            for info in archive.infolist()
            if not info.is_dir()
        }

    manifest = json.loads(entries["nikon-metadata/manifest.json"])
    old_paths = {
        name: name.replace("/", "\\") for name in manifest["sha256"]
    }

    def convert(value):
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        return old_paths.get(value, value) if isinstance(value, str) else value

    legacy_manifest = convert(manifest)
    legacy_manifest["sha256"] = {
        old_paths[name]: digest for name, digest in manifest["sha256"].items()
    }
    manifest_bytes = (
        json.dumps(legacy_manifest, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    entries["nikon-metadata/manifest.json"] = manifest_bytes

    descriptor = json.loads(entries["packed.json"])
    descriptor["sha256"] = {
        (
            "nikon-metadata/" + name[len("nikon-metadata/") :].replace("/", "\\")
            if name.startswith("nikon-metadata/")
            else name
        ): (
            hashlib.sha256(manifest_bytes).hexdigest()
            if name == "nikon-metadata/manifest.json"
            else digest
        )
        for name, digest in descriptor["sha256"].items()
    }
    entries["packed.json"] = (
        json.dumps(descriptor, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    legacy_path = tmp_path / "legacy-windows.tiff"
    _write_packed_payload(packed_path, legacy_path, entries)

    packed = read_packed_tiff(legacy_path, verify=True)
    reopened = CaptureBundle.load(legacy_path, verify=True)

    assert all("\\" not in name for name in packed.descriptor["sha256"])
    assert all("\\" not in name for name in packed.capture_manifest["sha256"])
    assert reopened.manifest["scan"]["infrared_channel"] == 3


def test_packed_tiff_file_list_error_names_the_difference(tmp_path):
    roll = tmp_path / "source-roll"
    roll.mkdir()
    bundle = _capture(roll)
    packed_path = tmp_path / "packed.tiff"
    pack_capture_tiff(bundle.root, packed_path)
    with tifffile.TiffFile(packed_path) as handle:
        payload = bytes(handle.pages[0].tags[PACKED_TIFF_TAG].value)
    with zipfile.ZipFile(BytesIO(payload[len(PACKED_MAGIC) :])) as archive:
        entries = {
            info.filename: archive.read(info)
            for info in archive.infolist()
            if not info.is_dir()
        }
    descriptor = json.loads(entries["packed.json"])
    descriptor["sha256"]["nikon-metadata/missing.bin"] = "0" * 64
    entries["packed.json"] = json.dumps(descriptor).encode("utf-8")
    broken_path = tmp_path / "missing-entry.tiff"
    _write_packed_payload(packed_path, broken_path, entries)

    try:
        read_packed_tiff(broken_path, verify=True)
    except ValueError as error:
        assert "missing=['nikon-metadata/missing.bin']" in str(error)
        assert "unexpected=[]" in str(error)
    else:
        raise AssertionError("a missing packed file passed validation")


def test_pack_roll_writes_a_separate_copy_without_changing_source(tmp_path):
    source_roll = tmp_path / "source-roll"
    source_roll.mkdir()
    bundle = _capture(source_roll)
    source_files = {
        path.relative_to(source_roll): path.read_bytes()
        for path in source_roll.rglob("*")
        if path.is_file()
    }
    destination = tmp_path / "packed-roll"

    outputs = pack_roll(source_roll, destination)

    assert outputs == [destination / "source.tiff"]
    assert is_packed_tiff(outputs[0])
    assert not (destination / "metadata").exists()
    assert source_files == {
        path.relative_to(source_roll): path.read_bytes()
        for path in source_roll.rglob("*")
        if path.is_file()
    }


def test_pack_roll_checks_every_image_before_it_writes(tmp_path):
    source_roll = tmp_path / "source-roll"
    source_roll.mkdir()
    _capture(source_roll)
    tifffile.imwrite(
        source_roll / "missing-sidecar.tiff",
        np.zeros((4, 5, 3), dtype=np.uint16),
        photometric="rgb",
    )
    destination = tmp_path / "packed-roll"

    try:
        pack_roll(source_roll, destination)
    except FileNotFoundError as error:
        assert "missing-sidecar.tiff" in str(error)
    else:
        raise AssertionError("roll with missing Nikon data passed validation")
    assert not destination.exists()


def test_pack_roll_refuses_to_replace_an_output_folder(tmp_path):
    source_roll = tmp_path / "source-roll"
    source_roll.mkdir()
    _capture(source_roll)
    destination = tmp_path / "packed-roll"
    destination.mkdir()

    try:
        pack_roll(source_roll, destination)
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing output folder was accepted")


def test_standalone_roll_script_needs_no_nkcolor_import(tmp_path):
    source_roll = tmp_path / "source-roll"
    source_roll.mkdir()
    _capture(source_roll)
    destination = tmp_path / "packed-roll"
    source_script = Path(__file__).parents[1] / "tools" / "pack_roll.py"
    source = source_script.read_text()
    script = tmp_path / "pack_roll.py"
    script.write_text(source)

    imports = [
        alias.name
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Import)
        for alias in node.names
    ] + [
        node.module or ""
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom)
    ]
    assert all(name != "nkcolor" and not name.startswith("nkcolor.") for name in imports)
    subprocess.run(
        [sys.executable, str(script), str(source_roll), "-o", str(destination)],
        check=True,
        cwd=tmp_path,
    )
    read_packed_tiff(destination / "source.tiff", verify=True)


def test_standalone_roll_script_recovers_verified_legacy_nikon_meter(tmp_path):
    source_roll = tmp_path / "source-roll"
    source_roll.mkdir()
    bundle = _capture(source_roll)
    command_path = bundle.root / "evidence" / "command.json"
    command_path.write_text(json.dumps([
        "nkscan.exe",
        "scan",
        "--film",
        "negative",
        "--meter",
        "--nikon-meter",
    ]))
    manifest_path = bundle.root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["meter"].pop("method")
    relative = str(command_path.relative_to(bundle.root))
    manifest["evidence"].append(relative)
    manifest["sha256"][relative] = hashlib.sha256(command_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    destination = tmp_path / "packed-roll"
    source_script = Path(__file__).parents[1] / "tools" / "pack_roll.py"

    subprocess.run(
        [sys.executable, str(source_script), str(source_roll), "-o", str(destination)],
        check=True,
        cwd=tmp_path,
    )

    packed = read_packed_tiff(destination / "source.tiff", verify=True)
    assert packed.capture_manifest["meter"]["method"] == "nikon-negative"


def test_standalone_roll_script_rejects_unidentified_legacy_meter(tmp_path):
    source_roll = tmp_path / "source-roll"
    source_roll.mkdir()
    bundle = _capture(source_roll)
    manifest_path = bundle.root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["meter"].pop("method")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    destination = tmp_path / "packed-roll"
    source_script = Path(__file__).parents[1] / "tools" / "pack_roll.py"

    result = subprocess.run(
        [sys.executable, str(source_script), str(source_roll), "-o", str(destination)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )

    assert result.returncode == 1
    assert "incomplete Nikon reconstruction data: source.tiff" in result.stderr
    assert not destination.exists()


def test_standalone_roll_script_can_skip_repeated_validation(tmp_path):
    source_roll = tmp_path / "source-roll"
    source_roll.mkdir()
    bundle = _capture(source_roll)
    manifest_path = bundle.root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    evidence_name = next(name for name in manifest["sha256"] if name != manifest["scan"]["file"])
    manifest["sha256"][evidence_name] = "0" * 64
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    destination = tmp_path / "packed-roll"
    source_script = Path(__file__).parents[1] / "tools" / "pack_roll.py"

    result = subprocess.run(
        [
            sys.executable,
            str(source_script),
            str(source_roll),
            "-o",
            str(destination),
            "--skip-validation",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert "Verifying" not in result.stdout
    assert is_packed_tiff(destination / "source.tiff")


def test_standalone_roll_script_closes_rgbi_map_before_cleanup(tmp_path, monkeypatch):
    source_script = Path(__file__).parents[1] / "tools" / "pack_roll.py"
    spec = importlib.util.spec_from_file_location("standalone_pack_roll", source_script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source_roll = tmp_path / "source-roll"
    source_roll.mkdir()
    bundle = _capture(source_roll)
    destination = tmp_path / "packed.tiff"
    real_interleave = module.interleave_rgbi
    real_temporary_directory = module.tempfile.TemporaryDirectory
    state = {}

    def capture_interleave(*args, **kwargs):
        result = real_interleave(*args, **kwargs)
        state["pixels"] = result
        return result

    class TrackingTemporaryDirectory:
        def __init__(self, *args, **kwargs):
            self._inner = real_temporary_directory(*args, **kwargs)

        def __enter__(self):
            return self._inner.__enter__()

        def __exit__(self, *args):
            assert state["pixels"]._mmap.closed
            return self._inner.__exit__(*args)

    monkeypatch.setattr(module, "interleave_rgbi", capture_interleave)
    monkeypatch.setattr(module.tempfile, "TemporaryDirectory", TrackingTemporaryDirectory)

    module.pack_capture(
        source_roll / "source.tiff",
        bundle.root,
        destination,
    )

    assert is_packed_tiff(destination)


def test_standalone_packed_ir_converter_writes_rgbi(tmp_path):
    roll = tmp_path / "source-roll"
    roll.mkdir()
    bundle = _capture(roll)
    rgb = tifffile.imread(bundle.path(bundle.manifest["scan"]["file"]))
    infrared_path = bundle.path("infrared.tiff")
    manifest = json.loads(json.dumps(bundle.manifest))
    entries = {
        "nikon-metadata/manifest.json": (
            json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8"),
        "nikon-metadata/infrared.tiff": infrared_path.read_bytes(),
    }
    descriptor = {
        "format": "nkcolor-packed-tiff-v1",
        "pixel_sha256": hashlib.sha256(
            str(rgb.dtype).encode("ascii")
            + np.asarray(rgb.shape, dtype="<u8").tobytes()
            + memoryview(np.ascontiguousarray(rgb)).cast("B")
        ).hexdigest(),
        "pixel_shape": list(rgb.shape),
        "pixel_dtype": str(rgb.dtype),
        "source_scan_name": "source.tiff",
        "source_scan_sha256": manifest["sha256"][manifest["scan"]["file"]],
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in entries.items()},
    }
    entries["packed.json"] = (
        json.dumps(descriptor, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    old_path = tmp_path / "old-packed.tiff"
    _write_packed_payload(bundle.path(bundle.manifest["scan"]["file"]), old_path, entries)
    output = tmp_path / "converted.tiff"
    script = Path(__file__).parents[1] / "tools" / "convert_packed_ir_to_rgbi.py"

    subprocess.run(
        [sys.executable, str(script), str(old_path), "-o", str(output)],
        check=True,
        cwd=tmp_path,
    )

    converted = read_packed_tiff(output, verify=True)
    pixels = tifffile.imread(output)
    assert pixels.shape == (8, 10, 4)
    assert np.array_equal(pixels[..., :3], rgb)
    assert np.array_equal(pixels[..., 3], tifffile.imread(infrared_path))
    assert converted.capture_manifest["scan"]["infrared_channel"] == 3
    assert "nikon-metadata/infrared.tiff" not in converted.files
