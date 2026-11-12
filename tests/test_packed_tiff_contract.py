"""Stable byte-level contracts for the packed TIFF writer.

The complete TIFF file is not hashed here. ``tifffile`` can change incidental
tag order or its Software tag between releases. These tests instead lock every
format field owned by nkcolor: the visible page, its raw pixel strip, the
private-tag prefix, and each ZIP member's name, bytes, storage method, time,
mode, CRC, descriptor field, and SHA-256 digest.
"""

from io import BytesIO
import hashlib
import json
from pathlib import Path
import stat
import struct
import zlib
import zipfile

import numpy as np
import pytest
import tifffile

from nkcolor.capture import CaptureBundle, FORMAT
from nkcolor.native_core import python_reference_for_tests
from nkcolor.packed_tiff import (
    PACKED_FORMAT,
    PACKED_MAGIC,
    PACKED_TIFF_TAG,
    pack_capture_tiff,
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _pixel_sha256(image: np.ndarray) -> str:
    pixels = np.ascontiguousarray(image)
    digest = hashlib.sha256()
    digest.update(str(pixels.dtype).encode("ascii"))
    digest.update(np.asarray(pixels.shape, dtype="<u8").tobytes())
    digest.update(memoryview(pixels).cast("B"))
    return digest.hexdigest()


def _tree_snapshot(root: Path):
    return {
        path.relative_to(root): (
            path.read_bytes(),
            stat.S_IMODE(path.stat().st_mode),
            path.stat().st_mtime_ns,
        )
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _synthetic_capture(tmp_path: Path):
    root = tmp_path / "capture"
    root.mkdir()
    pixels = np.asarray(
        [
            [[0, 1, 2], [255, 256, 257], [4095, 8191, 16383]],
            [[65535, 32768, 1234], [42, 43, 44], [500, 600, 700]],
        ],
        dtype=np.uint16,
    )
    tifffile.imwrite(root / "scan.tiff", pixels, photometric="rgb", metadata=None)
    (root / "evidence").mkdir()
    (root / "evidence" / "z-last.bin").write_bytes(b"last evidence\x00")
    (root / "evidence" / "a-first.bin").write_bytes(b"first evidence\xff")

    hashes = {
        relative: _sha256_bytes((root / relative).read_bytes())
        for relative in (
            "scan.tiff",
            "evidence/z-last.bin",
            "evidence/a-first.bin",
        )
    }
    manifest = {
        "format": FORMAT,
        "scanner": {"model": "Synthetic Nikon"},
        "scan": {"file": "scan.tiff", "native_bits": 14},
        "sha256": hashes,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    app = tmp_path / "app-metadata"
    app.mkdir()
    (app / "edits.json").write_bytes(b'{"edit":true}\n')
    (app / "autocrop.json").write_bytes(b'{"crop":[0,0,1,1]}\n')
    (app / "notes.json").write_bytes(b'{"must":"stay outside"}\n')
    (app / "preview.bin").write_bytes(b"not packed")
    (app / "nested").mkdir()
    (app / "nested" / "edits.json").write_bytes(b"not packed")
    return CaptureBundle(root, manifest), pixels, app


def test_writer_locks_visible_tiff_private_tag_and_embedded_archive(tmp_path):
    bundle, pixels, app = _synthetic_capture(tmp_path)
    source_before = _tree_snapshot(bundle.root)
    app_before = _tree_snapshot(app)
    pixels_before = pixels.copy()
    destination = tmp_path / "output" / "frame-01.tiff"

    packed = pack_capture_tiff(bundle, destination, app_metadata=app)

    raw_tiff = destination.read_bytes()
    assert raw_tiff[:2] in (b"II", b"MM")
    byte_order = "<" if raw_tiff[:2] == b"II" else ">"
    assert struct.unpack(byte_order + "H", raw_tiff[2:4])[0] == 42
    with tifffile.TiffFile(destination) as handle:
        assert len(handle.pages) == 1
        page = handle.pages[0]
        assert page.shape == pixels.shape
        assert page.dtype == np.dtype(np.uint16)
        assert page.bitspersample == 16
        assert page.samplesperpixel == 3
        assert page.photometric.name == "RGB"
        assert page.planarconfig.name == "CONTIG"
        assert page.compression.name == "NONE"
        assert not page.extrasamples
        assert not page.is_tiled
        assert page.rowsperstrip == pixels.shape[0]
        assert len(page.dataoffsets) == 1
        assert page.databytecounts == (pixels.nbytes,)
        strip_offset = page.dataoffsets[0]
        expected_strip = pixels.astype(byte_order + "u2", copy=False).tobytes(order="C")
        assert raw_tiff[strip_offset : strip_offset + pixels.nbytes] == expected_strip
        assert np.array_equal(page.asarray(), pixels)

        tag = page.tags[PACKED_TIFF_TAG]
        assert int(tag.dtype) == 1  # TIFF BYTE
        payload = bytes(tag.value)
        assert tag.count == len(payload)
        assert raw_tiff[tag.valueoffset : tag.valueoffset + tag.count] == payload
        assert payload[: len(PACKED_MAGIC)] == PACKED_MAGIC

    with zipfile.ZipFile(BytesIO(payload[len(PACKED_MAGIC) :]), "r") as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        expected_names = sorted(
            [
                "nikon-metadata/evidence/a-first.bin",
                "nikon-metadata/evidence/z-last.bin",
                "nikon-metadata/manifest.json",
                "nkcolor/autocrop.json",
                "nkcolor/edits.json",
                "packed.json",
            ]
        )
        assert names == expected_names
        contents = {info.filename: archive.read(info) for info in infos}
        for info in infos:
            assert info.compress_type == zipfile.ZIP_STORED
            assert info.compress_size == info.file_size
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.external_attr == 0o100644 << 16
            assert info.CRC == zlib.crc32(contents[info.filename])

    expected_manifest_value = json.loads(json.dumps(bundle.manifest))
    expected_manifest_value["scan"]["channels"] = ["red", "green", "blue"]
    expected_manifest_value["scan"]["shape"] = [2, 3, 3]
    expected_manifest = (
        json.dumps(expected_manifest_value, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    assert contents["nikon-metadata/manifest.json"] == expected_manifest
    assert contents["nikon-metadata/evidence/a-first.bin"] == b"first evidence\xff"
    assert contents["nikon-metadata/evidence/z-last.bin"] == b"last evidence\x00"
    assert contents["nkcolor/edits.json"] == b'{"edit":true}\n'
    assert contents["nkcolor/autocrop.json"] == b'{"crop":[0,0,1,1]}\n'
    assert not any("notes" in name or "preview" in name or "nested" in name for name in names)

    descriptor = json.loads(contents["packed.json"])
    assert set(descriptor) == {
        "format",
        "pixel_sha256",
        "pixel_shape",
        "pixel_dtype",
        "pixel_channels",
        "source_scan_name",
        "source_scan_sha256",
        "sha256",
    }
    assert descriptor == {
        "format": PACKED_FORMAT,
        "pixel_sha256": _pixel_sha256(pixels),
        "pixel_shape": [2, 3, 3],
        "pixel_dtype": "uint16",
        "pixel_channels": "RGB",
        "source_scan_name": "scan.tiff",
        "source_scan_sha256": bundle.manifest["sha256"]["scan.tiff"],
        "sha256": {
            name: _sha256_bytes(contents[name])
            for name in names
            if name != "packed.json"
        },
    }
    assert contents["packed.json"] == (
        json.dumps(descriptor, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    assert packed.descriptor == descriptor
    assert packed.files == {
        name: contents[name] for name in names if name != "packed.json"
    }

    assert _tree_snapshot(bundle.root) == source_before
    assert _tree_snapshot(app) == app_before
    assert np.array_equal(pixels, pixels_before)


@pytest.fixture
def python_reference():
    """Run the Python reference: the test replaces its internal calls."""
    with python_reference_for_tests():
        yield


@pytest.mark.parametrize("failure_stage", ["write", "publish"])
def test_writer_failure_removes_its_temporary_file(
    tmp_path, monkeypatch, failure_stage, python_reference
):
    import nkcolor.packed_tiff_reference as packed_module

    bundle, _pixels, app = _synthetic_capture(tmp_path)
    source_before = _tree_snapshot(bundle.root)
    app_before = _tree_snapshot(app)
    output = tmp_path / "output"
    output.mkdir()
    destination = output / "failed.tiff"
    temporary_paths = []

    if failure_stage == "write":
        def fail_write(path, *_args, **_kwargs):
            temporary_paths.append(Path(path))
            Path(path).write_bytes(b"partial TIFF")
            raise RuntimeError("synthetic write failure")

        monkeypatch.setattr(packed_module.tifffile, "imwrite", fail_write)
    else:
        def fail_publish(source, _destination):
            temporary_paths.append(Path(source))
            raise RuntimeError("synthetic publish failure")

        monkeypatch.setattr(packed_module.os, "replace", fail_publish)

    with pytest.raises(RuntimeError, match=f"synthetic {failure_stage} failure"):
        pack_capture_tiff(bundle, destination, app_metadata=app)

    assert len(temporary_paths) == 1
    assert temporary_paths[0].parent == output
    assert temporary_paths[0].name.startswith(".failed.tiff.")
    assert temporary_paths[0].name.endswith(".tmp")
    assert list(output.iterdir()) == []
    assert not destination.exists()
    assert _tree_snapshot(bundle.root) == source_before
    assert _tree_snapshot(app) == app_before


def test_native_writer_failure_removes_its_temporary_file(tmp_path):
    """The native writer stops on a scan that ends early and leaves nothing."""
    bundle, _pixels, app = _synthetic_capture(tmp_path)
    scan = bundle.root / "scan.tiff"
    with tifffile.TiffFile(scan) as handle:
        strip_end = handle.pages[0].dataoffsets[0] + handle.pages[0].databytecounts[0]
    scan.write_bytes(scan.read_bytes()[: strip_end - 4])
    manifest = dict(bundle.manifest)
    manifest["sha256"] = dict(manifest["sha256"], **{"scan.tiff": _sha256_bytes(scan.read_bytes())})
    bundle = CaptureBundle(bundle.root, manifest)
    output = tmp_path / "output"
    output.mkdir()
    destination = output / "failed.tiff"

    with pytest.raises(ValueError):
        pack_capture_tiff(bundle, destination, app_metadata=app)

    assert list(output.iterdir()) == []
    assert not destination.exists()
