"""End-to-end test for the after-scan dust helper.

The real cleaner is the nkscan `clean` subcommand, proven against its own
unit tests and a synthetic dusty pair. Here a stub cleaner stands in for
the binary, so this test exercises everything the helper owns: reading
the packed scan and its fourth infrared sample, invoking the cleaner, and
writing a new packed file with fresh hashes and a dust record.
"""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import tifffile

from nkcolor.packed_tiff import pack_capture_tiff, read_packed_tiff
from test_packed_tiff import _capture

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "clean_packed_scan.py"

STUB = """#!/bin/sh
if [ "$1" = "--version" ]; then
    echo "stub-nkscan 0"
    exit 0
fi
# nkscan clean RGB IR --model M --dpi D --quality Q OUT
last=""
for arg in "$@"; do
    last="$arg"
done
cp "$2" "$last"
echo "rebuilt 0 pixels"
"""


def _stub_nkscan(path: Path) -> str:
    path.write_text(STUB)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def test_clean_helper_repacks_with_dust_record(tmp_path):
    roll = tmp_path / "source-roll"
    roll.mkdir()
    bundle = _capture(roll)
    source_pixels = tifffile.imread(bundle.path(bundle.manifest["scan"]["file"]))
    packed_path = tmp_path / "packed.tiff"
    pack_capture_tiff(bundle.root, packed_path)
    before = read_packed_tiff(packed_path, verify=True)
    assert before.capture_manifest["scan"]["infrared_channel"] == 3

    cleaned_path = tmp_path / "packed-cleaned.tiff"
    result = subprocess.run(
        [
            sys.executable,
            str(TOOLS),
            str(packed_path),
            "--out",
            str(cleaned_path),
            "--nkscan",
            _stub_nkscan(tmp_path / "stub-nkscan"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr

    # The new file verifies exactly like a captured one.
    after = read_packed_tiff(cleaned_path, verify=True)
    assert np.array_equal(np.asarray(tifffile.imread(cleaned_path)), source_pixels)
    dust = after.capture_manifest["dust"]
    assert dust["driver"] == "nkscan"
    assert dust["applied"] == "after-scan"
    assert dust["quality"] == "normal"
    assert dust["pixels_rebuilt"] == 0
    assert "evidence/nkscan-clean.json" in after.capture_manifest["evidence"]
    record = json.loads(after.files["nikon-metadata/evidence/nkscan-clean.json"])
    assert record["pixels_rebuilt"] == 0
    assert after.capture_manifest["scan"]["channels"] == ["red", "green", "blue"]
    assert "infrared_channel" not in after.capture_manifest["scan"]

    # The original file is untouched.
    assert read_packed_tiff(packed_path, verify=True).descriptor == before.descriptor


def test_clean_helper_refuses_a_scan_without_infrared(tmp_path):
    roll = tmp_path / "source-roll"
    roll.mkdir()
    bundle = _capture(roll)
    # Strip the infrared file and every manifest reference to it, so the
    # remaining bundle still verifies and packs.
    (bundle.root / "infrared.tiff").unlink()
    manifest_path = bundle.root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["scan"].pop("infrared_file", None)
    manifest["sha256"].pop("infrared.tiff", None)
    manifest["evidence"] = [
        name for name in manifest["evidence"] if name != "infrared.tiff"
    ]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    packed_path = tmp_path / "packed.tiff"
    pack_capture_tiff(bundle.root, packed_path)

    cleaned_path = tmp_path / "packed-cleaned.tiff"
    result = subprocess.run(
        [
            sys.executable,
            str(TOOLS),
            str(packed_path),
            "--out",
            str(cleaned_path),
            "--nkscan",
            _stub_nkscan(tmp_path / "stub-nkscan"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode != 0
    assert "infrared" in result.stderr
    assert not cleaned_path.exists()
    assert not list(tmp_path.glob(".packed-cleaned.*.tmp"))
