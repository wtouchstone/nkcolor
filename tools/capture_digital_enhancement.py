r"""Windows-only reference capture for Digital ROC, GEM, and DEE.

Nikon performs these operations on the computer, not in the scanner. Its
host-side `DRAGNKL1.dll` holds all three. `NikonScan4.ds` creates the
combined ROC/GEM processor at `0x100349AE` and the DEE processor (called
`CREVProcess`) at `0x100349EB`. The DEE setters keep their binary names
until measurement establishes their exact meanings:
`SetREV_SB_Adjustment`, `SetREV_GT_Adjustment`, and `SetREV_DH_Adjustment`.

Capture runs through the proxy in `tools/drag_capture/`, not through this
file. The proxy parser currently writes a call trace. Pixel fixture export
must wait until the image-buffer layout is measured. On the Windows computer:

```cmd
capture-drag.cmd
python parse_drag_log.py C:\DragCapture\drag-capture.bin --out fixtures/enhancement
```

After the buffer layout is known, each case will write one
`<feature>-<index>.npz` file plus one manifest line. The finished application
never loads the DLL. Fixed pairs validate the independent implementation;
they are not runtime inputs. Keep Ultramax scans out of every capture
directory. Ultramax is a strict holdout and must not select any value.

The setter transfer functions are already measured by emulation
(`nikonscan4/re/drag_emu.py`). See
`docs/research/23-drag-roc-gem-dee-interface.md` for the addresses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Mapping

import numpy as np

FEATURES = ("gem", "roc", "dee")

# Processor creation addresses read out of `NikonScan4.ds`.
ROC_GEM_PROCESSOR_ADDRESS = 0x100349AE
DEE_PROCESSOR_ADDRESS = 0x100349EB

# DEE setter names read out of `DRAGNKL1.dll`. Keep them until measurement
# establishes what each control does.
DEE_SETTERS = (
    "SetREV_SB_Adjustment",
    "SetREV_GT_Adjustment",
    "SetREV_DH_Adjustment",
)

REQUIRED_CASES = (
    "all-disabled",
    "roc-alone",
    "gem-alone",
    "dee-each-control-alone",
    "pairwise-combinations",
    "all-enabled",
    "preview-path",
    "final-path",
    "gradient",
    "color-patches",
    "grain-sample",
    "edge-sample",
    "real-scan",
)


def fixture_payload(
    feature: str,
    control: Mapping[str, int],
    path: str,
    kind: str,
    input_pixels: np.ndarray,
    output_pixels: np.ndarray,
) -> dict:
    """Build one savable reference case from a measured input/output pair."""
    if feature not in FEATURES:
        raise ValueError(f"unknown enhancement feature: {feature}")
    for image in (input_pixels, output_pixels):
        image = np.asarray(image)
        if image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != 3:
            raise TypeError("reference pixels must be H by W by 3 uint16 images")
    if input_pixels.shape != output_pixels.shape:
        raise ValueError("the reference input and output shapes must match")
    digest = hashlib.sha256(np.ascontiguousarray(input_pixels).tobytes()).hexdigest()
    return {
        "feature": feature,
        "control": dict(control),
        "path": path,
        "kind": kind,
        "input": np.ascontiguousarray(input_pixels),
        "output": np.ascontiguousarray(output_pixels),
        "input_sha256": digest,
        "roc_gem_processor": np.int64(ROC_GEM_PROCESSOR_ADDRESS),
        "dee_processor": np.int64(DEE_PROCESSOR_ADDRESS),
    }


def write_fixture(directory: Path, index: int, payload: dict) -> Path:
    """Write one `.npz` reference file plus its manifest line."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{payload['feature']}-{index:04d}.npz"
    path = directory / name
    meta = {
        "feature": payload["feature"],
        "control": payload["control"],
        "path": payload["path"],
        "kind": payload["kind"],
        "input_sha256": payload["input_sha256"],
        "roc_gem_processor": int(payload["roc_gem_processor"]),
        "dee_processor": int(payload["dee_processor"]),
    }
    np.savez(
        path,
        input=payload["input"],
        output=payload["output"],
        meta=json.dumps(meta, sort_keys=True),
    )
    with open(directory / "manifest.jsonl", "a", encoding="utf-8") as manifest:
        manifest.write(json.dumps({"file": name, **meta}, sort_keys=True) + "\n")
    return path


def read_fixture(path: Path) -> dict:
    """Read one `.npz` reference file back with its metadata."""
    data = np.load(Path(path), allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    return {
        "input": data["input"],
        "output": data["output"],
        **meta,
    }


def check_fixture_dir(directory: Path) -> dict:
    """Report which required cases a fixture directory covers."""
    directory = Path(directory)
    manifest = directory / "manifest.jsonl"
    kinds = set()
    features = set()
    count = 0
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            kinds.add(str(entry.get("kind", "")))
            features.add(str(entry.get("feature", "")))
            count += 1
    missing = [case for case in REQUIRED_CASES if case not in kinds]
    return {
        "fixtures": count,
        "features": sorted(features),
        "kinds": sorted(kinds),
        "missing_kinds": missing,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Check Digital ROC/GEM/DEE fixture coverage"
    )
    parser.add_argument("directory", help="fixture output directory")
    args = parser.parse_args(argv)
    report = check_fixture_dir(Path(args.directory))
    print(json.dumps(report, indent=1, sort_keys=True))
    return 1 if report["missing_kinds"] else 0


if __name__ == "__main__":
    sys.exit(main())
