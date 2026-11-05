"""A/B test: nkcolor Digital ROC, GEM, and DEE against Nikon's original DLL.

Both sides receive the same 16-bit Nikon positive:

- Nikon's `DRAGNKL1.dll`, run under checked x86 emulation by
  `drag_reference_runner.py` in the project `.venv` (x87 control word 0x27F,
  the Windows runtime default); and
- the nkcolor enhancement stage that the Web UI calls.

The DLL writes the complement of its result (with all controls at zero it
returns `65535 - input`). The nkcolor stage returns the result before that
complement, so the A/B compares `stage(x)` with `65535 - DLL(x)`.

Visible controls map to DLL record fields as Nikon Scan maps them
(`NikonScan4.ds`):

- ROC 0-10 -> record +0x100 = 10 x level (table at 0x10141e48);
- GEM 0-4 -> record +0x108 = 0, 40, 60, 80, 95 (table at 0x10141e74);
- DEE Shadows/Highlights -> SB/DH = round(value x 2.55); Threshold -> GT.

Usage (from the repository root), one copy at a time::

    PYTHONPATH=nkcolor/src nice -n 15 nkcolor-webui/.build-standalone/venv/bin/python \\
        nkcolor/tools/enhancement_ab.py --only dee [--processes 2] [--cached-only] [--write-fixture]

Results: `diagnostics/enhancement-ab/summary.json` and one compact JPEG per
setting (input, Nikon DLL, nkcolor, difference x 64). DLL outputs are cached
in the system temporary folder, outside the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ORACLE_PYTHON = ROOT / ".venv" / "bin" / "python"
RUNNER = Path(__file__).resolve().parent / "drag_reference_runner.py"
OUTPUT = ROOT / "diagnostics" / "enhancement-ab"
FIXTURE = ROOT / "nkcolor" / "tests" / "fixtures-enhancement-dll-ab.npz"
CAPTURES = (
    ("ls8000", ROOT / "images/nikon-capture/ls8000/500t canon beach ls800/ETRSi Vision3 500T Cannon Beach(001).tiff"),
    ("ls50", ROOT / "images/nikon-capture/ls50/fuji 400 ecn2/Fuji 400 ECN-2 (011).tiff"),
)
FULL_SCALE = 65535
ROC_RAW = (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
GEM_RAW = (0, 40, 60, 80, 95)
MAX_ERROR = 2
MEAN_ERROR = 0.5

#: Shadows, highlights, threshold (visible units). Nikon Scan's own fields
#: accept 1-100 for Shadows and Highlights and 0-255 for Threshold.
DEE_GRID = (
    (0, 0, 0),
    *((value, 0, 0) for value in (1, 10, 25, 50, 75, 100)),
    *((0, value, 0) for value in (1, 10, 25, 50, 75, 100)),
    *((50, 50, value) for value in (0, 32, 64, 128, 192, 255)),
    (50, 0, 128),
    (0, 50, 128),
    (100, 100, 255),
)
DEE_LARGE = ((0, 0, 0), (50, 0, 0), (0, 50, 0), (50, 50, 128), (100, 100, 255))


def synthetic(size: int, seed: int) -> np.ndarray:
    """Return a gradient with colour patches, a white bar, and fine grain."""
    generator = np.random.default_rng(seed)
    rows, columns = np.indices((size, size), dtype=np.float64)
    image = np.stack(
        (columns / (size - 1), rows / (size - 1), 0.5 * (rows + columns) / (size - 1)),
        axis=2,
    ) * 60000.0 + 2000.0
    quarter = size // 4
    image[quarter:2 * quarter, quarter:2 * quarter] = (52000, 30000, 12000)
    image[2 * quarter:3 * quarter, 2 * quarter:3 * quarter] = (9000, 26000, 47000)
    image[quarter:3 * quarter, 3 * quarter - quarter // 2:3 * quarter] = (62000, 62000, 62000)
    image += generator.normal(0.0, 600.0, image.shape)
    return np.clip(np.rint(image), 0, FULL_SCALE).astype(np.uint16)


def real_positive(path: Path) -> np.ndarray:
    """Render the Nikon positive that the enhancement stage receives."""
    from nkcolor.nikon.edit import EditSettings, NikonEditSession

    session = NikonEditSession(path, verify=False)
    image, _metadata = session.render_preview_inversion(
        EditSettings.from_mapping({}), quality="editor"
    )
    return np.asarray(image)


def centre(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape[:2]
    top, left = (height - size) // 2, (width - size) // 2
    return np.ascontiguousarray(image[top:top + size, left:left + size])


def complement(image: np.ndarray) -> np.ndarray:
    return (FULL_SCALE - image.astype(np.int32)).astype(np.uint16)


def build_inputs() -> Dict[str, np.ndarray]:
    inputs = {"synth64": synthetic(64, 3)}
    for name, path in CAPTURES:
        positive = real_positive(path)
        for size in (96, 256, 512):
            inputs[f"{name}-{size}"] = centre(positive, size)
    return inputs


def plan(only: str) -> List[dict]:
    """Return one entry per (feature, visible setting, image)."""
    from nkcolor.nikon.dee_core import visible_to_bytes

    entries = []
    if only in ("all", "dee"):
        for images, grid in ((("synth64", "ls8000-96", "ls50-96"), DEE_GRID),
                             (("ls8000-256", "ls50-256"), DEE_LARGE)):
            for image in images:
                for shadow, highlight, threshold in grid:
                    sb, gt, dh = visible_to_bytes(shadow, highlight, threshold)
                    entries.append({
                        "feature": "dee",
                        "setting": f"s{shadow}-h{highlight}-t{threshold}",
                        "visible": {"enabled": True, "shadow": shadow,
                                    "highlight": highlight, "threshold": threshold},
                        "raw": {"kind": "dee", "sb": sb, "gt": gt, "dh": dh},
                        "image": image,
                    })
    if only in ("all", "roc"):
        for level in range(1, 11):
            for image in ("ls8000-512", "ls50-512"):
                entries.append({
                    "feature": "roc", "setting": f"l{level}", "visible": {"roc": level},
                    "raw": {"kind": "roc_gem", "roc": ROC_RAW[level]}, "image": image,
                })
    if only in ("all", "gem"):
        for level in range(1, 5):
            entries.append({
                "feature": "gem", "setting": f"l{level}", "visible": {"gem": level},
                "raw": {"kind": "roc_gem", "grain": GEM_RAW[level]}, "image": "ls8000-512",
            })
    for entry in entries:
        entry["id"] = f"{entry['feature']}-{entry['setting']}-{entry['image']}"
    return entries


def run_dll(entries: List[dict], inputs: Dict[str, np.ndarray], scratch: Path, processes: int,
            cached_only: bool = False) -> Path:
    scratch.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(b"fpcw-0x27f")
    for name in sorted(inputs):
        digest.update(name.encode())
        digest.update(inputs[name].tobytes())
    reference = scratch / ("ref-" + digest.hexdigest()[:16])
    reference.mkdir(exist_ok=True)
    input_file = reference / "inputs.npz"
    if not input_file.exists():
        np.savez(input_file, **inputs)
    cases = [{"id": entry["id"], "input": entry["image"], **entry["raw"]} for entry in entries]
    job = reference / "job.json"
    job.write_text(json.dumps({
        "input": str(input_file), "output": str(reference),
        "processes": min(2, max(1, processes)), "cases": cases,
    }))
    if not cached_only:
        # Low priority: each emulated DLL run holds one core for minutes.
        subprocess.run(["nice", "-n", "15", str(ORACLE_PYTHON), str(RUNNER), str(job)],
                       check=True, cwd=str(ROOT))
    return reference


def stage(entry: dict, image: np.ndarray) -> np.ndarray:
    """The enhancement stage the Web UI calls, with the gate opened."""
    from nkcolor.nikon import dee, gem, roc
    from nkcolor.nikon.dee import DeeSettings

    if entry["feature"] == "dee":
        return dee.apply(image, DeeSettings.from_mapping(entry["visible"]))
    if entry["feature"] == "roc":
        return roc.apply(image, entry["visible"]["roc"])
    return gem.apply(image, entry["visible"]["gem"])


def errors(a: np.ndarray, b: np.ndarray) -> dict:
    difference = np.abs(a.astype(np.int32) - b.astype(np.int32))
    return {"max": int(difference.max()), "mean": round(float(difference.mean()), 4)}


def panel(image: np.ndarray, height: int) -> np.ndarray:
    eight = (image >> 8).astype(np.uint8)
    scale = height / image.shape[0]
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST
    eight = cv2.resize(eight, (int(round(image.shape[1] * scale)), height), interpolation=interpolation)
    return cv2.cvtColor(eight, cv2.COLOR_RGB2BGR)


def comparison(path: Path, images: List[np.ndarray], labels: List[str]) -> None:
    height = 192
    tiles = []
    for image, label in zip(images, labels):
        tile = panel(image, height)
        cv2.putText(tile, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
        tiles.append(np.full((height, 3, 3), 128, dtype=np.uint8))
    cv2.imwrite(str(path), np.concatenate(tiles[:-1], axis=1), [cv2.IMWRITE_JPEG_QUALITY, 82])


#: (feature, setting, image, crop side) stored for the regression test.
FIXTURE_CASES = (
    *(("dee", setting, "synth64", 32) for setting in (
        "s0-h0-t0", "s50-h0-t0", "s0-h50-t0", "s50-h50-t0", "s50-h50-t128", "s100-h100-t255",
    )),
    *(("dee", setting, "ls8000-96", 48) for setting in ("s50-h50-t128", "s100-h100-t255")),
    ("roc", "l1", "ls8000-512", 64),
    ("roc", "l10", "ls8000-512", 64),
)


def write_fixture(entries: List[dict], inputs: Dict[str, np.ndarray], reference: Path) -> None:
    """Save compact DLL reference crops for `tests/test_enhancement_ab.py`."""
    arrays, cases = {}, []
    by_key = {(e["feature"], e["setting"], e["image"]): e for e in entries}
    for feature, setting, image, side in FIXTURE_CASES:
        entry = by_key.get((feature, setting, image))
        path = reference / (entry["id"] + ".npy") if entry else None
        if path is None or not path.exists():
            continue
        arrays[f"{feature}|{setting}|{image}"] = centre(np.load(path), side)
        cases.append({"feature": feature, "setting": setting, "image": image, "crop": side,
                      "visible": entry["visible"], "raw": entry["raw"]})
    for image in sorted({case["image"] for case in cases}):
        arrays[f"sha256|{image}"] = np.frombuffer(hashlib.sha256(inputs[image].tobytes()).digest(), np.uint8)
    arrays["cases"] = np.frombuffer(json.dumps(cases).encode(), dtype=np.uint8)
    np.savez_compressed(FIXTURE, **arrays)
    print(f"wrote {FIXTURE} ({FIXTURE.stat().st_size} bytes)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=("all", "dee", "roc", "gem"), default="all")
    parser.add_argument("--processes", type=int, default=2,
                        help="parallel DLL runs (at most 2 on a shared computer)")
    parser.add_argument("--cached-only", action="store_true",
                        help="score only the DLL outputs already in the scratch folder")
    parser.add_argument("--write-fixture", action="store_true",
                        help="also rewrite the compact regression-test references")
    parser.add_argument("--scratch", type=Path,
                        default=Path(tempfile.gettempdir()) / "nkcolor-enhancement-ab")
    arguments = parser.parse_args(argv)

    entries = plan(arguments.only)
    inputs = build_inputs()
    reference = run_dll(entries, inputs, arguments.scratch, arguments.processes, arguments.cached_only)
    if arguments.write_fixture:
        write_fixture(plan("all"), inputs, reference)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT / "summary.json"
    previous = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    results = [item for item in previous.get("cases", [])
               if arguments.only != "all" and item["feature"] != arguments.only]
    features = {entry["feature"] for entry in entries}
    for old in OUTPUT.glob("*.jpg"):
        if old.name.split("-", 1)[0] in features:
            old.unlink()
    for entry in entries:
        image = inputs[entry["image"]]
        record = {key: entry[key] for key in ("feature", "setting", "visible", "raw", "image")}
        path = reference / (entry["id"] + ".npy")
        if not path.exists():
            failure = reference / (entry["id"] + ".error.txt")
            record["dll"] = "failed: " + (failure.read_text().strip() if failure.exists() else "no output")
            results.append(record)
            continue
        nikon = complement(np.load(path))
        ours = stage(entry, image)
        error = errors(ours, nikon)
        record.update({
            "dll_change_from_input": errors(nikon, image),
            "nkcolor_vs_dll": error,
            "match": error["max"] <= MAX_ERROR and error["mean"] <= MEAN_ERROR,
        })
        results.append(record)
        if entry["image"] in ("ls8000-96", "ls8000-512"):
            difference = np.clip(np.abs(ours.astype(np.int32) - nikon.astype(np.int32)) * 64, 0, FULL_SCALE)
            comparison(OUTPUT / f"{entry['feature']}-{entry['setting']}.jpg",
                       [image, nikon, ours, difference.astype(np.uint16)],
                       ["input", "Nikon DLL", "nkcolor", "|diff| x64"])
    summary = {
        "dll": "nikonscan4/twain/Nikon/Nikon Scan 4.0/DRAGNKL1.dll",
        "comparison": "nkcolor stage(x) against 65535 - DLL(x), same 16-bit positive x",
        "tolerance": {"max": MAX_ERROR, "mean": MEAN_ERROR},
        "cases": results,
    }
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    matched = sum(1 for item in results if item.get("match"))
    print(f"wrote {summary_path}: {matched}/{len(results)} cases match; "
          f"{len(list(OUTPUT.glob('*.jpg')))} JPEG comparisons")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
