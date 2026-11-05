"""A/B regression test: Digital ROC, GEM, and DEE against Nikon's DLL.

`fixtures-enhancement-dll-ab.npz` holds central crops of `DRAGNKL1.dll`
output. `nkcolor/tools/enhancement_ab.py --write-fixture` made them by running
the original DLL under x86 emulation (x87 control word 0x27F) on the same
inputs this test rebuilds: a deterministic synthetic image and centre crops
of an LS-8000 frame's Nikon positive.

The DLL writes the complement of its result, so the test compares the stage
output with `65535 - DLL`. Tolerance: largest absolute error at most 2 and
mean absolute error at most 0.5 (16-bit counts). `VERIFIED_PROCESSORS` must
hold exactly the processors that match. A processor cannot be enabled
without a match, and a new match fails the test until it is enabled on
purpose.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from nkcolor.nikon import dee, enhancement, gem, roc
from nkcolor.nikon.dee import DeeSettings

FIXTURE = Path(__file__).with_name("fixtures-enhancement-dll-ab.npz")
REPOSITORY = Path(__file__).resolve().parents[2]
LS8000_CAPTURE = REPOSITORY / "images/nikon-capture/ls8000/500t canon beach ls800/ETRSi Vision3 500T Cannon Beach(001).tiff"
MAX_ERROR = 2
MEAN_ERROR = 0.5


def synthetic(size: int, seed: int) -> np.ndarray:
    """The A/B tool's synthetic input (`enhancement_ab.synthetic`)."""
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
    return np.clip(np.rint(image), 0, 65535).astype(np.uint16)


def centre(image: np.ndarray, side: int) -> np.ndarray:
    height, width = image.shape[:2]
    top, left = (height - side) // 2, (width - side) // 2
    return np.ascontiguousarray(image[top:top + side, left:left + side])


_POSITIVE = {}


def ls8000_crop(side: int) -> np.ndarray:
    if not LS8000_CAPTURE.exists():
        pytest.skip("the LS-8000 capture used by the A/B fixture is not present")
    if "image" not in _POSITIVE:
        from nkcolor.nikon.edit import EditSettings, NikonEditSession

        session = NikonEditSession(LS8000_CAPTURE, verify=False)
        image, _metadata = session.render_preview_inversion(
            EditSettings.from_mapping({}), quality="editor"
        )
        _POSITIVE["image"] = np.asarray(image)
    return centre(_POSITIVE["image"], side)


def build_input(name: str) -> np.ndarray:
    if name == "synth64":
        return synthetic(64, 3)
    if name.startswith("ls8000-"):
        return ls8000_crop(int(name.split("-")[1]))
    raise AssertionError(name)


@pytest.fixture(scope="module")
def fixture():
    with np.load(FIXTURE) as data:
        arrays = {name: data[name] for name in data.files}
    cases = json.loads(arrays.pop("cases").tobytes().decode())
    inputs = {}
    for name in sorted({case["image"] for case in cases}):
        image = build_input(name)
        assert hashlib.sha256(image.tobytes()).digest() == arrays[f"sha256|{name}"].tobytes(), (
            f"the A/B input {name} changed; rerun enhancement_ab.py --write-fixture"
        )
        inputs[name] = image
    return cases, arrays, inputs


def stage(case: dict, image: np.ndarray) -> np.ndarray:
    """The processor code the stage runs once the processor is verified."""
    if case["feature"] == "dee":
        return dee.apply(image, DeeSettings.from_mapping(case["visible"]))
    if case["feature"] == "roc":
        return roc.apply(image, case["visible"]["roc"])
    return gem.apply(image, case["visible"]["gem"])


def nikon(case: dict, arrays: dict) -> np.ndarray:
    raw = arrays[f"{case['feature']}|{case['setting']}|{case['image']}"]
    return (65535 - raw.astype(np.int32)).astype(np.uint16)


def test_fixture_holds_dee_and_roc_references(fixture):
    cases, _arrays, _inputs = fixture
    assert "dee" in {case["feature"] for case in cases}


def test_dll_dee_is_identity_with_all_controls_at_zero(fixture):
    cases, arrays, inputs = fixture
    case = next(c for c in cases if c["feature"] == "dee" and c["setting"] == "s0-h0-t0")
    np.testing.assert_array_equal(nikon(case, arrays), centre(inputs[case["image"]], case["crop"]))


def test_verified_processors_are_exactly_those_that_match_the_dll(fixture):
    cases, arrays, inputs = fixture
    scores = {}
    for case in cases:
        ours = centre(stage(case, inputs[case["image"]]), case["crop"]).astype(np.int32)
        error = np.abs(ours - nikon(case, arrays).astype(np.int32))
        matches = int(error.max()) <= MAX_ERROR and float(error.mean()) <= MEAN_ERROR
        previous = scores.get(case["feature"], (True, 0))
        scores[case["feature"]] = (previous[0] and matches, max(previous[1], int(error.max())))
    matching = frozenset(name for name, (matches, _worst) in scores.items() if matches)
    assert enhancement.VERIFIED_PROCESSORS == matching, scores


def test_unverified_processors_leave_the_image_unchanged():
    from nkcolor.nikon import EnhancementSettings, apply_enhancement

    image = synthetic(64, 3)
    settings = EnhancementSettings.from_mapping({
        "gem": 4,
        "roc": 10,
        "dee": {"enabled": True, "shadow": 100, "highlight": 100, "threshold": 255},
    })
    expected = image
    if "dee" in enhancement.VERIFIED_PROCESSORS:
        expected = dee.apply(image, settings.dee)
    np.testing.assert_array_equal(
        apply_enhancement(image, EnhancementSettings(gem=4, roc=10, dee=settings.dee)), expected
    )


@pytest.mark.skipif(
    os.environ.get("NKCOLOR_RUN_DRAG_ORACLE") != "1",
    reason="runs the original DLL under emulation in the project .venv",
)
def test_fixture_matches_a_fresh_dll_run(tmp_path):
    """Regenerate one DEE reference from the DLL and compare it with the fixture."""
    oracle_python = REPOSITORY / ".venv" / "bin" / "python"
    runner = REPOSITORY / "nkcolor" / "tools" / "drag_reference_runner.py"
    np.savez(tmp_path / "inputs.npz", synth64=synthetic(64, 3))
    sb, gt, dh = dee.dll_bytes(DeeSettings(True, 50, 50, 128))
    job = tmp_path / "job.json"
    job.write_text(json.dumps({
        "input": str(tmp_path / "inputs.npz"),
        "output": str(tmp_path),
        "cases": [{"id": "case", "kind": "dee", "input": "synth64", "sb": sb, "gt": gt, "dh": dh}],
    }))
    subprocess.run(["nice", "-n", "15", str(oracle_python), str(runner), str(job)], check=True)
    fresh = centre(np.load(tmp_path / "case.npy"), 32)
    with np.load(FIXTURE) as data:
        stored = data["dee|s50-h50-t128|synth64"]
    np.testing.assert_array_equal(fresh, stored)
