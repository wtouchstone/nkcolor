"""Validation for external Nikon enhancement reference captures."""

import json

import numpy as np
import pytest

from nkcolor.nikon.enhancement_reference import REFERENCE_DIR


def _fixtures():
    manifest = REFERENCE_DIR / "manifest.jsonl"
    if not manifest.is_file():
        pytest.skip("no Nikon enhancement pixel captures exist yet")
    return [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]


def test_reference_pairs_are_exact_uint16_rgb_images():
    for entry in _fixtures():
        data = np.load(REFERENCE_DIR / entry["file"], allow_pickle=False)
        image_in = data["input"]
        image_out = data["output"]
        assert image_in.shape == image_out.shape
        assert image_in.dtype == np.uint16
        assert image_out.dtype == np.uint16
        assert image_in.ndim == 3 and image_in.shape[2] == 3


def test_reference_manifest_matches_embedded_metadata():
    for entry in _fixtures():
        data = np.load(REFERENCE_DIR / entry["file"], allow_pickle=False)
        metadata = json.loads(str(data["meta"]))
        assert metadata["input_sha256"] == entry["input_sha256"]
        assert metadata["feature"] == entry["feature"]
