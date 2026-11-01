"""One-time local CPU and GPU correctness and performance selection."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter
from typing import Dict, Optional, Sequence

import numpy as np


ACCELERATION_SCHEMA = 2
DEFAULT_TEST_PIXELS = (65_536, 1_048_576, 4_194_304)


def default_cache_path() -> Path:
    override = os.environ.get("NKCOLOR_ACCELERATION_CACHE")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Caches"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return root / "nkcolor" / "acceleration-v1.json"


def _elapsed_ms(function, repeats: int) -> float:
    function()
    samples = []
    for _ in range(repeats):
        started = perf_counter()
        function()
        samples.append((perf_counter() - started) * 1000.0)
    return median(samples)


def _minimum_gpu_pixels(samples) -> Optional[int]:
    winners = [
        int(item["pixels"])
        for item in samples
        if item["exact"] and item["gpu_ms"] < item["cpu_ms"] * 0.9
    ]
    if not winners:
        return None
    threshold = min(winners)
    larger = [item for item in samples if int(item["pixels"]) >= threshold]
    if not all(item["exact"] and item["gpu_ms"] < item["cpu_ms"] for item in larger):
        return None
    return threshold


def _fingerprint(native) -> Dict[str, object]:
    gpu_compute = native.gpu_available()
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_threads": native.cpu_threads,
        "gpu": native.gpu_name(),
        "gpu_compute": gpu_compute,
    }


def analyze_acceleration(
    native,
    cache_path: Optional[Path] = None,
    *,
    force: bool = False,
    test_pixels: Sequence[int] = DEFAULT_TEST_PIXELS,
    repeats: int = 3,
) -> Dict[str, object]:
    """Select exact GPU operations only when this computer runs them faster."""
    path = Path(cache_path or default_cache_path())
    disabled = bool(os.environ.get("NKCOLOR_DISABLE_GPU"))
    fingerprint = _fingerprint(native) if not disabled else {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_threads": native.cpu_threads,
        "gpu": "disabled",
        "gpu_compute": False,
    }
    if not force and path.is_file():
        try:
            cached = json.loads(path.read_text())
            if (
                cached.get("schema") == ACCELERATION_SCHEMA
                and cached.get("fingerprint") == fingerprint
            ):
                return cached
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass

    result: Dict[str, object] = {
        "schema": ACCELERATION_SCHEMA,
        "fingerprint": fingerprint,
        "operations": {},
    }
    if disabled or not fingerprint["gpu_compute"]:
        result["operations"] = {
            "rgb16_lut": {"backend": "cpu", "minimum_pixels": None, "samples": []},
            "rgb16_to_rgb8": {"backend": "cpu", "minimum_pixels": None, "samples": []},
        }
    else:
        maximum = max(int(value) for value in test_pixels)
        sequence = np.arange(maximum * 3, dtype=np.uint32)
        image = np.mod(sequence, 16_384).astype(np.uint16).reshape(maximum, 3)
        table_codes = np.arange(16_384, dtype=np.uint32)
        tables = np.stack(
            [
                np.mod(table_codes * 3 + 17, 65_536),
                np.mod(table_codes * 5 + 29, 65_536),
                np.mod(table_codes * 7 + 43, 65_536),
            ]
        ).astype(np.uint16)
        operations = {
            "rgb16_lut": [],
            "rgb16_to_rgb8": [],
        }
        for count in test_pixels:
            sample = image[: int(count)]
            cpu = native.rgb16_lut(sample, tables)
            gpu = native.gpu_rgb16_lut(sample, tables)
            operations["rgb16_lut"].append({
                "pixels": int(count),
                "exact": bool(np.array_equal(cpu, gpu)),
                "cpu_ms": round(_elapsed_ms(lambda: native.rgb16_lut(sample, tables), repeats), 3),
                "gpu_ms": round(_elapsed_ms(lambda: native.gpu_rgb16_lut(sample, tables), repeats), 3),
            })
            cpu8 = native.rgb16_to_rgb8(sample)
            gpu8 = native.gpu_rgb16_to_rgb8(sample)
            operations["rgb16_to_rgb8"].append({
                "pixels": int(count),
                "exact": bool(np.array_equal(cpu8, gpu8)),
                "cpu_ms": round(_elapsed_ms(lambda: native.rgb16_to_rgb8(sample), repeats), 3),
                "gpu_ms": round(_elapsed_ms(lambda: native.gpu_rgb16_to_rgb8(sample), repeats), 3),
            })
        for name, samples in operations.items():
            minimum = _minimum_gpu_pixels(samples)
            result["operations"][name] = {
                "backend": "gpu" if minimum is not None else "cpu",
                "minimum_pixels": minimum,
                "samples": samples,
            }

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        os.replace(str(temporary), str(path))
    except OSError:
        pass
    return result
