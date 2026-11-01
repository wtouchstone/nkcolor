import json

import pytest

from nkcolor.acceleration import _minimum_gpu_pixels, analyze_acceleration
from nkcolor.native_core import get_native_core


@pytest.fixture(scope="module")
def native():
    result = get_native_core()
    if result is None:
        pytest.skip("the native core library is not built")
    return result


def test_gpu_threshold_requires_exact_sustained_speedup():
    assert _minimum_gpu_pixels([
        {"pixels": 10, "exact": True, "cpu_ms": 1.0, "gpu_ms": 2.0},
        {"pixels": 100, "exact": True, "cpu_ms": 2.0, "gpu_ms": 1.0},
        {"pixels": 1000, "exact": True, "cpu_ms": 3.0, "gpu_ms": 2.0},
    ]) == 100
    assert _minimum_gpu_pixels([
        {"pixels": 10, "exact": True, "cpu_ms": 1.0, "gpu_ms": 0.5},
        {"pixels": 100, "exact": False, "cpu_ms": 2.0, "gpu_ms": 1.0},
    ]) is None


def test_acceleration_analysis_is_cached(native, tmp_path):
    path = tmp_path / "acceleration.json"
    first = analyze_acceleration(
        native, path, force=True, test_pixels=(1024, 4096), repeats=1
    )
    second = analyze_acceleration(native, path, test_pixels=(99,), repeats=1)

    assert second == first
    assert json.loads(path.read_text()) == first
    assert set(first["operations"]) == {"rgb16_lut", "rgb16_to_rgb8"}


def test_unsupported_compute_gpu_selects_cpu_without_running_gpu_work(tmp_path):
    class UnsupportedGpu:
        cpu_threads = 4

        @staticmethod
        def gpu_available():
            return False

        @staticmethod
        def gpu_name():
            return "Old Intel GPU"

        def __getattr__(self, name):
            if name.startswith("gpu_") or name.startswith("rgb16_"):
                raise AssertionError(f"unexpected benchmark call: {name}")
            raise AttributeError(name)

    result = analyze_acceleration(
        UnsupportedGpu(), tmp_path / "acceleration.json", force=True
    )

    assert result["fingerprint"]["gpu"] == "Old Intel GPU"
    assert result["fingerprint"]["gpu_compute"] is False
    assert result["operations"]["rgb16_lut"]["backend"] == "cpu"
    assert result["operations"]["rgb16_lut"]["samples"] == []
