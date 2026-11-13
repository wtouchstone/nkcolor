"""Executable Phase 4 contract for lightweight Nikon frame contexts.

The production module is intentionally added after these tests. The proposed
API is ``NikonAssetCache.get(profile)``, immutable ``NikonFrameContext`` values,
and ``NikonFrameContextCache.get_or_create(key, factory)`` with an LRU byte
budget. Scanner assets do not count against each frame context.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
import hashlib
import importlib
from pathlib import Path
import struct
import threading
import time

import numpy as np
import pytest

from nkcolor.nikon import builder
from nkcolor.nikon.edit import _density_reference, _density_span
from nkcolor.nikon.pipeline import LS8000_PIPELINE, SMALL_SCANNER_PIPELINE


FIXTURES = Path(__file__).parent


def _contracts():
    try:
        module = importlib.import_module("nkcolor.nikon.frame_context")
        return (
            module.NikonAssetCache,
            module.NikonFrameContext,
            module.NikonFrameContextCache,
        )
    except (ImportError, AttributeError) as error:
        pytest.fail(f"Phase 4 frame-context contract is not implemented: {error}", pytrace=False)


def _fixture_components(name, profile, key="frame-00"):
    fixture_path = FIXTURES / name
    encoded = fixture_path.read_bytes()
    capture = builder.BuilderCapture.from_bytes(encoded)
    width, height = struct.unpack_from("<2I", capture.descriptor_before, 0)
    rect = struct.unpack_from("<4I", capture.descriptor_before, 8)
    rgb_size = width * height * 3 * 2
    rgba_size = width * height * 4 * 2
    if len(capture.pixels) == rgb_size:
        meter_pixels = np.frombuffer(capture.pixels, dtype="<u2").reshape(
            height, width, 3
        ).copy()
    elif len(capture.pixels) in (rgba_size, rgba_size - 2):
        padding = b"\0\0" if len(capture.pixels) == rgba_size - 2 else b""
        meter_pixels = np.frombuffer(capture.pixels + padding, dtype="<u2").reshape(
            height, width, 4
        )[:, :, :3].copy()
    else:
        raise AssertionError("the checked-in builder fixture has an unknown pixel shape")
    exposure_dtype = np.float64 if profile is LS8000_PIPELINE else np.float32
    startup = np.asarray(
        struct.unpack_from("<3I", capture.descriptor_before, 0x1C),
        dtype=exposure_dtype,
    )
    meter = np.asarray(
        struct.unpack_from("<3I", capture.descriptor_before, 0x28),
        dtype=exposure_dtype,
    )
    captured = np.asarray(
        struct.unpack_from("<3I", capture.descriptor_after, 0x34), dtype=np.float32
    )
    linear = meter_pixels.astype(np.float32) / np.float32(65535)
    reference = _density_reference(linear, rect)
    span = _density_span(linear, rect, reference)
    return {
        "key": key,
        "profile": profile,
        "native_bits": 14,
        "captured_exposures": captured,
        "meter_pixels": meter_pixels,
        "analysis_rect": rect,
        "startup_exposures": startup,
        "meter_exposures": meter,
        "reference": reference,
        "span": span,
        "captured_builder_digest": hashlib.sha256(encoded).hexdigest(),
        "captured_characteristic": capture.characteristic,
        "captured_tables": capture.tables,
        "captured_final_exposures": struct.unpack_from(
            "<3I", capture.descriptor_after, 0x34
        ),
    }


def _context(name="fixtures-nikon-builder-20260902.bin", profile=SMALL_SCANNER_PIPELINE, key="frame-00"):
    _asset_cache, context_type, _context_cache = _contracts()
    return context_type(**_fixture_components(name, profile, key))


def _array_bytes(context):
    names = (
        "captured_exposures",
        "meter_pixels",
        "startup_exposures",
        "meter_exposures",
        "reference",
        "span",
    )
    return {
        name: (
            getattr(context, name).dtype.str,
            getattr(context, name).shape,
            getattr(context, name).tobytes(),
        )
        for name in names
    }


def test_context_memory_uses_actual_builder_fixture_fields_and_excludes_shared_assets():
    small = _context()
    large = _context(
        "fixtures-nikon-builder-ls8000-20260910.bin",
        LS8000_PIPELINE,
        "frame-large",
    )

    expected_small = sum(array.nbytes for array in (
        small.captured_exposures,
        small.meter_pixels,
        small.startup_exposures,
        small.meter_exposures,
        small.reference,
        small.span,
    )) + len(small.captured_characteristic) + len(small.captured_tables)
    expected_large = sum(array.nbytes for array in (
        large.captured_exposures,
        large.meter_pixels,
        large.startup_exposures,
        large.meter_exposures,
        large.reference,
        large.span,
    )) + len(large.captured_characteristic) + len(large.captured_tables)
    assert small.meter_pixels.shape == (413, 281, 3)
    assert large.meter_pixels.shape == (558, 1494, 3)
    assert expected_small == 795_706
    assert expected_large == 5_101_324
    assert small.nbytes == expected_small
    assert large.nbytes == expected_large
    assert expected_small * 38 == 30_236_828
    assert expected_large * 38 == 193_850_312
    assert all(not hasattr(small, name) for name in ("master", "templates", "fixed", "gamma"))
    with pytest.raises(FrozenInstanceError):
        small.native_bits = 16
    for name in _array_bytes(small):
        assert not getattr(small, name).flags.writeable
        with pytest.raises(ValueError):
            getattr(small, name).flat[0] = 0


def test_byte_bounded_cache_retains_all_38_small_scanner_contexts():
    _asset_cache, context_type, cache_type = _contracts()
    template = _fixture_components(
        "fixtures-nikon-builder-20260902.bin", SMALL_SCANNER_PIPELINE
    )
    bytes_per_context = 795_706
    cache = cache_type(max_bytes=bytes_per_context * 38)
    contexts = []
    for index in range(38):
        values = dict(template, key=f"frame-{index:02d}")
        context = context_type(**values)
        contexts.append(cache.get_or_create(values["key"], lambda context=context: context))

    assert len(cache) == 38
    assert cache.total_bytes == bytes_per_context * 38
    assert all(cache.get(context.key) is context for context in contexts)


def test_context_cache_evicts_by_lru_and_reconstructs_exact_content():
    _asset_cache, context_type, cache_type = _contracts()
    template = _fixture_components(
        "fixtures-nikon-builder-20260902.bin", SMALL_SCANNER_PIPELINE
    )
    first = context_type(**dict(template, key="first"))
    second = context_type(**dict(template, key="second"))
    third = context_type(**dict(template, key="third"))
    cache = cache_type(max_bytes=first.nbytes * 2)
    cache.get_or_create(first.key, lambda: first)
    cache.get_or_create(second.key, lambda: second)
    assert cache.get(first.key) is first
    cache.get_or_create(third.key, lambda: third)

    assert cache.get(second.key) is None
    assert cache.get(first.key) is first
    assert cache.get(third.key) is third
    expected = _array_bytes(second)
    rebuilds = []

    def rebuild():
        rebuilds.append(second.key)
        return context_type(**dict(template, key=second.key))

    reconstructed = cache.get_or_create(second.key, rebuild)
    assert rebuilds == [second.key]
    assert reconstructed is not second
    assert reconstructed.profile == second.profile
    assert reconstructed.analysis_rect == second.analysis_rect
    assert reconstructed.captured_builder_digest == second.captured_builder_digest
    assert _array_bytes(reconstructed) == expected
    assert cache.total_bytes <= cache.max_bytes


def test_parallel_context_requests_build_one_immutable_value():
    _asset_cache, context_type, cache_type = _contracts()
    values = _fixture_components(
        "fixtures-nikon-builder-20260902.bin", SMALL_SCANNER_PIPELINE, "parallel"
    )
    template = context_type(**values)
    cache = cache_type(max_bytes=template.nbytes * 2)
    calls = []
    lock = threading.Lock()

    def build():
        with lock:
            calls.append("build")
        time.sleep(0.02)
        return context_type(**values)

    with ThreadPoolExecutor(max_workers=16) as pool:
        contexts = list(pool.map(lambda _index: cache.get_or_create("parallel", build), range(32)))

    assert calls == ["build"]
    assert all(context is contexts[0] for context in contexts)
    assert cache.get("parallel") is contexts[0]


def test_different_keys_build_in_parallel():
    """A slow build of one frame does not hold up another frame (2026-11-12)."""
    _asset_cache, context_type, cache_type = _contracts()
    first = _fixture_components("fixtures-nikon-builder-20260902.bin", SMALL_SCANNER_PIPELINE, "first")
    second = _fixture_components("fixtures-nikon-builder-20260902.bin", SMALL_SCANNER_PIPELINE, "second")
    cache = cache_type(max_bytes=context_type(**first).nbytes * 4)
    second_started = threading.Event()

    def build_first():
        # Waits until the second build runs: with one shared build lock the
        # second build cannot start and this times out.
        assert second_started.wait(5.0)
        return context_type(**first)

    def build_second():
        second_started.set()
        return context_type(**second)

    with ThreadPoolExecutor(max_workers=2) as pool:
        slow = pool.submit(cache.get_or_create, "first", build_first)
        time.sleep(0.05)
        fast = pool.submit(cache.get_or_create, "second", build_second)
        assert fast.result(timeout=5.0).key == "second"
        assert slow.result(timeout=5.0).key == "first"
    assert cache._building == {}


def test_asset_cache_loads_each_scanner_profile_once_under_parallel_access():
    asset_cache_type, _context_type, _context_cache = _contracts()
    reference_cache = asset_cache_type()
    references = {
        SMALL_SCANNER_PIPELINE.name: reference_cache.get(SMALL_SCANNER_PIPELINE),
        LS8000_PIPELINE.name: reference_cache.get(LS8000_PIPELINE),
    }
    for assets in references.values():
        arrays = (assets.master, assets.templates, assets.fixed, assets.gamma)
        assert assets.nbytes == sum(array.nbytes for array in arrays)
        assert assets.nbytes == 263_168
        assert all(not array.flags.writeable for array in arrays)

    calls = []
    lock = threading.Lock()

    def load(profile):
        with lock:
            calls.append(profile.name)
        time.sleep(0.02)
        return references[profile.name]

    cache = asset_cache_type(loader=load)
    profiles = [SMALL_SCANNER_PIPELINE, LS8000_PIPELINE] * 32
    with ThreadPoolExecutor(max_workers=16) as pool:
        assets = list(pool.map(cache.get, profiles))

    assert calls.count(SMALL_SCANNER_PIPELINE.name) == 1
    assert calls.count(LS8000_PIPELINE.name) == 1
    assert all(
        value is references[profile.name]
        for value, profile in zip(assets, profiles)
    )


def test_context_cache_remove_clear_and_resize_release_exact_byte_counts():
    _asset_cache, context_type, cache_type = _contracts()
    template = _fixture_components(
        "fixtures-nikon-builder-20260902.bin", SMALL_SCANNER_PIPELINE
    )
    first = context_type(**dict(template, key="first"))
    second = context_type(**dict(template, key="second"))
    cache = cache_type(max_bytes=first.nbytes * 2)
    cache.get_or_create("first", lambda: first)
    cache.get_or_create("second", lambda: second)

    cache.remove("first")
    assert cache.get("first") is None
    assert cache.total_bytes == second.nbytes
    cache.set_max_bytes(second.nbytes - 1)
    assert len(cache) == 0
    assert cache.total_bytes == 0

    cache.get_or_create("first", lambda: first)
    cache.clear()
    assert len(cache) == 0
    assert cache.total_bytes == 0
