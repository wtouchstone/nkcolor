from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, is_dataclass
import hashlib
import json
from pathlib import Path
import struct
import threading
import time

import numpy as np
import pytest
import tifffile

from nkcolor.capture import CaptureBundle, package_nkscan_frame
from nkcolor.nikon.cml4 import NikonCML4
import nkcolor.nikon.builder as builder_module
from nkcolor.nikon.edit import EditSettings, NikonEditSession


CAPTURE = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
BUILDER_FIXTURE = Path(__file__).with_name("fixtures-nikon-builder-20260902.bin")
SOURCE = np.asarray(
    (
        ((0, 1024, 2048), (4096, 8192, 16384), (20000, 30000, 40000), (50000, 60000, 65535)),
        ((3000, 2000, 1000), (10000, 22000, 34000), (48000, 25000, 12000), (64000, 32000, 16000)),
        ((100, 500, 900), (12345, 23456, 34567), (45678, 56789, 62000), (65535, 40000, 10000)),
    ),
    dtype=np.uint16,
)
MODIFIED = {
    "cms": False,
    "curves": {
        "red": [[0, 0], [0.35, 0.22], [1, 1]],
        "green": [[0, 0], [0.5, 0.62], [1, 1]],
        "blue": [[0, 0], [0.7, 0.55], [1, 1]],
    },
    "matrix": [[1, 0.04, -0.02], [-0.03, 1, 0.01], [0.02, -0.01, 1]],
    "analysis_rect": [0.1, 0.15, 0.9, 0.85],
}


def _digest(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


@pytest.fixture(scope="module")
def generic_session() -> NikonEditSession:
    return NikonEditSession(
        CAPTURE,
        source=SOURCE,
        draft_size=8,
        display_size=8,
        editor_size=8,
        verify=False,
    )


def _take_builder_part(data: bytes, offset: int):
    length, = struct.unpack_from("<I", data, offset)
    start = offset + 4
    return data[start : start + length], start + length


def _captured_builder_bundle(tmp_path: Path) -> CaptureBundle:
    fixture = BUILDER_FIXTURE.read_bytes()
    offset = 12
    descriptor_before, offset = _take_builder_part(fixture, offset)
    raw_meter, offset = _take_builder_part(fixture, offset)
    _characteristic, offset = _take_builder_part(fixture, offset)
    offset += 4
    descriptor_after, offset = _take_builder_part(fixture, offset)
    _tables, offset = _take_builder_part(fixture, offset)
    assert offset == len(fixture)

    width, height = struct.unpack_from("<2I", descriptor_before, 0)
    startup = struct.unpack_from("<3I", descriptor_before, 0x1C)
    selected = struct.unpack_from("<3I", descriptor_after, 0x34)
    meter = np.frombuffer(raw_meter + b"\0\0", dtype="<u2").reshape(
        height, width, 4
    )[..., :3].copy()

    source_root = tmp_path / "nkscan"
    source_root.mkdir()
    tifffile.imwrite(source_root / "scan_1.tiff", SOURCE, photometric="rgb")
    tifffile.imwrite(
        source_root / "scan_1_meter_1.tiff", meter, photometric="rgb"
    )
    names = ("red", "green", "blue")

    def exposures(values):
        return ",".join(f"{name}:{value}" for name, value in zip(names, values))

    (source_root / "scan_1_meter.txt").write_text(
        "format=nkscan-meter-v2\n"
        f"startup={exposures(startup)}\n"
        f"pass=1 dpi=285 rows={width} cols={height} bits=14 "
        "channels=[1, 2, 3] complete=true "
        f"exposures={exposures(startup)}\n"
        f"selected={exposures(selected)}\n",
        encoding="utf-8",
    )
    bundle = package_nkscan_frame(
        source_root,
        tmp_path / "capture",
        scanner_model="LS-50 ED",
    )
    builder_path = bundle.root / "evidence" / "nikon-builder.bin"
    builder_path.write_bytes(fixture)
    manifest_path = bundle.root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative_builder = "evidence/nikon-builder.bin"
    manifest["nikon_builder"] = {"file": relative_builder, "input_bits": 14}
    manifest["evidence"].append(relative_builder)
    manifest["sha256"][relative_builder] = hashlib.sha256(fixture).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return CaptureBundle.load(bundle.root, verify=True)


def test_generic_meter_frame_data_has_saved_values_and_bounded_size(generic_session):
    session = generic_session

    assert session.builder_capture is None
    assert session.builder_profile.name == "LS-50/LS-5000"
    assert session.native_bits == 14
    assert session.rect == (50, 36, 375, 245)
    assert session.captured_exposures.tolist() == [98540.0, 195910.0, 242203.0]
    assert session.startup_exposures.tolist() == [59536.0, 43137.0, 31992.0]
    assert session.meter_exposures.tolist() == [59536.0, 43137.0, 31992.0]
    assert _digest(session.meter_pixels) == (
        "11f1d64a97571121454c96deacbbb8e0bd1e7a2ccbbf234ea8ed7b1357704994"
    )
    assert _digest(session.reference) == (
        "f0741a7b15f38a01fa7a3793386e229220d16991b2214cccbd5530bb65b0e694"
    )
    assert _digest(session.span) == (
        "3cde495f40de1ae909b68ad93d88b24fa1854153bb652e8469a8745a1b9b6792"
    )
    frame_bytes = sum(
        value.nbytes
        for value in (
            session.meter_pixels,
            session.meter_linear,
            session.reference,
            session.span,
            session.captured_exposures,
            session.startup_exposures,
            session.meter_exposures,
        )
    )
    assert frame_bytes == 2_089_014
    assert frame_bytes * 38 < 80 * 1024 * 1024


@pytest.mark.parametrize(
    ("mapping", "exposures", "preoutput_sha256", "tables_sha256"),
    (
        (
            {"cms": False},
            (97948, 193456, 235466),
            "c41afad2c84645d7d1748bab1ad37946aa9d8ccd31ede257367e513f9785dd6d",
            "e31e63f89645625bc0a1a54b42f79f011f79a9a54fb602a5e9433646f5a44f4d",
        ),
        (
            MODIFIED,
            (100871, 200566, 247736),
            "bdb76f148a1cbdd8e490c897242305367fe087ff3eca39f3ec584cabb36a96a1",
            "0a03e00a246d29bfa3692869b234334fc4027a6d5ee7149be7e82c9f2ef4f1c5",
        ),
    ),
    ids=("identity", "modified-precalibration"),
)
def test_generic_meter_model_has_saved_exact_results(
    generic_session, mapping, exposures, preoutput_sha256, tables_sha256
):
    parameters, preoutput, tables = generic_session._build(
        EditSettings.from_mapping(mapping)
    )

    assert parameters.final_exposures == exposures
    assert _digest(preoutput) == preoutput_sha256
    assert _digest(tables) == tables_sha256


def test_captured_builder_path_rebuilds_the_saved_model(tmp_path):
    bundle = _captured_builder_bundle(tmp_path)
    session = NikonEditSession(
        bundle.root,
        source=SOURCE,
        draft_size=8,
        display_size=8,
        editor_size=8,
    )
    parameters, preoutput, tables = session._build(
        EditSettings.from_mapping({"cms": False})
    )

    assert session.builder_capture is not None
    assert parameters.final_exposures == (100454, 197670, 244673)
    assert _digest(preoutput) == (
        "d50e8d7a8c278a4b6b19cd88273d12aa6ee489e0268a82c1504a979d2e8adf5c"
    )
    assert _digest(tables) == (
        "a41b1ab7e066f96f891017f16fa2ebef22100408fd4ff10f6f15971dc44de36d"
    )
    full, _metadata = session.render_full_base(
        EditSettings.from_mapping({"cms": False}), tile_rows=1
    )
    preview, _metadata = session.render(
        EditSettings.from_mapping({"cms": False}), "draft"
    )
    assert _digest(full) == (
        "01d30c285b35bd554ba1d97eaa52731d7bf5d98365487f674a5c8dd25c81b517"
    )
    assert _digest(preview) == (
        "faad60386dca1aa08869f02ecd767607720660c91dda5b65b72ae3b8ecc94533"
    )


@pytest.mark.parametrize(
    ("mapping", "expected_16", "expected_8"),
    (
        (
            {"cms": False},
            "480d5671b3943c168f0d2c8395b672944f5eb153f66167001928eedf166fa58e",
            "7d9d83c3bc4173ac31503bc58c7ba742f77c6ddc5d4100f4d53c13a3f711979e",
        ),
        (
            MODIFIED,
            "a9634e31f7cf298631cec7bb9b56d5b6ed3af53134e5ce773d11e3fea4786987",
            "2836625a795c8a154ffd5321bac81599985619dd8c3642e23e533c621e7b3b6f",
        ),
    ),
    ids=("identity", "modified-precalibration"),
)
def test_generic_meter_render_has_saved_16_and_8_bit_pixels(
    generic_session, mapping, expected_16, expected_8
):
    settings = EditSettings.from_mapping(mapping)

    full, _metadata = generic_session.render_full_base(settings, tile_rows=2)
    preview, _metadata = generic_session.render(settings, "draft")

    assert _digest(full) == expected_16
    assert _digest(preview) == expected_8


def test_cms_is_separate_from_the_cms_off_model(generic_session):
    off_settings = EditSettings.from_mapping({"cms": False})
    on_settings = EditSettings.from_mapping({"cms": True})
    off_model = generic_session._build(off_settings)
    on_model = generic_session._build(on_settings)

    off, off_metadata = generic_session.render_full_base(off_settings, tile_rows=2)
    on, on_metadata = generic_session.render_full_base(on_settings, tile_rows=2)

    assert on_model is off_model
    assert _digest(off) == "480d5671b3943c168f0d2c8395b672944f5eb153f66167001928eedf166fa58e"
    assert _digest(on) == "e65579962e25fbfa61a50f0ceb0ee29d92154f902bcb7f95bca5f0f58a80d96f"
    assert np.array_equal(on, NikonCML4(profile="ls5000").apply(off))
    assert off_metadata["cms"] is False
    assert on_metadata["cms"] is True
    assert on_metadata["timings_ms"]["source"] >= 0
    assert on_metadata["timings_ms"]["inversion"] >= 0


def test_highlight_recovery_is_separate_from_the_cms_off_model(generic_session):
    off_settings = EditSettings.from_mapping({"cms": False})
    recovery_settings = EditSettings.from_mapping(
        {"cms": False, "highlight_recovery": True}
    )
    off_model = generic_session._build(off_settings)
    recovery_model = generic_session._build(recovery_settings)

    off, _off_metadata = generic_session.render_full_base(off_settings, tile_rows=2)
    recovered, metadata = generic_session.render_full_base(
        recovery_settings, tile_rows=2
    )

    assert recovery_model is off_model
    assert _digest(off) == "480d5671b3943c168f0d2c8395b672944f5eb153f66167001928eedf166fa58e"
    assert _digest(recovered) == (
        "c595d6958430fec5c65b0c0640122d00c577c569aa7064ce6dfb178a9d957ccb"
    )
    assert metadata["highlight_recovery"] is True
    assert metadata["highlight_headroom"] == 1.15


def test_parallel_requests_share_one_exact_model_build(monkeypatch):
    session = NikonEditSession(
        CAPTURE,
        source=SOURCE,
        draft_size=8,
        display_size=8,
        editor_size=8,
        verify=False,
    )
    settings = EditSettings.from_mapping(MODIFIED)
    original = builder_module.analyze_prescan
    count = 0
    count_lock = threading.Lock()

    def observed(*args, **kwargs):
        nonlocal count
        with count_lock:
            count += 1
        time.sleep(0.01)
        return original(*args, **kwargs)

    monkeypatch.setattr(builder_module, "analyze_prescan", observed)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _index: session._build(settings), range(16)))

    assert count == 1
    assert all(result is results[0] for result in results)
    assert results[0][0].final_exposures == (100871, 200566, 247736)
    assert _digest(results[0][1]) == (
        "bdb76f148a1cbdd8e490c897242305367fe087ff3eca39f3ec584cabb36a96a1"
    )
    assert _digest(results[0][2]) == (
        "0a03e00a246d29bfa3692869b234334fc4027a6d5ee7149be7e82c9f2ef4f1c5"
    )


def _phase4_types():
    import nkcolor.nikon as nikon

    names = (
        "NikonFrameContext",
        "PrecalibrationBuilder",
        "PrecalibrationModel",
        "NikonRenderer",
    )
    missing = [name for name in names if not hasattr(nikon, name)]
    if missing:
        pytest.xfail("Phase 4 public boundary is not implemented: " + ", ".join(missing))
    return tuple(getattr(nikon, name) for name in names)


def test_public_frame_context_is_immutable_and_has_no_full_scan(generic_session):
    NikonFrameContext, _Builder, _Model, _Renderer = _phase4_types()
    context = NikonFrameContext.from_capture(generic_session.bundle)

    assert is_dataclass(context)
    assert context.__dataclass_params__.frozen
    with pytest.raises(FrozenInstanceError):
        context.native_bits = 16
    assert not hasattr(context, "full_source")
    assert not hasattr(context, "sources")
    retained_bytes = 0
    for value in vars(context).values():
        if isinstance(value, np.ndarray):
            assert not value.flags.writeable
            retained_bytes += value.nbytes
        elif isinstance(value, bytes):
            retained_bytes += len(value)
    assert retained_bytes < 8 * 1024 * 1024


def test_public_model_and_renderer_match_the_generic_meter_path(generic_session):
    NikonFrameContext, PrecalibrationBuilder, PrecalibrationModel, NikonRenderer = (
        _phase4_types()
    )
    context = NikonFrameContext.from_capture(generic_session.bundle)
    settings = EditSettings.from_mapping(MODIFIED)
    model = PrecalibrationBuilder(context).build(settings)
    expected_model = generic_session._build(settings)
    expected, _metadata = generic_session.render_full_base(settings, tile_rows=2)
    actual = NikonRenderer(context).render(
        SOURCE,
        model,
        cms=False,
        highlight_recovery=False,
        highlight_headroom=1.0,
    )

    assert isinstance(model, PrecalibrationModel)
    assert is_dataclass(model)
    assert model.__dataclass_params__.frozen
    assert not model.preoutput.flags.writeable
    assert not model.tables.flags.writeable
    assert model.parameters.final_exposures == expected_model[0].final_exposures
    assert np.array_equal(model.preoutput, expected_model[1])
    assert np.array_equal(model.tables, expected_model[2])
    assert np.array_equal(actual, expected)


def test_public_renderer_keeps_cms_and_highlight_recovery_explicit(generic_session):
    NikonFrameContext, PrecalibrationBuilder, _Model, NikonRenderer = _phase4_types()
    context = NikonFrameContext.from_capture(generic_session.bundle)
    settings = EditSettings.from_mapping({"cms": False})
    model = PrecalibrationBuilder(context).build(settings)
    renderer = NikonRenderer(context)
    off = renderer.render(
        SOURCE,
        model,
        cms=False,
        highlight_recovery=False,
        highlight_headroom=1.0,
    )
    cms = renderer.render(
        SOURCE,
        model,
        cms=True,
        highlight_recovery=False,
        highlight_headroom=1.0,
    )
    recovered = renderer.render(
        SOURCE,
        model,
        cms=False,
        highlight_recovery=True,
        highlight_headroom=1.15,
    )

    assert _digest(off) == "480d5671b3943c168f0d2c8395b672944f5eb153f66167001928eedf166fa58e"
    assert _digest(cms) == "e65579962e25fbfa61a50f0ceb0ee29d92154f902bcb7f95bca5f0f58a80d96f"
    assert _digest(recovered) == (
        "c595d6958430fec5c65b0c0640122d00c577c569aa7064ce6dfb178a9d957ccb"
    )


def test_public_model_and_renderer_match_the_captured_builder_path(tmp_path):
    NikonFrameContext, PrecalibrationBuilder, _Model, NikonRenderer = _phase4_types()
    bundle = _captured_builder_bundle(tmp_path)
    legacy = NikonEditSession(
        bundle.root,
        source=SOURCE,
        draft_size=8,
        display_size=8,
        editor_size=8,
    )
    context = NikonFrameContext.from_capture(bundle)
    settings = EditSettings.from_mapping({"cms": False})
    model = PrecalibrationBuilder(context).build(settings)
    expected_model = legacy._build(settings)
    expected, _metadata = legacy.render_full_base(settings, tile_rows=1)
    actual = NikonRenderer(context).render(
        SOURCE,
        model,
        cms=False,
        highlight_recovery=False,
        highlight_headroom=1.0,
    )

    assert model.parameters.final_exposures == (100454, 197670, 244673)
    assert np.array_equal(model.preoutput, expected_model[1])
    assert np.array_equal(model.tables, expected_model[2])
    assert np.array_equal(actual, expected)


def test_compatibility_session_reuses_a_prebuilt_frame_context(monkeypatch):
    from nkcolor.nikon import NikonFrameContext

    bundle = CaptureBundle.load(CAPTURE, verify=False)
    context = NikonFrameContext.from_capture(bundle)

    def fail(_bundle):
        raise AssertionError("the session rebuilt an existing frame context")

    monkeypatch.setattr(NikonFrameContext, "from_capture", fail)
    session = NikonEditSession(
        CAPTURE,
        source=SOURCE,
        draft_size=8,
        display_size=8,
        editor_size=8,
        verify=False,
        bundle=bundle,
        frame_context=context,
    )
    pixels, _metadata = session.render_full_base(
        EditSettings.from_mapping({"cms": False}), tile_rows=2
    )

    assert session.frame_context is context
    assert _digest(pixels) == "480d5671b3943c168f0d2c8395b672944f5eb153f66167001928eedf166fa58e"
