import hashlib
import json
from pathlib import Path
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import nkcolor.nikon.edit as edit_module
from nkcolor.image import is_identity_curve

from nkcolor.nikon.edit import (
    EditSettings,
    FS16,
    NikonEditSession,
    _robust_highlight_headroom,
    identity_curve,
    normalize_curve,
)
from nkcolor.nikon.pipeline import supports_cms_model, supports_scanner_model


BASELINE_OUTPUTS = json.loads(
    Path(__file__).with_name("baseline-outputs-v1.json").read_text()
)


def test_infrared_dust_uses_nkscan_before_inversion_and_caches_preview():
    rgb = np.arange(6 * 8 * 3, dtype=np.uint16).reshape(6, 8, 3)
    infrared = np.arange(6 * 8, dtype=np.uint16).reshape(6, 8)
    calls = []

    def clean(source, infrared_source, model, dpi, quality):
        calls.append((source, infrared_source, model, dpi, quality))
        return np.add(source, 1, dtype=np.uint16), 12

    session = object.__new__(NikonEditSession)
    session.sources = {"editor": rgb}
    session.infrared_sources = {"editor": infrared}
    session._cleaned_sources = {}
    session._dust_cleaner = clean
    session.scanner_model = "LS-8000 ED"
    session.scan_dpi = 4000
    session.infrared_available = True
    session.full_source_shape = (12, 16, 3)
    settings = EditSettings.from_mapping({"infrared_dust": "fine"})

    first = session.source_for(settings, "editor")
    second = session.source_for(settings, "editor")

    assert np.array_equal(first, rgb + 1)
    assert first is second
    assert len(calls) == 1
    assert calls[0][1] is infrared
    assert calls[0][2:] == ("LS-8000 ED", 2000, "fine")


def test_infrared_dust_rejects_an_rgb_only_source():
    session = object.__new__(NikonEditSession)
    session.sources = {"editor": np.zeros((2, 3, 3), dtype=np.uint16)}
    session._cleaned_sources = {}
    session.infrared_available = False

    with pytest.raises(ValueError, match="no infrared channel"):
        session.source_for(
            EditSettings.from_mapping({"infrared_dust": "normal"}),
            "editor",
        )


def test_full_resolution_infrared_dust_uses_full_rgb_and_ir_each_time():
    rgb = np.arange(5 * 7 * 3, dtype=np.uint16).reshape(5, 7, 3)
    infrared = np.arange(5 * 7, dtype=np.uint16).reshape(5, 7)
    calls = []

    def clean(source, infrared_source, model, dpi, quality):
        calls.append((source, infrared_source, model, dpi, quality))
        return source.copy(), 2

    session = object.__new__(NikonEditSession)
    session._full_source = rgb
    session._full_infrared = infrared
    session._cleaned_sources = {}
    session._dust_cleaner = clean
    session.scanner_model = "LS-8000 ED"
    session.scan_dpi = 4000
    session.infrared_available = True
    session.full_source_shape = rgb.shape
    settings = EditSettings.from_mapping({"infrared_dust": "normal"})

    session.source_for(settings, "full")
    session.source_for(settings, "full")

    assert len(calls) == 2
    assert all(call[0] is rgb and call[1] is infrared for call in calls)
    assert all(call[2:] == ("LS-8000 ED", 4000, "normal") for call in calls)
    assert session._cleaned_sources == {}


def test_infrared_dust_rejects_an_unknown_quality():
    with pytest.raises(ValueError, match="must be off, normal, or fine"):
        EditSettings.from_mapping({"infrared_dust": "strong"})


def test_curve_accepts_any_number_of_ordered_points():
    assert normalize_curve(((0, 0), (.2, .1), (.4, .6), (1, 1))) == (
        (0.0, 0.0),
        (0.2, 0.1),
        (0.4, 0.6),
        (1.0, 1.0),
    )


def test_curve_rejects_crossed_points():
    with pytest.raises(ValueError):
        normalize_curve(((0, 0), (.5, .8), (.4, 1)))


def test_straight_precalibration_control_point_is_an_exact_noop():
    session = object.__new__(NikonEditSession)
    session.span = np.ones(3, dtype=np.float32)
    linear = np.asarray([[[0.125, 0.5, 0.875]]], dtype=np.float32)
    settings = EditSettings.from_mapping({
        "curves": {"red": [[0, 0], [0.5, 0.5], [1, 1]]},
        "cms": False,
    })

    corrected = session._correct(
        linear,
        settings,
        np.zeros(3, dtype=np.float32),
        16,
    )

    assert np.array_equal(corrected, linear)


def test_shifted_diagonal_endpoints_are_not_an_identity_curve():
    assert not is_identity_curve(((0.1, 0.1), (0.9, 0.9)))


def test_default_edit_is_identity_with_cms_on():
    settings = EditSettings.from_mapping({})
    assert settings.curves == (identity_curve(),) * 3
    assert np.array_equal(settings.matrix, np.eye(3, dtype=np.float32))
    assert settings.cms is True
    assert settings.highlight_recovery is False
    assert settings.analysis_rect is None


def test_analysis_rectangle_must_be_normalized_and_nonempty():
    assert EditSettings.from_mapping({"analysis_rect": [0.1, 0.2, 0.8, 0.9]}).analysis_rect == (
        0.1,
        0.2,
        0.8,
        0.9,
    )
    for rectangle in ((-0.1, 0, 1, 1), (0, 0, 1.1, 1), (0.5, 0, 0.5, 1)):
        with pytest.raises(ValueError):
            EditSettings.from_mapping({"analysis_rect": rectangle})


def test_analysis_rectangle_maps_to_inclusive_meter_pixels():
    session = object.__new__(NikonEditSession)
    session.meter_pixels = np.zeros((100, 200, 3), dtype=np.uint16)
    session.rect = (10, 20, 89, 179)

    default = EditSettings.from_mapping({})
    custom = EditSettings.from_mapping({"analysis_rect": [0.25, 0.2, 0.75, 0.8]})

    assert session.default_analysis_rectangle() == (0.1, 0.1, 0.9, 0.9)
    assert session.analysis_rectangle(default) == session.rect
    assert session.analysis_rectangle(custom) == (20, 50, 79, 149)


def test_edit_settings_know_nothing_about_output_edits():
    # Output edits (curves, balance, LCH, grading) run after nkcolor, in the
    # Web UI output-edit stage. nkcolor ignores the saved "output" object.
    settings = EditSettings.from_mapping({"output": {"brightness": 0.5, "curve_gamma": {"master": 2}}})
    names = set(EditSettings.__dataclass_fields__)
    assert not names & {
        "tone_curves", "brightness", "contrast", "color_balance", "temperature",
        "luminance", "saturation", "vibrance", "hue", "lch_curves", "grading",
        "hue_offset",
    }
    assert settings.curves == EditSettings.from_mapping({}).curves
    assert not hasattr(NikonEditSession, "apply_output")
    assert not hasattr(NikonEditSession, "prepare_output")


def test_density_curve_uses_one_base_relative_scale_across_exposures():
    session = object.__new__(NikonEditSession)
    session.span = np.ones(3, dtype=np.float32)
    settings = EditSettings.from_mapping({
        "curves": {
            "red": [[0, 0], [.5, .35], [1, 1]],
            "green": [[0, 0], [.5, .35], [1, 1]],
            "blue": [[0, 0], [.5, .35], [1, 1]],
        },
        "density_bounds": [[0, 1], [0, 1], [0, 1]],
        "cms": False,
    })
    first_reference = np.full(3, -np.log10(.2), dtype=np.float32)
    second_reference = np.full(3, -np.log10(.1), dtype=np.float32)
    first = session._correct(
        np.full((1, 1, 3), .2, dtype=np.float32),
        settings,
        first_reference,
        16,
        np.full(3, 10, dtype=np.float32),
    )
    second = session._correct(
        np.full((1, 1, 3), .1, dtype=np.float32),
        settings,
        second_reference,
        16,
        np.full(3, 5, dtype=np.float32),
    )

    first_relative = -np.log10(first) - first_reference
    second_relative = -np.log10(second) - second_reference
    assert np.allclose(first_relative, second_relative, atol=1e-6)


def test_density_probe_uses_meter_reference_and_shared_bounds():
    session = object.__new__(NikonEditSession)
    session.sources = {
        "editor": np.asarray([[[32768, 16384, 8192]]], dtype=np.uint16)
    }
    session.native_max = 65535
    session.captured_exposures = np.asarray([1, 10, 100], dtype=np.float32)
    session.meter_exposures = session.captured_exposures.copy()
    density = -np.log10(session.sources["editor"][0, 0].astype(np.float32) / FS16)
    session.reference = density - 0.5
    bounds = np.tile(np.asarray((0.0, 1.0), dtype=np.float32), (3, 1))

    assert np.allclose(session.density_at(0.5, 0.5, bounds), (0.5, 0.5, 0.5))


def test_density_bounds_for_crop_exclude_scan_border():
    session = object.__new__(NikonEditSession)
    source = np.full((100, 100, 3), 32000, dtype=np.uint16)
    source[:10] = 1
    source[-10:] = 1
    source[:, :10] = 1
    source[:, -10:] = 1
    session.sources = {"thumbnail": source}
    session.captured_exposures = np.ones(3, dtype=np.float32)
    session.meter_exposures = np.ones(3, dtype=np.float32)
    session.reference = np.zeros(3, dtype=np.float32)
    session._prepared_density_bounds = None

    bounds = session.density_bounds_for_crop((0.1, 0.1, 0.9, 0.9))

    assert np.allclose(bounds[:, 0], bounds[:, 1], atol=2e-6)


def test_density_bounds_for_crop_recalculate_after_each_crop_change():
    session = object.__new__(NikonEditSession)
    source = np.empty((80, 100, 3), dtype=np.uint16)
    source[:, :50] = 8000
    source[:, 50:] = 40000
    session.sources = {"thumbnail": source}
    session.captured_exposures = np.ones(3, dtype=np.float32)
    session.meter_exposures = np.ones(3, dtype=np.float32)
    session.reference = np.zeros(3, dtype=np.float32)

    dense = session.density_bounds_for_crop((0.0, 0.0, 0.5, 1.0))
    thin = session.density_bounds_for_crop((0.5, 0.0, 1.0, 1.0))

    assert np.all(dense > thin)


def test_concurrent_precalibration_matrix_work_runs_independently(monkeypatch):
    session = object.__new__(NikonEditSession)
    session.span = np.ones(3, dtype=np.float32)
    settings = EditSettings.from_mapping({
        "matrix": [[1, 0.03, 0], [-0.02, 1, 0.01], [0, 0.02, 1]],
        "cms": False,
    })
    linear = np.full((32, 32, 3), 0.25, dtype=np.float32)
    reference = np.zeros(3, dtype=np.float32)
    original = edit_module._mix_density_channels
    state_lock = threading.Lock()
    active = 0
    maximum_active = 0

    def observed_mix(*args, **kwargs):
        nonlocal active, maximum_active
        with state_lock:
            active += 1
            maximum_active = max(maximum_active, active)
        try:
            time.sleep(0.02)
            return original(*args, **kwargs)
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(edit_module, "_mix_density_channels", observed_mix)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _: session._correct(linear, settings, reference, 16),
                range(4),
            )
        )

    assert maximum_active > 1
    assert all(np.array_equal(results[0], result) for result in results[1:])


def test_source_transform_precedes_nikon_preview_and_full_processing():
    capture = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
    raw = NikonEditSession(capture).full_source.copy()
    calls = []

    def transform(source):
        calls.append(source.shape)
        return np.minimum(source.astype(np.uint32) + 7, FS16).astype(np.uint16)

    session = NikonEditSession(
        capture,
        source=raw,
        source_transform=transform,
        source_revision="banding-test",
    )

    np.testing.assert_array_equal(
        session.full_source,
        np.minimum(raw.astype(np.uint32) + 7, FS16).astype(np.uint16),
    )
    assert session.source_revision == "banding-test"
    assert calls == [raw.shape]


@pytest.mark.parametrize(
    "model",
    ("LS-50", "LS-5000", "COOLSCAN V ED", "SUPER COOLSCAN 5000 ED"),
)
def test_shared_small_scanner_pipeline_models(model):
    assert supports_scanner_model(model)


def test_ls8000_uses_its_color_builder_and_cms():
    assert supports_scanner_model("LS-8000 ED")
    assert supports_cms_model("LS-8000 ED")


def test_optimized_builder_keeps_rendered_pixels_exact():
    capture = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
    session = NikonEditSession(capture)
    settings = EditSettings.from_mapping({
        "curves": {
            "red": [[0, 0], [.4, .35], [1, 1]],
            "green": [[0, 0], [1, 1]],
            "blue": [[0, 0], [.6, .7], [1, 1]],
        },
        "matrix": [[1, .03, 0], [-.02, 1, .01], [0, .02, 1]],
        "cms": False,
    })
    image, metadata = session.render(settings, "thumbnail")
    assert metadata["final_exposures"] == [101059, 193708, 248000]
    assert hashlib.sha256(image.tobytes()).hexdigest() == (
        BASELINE_OUTPUTS["pixels"]["ls50_cms_off_display_u8"]
    )


def test_custom_analysis_rectangle_rebuilds_the_nikon_analyzer(monkeypatch):
    capture = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
    session = NikonEditSession(capture)
    settings = EditSettings.from_mapping({
        "analysis_rect": [0.2, 0.25, 0.8, 0.75],
        "cms": False,
    })
    observed = []
    original = edit_module.builder.analyze_prescan

    def analyze(*args, **kwargs):
        observed.append(kwargs["rect"])
        return original(*args, **kwargs)

    monkeypatch.setattr(edit_module.builder, "analyze_prescan", analyze)
    session._build(settings)

    assert observed == [session.analysis_rectangle(settings)]


def test_reduced_source_keeps_the_same_pixels_for_thumbnail_work():
    capture = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
    full = NikonEditSession(capture)
    reduced = NikonEditSession(capture, source=full.sources["thumbnail"])
    settings = EditSettings.from_mapping({"cms": False})

    expected, _metadata = full.render(settings, "thumbnail")
    actual, _metadata = reduced.render(settings, "thumbnail")

    assert np.array_equal(actual, expected)


def test_straight_precalibration_point_does_not_change_rendered_pixels():
    capture = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
    session = NikonEditSession(capture)
    unchanged = EditSettings.from_mapping({"cms": False})
    with_point = EditSettings.from_mapping({
        "cms": False,
        "curves": {"red": [[0, 0], [0.5, 0.5], [1, 1]]},
    })

    expected, _metadata = session.render(unchanged, "thumbnail")
    actual, _metadata = session.render(with_point, "thumbnail")

    assert np.array_equal(actual, expected)


def test_prepared_sources_delay_the_full_scan_read():
    capture = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
    full = NikonEditSession(capture)
    expected, _metadata = full.render(EditSettings.from_mapping({"cms": False}), "editor")
    prepared = NikonEditSession(
        capture,
        preview_sources=full.sources,
        density_bounds=full.absolute_density_bounds(),
        verify=False,
    )

    assert prepared._full_source is None
    actual, _metadata = prepared.render(EditSettings.from_mapping({"cms": False}), "editor")
    assert prepared._full_source is None
    assert np.array_equal(actual, expected)
    mapped = prepared.full_source
    assert mapped.shape == full.full_source.shape
    owners = []
    owner = mapped
    while owner is not None and all(owner is not seen for seen in owners):
        owners.append(owner)
        owner = getattr(owner, "base", None)
    assert any(isinstance(item, np.memmap) for item in owners)


def test_highlight_recovery_is_optional_and_maps_the_extended_range_to_white():
    capture = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
    session = NikonEditSession(capture)
    crop = (0.024386, 0.025848, 0.996541, 0.975418)
    exact, _ = session.render(
        EditSettings.from_mapping({"cms": False}),
        "thumbnail",
        recovery_bounds=crop,
    )
    recovered, _ = session.render(
        EditSettings.from_mapping({"cms": False, "highlight_recovery": True}),
        "thumbnail",
        recovery_bounds=crop,
    )

    assert recovered.max() == 255
    assert not np.array_equal(recovered, exact)

    explicit_off, _ = session.render(
        EditSettings.from_mapping({"cms": False, "highlight_recovery": False}),
        "thumbnail",
    )
    assert np.array_equal(explicit_off, exact)

    full_exact, _ = session.render_full_base(
        EditSettings.from_mapping({"cms": False, "highlight_recovery": False})
    )
    full_recovered, metadata = session.render_full_base(
        EditSettings.from_mapping({"cms": False, "highlight_recovery": True}),
        recovery_bounds=crop,
    )
    assert metadata["highlight_recovery"] is True
    assert metadata["highlight_headroom"] > 1.0
    assert metadata["timings_ms"]["source"] >= 0
    assert metadata["timings_ms"]["inversion"] >= 0
    assert not np.array_equal(full_recovered, full_exact)
    assert np.count_nonzero(full_recovered == FS16) < np.count_nonzero(full_exact == FS16)
    session.render_preview_base(
        EditSettings.from_mapping({"cms": False, "highlight_recovery": True}),
        recovery_bounds=crop,
    )
    assert len(session.highlight_recovery_cache.values) == 1


def test_parallel_full_cms_keeps_the_known_pixel_result():
    capture = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
    session = NikonEditSession(capture)
    image, metadata = session.render_full_base(
        EditSettings.from_mapping({"cms": True}),
        tile_rows=256,
    )

    assert metadata["cms_workers"] >= 1
    assert hashlib.sha256(image.tobytes()).hexdigest() == (
        BASELINE_OUTPUTS["pixels"]["ls50_cms_on_full_u16"]
    )


def test_highlight_white_point_ignores_isolated_dust_and_caps_recovery():
    # Normalized linear pre-output values (1.0 == Nikon clip point).
    values = np.full(1_000_000, 1.05, dtype=np.float64)
    values[:10] = 4.0

    assert _robust_highlight_headroom(values) == pytest.approx(1.05)
    assert _robust_highlight_headroom(np.full(1000, 2.0)) == pytest.approx(2.0)
    assert _robust_highlight_headroom(np.full(1000, 40.0)) == 16.0

    # Isolated single-pixel dust in 4x4 averaging adds at most (4.0-1.05)/16 = 0.184
    # to a tiny minority of blocks; 99.95th percentile stays near 1.05.
    dusty = np.full((800, 800), 1.05, dtype=np.float64)
    dusty[0, 0] = 4.0
    dusty[100, 100] = 4.0
    assert _robust_highlight_headroom(dusty) == pytest.approx(1.05)


def test_highlight_recovery_changes_the_cms_preview_inside_the_real_crop():
    capture = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
    session = NikonEditSession(capture)
    crop = (0.024386, 0.025848, 0.996541, 0.975418)

    exact, _ = session.render(
        EditSettings.from_mapping({"cms": True}), "thumbnail", recovery_bounds=crop
    )
    recovered, _ = session.render(
        EditSettings.from_mapping({"cms": True, "highlight_recovery": True}),
        "thumbnail",
        recovery_bounds=crop,
    )

    assert not np.array_equal(recovered, exact)


def test_inversion_balance_reads_the_editor_scale_as_builder_shifts():
    """Positive red or blue means more red or blue; the builder lowers its red
    curve by its red shift, so red changes sign (user request, 2026-11-02)."""
    assert EditSettings.from_mapping({}).inversion_balance is None
    assert EditSettings.from_mapping(
        {"inversion_balance": {"nikon": True, "red": 0.3, "blue": 0.1}}
    ).inversion_balance is None
    settings = EditSettings.from_mapping(
        {"inversion_balance": {"nikon": False, "red": 0.2, "blue": -0.05}}
    )
    assert settings.inversion_balance == (-0.2, -0.05)
    with pytest.raises(ValueError, match="red balance shift"):
        EditSettings.from_mapping({"inversion_balance": {"nikon": False, "red": 1.5}})
    with pytest.raises(ValueError, match="must be an object"):
        EditSettings.from_mapping({"inversion_balance": [0.1, 0.2]})


def test_preview_sizes_not_asked_for_are_built_when_first_read():
    """Roll analysis opens frames with no preview built (2026-11-03). A size
    built on first read is the same as one built at open, and ``in`` still
    answers for it."""
    capture = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
    eager = NikonEditSession(capture)
    lazy = NikonEditSession(capture, preview_qualities=())
    assert lazy._full_source is None and dict.__len__(lazy.sources) == 0
    assert all(quality in lazy.sources for quality in ("thumbnail", "editor"))
    assert "full" not in lazy.sources
    assert lazy.full_source_shape == eager.full_source_shape
    for quality in ("thumbnail", "editor"):
        assert np.array_equal(lazy.sources[quality], eager.sources[quality])
    settings = EditSettings.from_mapping({"cms": False})
    assert np.array_equal(lazy.render(settings, "thumbnail")[0], eager.render(settings, "thumbnail")[0])
    partial = NikonEditSession(capture, preview_qualities=("thumbnail",))
    assert dict.__contains__(partial.sources, "thumbnail") and not dict.__contains__(partial.sources, "editor")


def test_highlight_headroom_reads_only_its_samples_and_matches_the_full_scan():
    """Windows trace, 2026-11-18: each LS-8000 thumbnail read the whole scan
    for the highlight headroom. The sampled read gives the same headroom."""
    root = Path(__file__).resolve().parents[2]
    captures = [
        root / "images/verification/ls8000/Packed Nikon Captures/LS-8000 Frame 2 - packed.tiff",
        root / "images/verification/ls50/complete-20260902",
    ]
    captures = [path for path in captures if path.exists()]
    if not captures:
        pytest.skip("no verification captures")
    crop = (0.024386, 0.025848, 0.996541, 0.975418)
    settings = EditSettings.from_mapping({"cms": False, "highlight_recovery": True})
    for capture in captures:
        probe = NikonEditSession(capture, verify=False)
        # The server opens a frame with its prepared previews from disk
        previews = {name: probe.sources[name] for name in ("thumbnail", "editor")}
        sampled = NikonEditSession(capture, verify=False, preview_sources=previews)
        sampled.render(settings, "thumbnail", recovery_bounds=crop)
        assert sampled._full_source is None
        full = NikonEditSession(capture, verify=False)
        full.full_source
        full.render(settings, "thumbnail", recovery_bounds=crop)
        assert list(sampled.highlight_recovery_cache.values.values()) == list(
            full.highlight_recovery_cache.values.values()
        )
        # The grid is read once and reused: a saved grid gives the same
        # headroom with no read of the scan at all (2026-11-18)
        grid = sampled.headroom_grid()
        assert grid is sampled.headroom_grid()
        saved = NikonEditSession(capture, verify=False, preview_sources=previews, headroom_source=grid)
        saved._read_full_pixels = lambda: (_ for _ in ()).throw(AssertionError("read the scan"))
        saved.render(settings, "thumbnail", recovery_bounds=crop)
        assert list(saved.highlight_recovery_cache.values.values()) == list(
            full.highlight_recovery_cache.values.values()
        )
        # Another crop takes its part of the same grid
        other = (0.2, 0.1, 0.7, 0.9)
        sampled.render(settings, "thumbnail", recovery_bounds=other)
        full.render(settings, "thumbnail", recovery_bounds=other)
        assert sorted(sampled.highlight_recovery_cache.values.values()) == sorted(
            full.highlight_recovery_cache.values.values()
        )
