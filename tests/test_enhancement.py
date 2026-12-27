"""Tests for the measured Digital ROC, GEM, and DEE boundary."""

from pathlib import Path

import numpy as np
import pytest

from nkcolor.nikon import (
    DeeSettings,
    EnhancementSettings,
    PROCESSOR_ORDER,
    apply_enhancement,
)
from nkcolor.nikon import gem, roc
from nkcolor.nikon.custom_recovery import robust_highlight_headroom as moved_headroom
from nkcolor.nikon.edit import _robust_highlight_headroom as alias_headroom
from nkcolor.nikon.enhancement_reference import (
    dh_stored,
    grain_stored,
    gt_curve,
    gt_stored,
    roc_stored,
    sb_curve,
    sb_stored,
    setter_curves,
)


def _image(rows=17, columns=13, seed=7):
    generator = np.random.default_rng(seed)
    return generator.integers(0, 65536, size=(rows, columns, 3), dtype=np.uint16)


@pytest.mark.parametrize("module, maximum", ((gem, 4), (roc, 10)))
def test_measured_user_control_ranges(module, maximum):
    assert module.validate(0) == 0
    assert module.validate(maximum) == maximum
    assert module.is_disabled(0)
    with pytest.raises(ValueError):
        module.validate(-1)
    with pytest.raises(ValueError):
        module.validate(maximum + 1)
    with pytest.raises(ValueError):
        module.validate(1.5)


def test_processor_order_matches_the_two_nikon_objects():
    assert PROCESSOR_ORDER == ("roc_gem", "dee")


def test_dee_is_one_enabled_processor_with_three_parameters():
    settings = DeeSettings.from_mapping(
        {"enabled": True, "shadow": 20, "highlight": 30, "threshold": 0}
    )
    assert settings.enabled
    assert settings.threshold == 0
    assert settings.cache_key() == (True, 20, 30, 0)


def test_enhancement_settings_use_processor_shape():
    settings = EnhancementSettings.from_mapping(
        {
            "gem": 1,
            "roc": 2,
            "dee": {"enabled": True, "shadow": 3, "highlight": 4, "threshold": 5},
        }
    )
    assert settings.to_mapping() == {
        "gem": 1,
        "roc": 2,
        "dee": {"enabled": True, "shadow": 3, "highlight": 4, "threshold": 5},
    }
    assert settings.requested_names() == ("Digital GEM", "Digital ROC", "Digital DEE")
    # Only DEE matches DRAGNKL1.dll, so only DEE changes pixels.
    assert settings.active_names() == ("Digital DEE",)


def test_old_five_control_shape_migrates_to_one_dee_processor():
    settings = EnhancementSettings.from_mapping(
        {"dee_shadows": 3, "dee_highlights": 4, "dee_threshold": 5}
    )
    assert settings.dee == DeeSettings(True, 3, 4, 5)


def test_disabled_boundary_is_identity_and_active_work_runs(monkeypatch):
    from nkcolor.nikon import enhancement

    image = _image()
    assert apply_enhancement(image, EnhancementSettings()) is image
    monkeypatch.setattr(enhancement, "VERIFIED_PROCESSORS", frozenset({"roc", "gem", "dee"}))
    restored = apply_enhancement(image, EnhancementSettings(roc=10))
    detailed = apply_enhancement(
        image,
        EnhancementSettings(dee=DeeSettings(enabled=True, shadow=50)),
    )
    assert restored.dtype == np.uint16
    assert detailed.dtype == np.uint16
    assert restored.shape == image.shape
    assert detailed.shape == image.shape
    assert not np.shares_memory(restored, image)
    assert not np.shares_memory(detailed, image)


def test_active_stages_preserve_input_and_change_pixels(monkeypatch):
    from nkcolor.nikon import enhancement

    monkeypatch.setattr(enhancement, "VERIFIED_PROCESSORS", frozenset({"roc", "gem", "dee"}))
    image = _image(rows=73, columns=91)
    original = image.copy()
    settings = EnhancementSettings(
        gem=2,
        roc=5,
        dee=DeeSettings(enabled=True, shadow=35, highlight=40, threshold=96),
    )
    result = apply_enhancement(image, settings, tile_rows=23)
    np.testing.assert_array_equal(image, original)
    assert np.count_nonzero(result != image) > image.size // 2


def test_gem_block_boundaries_are_byte_exact():
    image = _image(rows=73, columns=91)
    measured = gem.analyze(image)
    whole = gem.apply(image, 3, analysis=measured, tile_rows=1000)
    blocked = gem.apply(image, 3, analysis=measured, tile_rows=23)
    np.testing.assert_array_equal(blocked, whole)


def test_dee_reuses_one_analysis_for_different_controls():
    from nkcolor.nikon import dee

    image = _image(rows=73, columns=91)
    measured = dee.analyze(image)
    shadows = dee.apply(
        image,
        DeeSettings(enabled=True, shadow=50),
        analysis=measured,
        tile_rows=19,
    )
    highlights = dee.apply(
        image,
        DeeSettings(enabled=True, highlight=50),
        analysis=measured,
        tile_rows=31,
    )
    assert np.count_nonzero(shadows != image)
    assert np.count_nonzero(highlights != image)


def test_disabled_enhancement_keeps_existing_render_paths_identical():
    from nkcolor.nikon import EditSettings, NikonEditSession

    capture = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
    session = NikonEditSession(capture)
    plain = EditSettings.from_mapping({"cms": True})
    explicit = EditSettings.from_mapping(
        {"cms": True, "enhancement": EnhancementSettings().to_mapping()}
    )
    preview_plain, _ = session.render(plain, "thumbnail")
    preview_explicit, _ = session.render(explicit, "thumbnail")
    np.testing.assert_array_equal(preview_explicit, preview_plain)
    full_plain, _ = session.render_full_base(plain, tile_rows=256)
    session.release_full_source()
    full_explicit, _ = session.render_full_base(explicit, tile_rows=256)
    np.testing.assert_array_equal(full_explicit, full_plain)


def test_custom_highlight_recovery_kept_its_pixels():
    values = np.linspace(0.0, 2.0, 2000)
    assert alias_headroom(values) == moved_headroom(values)
    assert moved_headroom(np.full(1000, 2.0)) == pytest.approx(2.0)
    assert moved_headroom(np.full(1000, 32.0)) == 16.0


def test_measured_setter_curves_match_the_emulated_binary():
    curves = setter_curves()
    assert curves["provenance"]["method"].startswith("unicorn")
    assert len(curves["sb_0_255"]) == 256
    assert len(curves["gt_0_255"]) == 256
    table = sb_curve()
    assert table[0] == 0.0
    assert table[208] == pytest.approx(0.891549, abs=1e-6)
    assert table[217] == pytest.approx(0.904157, abs=1e-6)
    assert table[238] == 1.0
    assert gt_curve()[255] == 1.0
    assert gt_stored(1) == pytest.approx(1 / 255)
    assert sb_stored(217) == pytest.approx(0.904157, abs=1e-6)
    assert roc_stored(7) == 7
    assert isinstance(dh_stored(1, 0), tuple)
    assert isinstance(grain_stored(1, 0), tuple)
