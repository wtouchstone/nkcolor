"""The LS-5000 black rules on an LS-8000 frame (``nkcolor.nikon.ls5000_black``)."""

from pathlib import Path

import numpy as np
import pytest

from nkcolor.nikon import builder, ls5000_black
from nkcolor.nikon.assets import DEFAULT_ASSET_CACHE
from nkcolor.nikon.edit import EditSettings, NikonEditSession
from nkcolor.nikon.profiles import FS16, LS8000_PIPELINE, SMALL_SCANNER_PIPELINE

ROOT = Path(__file__).resolve().parents[2]
LS8000_CAPTURE = ROOT / "images/verification/ls8000/Packed Nikon Captures/LS-8000 Frame 2 - packed.tiff"
LS50_CAPTURE = ROOT / "images/verification/ls50/complete-20260902"


def test_toe_clip_turns_the_ls8000_table_into_the_ls5000_table_word_for_word():
    ls8000 = DEFAULT_ASSET_CACHE.get(LS8000_PIPELINE).fixed
    ls5000 = DEFAULT_ASSET_CACHE.get(SMALL_SCANNER_PIPELINE).fixed

    clipped = ls5000_black.toe_clip(ls8000)

    assert clipped.dtype == np.uint16
    assert np.array_equal(clipped, ls5000)
    # The LS-8000 table holds 642 at black (entry 825), and keeps it; the
    # clipped table holds 0 there.
    assert int(ls8000[825]) == 642 and int(clipped[825]) == 0


def test_settings_read_the_ls5000_black_setting():
    read = lambda value: EditSettings.from_mapping({"ls5000_black": value}).ls5000_black
    assert EditSettings.from_mapping({}).ls5000_black == ls5000_black.OFF
    assert read(None) == ls5000_black.OFF
    assert read({"clip": False, "channel_mix": True}) == ls5000_black.OFF
    assert read({"clip": True}) == ls5000_black.CLIP
    assert read({"clip": True, "channel_mix": False}) == ls5000_black.CLIP
    assert read({"clip": True, "channel_mix": True}) == ls5000_black.CLIP_AND_MIX
    with pytest.raises(ValueError):
        read("darker")
    with pytest.raises(ValueError):
        read([True])


def test_the_setting_applies_only_to_the_ls8000():
    assert ls5000_black.applies(LS8000_PIPELINE)
    assert not ls5000_black.applies(SMALL_SCANNER_PIPELINE)
    assert ls5000_black.active_mode(SMALL_SCANNER_PIPELINE, ls5000_black.CLIP) == ls5000_black.OFF
    assert ls5000_black.active_mode(LS8000_PIPELINE, ls5000_black.CLIP) == ls5000_black.CLIP


def test_the_mix_rule_changes_only_the_channel_mix_flag():
    variant = ls5000_black.LS5000_MIX_VARIANT
    nikon = builder.LS8000_BUILDER
    assert variant.mix_uses_high_difference is False
    for name in (
        "ratio_low", "ratio_high", "require_both_ratios",
        "balanced_threshold_uses_rectangle", "range_power_base", "range_power_offset",
        "align_high_density_to_bottom", "native_id",
    ):
        assert getattr(variant, name) == getattr(nikon, name)
    profile = ls5000_black.frame_context(_ls8000_session().frame_context, ls5000_black.CLIP_AND_MIX).profile
    startup = np.array([2.0, 3.0, 4.0])
    meter = np.array([4.0, 6.0, 8.0])
    # The LS-8000 meter exposure rule stays (it picks by the variant's identity)
    assert np.array_equal(profile.analyzer_exposure(startup, meter), startup / meter)


_SESSIONS = {}


def _ls8000_session():
    if not LS8000_CAPTURE.is_file():
        pytest.skip("the LS-8000 verification capture is not in this checkout")
    if "ls8000" not in _SESSIONS:
        _SESSIONS["ls8000"] = NikonEditSession(LS8000_CAPTURE, preview_qualities=("thumbnail",))
    return _SESSIONS["ls8000"]


def _same_parameters(first, second):
    return (
        first.final_exposures == second.final_exposures
        and np.array_equal(first.control_x, second.control_x)
        and np.array_equal(first.control_y, second.control_y)
        and np.array_equal(first.curve_scalars(), second.curve_scalars())
    )


def _rendered(session, fixed, preoutput):
    tables = builder.finish_builder_tables(preoutput, fixed, session.native_bits, session.native_bits)
    device16 = np.rint(tables.astype(np.float32) * (FS16 / session.native_max)).astype(np.uint16)
    return session.gamma[device16]


def test_off_is_nikon_exactly_on_the_ls8000():
    session = _ls8000_session()
    assert session.ls5000_black_applies
    nikon = session.precalibration_model(EditSettings.from_mapping({"cms": False}))
    off = session.precalibration_model(EditSettings.from_mapping(
        {"cms": False, "ls5000_black": {"clip": False, "channel_mix": True}}
    ))
    # Same builder, same cached model: the capture check of Nikon's tables ran
    assert off is nikon
    expected, _ = session.render(EditSettings.from_mapping({"cms": False}), "thumbnail")
    actual, _ = session.render(EditSettings.from_mapping({"cms": False, "ls5000_black": None}), "thumbnail")
    assert np.array_equal(actual, expected)


def test_clip_replaces_only_the_fixed_output_table():
    session = _ls8000_session()
    nikon = session.precalibration_model(EditSettings.from_mapping({"cms": False}))
    clip = session.precalibration_model(EditSettings.from_mapping(
        {"cms": False, "ls5000_black": {"clip": True}}
    ))
    assert _same_parameters(clip.parameters, nikon.parameters)
    assert np.array_equal(clip.preoutput, nikon.preoutput)
    assert np.array_equal(clip.selected_exposures, nikon.selected_exposures)
    clipped_fixed = ls5000_black.toe_clip(session.fixed)
    assert np.array_equal(clip.rendered_tables, _rendered(session, clipped_fixed, nikon.preoutput))
    assert not np.array_equal(clip.rendered_tables, nikon.rendered_tables)
    # Nikon's LS-8000 output never goes below about 31/255; the clip lowers
    # every channel's floor well under it.
    assert int(nikon.rendered_tables.min()) / 257 >= 30
    assert np.all(clip.rendered_tables.min(axis=1) / 257 < 20)
    image, _ = session.render(EditSettings.from_mapping({"cms": False, "ls5000_black": {"clip": True}}), "thumbnail")
    assert image.shape == session.sources["thumbnail"].shape


def test_clip_and_mix_runs_the_ls5000_channel_mix_rule():
    session = _ls8000_session()
    context = session.frame_context
    assets = session.precalibration_builder.assets
    model = session.precalibration_model(EditSettings.from_mapping(
        {"cms": False, "ls5000_black": {"clip": True, "channel_mix": True}}
    ))
    ranges = builder.analyze_prescan(
        context.meter_pixels,
        exposure=context.profile.analyzer_exposure(context.startup_exposures, context.meter_exposures),
        densities=builder.DEFAULT_DENSITIES,
        rect=context.analysis_rectangle(None),
        variant=builder.LS8000_BUILDER,
    )
    expected = builder.derive_builder_parameters(
        assets.master, assets.templates, builder.DEFAULT_DENSITIES, ranges,
        context.startup_exposures, context.meter_exposures,
        balance=context.frame_balance, variant=ls5000_black.LS5000_MIX_VARIANT,
    )
    assert _same_parameters(model.parameters, expected)
    preoutput = builder.build_preoutput_tables(expected)
    assert np.array_equal(
        model.rendered_tables, _rendered(session, ls5000_black.toe_clip(session.fixed), preoutput)
    )


def test_the_setting_has_no_effect_on_another_scanner():
    session = NikonEditSession(LS50_CAPTURE, preview_qualities=("thumbnail",))
    assert not session.ls5000_black_applies
    nikon = session.precalibration_model(EditSettings.from_mapping({"cms": False}))
    on = session.precalibration_model(EditSettings.from_mapping(
        {"cms": False, "ls5000_black": {"clip": True, "channel_mix": True}}
    ))
    assert on is nikon
