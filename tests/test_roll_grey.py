"""Roll grey-scale analysis (user request, 2026-10-29)."""

from __future__ import annotations

import numpy as np
import pytest

from nkcolor import roll_grey
from nkcolor.roll_grey import GreyScale, grey_scale, neutral_weights


def _red_axis(green):
    # A cross-processed red layer: shallow, and bending.
    return 0.7 * green + 0.08 * np.sin(3.0 * green)


def _blue_axis(green):
    return 1.2 * green - 0.1 * green ** 2


def _frame(rng, count=40000, foliage=0.45):
    green = rng.uniform(0.0, 1.2, count)
    red = _red_axis(green) + rng.normal(0, 0.03, count)
    blue = _blue_axis(green) + rng.normal(0, 0.03, count)
    # A large colored population that is not grey: it runs only in a
    # narrow band of densities, offset in red and blue.
    n = int(count * foliage)
    g2 = rng.uniform(0.3, 0.5, n)
    red2 = g2 + 0.25 + rng.normal(0, 0.02, n)
    blue2 = g2 - 0.2 + rng.normal(0, 0.02, n)
    rows = np.column_stack((np.r_[red, red2], np.r_[green, g2], np.r_[blue, blue2]))
    return rows


def test_the_grey_scale_follows_the_bending_grey_and_ignores_a_colored_band():
    rng = np.random.default_rng(7)
    result = grey_scale([_frame(rng) for _ in range(5)])
    green = np.asarray(result.green)
    inner = (green > 0.08) & (green < 1.1)

    assert np.max(np.abs(np.asarray(result.red)[inner] - _red_axis(green[inner]))) < 0.03
    assert np.max(np.abs(np.asarray(result.blue)[inner] - _blue_axis(green[inner]))) < 0.03


def test_adjustments_and_straight_lines_report_what_each_channel_needs():
    scale = GreyScale(
        green=(0.0, 0.5, 1.0), red=(0.0, 0.4, 0.8), blue=(0.0, 0.6, 1.1),
        share=(1.0, 1.0, 1.0), frame_count=1, base=(0, 0, 0), base_frames=(1, 1, 1),
    )
    assert scale.adjustments()["red"] == pytest.approx((0.0, 0.1, 0.2))
    assert scale.adjustments()["green"] == (0.0, 0.0, 0.0)
    assert scale.adjustments()["blue"] == pytest.approx((0.0, -0.1, -0.1))
    slope, offset, bend = scale.straight_lines()["red"]
    assert (slope, offset, bend) == pytest.approx((0.8, 0.0, 0.0), abs=1e-9)
    assert scale.to_mapping()["lines"]["blue"][2] > 0.01


def test_a_roll_without_pixels_is_refused():
    with pytest.raises(ValueError):
        grey_scale([np.zeros((0, 3))])


def test_the_curves_move_a_grey_onto_green_in_the_shared_density_domain():
    """2026-10-29: the points go into the pre-calibration curves, in their
    density domain between the global dmin and dmax."""
    from nkcolor.roll_grey import neutralizing_curves

    green = np.linspace(0.05, 1.2, 24)
    scale = GreyScale(
        green=tuple(green), red=tuple(_red_axis(green)), blue=tuple(_blue_axis(green)),
        share=tuple(np.ones(24) / 24), frame_count=1, base=(0, 0, 0), base_frames=(0, 0, 0),
    )
    low, high = np.full(3, -0.2), np.full(3, 3.0)
    curves = neutralizing_curves(scale, low, high)
    norm = lambda d: (d - low[0]) / (high[0] - low[0])

    assert curves["green"] == [[0.0, 0.0], [1.0, 1.0]]
    for name, axis in (("red", _red_axis), ("blue", _blue_axis)):
        points = np.asarray(curves[name])
        assert points[0, 0] == 0.0 and points[-1, 0] == 1.0
        assert np.all(np.diff(points[:, 0]) > 0) and np.all(np.diff(points[:, 1]) >= 0)
        assert np.all((points >= 0) & (points <= 1))
        g = np.linspace(0.2, 1.1, 10)
        moved = np.interp(norm(axis(g)), points[:, 0], points[:, 1])
        assert np.max(np.abs(moved - norm(g))) < 0.01


def test_weights_follow_the_grey_when_a_warm_population_runs_through_every_density():
    """2026-10-29, Amsterdam roll: warm interiors outnumber the greys at every
    density, so the unweighted path followed them. Weights from the render
    keep the path on the greys."""
    rng = np.random.default_rng(3)
    frames, weights = [], []
    for _ in range(4):
        green = rng.uniform(0.0, 1.2, 20000)
        grey = np.column_stack((_red_axis(green), green, _blue_axis(green)))
        warm_green = rng.uniform(0.0, 1.2, 60000)
        warm = np.column_stack((_red_axis(warm_green) - 0.2, warm_green, _blue_axis(warm_green) + 0.15))
        rows = np.vstack((grey, warm)) + rng.normal(0, 0.02, (80000, 3))
        frames.append(rows)
        # The render calls the greys neutral and the warm pixels orange
        weights.append(np.r_[np.full(20000, 0.9), np.full(60000, 0.05)])

    unweighted = grey_scale(frames)
    weighted = grey_scale(frames, weights=weights)
    green = np.asarray(weighted.green)
    inner = (green > 0.08) & (green < 1.1)

    assert np.median(np.asarray(unweighted.red)[inner] - _red_axis(green[inner])) < -0.15
    assert np.max(np.abs(np.asarray(weighted.red)[inner] - _red_axis(green[inner]))) < 0.03
    assert np.max(np.abs(np.asarray(weighted.blue)[inner] - _blue_axis(green[inner]))) < 0.03
    with pytest.raises(ValueError):
        grey_scale(frames, weights=[w[:-1] for w in weights])


def test_neutral_weights_favour_grey_and_skip_clipped_or_dark_pixels():
    rows = np.array([
        [0.5, 0.5, 0.5],      # grey
        [0.55, 0.5, 0.46],    # warm
        [0.9, 0.5, 0.2],      # orange
        [0.99, 0.99, 0.99],   # clipped
        [0.01, 0.01, 0.01],   # too dark
    ])
    w = neutral_weights(rows)
    assert w[0] == pytest.approx(1.0)
    assert 0.2 < w[1] < 0.8
    assert w[2] < 0.01
    assert w[3] == 0.0 and w[4] == 0.0


def test_the_neutral_gate_keeps_the_pixels_nikons_analyzer_keeps():
    """User direction (2026-11-03): find neutrals the way Nikon Scan does.
    Each channel's gated codes give the same balanced limits as the
    transcribed analyzer (``LS5000.md3:0x100100d0``), on both scanner
    families."""
    from nkcolor.nikon import builder
    from nkcolor.roll_grey import nikon_neutral_mask

    rng = np.random.default_rng(7)
    image = rng.integers(200, 65000, (60, 80, 3)).astype(np.uint16)
    image[:20, :, 0] //= 9  # a strongly coloured band the gate rejects
    exposure = (1.4, 0.9, 0.7)
    for variant in (builder.SMALL_SCANNER_BUILDER, builder.LS8000_BUILDER):
        ranges = builder._analyze_prescan_python(image, exposure=exposure, variant=variant)
        rows = image.reshape(-1, 3)
        masks = nikon_neutral_mask(rows, exposure, variant=variant, per_channel=True)
        for channel in range(3):
            codes = rows[masks[:, channel], channel]
            population = rows.shape[0] if variant.balanced_threshold_uses_rectangle else codes.size
            low, high = builder._histogram_range(codes, int(population * builder.HISTOGRAM_FRACTION))
            assert (low, high) == (ranges.balanced_low[channel], ranges.balanced_high[channel])
        grey = nikon_neutral_mask(rows, exposure, variant=variant)
        assert np.array_equal(grey, masks.all(axis=1))
        assert 0 < grey.sum() < rows.shape[0]


def test_the_curves_can_aim_a_grey_at_another_target():
    """2026-11-07: the web UI aims a grey at Nikon's grey line, where red rises
    less and blue more than green."""
    from nkcolor.roll_grey import neutralizing_curves

    green = np.linspace(0.05, 1.2, 24)
    scale = GreyScale(
        green=tuple(green), red=tuple(_red_axis(green)), blue=tuple(_blue_axis(green)),
        share=tuple(np.ones(24) / 24), frame_count=1, base=(0, 0, 0), base_frames=(0, 0, 0),
    )
    low, high = np.full(3, -0.2), np.full(3, 3.0)
    curves = neutralizing_curves(scale, low, high, target=lambda g: np.stack((0.8 * g, g, 1.1 * g)))
    norm = lambda d: (d - low[0]) / (high[0] - low[0])
    g = np.linspace(0.2, 1.1, 10)
    for name, axis, factor in (("red", _red_axis, 0.8), ("blue", _blue_axis, 1.1)):
        points = np.asarray(curves[name])
        moved = np.interp(norm(axis(g)), points[:, 0], points[:, 1])
        assert np.max(np.abs(moved - norm(factor * g))) < 0.01


def test_the_curves_keep_film_base_in_place():
    """User report 2026-11-07: purple-blue shadows. The curves moved film base
    (red +0.028, blue -0.039 on the Berlin 500T roll); film base is every
    frame's black point, so it must stay put in every channel."""
    from nkcolor.roll_grey import neutralizing_curves

    green = np.linspace(0.035, 1.2, 24)
    scale = GreyScale(
        green=tuple(green), red=tuple(green - 0.03), blue=tuple(green + 0.1 + 0.2 * green),
        share=tuple(np.ones(24) / 24), frame_count=1, base=(0, 0, 0), base_frames=(0, 0, 0),
    )
    low, high = np.full(3, -0.0866), np.full(3, 2.316)
    curves = neutralizing_curves(scale, low, high)
    base = 0.0866 / (2.316 + 0.0866)
    for name in ("red", "green", "blue"):
        points = np.asarray(curves[name])
        assert np.interp(base, points[:, 0], points[:, 1]) == pytest.approx(base, abs=1e-5)
        assert np.interp(base / 2, points[:, 0], points[:, 1]) == pytest.approx(base / 2, abs=1e-5)


def test_the_grey_scale_is_one_smooth_curve_above_the_toe():
    """User direction, 2026-11-12: one coloured surface (blue sky) must not
    bend the grey scale. Above the knee each channel is one quadratic; the
    toe keeps its own shape."""
    green = np.linspace(0.03, 1.5, 30)
    share = np.full(30, 0.03)
    toe = np.where(green < 0.2, 0.08 * np.sin(green / 0.2 * np.pi), 0.0)
    red = green - 0.1 * green ** 2 + toe
    sky = np.where((green > 1.0) & (green < 1.3), 0.12, 0.0)
    blue = green - 0.02 * green + sky
    new_red, new_blue = roll_grey.smooth_above_toe(green, red, blue, share)
    new_red, new_blue = np.asarray(new_red), np.asarray(new_blue)
    above = green >= roll_grey.TOE_KNEE
    below = green < roll_grey.TOE_KNEE
    # A true quadratic offset stays; the toe below the knee stays exactly
    assert np.allclose(new_red[above], red[above], atol=1e-9)
    assert np.array_equal(new_red[below], red[below])
    # The sky bump shrinks to under half
    bump = (green > 1.0) & (green < 1.3)
    assert np.max(np.abs(new_blue[bump] - (green[bump] - 0.02 * green[bump]))) < 0.06
    # Too few points above the knee: as found
    few = green < 0.4
    kept = roll_grey.smooth_above_toe(green[few], red[few], blue[few], share[few])
    assert np.array_equal(np.asarray(kept[0]), red[few]) and np.array_equal(np.asarray(kept[1]), blue[few])
