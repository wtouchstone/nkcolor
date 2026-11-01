"""Tungsten frame detection (user direction, 2026-10-29)."""

from __future__ import annotations

import numpy as np

from nkcolor.roll_light import MIN_SPLIT, channel_shifts, detect


def _frame(rng, red_shift=0.0, blue_shift=0.0, count=20000):
    green = rng.uniform(0.0, 1.4, count)
    red = 0.7 * green + red_shift + rng.normal(0, 0.03, count)
    blue = green + blue_shift + rng.normal(0, 0.03, count)
    return np.column_stack((red, green, blue))


def test_tungsten_frames_have_more_red_and_less_blue():
    rng = np.random.default_rng(3)
    frames = [_frame(rng) for _ in range(5)] + [_frame(rng, 0.08, -0.15) for _ in range(4)]
    light = detect(frames)
    assert light.tungsten == (False,) * 5 + (True,) * 4
    shifts = channel_shifts(frames)
    assert shifts[5:, 0].min() > shifts[:5, 0].max() and shifts[5:, 1].max() < shifts[:5, 1].min()


def test_a_roll_with_one_light_has_no_tungsten_frames():
    """Two groups always exist along warmth. Their means must be far apart."""
    rng = np.random.default_rng(4)
    frames = [_frame(rng, *rng.normal(0, 0.02, 2)) for _ in range(8)]
    light = detect(frames)
    assert not any(light.tungsten)
    assert max(light.warmth) - min(light.warmth) < MIN_SPLIT


def test_a_single_frame_is_daylight():
    light = detect([_frame(np.random.default_rng(5))])
    assert light.tungsten == (False,)
