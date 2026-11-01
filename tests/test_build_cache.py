import numpy as np

from nkcolor.nikon.build_cache import NikonBuildCache, precalibration_key


def test_precalibration_key_ignores_output_edits():
    curves = (((0.0, 0.0), (1.0, 1.0)),) * 3
    matrix = np.eye(3, dtype=np.float32)
    first = precalibration_key(curves, matrix, None)
    second = precalibration_key(curves, matrix.copy(), None)

    assert first == second


def test_precalibration_key_changes_with_the_analysis_rectangle():
    curves = (((0.0, 0.0), (1.0, 1.0)),) * 3
    matrix = np.eye(3, dtype=np.float32)

    captured = precalibration_key(curves, matrix, None)
    custom = precalibration_key(curves, matrix, None, (0.1, 0.2, 0.8, 0.9))

    assert captured != custom


def test_precalibration_key_ignores_a_redundant_straight_control_point():
    identity = ((0.0, 0.0), (1.0, 1.0))
    with_point = ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0))
    matrix = np.eye(3, dtype=np.float32)

    before = precalibration_key((identity,) * 3, matrix, None)
    after = precalibration_key((with_point, identity, identity), matrix, None)

    assert after == before


def test_precalibration_key_keeps_a_point_that_bends_the_curve():
    identity = ((0.0, 0.0), (1.0, 1.0))
    bent = ((0.0, 0.0), (0.5, 0.51), (1.0, 1.0))
    matrix = np.eye(3, dtype=np.float32)

    before = precalibration_key((identity,) * 3, matrix, None)
    after = precalibration_key((bent, identity, identity), matrix, None)

    assert after != before


def test_precalibration_key_keeps_collinear_points_in_a_curve_that_later_bends():
    with_point = ((0.0, 0.0), (0.25, 0.25), (0.5, 0.5), (1.0, 0.8))
    without_point = ((0.0, 0.0), (0.5, 0.5), (1.0, 0.8))
    identity = ((0.0, 0.0), (1.0, 1.0))
    matrix = np.eye(3, dtype=np.float32)

    first = precalibration_key((with_point, identity, identity), matrix, None)
    second = precalibration_key((without_point, identity, identity), matrix, None)

    assert first != second


def test_build_cache_reuses_a_result_and_evicts_the_oldest():
    cache = NikonBuildCache(capacity=2)
    calls = []

    def build(value):
        calls.append(value)
        return object()

    first, cached = cache.get_or_build("first", lambda: build("first"))
    repeated, cached_again = cache.get_or_build("first", lambda: build("repeat"))
    cache.get_or_build("second", lambda: build("second"))
    cache.get_or_build("third", lambda: build("third"))
    replaced, replaced_cached = cache.get_or_build("first", lambda: build("replacement"))

    assert cached is False
    assert cached_again is True
    assert repeated is first
    assert replaced is not first
    assert replaced_cached is False
    assert calls == ["first", "second", "third", "replacement"]
