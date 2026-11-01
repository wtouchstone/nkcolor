import numpy as np

from nkcolor.density_bounds import measured_density_bounds, shared_relative_density_bounds


def test_density_bounds_ignore_isolated_dark_and_bright_pixels():
    source = np.full((100, 100, 3), 12000, dtype=np.uint16)
    source[0, 0] = 1
    source[0, 1] = 65535

    bounds = measured_density_bounds(source)
    expected = -np.log10(12000 / 65535)

    assert np.allclose(bounds[:, 0], expected)
    assert np.allclose(bounds[:, 1], expected + 1e-6, atol=1e-6)


def test_density_bounds_include_capture_exposure():
    source = np.full((100, 100, 3), 12000, dtype=np.uint16)
    base = measured_density_bounds(source)
    shifted = measured_density_bounds(source, exposures=[10, 100, 1000])

    assert np.allclose(shifted - base, [[1, 1], [2, 2], [3, 3]])


def test_shared_relative_bounds_remove_per_channel_scan_balance():
    ramp = np.linspace(2000, 30000, 10000, dtype=np.uint16).reshape(100, 100)
    source = np.stack((ramp, ramp // 2, ramp // 4), axis=-1)

    bounds, reference = shared_relative_density_bounds(source)

    assert np.allclose(bounds[0], bounds[1])
    assert np.allclose(bounds[1], bounds[2])
    assert np.allclose(
        reference - reference[0],
        [0.0, np.log10(2.0), np.log10(4.0)],
        atol=2e-3,
    )
