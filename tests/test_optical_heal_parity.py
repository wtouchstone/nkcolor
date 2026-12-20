"""Parity and regression tests for optical dust detection, refinement, and combination."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from nkcolor.capture import package_nkscan_frame
from nkcolor.nikon import optical_heal
from nkcolor.nikon.edit import EditSettings, NikonEditSession
from nkcolor.packed_tiff import pack_capture_tiff


def _make_textured_scan(h: int, w: int, *, seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 260.0, size=(h, w, 1))
    base = np.clip(42_000.0 + noise, 8_000.0, 58_000.0)
    return np.repeat(np.rint(base).astype(np.uint16), 3, axis=2)


def _write_nikon_packed_scan(
    tmp_path: Path,
    rgb: np.ndarray,
    *,
    exposures: str = "red:90000,green:140000,blue:190000",
    selected: str = "red:150000,green:140000,blue:120000",
) -> Path:
    staging = tmp_path / "staging"
    staging.mkdir(parents=True)
    steps = np.linspace(4000, 50000, 413, dtype=np.float64)
    meter = np.repeat(np.repeat(steps[None, :, None], 281, axis=0), 3, axis=2)
    meter = np.rint(meter * 16383 / 65535).astype(np.uint16)
    tifffile.imwrite(staging / "scan_1.tiff", np.ascontiguousarray(rgb, dtype=np.uint16), photometric="rgb")
    tifffile.imwrite(staging / "scan_1_meter_1.tiff", meter, photometric="rgb")
    (staging / "scan_1_meter.txt").write_text(
        "format=nkscan-meter-v2\n"
        "method=nikon-monochrome-negative\n"
        "startup=red:50000,green:50000,blue:50000\n"
        f"pass=1 dpi=285 rows=281 cols=413 bits=14 channels=[1, 2, 3] complete=true exposures={exposures}\n"
        f"selected={selected}\n"
    )
    (staging / "scan_1_scan_windows.bin").write_bytes(b"window")
    bundle = package_nkscan_frame(
        staging,
        tmp_path / "bundle",
        nkscan_version="0.21.1",
        scanner_model="LS-50 ED",
    )
    packed = tmp_path / "scan.packed.tiff"
    pack_capture_tiff(bundle.root, packed)
    return packed


def test_chronological_stroke_erase_and_polarity_ordering():
    h, w = 160, 160
    img = _make_textured_scan(h, w, seed=11)
    # Plant a light dust hair (dense on negative -> low code) and two dark pinholes (high code).
    img[48:52, 30:70, :] = 12_000
    img[46:54, 108:116, :] = 63_000
    img[98:104, 78:84, :] = 63_000
    detected = np.zeros((h, w), dtype=bool)
    detected[120:130, 35:45] = True

    strokes = [
        # L1 covers hair + overlapping right pinhole.
        {"points": [[40 / w, 50 / h], [60 / w, 50 / h]], "size": 0.08, "erase": False},
        # E1 erases right half of L1, covers dark pinhole at (112, 50), and nibbles auto-detect.
        {"points": [[56 / w, 50 / h]], "size": 0.08, "erase": True},
        {"points": [[112 / w, 50 / h]], "size": 0.10, "erase": True},
        {"points": [[40 / w, 125 / h]], "size": 0.05, "erase": True},
        # D1 painted AFTER E1 right at (112, 50) must NOT be erased by E1!
        {"points": [[112 / w, 50 / h]], "size": 0.08, "erase": False, "polarity": "dark"},
        # R1 (raw) painted AFTER E1 inside E1's erased box at (56, 50) must survive!
        {"points": [[56 / w, 50 / h]], "size": 0.025, "erase": False, "raw": True},
        # D2 -> E2 must keep D2 erased under E2, then L2 nearby still works.
        {"points": [[81 / w, 101 / h]], "size": 0.08, "erase": False, "polarity": "dark"},
        {"points": [[81 / w, 101 / h]], "size": 0.10, "erase": True},
    ]

    light_mask, dark_mask = optical_heal.combine_polarity_masks(img, detected, strokes)

    assert light_mask[48:52, 36:46].any(), "earlier un-erased portion of hair should remain"
    assert light_mask[50, 56], "raw stroke painted after erase must survive"
    assert not detected[125, 40] or not light_mask[125, 40], "erase must clip auto-detect"
    assert dark_mask[48:52, 110:114].any(), "dark stroke painted after earlier erase must survive"
    assert not dark_mask[99:103, 79:83].any(), "erase after dark stroke must erase dark spot"


def test_refine_roi_tiled_matches_full_image_at_coarse_stride():
    h, w = 280, 3200  # long_edge=3200 -> coarse_stride=2
    img = _make_textured_scan(h, w, seed=23)
    # Plant two wide dense fibers and one dark pinhole in distant ROIs.
    img[136:142, 380:440, :] = 14_000
    img[80:86, 2680:2740, :] = 14_000
    img[200:208, 2700:2708, :] = 63_000

    strokes = [
        {"points": [[410 / w, 139 / h]], "size": 0.015, "erase": False},
        {"points": [[2710 / w, 83 / h]], "size": 0.015, "erase": False},
        {"points": [[2704 / w, 204 / h]], "size": 0.015, "erase": False, "polarity": "dark"},
        {"points": [[2710 / w, 83 / h]], "size": 0.004, "erase": True},
        {"points": [[1500 / w, 140 / h]], "size": 0.005, "erase": False, "raw": True},
    ]
    detected = np.zeros((h, w), dtype=bool)
    detected[20:26, 20:26] = True

    full_light, full_dark = optical_heal.combine_polarity_masks(img, detected, strokes)

    pixels_read = 0

    def read_tile(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        nonlocal pixels_read
        pixels_read += (y1 - y0) * (x1 - x0)
        return np.ascontiguousarray(img[y0:y1, x0:x1])

    tiled_light, tiled_dark = optical_heal.combine_polarity_masks_tiled(
        (h, w), read_tile, detected, strokes
    )

    assert np.array_equal(tiled_light, full_light)
    assert np.array_equal(tiled_dark, full_dark)
    assert pixels_read < (h * w) * 0.25


def test_downsample_mask_preserves_one_pixel_hair():
    full = np.zeros((4000, 3000), dtype=bool)
    full[400:1200, 1500] = True
    small = optical_heal.downsample_mask(full, (600, 450))
    # Row range [400..1200) -> [60..180) at x = (1500*450)//3000 = 225.
    assert small[60:180, 225].all()


def test_detect_mask_finds_thin_hair_and_skips_tiny_speck():
    h, w = 320, 320
    img = _make_textured_scan(h, w, seed=31)
    for k in range(44):
        img[120 + k : 122 + k, 110 + k // 2, :] = 10_000
    # Isolated 1x1 impulse at stride=1 stays well below min_hair=24 / min_big=48.
    img[50, 50, :] = 12_000

    mask = optical_heal.detect_mask(img, model="heuristic")
    assert mask[118:170, 106:140].sum() >= 20
    assert mask[48:55, 48:55].sum() == 0

    # At typical scanner resolution (stride=2) with realistic grain, a tiny speck
    # stays skipped while an authentic thin hair is detected.
    rng = np.random.default_rng(33)
    wide = np.repeat(
        np.rint(np.clip(42_000.0 + rng.normal(0.0, 1_100.0, size=(240, 3200, 1)), 8_000.0, 58_000.0)).astype(np.uint16),
        3,
        axis=2,
    )
    for k in range(48):
        wide[100 + k : 102 + k, 1500 + k // 2, :] = 10_000
    wide[60:62, 600:602, :] = 35_000
    wide_mask = optical_heal.detect_mask(wide, model="heuristic")
    assert wide_mask[98:155, 1495:1530].sum() >= 20
    assert wide_mask[54:68, 594:608].sum() == 0


def test_nikon_session_full_optical_masks_after_release_with_skewed_exposures(tmp_path):
    h, w = 220, 260
    raw = _make_textured_scan(h, w, seed=41)
    # Plant a hair visible once exposure-scaled and in density.
    raw[105:111, 90:140, :] = 8_000
    raw[60:66, 180:186, :] = 63_000
    packed = _write_nikon_packed_scan(tmp_path, raw)

    session = NikonEditSession(packed, draft_size=64, display_size=96, editor_size=130)
    settings_auto = EditSettings.from_mapping(
        {
            "infrared_dust": "off",
            "optical_dust_detect": True,
            "dust_strokes": (
                {"points": ((115 / w, 108 / h),), "size": 0.12, "erase": False},
                {"points": ((183 / w, 63 / h),), "size": 0.08, "erase": False, "polarity": "dark"},
            ),
        }
    )

    ref_light, ref_dark = session.full_optical_polarity_masks(settings_auto)
    assert ref_light[104:112, 90:140].any()
    assert ref_dark[59:67, 179:187].any()

    session.release_full_source()
    assert session._full_source is None

    # Change stroke set slightly so cache misses and exercises tiled ROI reader.
    settings_edit2 = EditSettings.from_mapping(
        {
            "infrared_dust": "off",
            "optical_dust_detect": True,
            "dust_strokes": (
                {"points": ((116 / w, 108 / h),), "size": 0.12, "erase": False},
                {"points": ((183 / w, 63 / h),), "size": 0.08, "erase": False, "polarity": "dark"},
            ),
        }
    )
    rel_light, rel_dark = session.full_optical_polarity_masks(settings_edit2)
    assert session._full_source is None
    assert rel_light[104:112, 90:140].any()
    assert rel_dark[59:67, 179:187].any()

    # Check editor preview optical_polarity_masks uses full-res + sparse downsample.
    ed_light, ed_dark = session.optical_polarity_masks(session.sources["editor"], settings_edit2, "editor")
    assert np.array_equal(ed_light, optical_heal.downsample_mask(rel_light, session.sources["editor"].shape[:2]))
    assert np.array_equal(ed_dark, optical_heal.downsample_mask(rel_dark, session.sources["editor"].shape[:2]))

    # Verify full-res cache eviction across strokes so 60 MP sessions don't retain stale masks.
    full_polarity_keys = [k for k in session._optical_masks if k[0] == "polarity" and k[1] == "full"]
    assert len(full_polarity_keys) == 1

    # Verify erase safety in _optical_source does not corrupt healed pixels via stale incremental state.
    s_paint = EditSettings.from_mapping(
        {
            "infrared_dust": "off",
            "optical_dust_detect": False,
            "dust_strokes": (
                {"points": ((115 / w, 108 / h),), "size": 0.12, "erase": False},
            ),
        }
    )
    s_erase = EditSettings.from_mapping(
        {
            "infrared_dust": "off",
            "optical_dust_detect": False,
            "dust_strokes": (
                {"points": ((115 / w, 108 / h),), "size": 0.12, "erase": False},
                {"points": ((115 / w, 108 / h),), "size": 0.25, "erase": True},
            ),
        }
    )
    _ = session.source_for(s_paint, "editor")
    healed_after_erase = session.source_for(s_erase, "editor")
    assert np.array_equal(healed_after_erase, session.sources["editor"])


def test_editor_preview_heal_uses_full_res_skirt_not_overdilated_preview_mask(tmp_path):
    """Preview healing must stay inside the 2-px full-res skirt, not dilate 2 preview pixels."""
    h, w = 500, 500
    raw = _make_textured_scan(h, w, seed=55)
    # Sharp sky/treeline step edge at y = 250; plant small specks 8 full-res px below it.
    raw[:250, :, :] = 52_000
    raw[250:, :, :] = 18_000
    raw[258:262, 248:252, :] = 6_000
    packed = _write_nikon_packed_scan(tmp_path, raw)

    # 5x downsampled editor preview (100x100): old 2-preview-px dilation reached +10 full-res px
    # right across the y=250 sky edge.
    session = NikonEditSession(packed, draft_size=50, display_size=80, editor_size=100)
    session.release_full_source()

    settings = EditSettings.from_mapping(
        {
            "infrared_dust": "off",
            "optical_dust_detect": False,
            "dust_strokes": (
                {"points": ((250 / w, 260 / h),), "size": 0.025, "erase": False},
            ),
        }
    )
    orig_editor = session.sources["editor"].copy()
    healed_editor = session.source_for(settings, "editor")

    full_light, full_dark = session.full_optical_polarity_masks(settings)
    full_dilated = optical_heal.dilate_mask_cross(full_light | full_dark, iterations=2)
    allowed_editor = optical_heal.downsample_mask(full_dilated, orig_editor.shape[:2])

    changed = np.any(healed_editor != orig_editor, axis=2)
    assert changed.any(), "expected preview heal to repair the planted speck"
    assert not (changed & ~allowed_editor).any(), (
        "preview heal modified pixels outside the 2-px full-res healed skirt"
    )
    # Sky pixels above y=250 (preview rows < 50) must be completely untouched.
    assert np.array_equal(healed_editor[:50], orig_editor[:50])


def test_ml_optical_dust_detector_and_edit_settings_validation():
    h, w = 240, 240
    rgb = _make_textured_scan(h, w, seed=41)
    for k in range(70, 170):
        for d in (-1, 0, 1):
            rgb[k + d, k, :] = 12_000

    ml_mask = optical_heal.detect_mask(rgb, model="ml")
    assert ml_mask.shape == (h, w)
    assert ml_mask.dtype == bool
    assert ml_mask.any(), "expected ML detector to detect planted diagonal hair"
    assert not ml_mask[:20, :20].any(), "border must stay clean"

    assert optical_heal.DEFAULT_OPTICAL_DUST_MODEL == "ml"
    assert optical_heal.OPTICAL_DUST_ML_LABEL == f"ML v{optical_heal.OPTICAL_DUST_ML_VERSION}"
    s_default = EditSettings.from_mapping({})
    assert s_default.optical_dust_model == "ml"
    s_heur = EditSettings.from_mapping({"optical_dust_model": "heuristic"})
    assert s_heur.optical_dust_model == "heuristic"
    s_ml = EditSettings.from_mapping({"optical_dust_detect": True, "optical_dust_model": "ML"})
    assert s_ml.optical_dust_model == "ml"

    try:
        EditSettings.from_mapping({"optical_dust_model": "bogus"})
    except ValueError as exc:
        assert "optical dust model" in str(exc)
    else:
        raise AssertionError("expected ValueError for unsupported optical_dust_model")


def test_dilate_and_downsample_mask_exact_parity_and_cache_probe():
    # Empty mask fast path
    empty = np.zeros((100, 140), dtype=bool)
    assert not optical_heal.dilate_and_downsample_mask(empty, (30, 40), iterations=2).any()

    # Sparse mask including border corners
    sparse = np.zeros((123, 187), dtype=bool)
    sparse[0, 0] = True
    sparse[0, 186] = True
    sparse[122, 0] = True
    sparse[122, 186] = True
    sparse[40, 90:96] = True
    sparse[80:84, 150] = True
    for target in ((31, 47), (123, 187), (60, 80)):
        for iters in (0, 1, 2):
            expected = optical_heal.downsample_mask(
                optical_heal.dilate_mask_cross(sparse, iterations=iters), target
            )
            actual = optical_heal.dilate_and_downsample_mask(sparse, target, iterations=iters)
            assert np.array_equal(actual, expected), f"mismatch target={target} iters={iters}"

    # Dense mask triggers fallback path and still matches bit-for-bit
    rng = np.random.default_rng(7)
    dense = rng.random((60, 80)) > 0.5
    expected_dense = optical_heal.downsample_mask(
        optical_heal.dilate_mask_cross(dense, iterations=2), (20, 30)
    )
    actual_dense = optical_heal.dilate_and_downsample_mask(dense, (20, 30), iterations=2)
    assert np.array_equal(actual_dense, expected_dense)


def test_brush_refine_catches_thin_22deg_hair_and_wide_tendril():
    h, w = 220, 220
    rng = np.random.default_rng(91)
    noise = rng.normal(0.0, 900.0, size=(h, w, 1))
    base = np.clip(18_000.0 + noise, 6_000.0, 40_000.0)
    img = np.repeat(np.rint(base).astype(np.uint16), 3, axis=2)

    # Plant a 1-px thin hair at ~22 degrees (between the old 0 and 45 deg filters).
    for k in range(0, 70):
        x = 60 + k
        y = 50 + int(round(k * 0.404))
        img[y, x, :] = np.clip(img[y, x, :].astype(np.int32) - 4_500, 1_000, 65_000).astype(np.uint16)

    painted_hair = np.zeros((h, w), dtype=bool)
    for k in range(0, 70):
        x = 60 + k
        y = 50 + int(round(k * 0.404))
        painted_hair[max(0, y - 6) : min(h, y + 7), max(0, x - 6) : min(w, x + 7)] = True

    refined_hair = optical_heal.refine_painted_mask(img, painted_hair, sign=1.0, full_long_edge=8964)
    hit_count = sum(
        1 for k in range(5, 65) if refined_hair[50 + int(round(k * 0.404)), 60 + k]
    )
    assert hit_count >= 40, f"expected >= 40/60 hits on 22-deg thin hair, got {hit_count}"

    # Plant a wide fat dust body with a lower-contrast tendril inside a painted brush region.
    img[145:165, 90:120, :] = 6_000
    img[152:160, 120:145, :] = 12_500
    painted_fat = np.zeros((h, w), dtype=bool)
    painted_fat[138:172, 82:152] = True
    refined_fat = optical_heal.refine_painted_mask(img, painted_fat, sign=1.0, full_long_edge=8964)
    assert refined_fat[152:160, 125:142].sum() >= 90, "expected tendril on fat dust to be captured"


def test_film_dmax_rust_python_parity_and_super_dmax_detection():
    from nkcolor.native_core import python_reference_for_tests
    from nkcolor.nikon import roll_negative

    h, w = 140, 140
    rng = np.random.default_rng(77)
    raw = rng.integers(14_000, 48_000, size=(h, w, 3), dtype=np.uint16)
    # Dark border outside interior crop and tiny opaque dust specks.
    raw[:10, :, :] = 15
    raw[-10:, :, :] = 15
    raw[60:62, 60:62, :] = 20

    rust_dm = roll_negative.find_film_dmax_codes(raw)
    with python_reference_for_tests():
        py_dm = roll_negative.find_film_dmax_codes(raw)
    assert rust_dm.ok and py_dm.ok
    assert np.allclose(rust_dm.value, py_dm.value, atol=1e-12)

    # Roll Dmax aggregation takes the per-channel max across frames.
    exp1 = np.array([100_000.0, 100_000.0, 100_000.0])
    dm_vals, dm_cnt = roll_negative.roll_dmax(
        [(rust_dm, exp1), (roll_negative.FilmDmaxReading(rust_dm.value * 0.5, True, "ok"), exp1)]
    )
    assert np.all(dm_cnt == 2)
    expected_max = roll_negative.normalized_density(rust_dm.value * 0.5, exp1)
    assert np.allclose(dm_vals, expected_max, atol=1e-6)
    frame_dmax = roll_negative.frame_dmax_density(dm_vals, exp1)
    assert frame_dmax is not None and frame_dmax > 0.0

    # Opaque super-Dmax speck inside textured background is caught when dmax_ceiling is set.
    yy, xx = np.mgrid[:220, :220]
    wave = 0.5 * (np.sin(xx * 0.45) + np.cos(yy * 0.37))
    tex = np.rint(18_000.0 + wave * 6_500.0).astype(np.uint16)
    scene = np.repeat(tex[..., None], 3, axis=2)
    scene[108:112, 108:112, :] = 600
    mask_dmax = optical_heal.detect_mask(scene, model="heuristic", dmax_ceiling=0.90)
    assert mask_dmax[106:114, 106:114].sum() >= 4
    assert mask_dmax[20:60, 20:60].sum() == 0


def test_tiny_1px_speck_fine_pass_catches_in_flat_midgrey():
    h, w = 160, 160
    flat = np.full((h, w, 3), 12_000, dtype=np.uint16)
    flat[80, 80, :] = 3_000

    for model in ("heuristic", "ml"):
        mask = optical_heal.detect_mask(flat, model=model)
        assert mask[80, 80], f"{model} fine pass must catch 1-px speck at (80, 80)"
        assert int(mask.sum()) == 1, f"{model} fine pass should have zero FPs on flat background"

    # Bright background below bg_lo=0.30 (code 45000 -> dens ~0.163) must stay untouched.
    bright = np.full((h, w, 3), 45_000, dtype=np.uint16)
    bright[80, 80, :] = 12_000
    assert int(optical_heal.detect_mask(bright, model="heuristic").sum()) == 0


def test_optical_source_cache_invalidates_when_roll_dmax_changes(tmp_path):
    from nkcolor.nikon.edit import NikonEditSession

    h, w = 220, 220
    yy, xx = np.mgrid[:h, :w]
    wave = 0.5 * (np.sin(xx * 0.45) + np.cos(yy * 0.37))
    tex = np.rint(18_000.0 + wave * 6_500.0).astype(np.uint16)
    raw = np.repeat(tex[..., None], 3, axis=2)
    raw[108:112, 108:112, :] = 600
    packed = _write_nikon_packed_scan(tmp_path, raw)
    session = NikonEditSession(packed, draft_size=60, display_size=90, editor_size=120)
    settings = EditSettings.from_mapping(
        {"optical_dust_detect": True, "optical_dust_model": "heuristic", "cms": False}
    )

    healed_no_dmax = session._optical_source(session.full_source, settings, "full")
    keys_before = {k for k in session._optical_cleaned if k[0] == "healed"}
    assert len(keys_before) == 1
    assert None in next(iter(keys_before))

    scan_exp = np.array(
        [float(session.bundle.manifest["scan"]["exposures"][c]) for c in ("red", "green", "blue")]
    )
    session.set_roll_dmax(0.90 + np.log10(scan_exp))
    healed_with_dmax = session._optical_source(session.full_source, settings, "full")
    keys_after = {k for k in session._optical_cleaned if k[0] == "healed"}
    assert len(keys_after) == 1
    assert keys_after != keys_before
    expected_dmax_key = session._dmax_cache_key()
    assert expected_dmax_key is not None and expected_dmax_key in next(iter(keys_after))
    assert int(healed_with_dmax[108:112, 108:112].mean()) > int(raw[108:112, 108:112].mean()) + 5_000


