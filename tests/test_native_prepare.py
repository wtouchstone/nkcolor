"""Capture preparation and roll analysis steps run in Rust, bit for bit.

User direction, 2026-11-11: port the shipping work code to Rust "with VERY
robust tests to ensure parity". Port step 5 moves the density bounds, the
film base finder and the roll analysis pixel rows (Nikon's neutral gate
and the readable densities). Each test compares the native path with the
Python reference on the same input: random pictures over many seeds and
sizes, strided views as the callers pass them, extremes, and real LS-50 and
LS-8000 captures through the real call sites.

Run them under the workspace interpreter (NumPy 1.24) and the shipped build
interpreter (NumPy 2.2): the references must agree with Rust under both.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from nkcolor import density_bounds, native_core, native_prepare, roll_grey
from nkcolor.capture import CaptureBundle, to_nikon_exposures
from nkcolor.nikon import builder, roll_negative

REPO = Path(__file__).resolve().parents[2]
CAPTURES = REPO / "images/nikon-capture"
#: One frame from each kind of real capture: LS-50 full size and reduced,
#: LS-8000 645, a chart frame, C-41 and ECN-2 film.
REAL_FRAMES = [
    CAPTURES / "ls50/vision3 500t xa berlin roll (low res)/Olympus XA Vision3 500T Berlin (006).tiff",
    CAPTURES / "ls8000/500t canon beach ls800/ETRSi Vision3 500T Cannon Beach(000).tiff",
    CAPTURES / "ls50/ultramax olympic rebel",
    CAPTURES / "ls50/250d test charts xa",
    CAPTURES / "ls50/fuji 400 ecn2",
    CAPTURES / "ls50/vision3 250d london roll",
]


def _frame(entry: Path) -> Path:
    if entry.is_file():
        return entry
    frames = sorted(path for path in entry.glob("*.tif*") if path.is_file())
    if not frames:
        pytest.skip(f"{entry} has no captures")
    return frames[len(frames) // 2]


@pytest.fixture(scope="module")
def native():
    result = native_core.get_native_core(native_prepare.DENSITY_BOUNDS)
    if result is None:
        pytest.skip("the test run selects the Python references")
    return result


def reference(function, *args, **kwargs):
    with native_core.python_reference_for_tests():
        return function(*args, **kwargs)


def bits(array) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(array))
    return array.view({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[array.dtype.itemsize])


def assert_same(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(bits(actual), bits(expected))


def scan_pixels(path: Path) -> tuple:
    """The stored scan of a capture, mapped, and its manifest."""
    bundle = CaptureBundle.load(path, verify=False)
    scan = bundle.manifest["scan"]
    try:
        source = np.asarray(tifffile.memmap(bundle.path(scan["file"]), mode="r"))
    except (OSError, ValueError):
        source = np.asarray(tifffile.imread(bundle.path(scan["file"])))
    return source, bundle.manifest


def test_steps_are_registered_exact():
    steps = native_core.native_steps()
    for name in ("density_bounds", "display_negative", "film_base", "roll_pixels"):
        assert steps[name].exact is True


# ---------------------------------------------------------------------------
# Density bounds

SHAPES = [(1, 1), (1, 7), (2, 3), (7, 9), (31, 17), (64, 63), (129, 200), (300, 7)]


def random_picture(generator, shape, dtype, channels=3):
    top = np.iinfo(dtype).max
    kind = int(generator.integers(0, 4))
    if kind == 0:
        values = generator.integers(0, top + 1, shape + (channels,))
    elif kind == 1:
        # Narrow, film-like range with ties.
        centre = int(generator.integers(0, top))
        spread = max(1, top // 50)
        values = np.clip(generator.normal(centre, spread, shape + (channels,)), 0, top)
    elif kind == 2:
        # Clipped highlights and black pixels.
        values = generator.integers(0, top + 1, shape + (channels,))
        values[generator.random(shape) < 0.2] = top
        values[generator.random(shape) < 0.1] = 0
    else:
        values = np.full(shape + (channels,), int(generator.integers(0, top + 1)))
    return np.asarray(values, dtype=dtype)


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize("dtype", [np.uint16, np.uint8])
def test_density_bounds_match_reference(native, seed, dtype):
    generator = np.random.default_rng(seed)
    for shape in SHAPES:
        image = random_picture(generator, shape, dtype, channels=int(generator.choice([3, 4])))
        exposures = None if seed % 2 else generator.uniform(0.2, 12_000.0, 3)
        source_max = None if seed % 3 else float(generator.choice([255.0, 4095.0, 65535.0, 1e6]))
        expected = reference(
            density_bounds.measured_density_bounds, image, source_max=source_max, exposures=exposures
        )
        actual = density_bounds.measured_density_bounds(
            image, source_max=source_max, exposures=exposures
        )
        assert_same(actual, expected)
        ref = None if seed % 4 < 2 else generator.uniform(-1.0, 3.0, 3)
        expected = reference(
            density_bounds.shared_relative_density_bounds, image, source_max=source_max, reference=ref
        )
        actual = density_bounds.shared_relative_density_bounds(
            image, source_max=source_max, reference=ref
        )
        assert_same(actual[0], expected[0])
        assert_same(actual[1], expected[1])


@pytest.mark.parametrize("seed", range(6))
def test_density_bounds_of_strided_views(native, seed):
    """The callers pass crops (``crop_normalized``), subsampled scans and
    three-channel views of four-channel scans."""
    generator = np.random.default_rng(1000 + seed)
    image = random_picture(generator, (517, 389), np.uint16, channels=4)
    views = [
        image[..., :3],
        image[::3, ::5, :3],
        image[7:300, 11:200],
        density_bounds.crop_normalized(image, generator.uniform(0, 1, 4).tolist()),
        density_bounds.crop_normalized(image, (0.1, 0.2, 0.9, 0.95)),
        image[::-1, ::2],
        np.asfortranarray(image[..., :3]),
    ]
    for view in views:
        expected = reference(density_bounds.shared_relative_density_bounds, view)
        actual = density_bounds.shared_relative_density_bounds(view)
        assert_same(actual[0], expected[0])
        assert_same(actual[1], expected[1])


def test_density_bounds_extremes(native):
    for value in (0, 1, 2, 65534, 65535):
        image = np.full((5, 4, 3), value, dtype=np.uint16)
        assert_same(
            density_bounds.measured_density_bounds(image),
            reference(density_bounds.measured_density_bounds, image),
        )
    # One pixel per code: each percentile falls between two codes.
    image = np.arange(65536, dtype=np.uint16).reshape(256, 256, 1).repeat(3, axis=2)
    assert_same(
        density_bounds.measured_density_bounds(image, exposures=(1.0, 0.5, 70_000.0)),
        reference(density_bounds.measured_density_bounds, image, exposures=(1.0, 0.5, 70_000.0)),
    )


def test_density_bounds_keep_their_errors(native):
    with pytest.raises(ValueError):
        density_bounds.measured_density_bounds(np.zeros((4, 4), dtype=np.uint16))
    with pytest.raises(TypeError):
        density_bounds.measured_density_bounds(np.zeros((4, 4, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        density_bounds.measured_density_bounds(np.zeros((4, 4, 3), dtype=np.uint16), source_max=0.0)
    with pytest.raises(ValueError):
        density_bounds.shared_relative_density_bounds(
            np.zeros((4, 4, 3), dtype=np.uint16), reference=(0.0, np.nan, 0.0)
        )


@pytest.mark.parametrize("entry", REAL_FRAMES, ids=lambda path: path.stem[:24])
def test_density_bounds_on_real_frames(native, entry):
    """The editor's call sites (``absolute_density_bounds``,
    ``density_bounds_for_crop``) and the server's full-scan measure
    (``State._density_bounds``: every step-th pixel of the scan)."""
    from nkcolor.nikon.edit import NikonEditSession

    frame = _frame(entry)
    session = NikonEditSession(frame, verify=False)
    crop = (0.06, 0.04, 0.95, 0.97)
    actual = (session.absolute_density_bounds(), session.density_bounds_for_crop(crop))
    with native_core.python_reference_for_tests():
        expected_session = NikonEditSession(frame, verify=False)
        expected = (
            expected_session.absolute_density_bounds(),
            expected_session.density_bounds_for_crop(crop),
        )
    assert_same(actual[0], expected[0])
    assert_same(actual[1], expected[1])

    source, manifest = scan_pixels(frame)
    height, width = source.shape[:2]
    step = max(1, int(np.ceil(np.sqrt((height * width) / 1_000_000.0))))
    pixels = to_nikon_exposures(np.asarray(source[::step, ::step, :3]), manifest)
    full, ref = density_bounds.shared_relative_density_bounds(pixels, source_max=65535.0)
    expected_full, expected_ref = reference(
        density_bounds.shared_relative_density_bounds, pixels, source_max=65535.0
    )
    assert_same(full, expected_full)
    assert_same(ref, expected_ref)
    cropped = density_bounds.crop_normalized(pixels, crop)
    assert_same(
        density_bounds.shared_relative_density_bounds(cropped, source_max=65535.0, reference=ref)[0],
        reference(
            density_bounds.shared_relative_density_bounds, cropped, source_max=65535.0, reference=ref
        )[0],
    )


# ---------------------------------------------------------------------------
# Film base


def assert_same_reading(actual: roll_negative.FilmBaseReading, expected: roll_negative.FilmBaseReading):
    assert_same(actual.value, expected.value)
    assert_same(actual.clipped, expected.clipped)
    assert actual.ok == expected.ok
    assert actual.reason == expected.reason
    assert actual.structural_failure == expected.structural_failure


def film_strip(generator, shape):
    """A synthetic negative: a thin film base strip beside a denser picture,
    with holes at full scale and some railed pixels."""
    height, width = shape
    picture = generator.uniform(2_000, 30_000, (height, width, 3))
    base = generator.uniform(40_000, 52_000, 3)
    strip = max(1, width // int(generator.integers(5, 30)))
    picture[:, :strip] = base + generator.normal(0, float(generator.choice([10, 300, 4000])), (height, strip, 3))
    if generator.random() < 0.5:
        picture[: height // 4, -strip:] = 65535
    if generator.random() < 0.3:
        picture[:, :strip, int(generator.integers(0, 3))] = 65535
    if generator.random() < 0.3:
        picture[generator.random((height, width)) < 0.02] = 0
    return np.clip(np.rint(picture), 0, 65535).astype(np.uint16)


@pytest.mark.parametrize("seed", range(24))
def test_film_base_matches_reference(native, seed):
    generator = np.random.default_rng(2000 + seed)
    shapes = [(80, 120), (120, 80), (400, 403), (16, 400), (90, 70), (1700, 1201)]
    shape = shapes[seed % len(shapes)]
    source = film_strip(generator, shape)
    if seed % 5 == 0:
        source = np.concatenate([source, generator.integers(0, 65535, shape + (1,), dtype=np.uint16)], axis=2)
    expected = reference(roll_negative.find_film_base_codes, source)
    actual = roll_negative.find_film_base_codes(source)
    assert_same_reading(actual, expected)
    # The reference entry point on the same linear values agrees too.
    linear = source[..., :3].astype(np.float64) / 65535
    assert_same_reading(actual, roll_negative.find_film_base(linear))


def test_film_base_reaches_every_state(native):
    generator = np.random.default_rng(7)
    states = set()
    tiny = np.full((8, 8, 3), 30_000, dtype=np.uint16)
    few_blocks = np.full((16, 16, 3), 30_000, dtype=np.uint16)
    railed = film_strip(generator, (200, 200))
    railed[:, :60] = 65535
    uniform_wall = np.full((200, 200, 3), 40_000, dtype=np.uint16)
    uniform_wall[::2, ::2, 1] = 40_001
    # Two kinds of equally ranked blocks with different colours: the
    # selected population is not uniform.
    spread = np.full((200, 200, 3), 1000, dtype=np.uint16)
    spread[:20, :40] = (20_000, 40_000, 40_000)
    spread[20:40, :40] = (40_000, 20_000, 40_000)
    spread[199, 199] = 65535
    clean = np.clip(generator.uniform(2_000, 30_000, (240, 300, 3)), 0, 65535).astype(np.uint16)
    clean[:, :40] = np.rint(generator.normal(45_000, 10, (240, 40, 3))).astype(np.uint16)
    clean[239, 299] = 65535
    for source in (tiny, few_blocks, railed, uniform_wall, spread, clean):
        expected = reference(roll_negative.find_film_base_codes, source)
        actual = roll_negative.find_film_base_codes(source)
        assert_same_reading(actual, expected)
        states.add(actual.reason.split(":")[0].split(" (")[0])
    assert {"scan too small to block", "clipped", "ok", "population not uniform"} <= states


@pytest.mark.parametrize("entry", REAL_FRAMES, ids=lambda path: path.stem[:24])
def test_film_base_on_real_frames(native, entry):
    """Both call sites: the roll base measurement (every second pixel of the
    scan at Nikon's exposures) and the editor's own reading."""
    frame = _frame(entry)
    source, manifest = scan_pixels(frame)
    codes = to_nikon_exposures(source[::2, ::2, :3], manifest)
    actual = roll_negative.find_film_base_codes(codes)
    expected = roll_negative.find_film_base(np.asarray(codes, dtype=np.float64) / 65535.0)
    assert_same_reading(actual, expected)

    from nkcolor.nikon.edit import NikonEditSession

    session = NikonEditSession(frame, verify=False)
    editor = session.sources["editor"]
    assert_same_reading(
        roll_negative.find_film_base_codes(editor),
        roll_negative.find_film_base(editor.astype(np.float64) / 65535),
    )
    assert_same(session._film_base_density()[0], reference(session._film_base_density)[0])


# ---------------------------------------------------------------------------
# Roll analysis rows


def random_rows(generator, count):
    rows = generator.integers(0, 65536, (count, 3), dtype=np.uint16)
    # Codes on both sides of the readable limits (131.07 and 64224.3).
    edges = np.array([0, 1, 130, 131, 132, 133, 64223, 64224, 64225, 65534, 65535], dtype=np.uint16)
    rows[::7] = generator.choice(edges, (rows[::7].shape[0], 3))
    rows[::11, int(generator.integers(0, 3))] = 0
    return rows


@pytest.mark.parametrize("seed", range(12))
def test_readable_densities_match_reference(native, seed):
    generator = np.random.default_rng(3000 + seed)
    for count in (0, 1, 2, 17, 1000, 40_001):
        rows = random_rows(generator, count)
        subtract = generator.uniform(-0.5, 1.5, 3)
        exposures = None if seed % 2 else np.maximum(generator.uniform(0.0, 4000.0, 3), 1.0)
        keep, density = roll_grey.readable_densities(rows, subtract, exposures)
        expected_keep, expected_density = reference(roll_grey.readable_densities, rows, subtract, exposures)
        assert_same(keep, expected_keep)
        assert_same(density, expected_density)
        assert_same(roll_grey.readable_rows(rows), reference(roll_grey.readable_rows, rows))


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("variant", [builder.SMALL_SCANNER_BUILDER, builder.LS8000_BUILDER], ids=["ls50", "ls8000"])
def test_neutral_mask_matches_reference(native, seed, variant):
    generator = np.random.default_rng(4000 + seed)
    for count in (1, 3, 100, 5000, 60_000):
        rows = random_rows(generator, count)
        if seed % 3 == 0:
            # Mostly grey rows, so the 90 % reject rule is reached late or never.
            grey = generator.integers(1000, 60000, (count, 1))
            rows = np.clip(grey * generator.uniform(0.6, 1.6, (count, 3)), 0, 65535).astype(np.uint16)
        exposure = generator.uniform(0.0, 3.0, 3)
        densities = builder.DEFAULT_DENSITIES if seed % 2 else generator.uniform(0.0, 1.5, 3)
        for per_channel in (False, True):
            actual = roll_grey.nikon_neutral_mask(rows, exposure, variant, densities, per_channel)
            expected = reference(roll_grey.nikon_neutral_mask, rows, exposure, variant, densities, per_channel)
            assert_same(actual, expected)


@pytest.mark.parametrize("entry", REAL_FRAMES[:4], ids=lambda path: path.stem[:24])
def test_roll_rows_on_real_frames(native, entry):
    """The roll analysis sample of a real frame: every fourth picture pixel
    of the display source, with the frame's own gate exposure."""
    from nkcolor.nikon.edit import NikonEditSession
    from nkcolor.nikon.frame_context import NikonFrameContext

    frame = _frame(entry)
    session = NikonEditSession(frame, verify=False)
    rows = roll_negative.picture(np.asarray(session.sources["display"])[..., :3]).reshape(-1, 3)[::4]
    rows = rows.astype(np.uint16)
    context = session.frame_context
    reference_density = np.asarray(
        NikonFrameContext.from_capture(session.bundle).scan_density_reference(), dtype=np.float64
    )
    for exposures in (None, np.maximum(np.asarray(context.captured_exposures, dtype=np.float64), 1.0)):
        keep, density = roll_grey.readable_densities(rows, reference_density, exposures)
        expected = reference(roll_grey.readable_densities, rows, reference_density, exposures)
        assert_same(keep, expected[0])
        assert_same(density, expected[1])
    exposure = roll_grey.nikon_gate_exposure(
        context.captured_exposures, context.meter_exposures, context.startup_exposures, context.profile,
    )
    actual = roll_grey.nikon_neutral_mask(rows, exposure, variant=context.profile.variant)
    expected = reference(roll_grey.nikon_neutral_mask, rows, exposure, variant=context.profile.variant)
    assert_same(actual, expected)


# ---------------------------------------------------------------------------
# Test charts

from nkcolor import test_chart  # noqa: E402

#: Hand-marked chart corners of the XA 250D chart frames (the web UI's saved
#: marks, 2026-11).
XA_CHARTS = {
    "018": [[0.343595297029703, 0.1597191595262097], [0.4671256188118812, 0.16022056661626344],
            [0.46202563549894315, 0.4435641381048387], [0.3447025531204806, 0.4397038285450269]],
    "019": [[0.28291870619646237, 0.30246004494287637], [0.3932871078540438, 0.3033105993783602],
            [0.3964385290354878, 0.5510765814012096], [0.2830612415174102, 0.5520347677251344]],
    "020": [[0.2893195577783627, 0.2526001473270661], [0.41265600080516546, 0.2609983747252233],
            [0.4108705077187495, 0.5244200458350873], [0.29077021042689255, 0.5200177727889247]],
    "021": [[0.35645796881532293, 0.2778708315794397], [0.4685559667404735, 0.27826984238342456],
            [0.4668769258163913, 0.5285855432393246], [0.3528211758512302, 0.5275697465039053]],
    "022": [[0.37653484663146647, 0.2511195687760161], [0.4873457411393091, 0.2541260347972499],
            [0.4825737810259666, 0.5046814344511482], [0.37085707539135687, 0.5019848229736682]],
}
XA_FRAME = CAPTURES / "ls50/250d test charts xa/Olympus XA Vision3 250D Lake Valhalla ({}).tiff"
#: Pro Image 100 chart frames: corners around the classic chart's patch
#: centres (``film-test-charts/rolls/proimage-100-canon-a1-horseback``).
PROIMAGE_CHARTS = {
    "021": [[1152, 1520], [2204, 1556], [2160, 3304], [1104, 3312]],
    "023": [[1476, 1272], [2572, 1288], [2544, 3064], [1460, 3064]],
}
PROIMAGE_FRAME = CAPTURES / "ls50/proimage 100 canon a1 horseback/full/Canon A1 Primage Horseback ({}).tiff"


def synthetic_chart(generator, noise=60.0, shape=(400, 600)):
    """A 4 by 6 chart on a bright surround, as ``test_test_chart``."""
    height, width = shape
    image = np.full((height, width, 3), 60000.0)
    left, top, pitch = width * 0.15, height * 0.15, min(width, height) * 0.175
    left, top, pitch = int(left), int(top), int(pitch)
    green = np.linspace(0.55, 1.45, 6)
    greys = np.column_stack([0.82 * green - 0.08 * (green - 1.0) ** 2, green, 0.95 * green + 0.06])
    colours = generator.uniform(0.3, 1.5, (18, 3))
    colours[:, 0] += 0.4
    image[top - 10:top + 4 * pitch + 10, left - 10:left + 6 * pitch + 10] = 65535 * 10 ** -1.9
    for index, value in enumerate(list(greys) + list(colours)):
        row, column = (3, index) if index < 6 else divmod(index - 6, 6)
        y, x = top + row * pitch, left + column * pitch
        image[y + 6:y + pitch - 6, x + 6:x + pitch - 6] = 65535 * 10 ** -np.asarray(value)
    image += generator.normal(0, noise, image.shape)
    corners = [[(left - 10) / width, (top - 10) / height],
               [(left + 6 * pitch + 10) / width, (top - 10) / height],
               [(left + 6 * pitch + 10) / width, (top + 4 * pitch + 10) / height],
               [(left - 10) / width, (top + 4 * pitch + 10) / height]]
    return np.clip(np.round(image), 0, 65535).astype(np.uint16), corners


def tilted(corners, generator, amount=0.01):
    """The corners moved a little, in a random click order."""
    points = np.asarray(corners, dtype=np.float64) + generator.uniform(-amount, amount, (4, 2))
    return points[generator.permutation(4)].tolist()


def assert_same_patches(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert a["kind"] == b["kind"]
        assert a["pixels"] == b["pixels"]
        assert_same(np.asarray(a["rect"]), np.asarray(b["rect"]))
        assert_same(np.asarray(a["code"]), np.asarray(b["code"]))


@pytest.mark.parametrize("seed", range(12))
def test_chart_patches_match_reference(native, seed):
    generator = np.random.default_rng(5000 + seed)
    shape = [(400, 600), (480, 360), (733, 1021), (301, 455)][seed % 4]
    image, corners = synthetic_chart(generator, noise=float(generator.choice([10.0, 60.0, 400.0])), shape=shape)
    corners = tilted(corners, generator, 0.004 * (seed % 3))
    if seed % 5 == 0:
        image = np.concatenate([image, np.zeros(image.shape[:2] + (1,), np.uint16)], axis=2)
    actual = test_chart.find_patches(image, corners)
    expected = reference(test_chart.find_patches, image, corners)
    assert_same_patches(actual, expected)
    assert actual, "the synthetic chart has patches"
    for patch in actual[:: max(1, len(actual) // 6)]:
        code, pixels = test_chart.patch_colour(image, corners, patch["rect"])
        expected_code, expected_pixels = reference(test_chart.patch_colour, image, corners, patch["rect"])
        assert pixels == expected_pixels
        assert_same(code, expected_code)


def test_chart_patch_errors_match_reference(native):
    image, corners = synthetic_chart(np.random.default_rng(9))
    for rect in ((0.5, 0.5, 0.5001, 0.5001), (2.0, 2.0, 3.0, 3.0)):
        with pytest.raises(ValueError, match="too few pixels"):
            test_chart.patch_colour(image, corners, rect)
        with pytest.raises(ValueError, match="too few pixels"):
            reference(test_chart.patch_colour, image, corners, rect)
    # A frame of one colour: no peak survives in an empty chart.
    flat = np.full((300, 300, 3), 0, dtype=np.uint16)
    assert test_chart.find_patches(flat, corners) == reference(test_chart.find_patches, flat, corners) == []


@pytest.mark.parametrize("seed", range(16))
def test_chart_view_matches_reference(native, seed):
    """``warp_view``: 8-bit and 16-bit pictures, one to four channels, view
    sizes with an odd and an even pixel count, corners partly outside."""
    generator = np.random.default_rng(6000 + seed)
    height, width = int(generator.integers(5, 300)), int(generator.integers(5, 300))
    dtype = np.uint8 if seed % 2 else np.uint16
    channels = [None, 1, 3, 4][seed % 4]
    shape = (height, width) if channels is None else (height, width, channels)
    image = generator.integers(0, np.iinfo(dtype).max + 1, shape).astype(dtype)
    corners = [[0.2, 0.1], [0.85, 0.15], [0.9, 0.95], [0.1, 0.8]]
    if seed % 3 == 0:
        corners = [[-0.1, -0.05], [1.05, 0.0], [1.1, 1.2], [0.0, 1.0]]
    corners = tilted(corners, generator, 0.03)
    transform = test_chart.corner_map(corners)
    for size in [(int(generator.integers(1, 90)), int(generator.integers(1, 90))), (37, 21), (40, 30), (1, 1)]:
        actual = test_chart.warp_view(image, transform, size)
        expected = reference(test_chart.warp_view, image, transform, size)
        assert_same(actual, expected)


def test_chart_view_map_follows_one_rule():
    """The reference's matrix product: every coordinate is
    ``fma(y, m1, x * m0) + m2`` (checked against the exact product)."""
    from fractions import Fraction

    generator = np.random.default_rng(7)
    matrix = generator.normal(0, 1, (3, 3))
    matrix[2] = (1e-3, -2e-3, 1.0)
    for count in (1, 2, 5, 37, 400, 999):
        points = generator.uniform(0, 1, (count, 2))
        mapped = test_chart._map_view(matrix, points)
        for index in sorted({0, count // 2, count - 1}):
            x, y = points[index]
            values = [
                float(Fraction(float(y)) * Fraction(float(matrix[row, 1])) + Fraction(float(x * matrix[row, 0])))
                + matrix[row, 2]
                for row in range(3)
            ]
            assert mapped[index, 0] == values[0] / values[2]
            assert mapped[index, 1] == values[1] / values[2]


@pytest.mark.parametrize("frame", sorted(XA_CHARTS), ids=lambda name: f"xa-{name}")
def test_chart_patches_on_real_xa_charts(native, frame):
    """The XA 250D chart frames with their hand-marked corners: the editor
    source, as ``ChartMarkService.set_chart`` reads it, and the 8-bit chart
    view image of the web UI."""
    from nkcolor.nikon.edit import NikonEditSession

    path = Path(str(XA_FRAME).format(frame))
    if not path.is_file():
        pytest.skip(f"{path} is missing")
    source = np.asarray(NikonEditSession(path, verify=False).sources["editor"])[..., :3]
    corners = XA_CHARTS[frame]
    actual = test_chart.find_patches(source, corners)
    assert_same_patches(actual, reference(test_chart.find_patches, source, corners))
    assert sum(patch["kind"] == "grey" for patch in actual) >= 5
    for patch in actual:
        assert test_chart.patch_colour(source, corners, patch["rect"])[1] == reference(
            test_chart.patch_colour, source, corners, patch["rect"]
        )[1]
    transform = test_chart.corner_map(corners)
    size = test_chart.view_size(corners, source.shape[1], source.shape[0])
    eight = np.round(source / 257.0).astype(np.uint8)
    for image in (source, eight):
        assert_same(test_chart.warp_view(image, transform, size),
                    reference(test_chart.warp_view, image, transform, size))


@pytest.mark.parametrize("frame", sorted(PROIMAGE_CHARTS), ids=lambda name: f"proimage-{name}")
def test_chart_patches_on_real_proimage_charts(native, frame):
    from nkcolor.nikon.edit import NikonEditSession

    path = Path(str(PROIMAGE_FRAME).format(frame))
    if not path.is_file():
        pytest.skip(f"{path} is missing")
    session = NikonEditSession(path, verify=False)
    source = np.asarray(session.sources["editor"])[..., :3]
    full_height, full_width = session.full_source_shape[:2]
    centres = np.asarray(PROIMAGE_CHARTS[frame], dtype=np.float64)
    middle = centres.mean(axis=0)
    corners = ((centres - middle) * 1.25 + middle) / [full_width, full_height]
    actual = test_chart.find_patches(source, corners.tolist())
    assert_same_patches(actual, reference(test_chart.find_patches, source, corners.tolist()))
    assert actual


def test_chart_patch_on_the_spot_of_a_later_patch_replaces_it(native):
    """Regression (found in port step 5, 2026-11-13): when a later histogram
    peak sat on the spot of a found patch that was not the first one, the
    reference removed that patch with ``list.remove``, which compared dicts
    of arrays and raised ValueError. Striped two-colour patches make two
    peaks share one spot; this layout reached that case."""
    generator = np.random.default_rng(127)
    image = np.full((300, 300, 3), 65535 * 10 ** -1.9)
    for _ in range(int(generator.integers(2, 5))):
        y, x = int(generator.integers(40, 200)), int(generator.integers(40, 200))
        size = int(generator.integers(30, 70))
        first, second = generator.uniform(0.2, 1.4, 3), generator.uniform(0.2, 1.4, 3)
        share = generator.uniform(0.3, 0.7)
        width = int(generator.integers(4, 14))
        stripe = (np.arange(size) // width) % 10 < share * 10
        block = np.where(stripe[None, :, None], 65535 * 10 ** -first, 65535 * 10 ** -second)
        image[y:y + size, x:x + size] = block.repeat(size, axis=0)
    image = np.clip(np.round(image + generator.normal(0, 15, image.shape)), 0, 65535).astype(np.uint16)
    corners = [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]]
    expected = reference(test_chart.find_patches, image, corners)
    assert expected
    assert_same_patches(test_chart.find_patches(image, corners), expected)
