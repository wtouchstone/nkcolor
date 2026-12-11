"""Small stages from the Nikon negative analyzers in the scanner modules.

The source is the Nikon binary.  ScanStudio is not used here.

Addresses in ``LS5000.md3``:

* ``0x100100d0`` builds six 65,536-bin histograms and returns 12 limits.
* ``0x1000f470`` evaluates one 32-point characteristic table.
* ``0x100126f3`` converts the balanced high limits into full-scan exposure.
* ``0x100ce578`` is the 1,024-byte characteristic resource (colour negative,
  film type ``0x20``). ``0x100ce978`` is the black and white negative set
  (film type ``0x21``), chosen at ``0x1003c647``. The rest of the code is the
  same for both.

* ``0x10010950`` balances the three characteristic tables.
* ``0x10010b20`` selects the output range and contrast.
* ``0x10010c30`` builds each 65,536-entry intermediate table.
* ``0x10010d60`` combines those tables with the fixed negative output table.

Keep these stages small so each one can be checked against the binary on its
own.

The LS-8000 equivalents are the analyzer at ``LS8000.md3:0x10011c30`` and the
builder at ``LS8000.md3:0x10012690``. The scanner-family settings below keep
their measured differences explicit.
"""

from dataclasses import dataclass
import hashlib
import struct
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from nkcolor.native_core import get_native_core


BUILDER_CAPTURE_MAGIC = b"NBLD\x01\x00\x00\x00"
HISTOGRAM_FRACTION = 0.0042  # LS5000.md3:0x100bb880
RATIO_LOW = 1.0 / 3.0       # LS5000.md3:0x100bb878
RATIO_HIGH = 3.0            # LS5000.md3:0x100bb870
REJECT_LIMIT = 0.9          # LS5000.md3:0x100bb868
DEFAULT_DENSITIES = np.array([0.316, 0.737, 0.886], dtype=np.float64)

RESOURCE_SIZE = 0x400
RESOURCE_SHA256 = "cd934185df496f071d307ba4f96a2a2b6ac31c3c85efc62a7fa1e3216fdba70c"
# LS5000.md3:0x100ce978, the black and white negative characteristic resource
MONOCHROME_RESOURCE_SHA256 = "763800aa4a0eec2e64eaba15917ffbcdec709f45193363100935c07c9713bc0a"
FIXED_OUTPUT_TABLE_SIZE = 65536 * 2
FIXED_OUTPUT_TABLE_SHA256 = (
    "28572aea94aa7fbddbd9cd978865f39ff144a37871f2d3498595fc894b6ba1fc"
)
LS8000_RESOURCE_SHA256 = "b8a238de5b39d3498c546c062411eb97a06cce62ab7738bb8f9a6abb9af4e20f"
LS8000_FIXED_OUTPUT_TABLE_SHA256 = (
    "5c49a66f9f5655a814530623f3689c0071397499775ff7a23a3787572f1517e1"
)
ANCHOR_DENSITY_OFFSET = 0.15  # LS5000.md3:0x100bb900
NEGATIVE_FOUR_PASS_FACTORS = np.array(
    [
        [1.65959, 1.15942, 0.9, 0.9],
        [3.98107, 2.84605, 1.4264, 0.9],
        [5.37032, 3.19332, 1.60045, 0.9],
    ],
    dtype=np.float64,
)  # LS5000.md3:0x100cedc0

# Every builder call evaluates the same input-code density axis. Build it once.
# Index zero is never read because the table starts at a positive code.
_CODE_DENSITY_AXIS = np.empty(65536, dtype=np.float64)
_CODE_DENSITY_AXIS[0] = np.inf
_CODE_DENSITY_AXIS[1:] = np.log10(
    65535.0 / np.arange(1, 65536, dtype=np.float64)
)


@dataclass(frozen=True)
class BuilderCapture:
    """One complete input and output record from Nikon's table builder."""

    sequence: int
    descriptor_before: bytes
    pixels: bytes
    characteristic: bytes
    result: int
    descriptor_after: bytes
    tables: bytes

    @classmethod
    def load(cls, path: Path) -> "BuilderCapture":
        return cls.from_bytes(Path(path).read_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> "BuilderCapture":
        if len(data) < 12:
            raise ValueError("truncated Nikon builder capture")
        if data[:8] != BUILDER_CAPTURE_MAGIC:
            raise ValueError("invalid Nikon builder capture header")
        sequence, = struct.unpack_from("<I", data, 8)
        offset = 12

        def take() -> bytes:
            nonlocal offset
            if offset + 4 > len(data):
                raise ValueError("truncated Nikon builder capture")
            length, = struct.unpack_from("<I", data, offset)
            offset += 4
            end = offset + length
            if end > len(data):
                raise ValueError("truncated Nikon builder capture")
            value = data[offset:end]
            offset = end
            return value

        descriptor_before = take()
        pixels = take()
        characteristic = take()
        if offset + 4 > len(data):
            raise ValueError("truncated Nikon builder capture")
        result, = struct.unpack_from("<i", data, offset)
        offset += 4
        descriptor_after = take()
        tables = take()
        if offset != len(data):
            raise ValueError("unexpected data after Nikon builder capture")
        return cls(
            sequence=sequence,
            descriptor_before=descriptor_before,
            pixels=pixels,
            characteristic=characteristic,
            result=result,
            descriptor_after=descriptor_after,
            tables=tables,
        )


@dataclass(frozen=True)
class BuilderVariant:
    """Measured differences between Nikon scanner-family builder modules."""

    name: str
    ratio_low: float
    ratio_high: float
    require_both_ratios: bool
    balanced_threshold_uses_rectangle: bool
    range_power_base: float
    range_power_offset: float
    mix_uses_high_difference: bool
    align_high_density_to_bottom: bool
    native_id: int


SMALL_SCANNER_BUILDER = BuilderVariant(
    name="LS-50/LS-5000",
    ratio_low=RATIO_LOW,
    ratio_high=RATIO_HIGH,
    require_both_ratios=False,
    balanced_threshold_uses_rectangle=False,
    range_power_base=10.0,
    range_power_offset=0.4,
    mix_uses_high_difference=False,
    align_high_density_to_bottom=False,
    native_id=0,
)
LS8000_BUILDER = BuilderVariant(
    name="LS-8000",
    ratio_low=0.125,       # LS8000.md3:0x100be8e8
    ratio_high=8.0,        # LS8000.md3:0x100be8e0
    require_both_ratios=True,
    balanced_threshold_uses_rectangle=True,
    range_power_base=0.4,  # LS8000.md3:0x100be948
    range_power_offset=0.23,
    mix_uses_high_difference=True,
    align_high_density_to_bottom=True,
    native_id=1,
)


@dataclass(frozen=True)
class AnalyzerRanges:
    """The 12 values returned by ``LS5000.md3:0x100100d0``.

    Each row is red, green, and blue.  ``low`` is the 0.42% cumulative code.
    ``high`` is the largest occupied code.  The balanced histograms apply the
    Nikon color-ratio gate before they measure the same two limits.
    """

    low: np.ndarray
    high: np.ndarray
    balanced_low: np.ndarray
    balanced_high: np.ndarray

    def binary_order(self) -> Tuple[float, ...]:
        """Return the exact output-pointer order used at ``0x10011840``."""
        return tuple(float(v) for v in np.concatenate(
            [self.low, self.high, self.balanced_low, self.balanced_high]
        ))


@dataclass(frozen=True)
class BuilderParameters:
    """The separate values passed to ``LS5000.md3:0x10010c30``.

    Rows in the array fields are red, green, and blue.  The seven scalar
    columns follow the binary call order: top, bottom, contrast, channel end,
    channel mix, density at top, and high input density.
    """

    densities: np.ndarray
    final_exposures: Tuple[int, int, int]
    control_x: np.ndarray
    control_y: np.ndarray
    top: float
    bottom: float
    contrast: float
    channel_end: np.ndarray
    channel_mix: np.ndarray
    density_at_top: np.ndarray
    high_density: np.ndarray

    def curve_scalars(self) -> np.ndarray:
        return np.column_stack([
            np.full(3, self.top, dtype=np.float64),
            np.full(3, self.bottom, dtype=np.float64),
            np.full(3, self.contrast, dtype=np.float64),
            self.channel_end,
            self.channel_mix,
            self.density_at_top,
            self.high_density,
        ])


def oracle_rectangle(shape: Sequence[int]) -> Tuple[int, int, int, int]:
    """Scale Nikon's inclusive 425 by 281 analyzer rectangle to ``shape``."""
    height, width = int(shape[0]), int(shape[1])
    return (
        int(round(50.0 / 425.0 * (height - 1))),
        int(round(36.0 / 281.0 * (width - 1))),
        int(round(375.0 / 425.0 * (height - 1))),
        int(round(245.0 / 281.0 * (width - 1))),
    )


def _histogram_range(codes: np.ndarray, threshold: int) -> Tuple[float, float]:
    # The binary allocates 0x20000 bytes per histogram.  Each bin is uint16.
    hist = np.bincount(codes.astype(np.int64), minlength=65536).astype(np.uint64)
    hist &= 0xFFFF
    cumulative = np.cumsum(hist, dtype=np.uint64)
    low = int(np.searchsorted(cumulative, threshold, side="left"))
    occupied = np.flatnonzero(hist)
    high = int(occupied[-1]) if occupied.size else 0
    return float(low), float(high)


def _balanced_mask(
    first: np.ndarray,
    second: np.ndarray,
    total: int,
    require_both: bool = False,
) -> np.ndarray:
    good = (first & second) if require_both else (first | second)
    # At 0x10010414, 0x10010468, and 0x100104bd the binary rejects bad pixels
    # until the rejected count reaches 90% of the rectangle.  It then accepts
    # later bad pixels.  The order is raster order.
    bad_rank = np.cumsum(~good)
    return good | (bad_rank > REJECT_LIMIT * total)


def _analyze_prescan_python(
    pixels: np.ndarray,
    exposure: Sequence[float] = (1.0, 1.0, 1.0),
    densities: Sequence[float] = DEFAULT_DENSITIES,
    rect: Optional[Tuple[int, int, int, int]] = None,
    variant: BuilderVariant = SMALL_SCANNER_BUILDER,
) -> AnalyzerRanges:
    """Transcribe ``LS5000.md3:0x100100d0`` for interleaved 16-bit RGB.

    ``rect`` is inclusive and uses ``(row0, column0, row1, column1)``.
    The returned histogram codes are not exposure-scaled.  The caller at
    ``0x10011840`` applies that scale after this function returns.
    """
    image = np.asarray(pixels)
    if image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("pixels must be an H by W by 3 uint16 array")

    height, width = image.shape[:2]
    if rect is None:
        rect = (0, 0, height - 1, width - 1)
    row0, column0, row1, column1 = (int(v) for v in rect)
    if not (0 <= row0 <= row1 < height and 0 <= column0 <= column1 < width):
        raise ValueError("rect is outside the image")

    selected = image[row0 : row1 + 1, column0 : column1 + 1].reshape(-1, 3)
    total = selected.shape[0]
    # The call at 0x10010221 uses Microsoft's floating-to-integer helper.
    # It truncates toward zero.
    threshold = int(total * HISTOGRAM_FRACTION)
    base = np.asarray([
        _histogram_range(selected[:, channel], threshold) for channel in range(3)
    ], dtype=np.float64)

    scale = np.asarray(exposure, dtype=np.float64).reshape(3)
    density = np.asarray(densities, dtype=np.float64).reshape(3)
    values = selected.astype(np.float64) * scale
    characteristic_balance = 10.0 ** np.array([
        density[1] - density[0],
        density[2] - density[0],
        density[2] - density[1],
    ])

    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.column_stack([
            values[:, 0] / (characteristic_balance[0] * values[:, 1]),
            values[:, 0] / (characteristic_balance[1] * values[:, 2]),
            values[:, 1] / (characteristic_balance[2] * values[:, 2]),
        ])
    valid = (ratios > variant.ratio_low) & (ratios < variant.ratio_high)
    channel_pairs = ((0, 1), (0, 2), (1, 2))

    balanced = []
    for channel, pair in enumerate(channel_pairs):
        mask = _balanced_mask(
            valid[:, pair[0]],
            valid[:, pair[1]],
            total,
            require_both=variant.require_both_ratios,
        )
        codes = selected[mask, channel]
        threshold_population = total if variant.balanced_threshold_uses_rectangle else codes.size
        gated_threshold = int(threshold_population * HISTOGRAM_FRACTION)
        balanced.append(_histogram_range(codes, gated_threshold))
    balanced = np.asarray(balanced, dtype=np.float64)

    return AnalyzerRanges(
        low=base[:, 0],
        high=base[:, 1],
        balanced_low=balanced[:, 0],
        balanced_high=balanced[:, 1],
    )


def analyze_prescan(
    pixels: np.ndarray,
    exposure: Sequence[float] = (1.0, 1.0, 1.0),
    densities: Sequence[float] = DEFAULT_DENSITIES,
    rect: Optional[Tuple[int, int, int, int]] = None,
    variant: BuilderVariant = SMALL_SCANNER_BUILDER,
) -> AnalyzerRanges:
    """Run Nikon's meter analyzer in Rust when the native core is available."""
    image = np.asarray(pixels)
    if image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("pixels must be an H by W by 3 uint16 array")
    height, width = image.shape[:2]
    if rect is None:
        rect = (0, 0, height - 1, width - 1)
    rectangle = tuple(int(value) for value in rect)
    row0, column0, row1, column1 = rectangle
    if not (0 <= row0 <= row1 < height and 0 <= column0 <= column1 < width):
        raise ValueError("rect is outside the image")
    scale = np.asarray(exposure, dtype=np.float64).reshape(3)
    density = np.asarray(densities, dtype=np.float64).reshape(3)
    native = get_native_core("frame_setup")
    if native is None:
        return _analyze_prescan_python(image, scale, density, rectangle, variant)
    values = native.analyze_prescan(
        image, rectangle, scale, density, variant_id=variant.native_id
    )
    return AnalyzerRanges(
        low=values[0:3],
        high=values[3:6],
        balanced_low=values[6:9],
        balanced_high=values[9:12],
    )


def final_scan_exposures(
    base_exposures: Sequence[float],
    meter_exposures: Sequence[float],
    balanced_high: Sequence[float],
) -> Tuple[int, int, int]:
    """Transcribe the exposure calculation at ``LS5000.md3:0x100126f3``.

    The binary first puts each balanced high code into the start-up exposure
    coordinate.  It then uses base-10 logarithms and powers to place that code
    at 65,535.  The final floating-to-integer conversion truncates toward zero.
    """
    base = np.asarray(base_exposures, dtype=np.float64).reshape(3)
    meter = np.asarray(meter_exposures, dtype=np.float64).reshape(3)
    high = np.asarray(balanced_high, dtype=np.float64).reshape(3)
    if np.any(base <= 0.0) or np.any(meter <= 0.0) or np.any(high <= 0.0):
        raise ValueError("exposure values and balanced high codes must be positive")

    scaled_high = high * base / meter
    density_shift = np.log10(65535.0 / scaled_high)
    result = np.trunc(np.power(10.0, density_shift) * base)
    return tuple(int(value) for value in result)


def negative_meter_exposures(
    base_exposures: Sequence[float], pass_index: int = 0
) -> Tuple[int, int, int]:
    """Return Nikon's four-pass negative exposure for one pass.

    The binary table is at ``LS5000.md3:0x100cedc0``.  A clipped channel can
    move to a later column on a later pass.  The first meter pass uses column
    zero for all three channels and truncates the scaled values toward zero.
    """
    if not 0 <= pass_index < NEGATIVE_FOUR_PASS_FACTORS.shape[1]:
        raise ValueError("pass_index must be from 0 through 3")
    base = np.asarray(base_exposures, dtype=np.float64).reshape(3)
    if np.any(base <= 0.0):
        raise ValueError("base exposure values must be positive")
    values = np.trunc(base * NEGATIVE_FOUR_PASS_FACTORS[:, pass_index])
    return tuple(int(value) for value in values)


def load_characteristic_resource(
    path: Path,
    expected_sha256: str = RESOURCE_SHA256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load the four 32-double tables of a characteristic resource.

    ``LS5000.md3:0x100ce578`` (colour negative) and ``0x100ce978`` (black and
    white negative) have this layout.
    """
    data = Path(path).read_bytes()
    if len(data) != RESOURCE_SIZE:
        raise ValueError(f"expected {RESOURCE_SIZE} bytes, got {len(data)}")
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"unexpected Nikon resource SHA-256: {digest}")
    tables = np.asarray(struct.unpack("<128d", data), dtype=np.float64).reshape(4, 32)
    return tables[0].copy(), tables[1:].copy()


def shift_characteristic(
    master: np.ndarray, templates: np.ndarray, densities: Sequence[float]
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the three template shifts at ``LS5000.md3:0x10011c9d``."""
    y = np.asarray(master, dtype=np.float64).reshape(32).copy()
    x = np.asarray(templates, dtype=np.float64).reshape(3, 32).copy()
    density = np.asarray(densities, dtype=np.float64).reshape(3)
    x += (density - x[:, 0])[:, None]
    return y, x


def interpolate_characteristic(x: np.ndarray, y: np.ndarray, query):
    """Transcribe the 32-point linear evaluator at ``LS5000.md3:0x1000f470``."""
    xp = np.asarray(x, dtype=np.float64).reshape(32)
    yp = np.asarray(y, dtype=np.float64).reshape(32)
    q = np.asarray(query, dtype=np.float64)
    index = np.searchsorted(xp, q, side="right")
    clipped = np.clip(index, 1, 31)
    x0, x1 = xp[clipped - 1], xp[clipped]
    y0, y1 = yp[clipped - 1], yp[clipped]
    with np.errstate(divide="ignore", invalid="ignore"):
        value = y0 + (q - x0) * (y1 - y0) / (x1 - x0)
    value = np.where(x1 == x0, y0, value)
    value = np.where(index >= 32, yp[-1], value)
    value = np.where(index == 0, yp[0], value)
    return float(value) if q.ndim == 0 else value


def interpolate_characteristic_extrapolated(x: np.ndarray, y: np.ndarray, query):
    """Evaluate the 32-point characteristic table, continuing linearly past
    its top knot for highlight recovery instead of clamping flat."""
    xp = np.asarray(x, dtype=np.float64).reshape(32)
    yp = np.asarray(y, dtype=np.float64).reshape(32)
    q = np.asarray(query, dtype=np.float64)
    index = np.searchsorted(xp, q, side="right")
    clipped = np.clip(index, 1, 31)
    x0, x1 = xp[clipped - 1], xp[clipped]
    y0, y1 = yp[clipped - 1], yp[clipped]
    with np.errstate(divide="ignore", invalid="ignore"):
        value = y0 + (q - x0) * (y1 - y0) / (x1 - x0)
    value = np.where(x1 == x0, y0, value)
    top_dx = xp[-1] - xp[-4]
    top_slope = (yp[-1] - yp[-4]) / top_dx if top_dx > 0.0 else 0.0
    value = np.where(index >= 32, yp[-1] + (q - xp[-1]) * top_slope, value)
    value = np.where(index == 0, yp[0], value)
    return float(value) if q.ndim == 0 else value


def _balance_offsets(
    low_difference: np.ndarray,
    high_difference: np.ndarray,
    low_value: np.ndarray,
    high_value: np.ndarray,
) -> Tuple[float, float]:
    """Transcribe the color balance helper at ``LS5000.md3:0x10010950``."""
    low = np.asarray(low_difference, dtype=np.float64).reshape(3)
    high = np.asarray(high_difference, dtype=np.float64).reshape(3)
    low_y = np.asarray(low_value, dtype=np.float64).reshape(3)
    high_y = np.asarray(high_value, dtype=np.float64).reshape(3)

    green_span = low[1] - high[1]
    red_pair = 10.0 ** (-abs(high[0] - high[1]))
    blue_pair = 10.0 ** (-abs(high[2] - high[1]))
    red_shape = 3.0 ** (-abs((low[0] - high[0]) - green_span))
    blue_shape = 3.0 ** (-abs(green_span - (low[2] - high[2])))
    weight = min(1.0, 10.0 ** (float(np.min(low)) - 0.8))
    red_mix = ((1.0 - red_pair) + red_shape * red_pair) * weight
    blue_mix = ((1.0 - blue_pair) + blue_shape * blue_pair) * weight

    red_shift = (
        (low_y[0] - low_y[1]) * red_mix
        + (high_y[0] - high_y[1]) * (1.0 - red_mix) * red_pair
    )
    blue_shift = (
        (low_y[1] - low_y[2]) * blue_mix
        + (high_y[1] - high_y[2]) * (1.0 - blue_mix) * blue_pair
    )
    return float(red_shift), float(blue_shift)


def _adjust_builder_range(
    factor: float,
    lower_span: float,
    upper_span: float,
    top: float,
    bottom: float,
    variant: BuilderVariant = SMALL_SCANNER_BUILDER,
) -> Tuple[float, float, float]:
    """Transcribe the output range helper at ``LS5000.md3:0x10010b20``."""
    width = top - bottom
    if width < 0.6:
        previous_top = top
        bottom -= (1.0 - factor) * (0.6 - width)
        top = bottom + 0.6
        top = max(top, previous_top + 0.05)
    else:
        top += 0.05

    width = top - bottom
    candidate = min(
        1.9,
        1.9 * variant.range_power_base ** (lower_span + variant.range_power_offset),
    )
    contrast = max(candidate, width) if width < 1.9 else 1.9
    if upper_span < 1.2:
        top += (1.2 - upper_span) * (width / contrast)
    return float(top), float(bottom), float(contrast)


def _code_density(code: np.ndarray) -> np.ndarray:
    values = np.asarray(code, dtype=np.float64)
    return np.log10(65535.0 / values)


def thinnest_meter_codes(meter_codes: np.ndarray) -> np.ndarray:
    """Each channel's largest meter code below the rail, over the whole
    meter image (``derive_builder_parameters`` ``meter_high``). Codes on the
    rail are holes or clipped base: they say nothing about the film."""
    codes = np.asarray(meter_codes).reshape(-1, 3)
    out = np.ones(3, dtype=np.float64)
    for c in range(3):
        below = codes[:, c][codes[:, c] < 65535]
        if below.size:
            out[c] = float(below.max())
    return out


def derive_builder_parameters(
    master: np.ndarray,
    templates: np.ndarray,
    input_densities: Sequence[float],
    ranges: AnalyzerRanges,
    base_exposures: Sequence[float],
    meter_exposures: Sequence[float],
    balance: bool = True,
    variant: BuilderVariant = SMALL_SCANNER_BUILDER,
    black_densities: Optional[Sequence[float]] = None,
    balance_shifts: Optional[Tuple[float, float]] = None,
    meter_high: Optional[Sequence[float]] = None,
) -> BuilderParameters:
    """Transcribe the table setup in ``LS5000.md3:0x10011840``.

    The inputs are the meter pixels' measured ranges, the three exposure
    values used for that meter scan, and the start-up exposure values stored in
    the builder descriptor.  The result contains every argument for the three
    calls to the intermediate table builder.

    ``black_densities`` is not Nikon's: a pre-calibration feature (the test
    chart correction) sets each channel's black point to the roll's film base
    in the builder's density scale, in place of the frame's thinnest meter
    pixel. The scan exposure and the table's full-scale density then follow
    that black too, so film base sits at code 65,535 and every channel can
    reach black. With Nikon's frame-content placement, a channel whose
    thinnest meter pixel was denser than film base never reached black, and
    the shadows took that channel's colour (user report, 2026-11-07: "shadows
    still blue purple"; blue's thinnest pixel sat 0.02-0.23 above film base
    on 20 of the 39 Berlin 500T frames). When the frame's thinnest meter
    pixel is thinner than that black, full scale goes to the pixel instead,
    so the scan does not clip it flat at the black; the black itself does not
    move (user direction, 2026-11-23). ``meter_high`` widens that search to
    the whole meter image (each channel's thinnest code below the rail, not
    exposure-scaled, like ``ranges.high``): Nikon's analysis rectangle leaves
    out the picture's edges. Both are used only with ``black_densities``. The
    default None keeps Nikon's exact result.

    ``balance_shifts`` is not Nikon's either: the editor's manual colour
    balance (user request, 2026-11-02) gives the red and blue shifts in place
    of the ones ``_balance_offsets`` measures. The default None keeps Nikon's
    exact result.
    """
    base = np.asarray(base_exposures, dtype=np.float64).reshape(3)
    meter = np.asarray(meter_exposures, dtype=np.float64).reshape(3)
    if np.any(base <= 0.0) or np.any(meter <= 0.0):
        raise ValueError("exposure values must be positive")
    scale = base / meter

    low_code = np.maximum(np.asarray(ranges.low, dtype=np.float64) * scale, 1.0)
    high_code = np.maximum(np.asarray(ranges.high, dtype=np.float64) * scale, 1.0)
    balanced_low_code = np.asarray(ranges.balanced_low, dtype=np.float64) * scale
    balanced_high_code = np.asarray(ranges.balanced_high, dtype=np.float64) * scale
    if np.any(balanced_low_code <= 0.0) or np.any(balanced_high_code <= 0.0):
        raise ValueError("balanced meter ranges must be positive")

    balanced_low_density = _code_density(balanced_low_code)
    balanced_high_density = _code_density(balanced_high_code)
    densities = np.minimum(
        np.asarray(input_densities, dtype=np.float64).reshape(3),
        balanced_high_density,
    )
    control_master, control_x = shift_characteristic(master, templates, densities)

    balanced_low_y = np.array([
        interpolate_characteristic(control_x[c], control_master, balanced_low_density[c])
        for c in range(3)
    ])
    balanced_high_y = np.array([
        interpolate_characteristic(control_x[c], control_master, balanced_high_density[c])
        for c in range(3)
    ])
    anchor_y = np.array([
        interpolate_characteristic(
            control_x[c], control_master, densities[c] + ANCHOR_DENSITY_OFFSET
        )
        for c in range(3)
    ])
    if balance_shifts is not None:
        red_shift, blue_shift = (float(value) for value in balance_shifts)
    elif balance:
        red_shift, blue_shift = _balance_offsets(
            balanced_low_y - anchor_y,
            balanced_high_y - anchor_y,
            balanced_low_y,
            balanced_high_y,
        )
    else:
        red_shift, blue_shift = 0.0, 0.0
    control_y = np.vstack([
        control_master - red_shift,
        control_master,
        control_master + blue_shift,
    ])

    low_density = _code_density(low_code)
    high_density = _code_density(high_code)
    base_y = np.array([
        interpolate_characteristic(
            control_x[c], control_y[c], densities[c] + ANCHOR_DENSITY_OFFSET
        )
        for c in range(3)
    ])
    low_difference = np.array([
        interpolate_characteristic(control_x[c], control_y[c], low_density[c])
        for c in range(3)
    ]) - base_y
    high_difference = np.array([
        interpolate_characteristic(control_x[c], control_y[c], high_density[c])
        for c in range(3)
    ]) - base_y
    lower_span = float(np.min(high_difference))
    upper_span = float(np.max(low_difference))

    top_queries = np.minimum(low_density, control_x[:, -1])
    top_values = np.array([
        interpolate_characteristic(control_x[c], control_y[c], top_queries[c])
        for c in range(3)
    ])
    top = float(np.max(top_values))

    black = high_density if black_densities is None else np.asarray(black_densities, dtype=np.float64).reshape(3)
    bottom_queries = np.maximum(black, control_x[:, 0])
    channel_end = np.array([
        interpolate_characteristic(control_x[c], control_y[c], bottom_queries[c])
        for c in range(3)
    ])
    bottom = float(np.min(channel_end))
    mix_source = high_difference if variant.mix_uses_high_difference else channel_end
    channel_mix = np.minimum(1.0, 10.0 ** (-4.0 * (mix_source + 0.23)))
    factor = float(np.min(channel_mix))
    top, bottom, contrast = _adjust_builder_range(
        factor, lower_span, upper_span, top, bottom, variant
    )
    # The frame's thinnest meter pixel (Nikon's own full-scale density)
    thinnest = high_density.copy()
    if meter_high is not None:
        whole = np.maximum(np.asarray(meter_high, dtype=np.float64).reshape(3) * scale, 1.0)
        thinnest = np.minimum(thinnest, _code_density(whole))
    if variant.align_high_density_to_bottom:
        high_density = np.array([
            interpolate_characteristic(control_y[c], control_x[c], bottom)
            for c in range(3)
        ])
        if black_densities is not None:
            # Not Nikon's: a roll black denser than the frame's thinnest
            # pixel put that pixel past full scale, and the scan clipped it
            # flat at the black (user direction, 2026-11-23: "we should not
            # be clipping the black point"). Full scale goes to the thinner
            # of the two; the black stays where it is.
            high_density = np.minimum(high_density, thinnest)
    density_at_top = np.array([
        interpolate_characteristic(control_y[c], control_x[c], top)
        for c in range(3)
    ])
    black_exposures = None
    if black_densities is not None and not variant.align_high_density_to_bottom:
        # Film base at full scale: the table reads code 65,535 as the black.
        # A frame pixel thinner than the black moves full scale out to it,
        # so it is not clipped (user direction, 2026-11-23)
        high_density = np.minimum(np.asarray(black, dtype=np.float64), thinnest)
        black_exposures = tuple(int(value) for value in np.trunc(base * 10.0 ** high_density))

    return BuilderParameters(
        densities=densities,
        final_exposures=(
            black_exposures
            if black_exposures is not None
            else tuple(int(value) for value in np.trunc(base * 10.0 ** high_density))
            if variant.align_high_density_to_bottom
            else final_scan_exposures(
                base_exposures, meter_exposures, ranges.balanced_high
            )
        ),
        control_x=control_x,
        control_y=control_y,
        top=top,
        bottom=bottom,
        contrast=contrast,
        channel_end=channel_end,
        channel_mix=channel_mix,
        density_at_top=density_at_top,
        high_density=high_density,
    )


def build_preoutput_table(
    top: float,
    bottom: float,
    contrast: float,
    channel_end: float,
    channel_mix: float,
    density_at_top: float,
    high_density: float,
    control_x: np.ndarray,
    control_y: np.ndarray,
) -> np.ndarray:
    """Transcribe one call to ``LS5000.md3:0x10010c30``."""
    slope = np.clip(
        (top - ((1.0 - channel_mix) * bottom + channel_end * channel_mix))
        / contrast,
        0.01,
        4.0,
    )
    first = int(np.trunc(65535.0 * 10.0 ** (-abs(density_at_top - high_density)))) + 1
    first = min(max(first, 0), 65536)
    table = np.full(65536, 65535, dtype=np.uint16)
    if first < 65536:
        density = _CODE_DENSITY_AXIS[first:] + high_density
        curve = interpolate_characteristic(control_x, control_y, density)
        values = np.trunc(65535.0 * 10.0 ** ((top - curve) * (-1.0 / slope)))
        table[first:] = np.clip(values, 0.0, 65535.0).astype(np.uint16)
    return table


def build_unclipped_preoutput_table(
    top: float,
    bottom: float,
    contrast: float,
    channel_end: float,
    channel_mix: float,
    density_at_top: float,
    high_density: float,
    control_x: np.ndarray,
    control_y: np.ndarray,
) -> np.ndarray:
    """Evaluate the same Nikon curve without its 65,535 output clamp.

    Nikon does not use this table. It exists only for the optional highlight
    recovery mode. The exact path continues to use ``build_preoutput_table``.
    """
    slope = np.clip(
        (top - ((1.0 - channel_mix) * bottom + channel_end * channel_mix))
        / contrast,
        0.01,
        4.0,
    )
    density = _CODE_DENSITY_AXIS.copy()
    density[0] = density[1]
    curve = interpolate_characteristic_extrapolated(control_x, control_y, density + high_density)
    return 65535.0 * 10.0 ** ((top - curve) * (-1.0 / slope))


def _build_preoutput_tables_python(parameters: BuilderParameters) -> np.ndarray:
    """Build the three 65,536-entry tables used by the final table stage."""
    scalars = parameters.curve_scalars()
    return np.stack([
        build_preoutput_table(
            *scalars[channel],
            parameters.control_x[channel],
            parameters.control_y[channel],
        )
        for channel in range(3)
    ])


def build_preoutput_tables(parameters: BuilderParameters) -> np.ndarray:
    """Build Nikon's intermediate tables in Rust when it is available."""
    native = get_native_core("frame_setup")
    if native is not None:
        return native.build_preoutput_tables(
            parameters.curve_scalars(), parameters.control_x, parameters.control_y
        )
    return _build_preoutput_tables_python(parameters)


def build_unclipped_preoutput_tables(parameters: BuilderParameters) -> np.ndarray:
    """Build the optional floating-point continuation of all three tables."""
    scalars = parameters.curve_scalars()
    return np.stack([
        build_unclipped_preoutput_table(
            *scalars[channel],
            parameters.control_x[channel],
            parameters.control_y[channel],
        )
        for channel in range(3)
    ])


def load_fixed_output_table(
    path: Path,
    expected_sha256: str = FIXED_OUTPUT_TABLE_SHA256,
) -> np.ndarray:
    """Load the global negative output table built at ``0x100111c0``."""
    data = Path(path).read_bytes()
    if len(data) != FIXED_OUTPUT_TABLE_SIZE:
        raise ValueError(
            f"expected {FIXED_OUTPUT_TABLE_SIZE} bytes, got {len(data)}"
        )
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"unexpected fixed output table SHA-256: {digest}")
    return np.frombuffer(data, dtype="<u2").copy()


def _finish_builder_tables_python(
    preoutput_tables: np.ndarray,
    fixed_output_table: np.ndarray,
    input_bits: int = 14,
    output_bits: int = 14,
) -> np.ndarray:
    """Transcribe the table combination in ``LS5000.md3:0x10010d60``."""
    if not 1 <= input_bits <= 16 or not 1 <= output_bits <= 16:
        raise ValueError("input_bits and output_bits must be from 1 through 16")
    preoutput = np.asarray(preoutput_tables, dtype=np.uint16).reshape(3, 65536)
    fixed = np.asarray(fixed_output_table, dtype=np.uint16).reshape(65536)
    indexes = np.arange(1 << input_bits, dtype=np.uint32) << (16 - input_bits)
    return (fixed[preoutput[:, indexes]] >> (16 - output_bits)).astype(np.uint16)


def finish_builder_tables(
    preoutput_tables: np.ndarray,
    fixed_output_table: np.ndarray,
    input_bits: int = 14,
    output_bits: int = 14,
) -> np.ndarray:
    """Combine Nikon's tables in Rust when the native core is available."""
    if not 1 <= input_bits <= 16 or not 1 <= output_bits <= 16:
        raise ValueError("input_bits and output_bits must be from 1 through 16")
    preoutput = np.asarray(preoutput_tables, dtype=np.uint16).reshape(3, 65536)
    fixed = np.asarray(fixed_output_table, dtype=np.uint16).reshape(65536)
    native = get_native_core("frame_setup")
    if native is not None:
        return native.finish_builder_tables(preoutput, fixed, input_bits, output_bits)
    return _finish_builder_tables_python(preoutput, fixed, input_bits, output_bits)


def build_builder_tables(
    parameters: BuilderParameters,
    fixed_output_table: np.ndarray,
    input_bits: int = 14,
    output_bits: int = 14,
) -> np.ndarray:
    """Build all three final Nikon negative tables without the Nikon binary."""
    return finish_builder_tables(
        build_preoutput_tables(parameters),
        fixed_output_table,
        input_bits=input_bits,
        output_bits=output_bits,
    )
