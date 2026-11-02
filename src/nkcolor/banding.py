"""Multi-line CCD banding: calibrate from a matched pair, then correct scans.

A multi-line scanner reads several CCD rows at once. nkscan lays each block of
the feed out as a run of lines from row 0, then a run from row 1, and so on.
Each line in the block has its own small response, which changes along the
CCD and with the signal level. So a multi-line scan shows a pattern that
repeats every block. Super Fine reads one row at a time and has no such
pattern.

Calibration takes one multi-line scan and one Super Fine scan of the same frame
at the same position. Their ratio cancels the picture and leaves the pattern.
Every value is keyed on the scanner, not on the scan: the position of the line
in its block, the scanner address along the CCD, and the signal level. nkscan
writes the first two beside each scan (:class:`CcdGeometry`). So one
calibration holds for any window on any roll.

A new calibration replaces the saved one wherever it has data. The saved one
keeps the signal levels and the parts of the CCD that the new frame does not
reach (:func:`merge_banding_calibrations`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import numpy as np


#: 4 (2026-11-01): nkscan now keeps each CCD row's gain under its curve's
#: first point. Version 3 calibrations measured those levels uncorrected.
_VERSION = 4
_CHANNELS = 3
#: Scanner addresses between two calibration points along the CCD. The points
#: sit on multiples of this, so calibrations of other windows line up.
_ADDRESS_SPACING = 512
#: Largest square that registration correlates.
_REGISTRATION_SIZE = 2048
#: Smallest share of the pair that must overlap after registration.
_MIN_OVERLAP = 0.5
#: Samples one cell (line, place along the CCD, signal level) needs.
_MIN_CELL_SAMPLES = 64
#: Pixels whose log ratio is this far from the median are left out. Picture
#: edges that registration leaves a fraction of a pixel apart give such values.
#: Banding is near one percent, far inside this limit.
_OUTLIER_LOG = 0.2
#: Largest stored-value table the correction builds. 16-bit scans fit.
_MAX_TABLE_ENTRIES = 1 << 16
#: Rows that calibration and correction work on at one time.
_STRIP_ROWS = 256
#: Most pixels of one color that calibration keeps. Larger scans use every
#: second row, or every third, and so on.
_MAX_CALIBRATION_SAMPLES = 16_000_000
_SIGNAL_EDGES = np.geomspace(2.0**-12, 1.0, 21, dtype=np.float64)
_SIGNAL_KNOTS = np.sqrt(_SIGNAL_EDGES[:-1] * _SIGNAL_EDGES[1:])
#: Values at or above this share of full scale are treated as clipped.
_CLIP_FRACTION = 0.98

CCD_RECORD_FORMAT = "nkscan-ccd-v1"


@dataclass(frozen=True)
class CcdGeometry:
    """Where each pixel of one scan came from on the CCD, from nkscan.

    Column ``x`` is at ``(first_block_line + x) % period`` in its block and
    came from CCD row ``position // lines_per_row``. Row ``y`` sat at scanner
    address ``address_first + y * address_step`` along the CCD.
    ``row_curves`` says whether nkscan remapped the rows with the scanner's
    own curves.
    """

    dpi: int
    rows: int
    ccd_rows: int
    lines_per_row: int
    first_block_line: int
    row_curves: bool
    address_first: int
    address_step: int

    @property
    def period(self) -> int:
        return self.ccd_rows * self.lines_per_row

    def positions(self, first_column: int, count: int) -> np.ndarray:
        """Return the block position of ``count`` columns from ``first_column``."""
        columns = np.arange(first_column, first_column + count, dtype=np.int64)
        return (columns + self.first_block_line) % self.period

    def addresses(self, first_row: int, count: int) -> np.ndarray:
        """Return the scanner address of ``count`` rows from ``first_row``."""
        rows = np.arange(first_row, first_row + count, dtype=np.int64)
        return self.address_first + rows * self.address_step

    def compatible(self, other: "CcdGeometry") -> bool:
        """Whether a correction measured on ``other`` applies to this scan."""
        return (
            self.ccd_rows == other.ccd_rows
            and self.lines_per_row == other.lines_per_row
            and self.row_curves == other.row_curves
            and abs(self.address_step) == abs(other.address_step)
        )

    @classmethod
    def parse(cls, text: str) -> "CcdGeometry":
        """Read the text nkscan writes as ``<basename>_<n>_ccd.txt``."""
        fields = {}
        for line in text.splitlines():
            key, separator, value = line.strip().partition("=")
            if separator:
                fields[key] = value
        if fields.get("format") != CCD_RECORD_FORMAT:
            raise ValueError("the CCD record has an unsupported format")
        try:
            curves = fields["row_curves"]
            if curves not in ("applied", "none"):
                raise ValueError(curves)
            geometry = cls(
                dpi=int(fields["dpi"]),
                rows=int(fields["rows"]),
                ccd_rows=int(fields["ccd_rows"]),
                lines_per_row=int(fields["lines_per_row"]),
                first_block_line=int(fields["first_block_line"]),
                row_curves=curves == "applied",
                address_first=int(fields["address_first"]),
                address_step=int(fields["address_step"]),
            )
        except (KeyError, ValueError) as error:
            raise ValueError("the CCD record is incomplete") from error
        if geometry.ccd_rows < 1 or geometry.lines_per_row < 1 or geometry.address_step == 0:
            raise ValueError("the CCD record describes no CCD")
        return geometry

    @classmethod
    def read(cls, path: Path) -> "CcdGeometry":
        return cls.parse(Path(path).read_text(encoding="utf-8"))

    def to_mapping(self) -> dict:
        return {
            "dpi": self.dpi,
            "rows": self.rows,
            "ccd_rows": self.ccd_rows,
            "lines_per_row": self.lines_per_row,
            "first_block_line": self.first_block_line,
            "row_curves": self.row_curves,
            "address_first": self.address_first,
            "address_step": self.address_step,
        }


def ccd_record_path(scan_path: Path) -> Path:
    """Return the CCD record nkscan writes beside ``scan_path``."""
    scan_path = Path(scan_path)
    return scan_path.with_name(f"{scan_path.stem}_ccd.txt")


@dataclass(frozen=True)
class BandingCalibration:
    """The line response of a multi-line scanner, keyed on the scanner.

    ``log_response`` is indexed by color, block position, place along the CCD
    (``address_knots``), then signal knot. Each value is a natural-log gain of
    that line over the mean of all lines in the block, so the correction does
    not change the overall exposure. ``samples`` is indexed by color, place,
    then signal knot. It holds the fewest pixels that any line had in that
    cell. Zero means the cell was not measured; its value is filled from its
    neighbours.
    """

    ccd_rows: int
    lines_per_row: int
    row_curves: bool
    address_spacing: int
    address_knots: Tuple[int, ...]
    signal_knots: Tuple[float, ...]
    log_response: Tuple[Tuple[Tuple[Tuple[float, ...], ...], ...], ...]
    samples: Tuple[Tuple[Tuple[int, ...], ...], ...]
    registration: Tuple[int, int]
    version: int = _VERSION

    @property
    def period(self) -> int:
        return self.ccd_rows * self.lines_per_row

    def response_array(self) -> np.ndarray:
        return np.asarray(self.log_response, dtype=np.float64)

    def samples_array(self) -> np.ndarray:
        return np.asarray(self.samples, dtype=np.int64)

    def accepts(self, geometry: CcdGeometry) -> bool:
        """Whether this calibration applies to a scan with ``geometry``."""
        return (
            geometry.ccd_rows == self.ccd_rows
            and geometry.lines_per_row == self.lines_per_row
            and geometry.row_curves == self.row_curves
        )

    def to_mapping(self) -> dict:
        """Return a JSON-compatible representation."""

        return {
            "version": self.version,
            "ccd_rows": self.ccd_rows,
            "lines_per_row": self.lines_per_row,
            "row_curves": self.row_curves,
            "address_spacing": self.address_spacing,
            "address_knots": list(self.address_knots),
            "signal_knots": list(self.signal_knots),
            "log_response": [
                [[list(curve) for curve in position] for position in channel]
                for channel in self.log_response
            ],
            "samples": [[list(curve) for curve in channel] for channel in self.samples],
            "registration": list(self.registration),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "BandingCalibration":
        """Load and validate a JSON-compatible representation."""

        try:
            calibration = cls(
                version=int(value["version"]),
                ccd_rows=int(value["ccd_rows"]),
                lines_per_row=int(value["lines_per_row"]),
                row_curves=bool(value["row_curves"]),
                address_spacing=int(value["address_spacing"]),
                address_knots=tuple(int(item) for item in value["address_knots"]),
                signal_knots=tuple(float(item) for item in value["signal_knots"]),
                log_response=_nested(value["log_response"], float, 4),
                samples=_nested(value["samples"], int, 3),
                registration=tuple(int(item) for item in value["registration"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid banding calibration") from error
        _validate_calibration(calibration)
        return calibration


def _nested(value, kind, depth):
    if depth == 1:
        return tuple(kind(item) for item in value)
    return tuple(_nested(item, kind, depth - 1) for item in value)


def _validate_calibration(calibration: BandingCalibration) -> None:
    if calibration.version != _VERSION:
        raise ValueError("unsupported banding calibration version")
    if calibration.ccd_rows < 2 or calibration.lines_per_row < 1:
        raise ValueError("banding needs a multi-line CCD")
    if calibration.address_spacing < 1:
        raise ValueError("banding address spacing must be positive")
    if len(calibration.registration) != 2:
        raise ValueError("banding registration needs a row and a column shift")

    places = np.asarray(calibration.address_knots, dtype=np.int64)
    knots = np.asarray(calibration.signal_knots, dtype=np.float64)
    response = calibration.response_array()
    samples = calibration.samples_array()
    if places.ndim != 1 or places.size < 1 or np.any(np.diff(places) <= 0):
        raise ValueError("banding places along the CCD must increase")
    if knots.ndim != 1 or knots.size < 2:
        raise ValueError("banding calibration needs at least two signal knots")
    if not np.all(np.isfinite(knots)) or not np.all(np.diff(knots) > 0):
        raise ValueError("banding signal knots must be finite and increasing")
    if knots[0] <= 0.0 or knots[-1] > 1.0:
        raise ValueError("banding signal knots must be normalized")
    shape = (_CHANNELS, calibration.period, places.size, knots.size)
    if response.shape != shape:
        raise ValueError("banding response has the wrong shape")
    if samples.shape != (_CHANNELS, places.size, knots.size):
        raise ValueError("banding sample counts have the wrong shape")
    if not np.all(np.isfinite(response)):
        raise ValueError("banding response must be finite")
    if np.any(samples < 0):
        raise ValueError("banding sample counts must be nonnegative")
    if not np.allclose(response.mean(axis=1), 0.0, rtol=0.0, atol=1.0e-9):
        raise ValueError("banding position responses must have zero mean")


def _validate_image(image: np.ndarray, name: str) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"the {name} must be a NumPy array")
    if image.ndim != 3 or image.shape[2] < _CHANNELS:
        raise ValueError(f"the {name} must have at least three channels")
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError(f"the {name} must not be empty")
    if not (
        np.issubdtype(image.dtype, np.unsignedinteger)
        or np.issubdtype(image.dtype, np.floating)
    ):
        raise TypeError("banding pixels must use an unsigned integer or floating dtype")


def _validate_geometry(image: np.ndarray, geometry: CcdGeometry, name: str) -> None:
    if not isinstance(geometry, CcdGeometry):
        raise TypeError(f"the {name} needs its CCD record")
    if geometry.rows != image.shape[0]:
        raise ValueError(f"the CCD record of the {name} describes another scan")


def _signal_scale(image: np.ndarray) -> float:
    if np.issubdtype(image.dtype, np.unsignedinteger):
        return float(np.iinfo(image.dtype).max)
    return 1.0


def _log_floor(image: np.ndarray) -> float:
    # One step of an integer scan. The smallest float would give a logarithm
    # near -87, and one dark pixel would then control its line.
    return 1.0 if np.issubdtype(image.dtype, np.unsignedinteger) else 2.0**-16


def _registration(multi: np.ndarray, single: np.ndarray) -> Tuple[int, int]:
    """Return the multi-line row and column of Super Fine's first pixel.

    Both scans are smoothed first so that the line pattern does not take part.
    Sub-pixel error is left in place. It follows picture edges, which do not
    repeat with the line pattern, so the medians leave it out.
    """

    import cv2

    height = min(multi.shape[0], single.shape[0])
    width = min(multi.shape[1], single.shape[1])
    size_y = min(height, _REGISTRATION_SIZE)
    size_x = min(width, _REGISTRATION_SIZE)
    top = (height - size_y) // 2
    left = (width - size_x) // 2

    def prepared(image: np.ndarray) -> np.ndarray:
        green = image[top:top + size_y, left:left + size_x, 1].astype(np.float32)
        green = np.log(np.maximum(green, np.float32(_log_floor(image))))
        green = cv2.GaussianBlur(green, (0, 0), 3.0)
        return green - float(green.mean())

    window = cv2.createHanningWindow((size_x, size_y), cv2.CV_32F)
    (shift_x, shift_y), _response = cv2.phaseCorrelate(
        prepared(single), prepared(multi), window
    )
    return int(round(shift_y)), int(round(shift_x))


def _overlap(
    multi: np.ndarray, single: np.ndarray, shift: Tuple[int, int]
) -> Tuple[slice, slice, slice, slice]:
    """Return the multi-line and Super Fine slices that hold the same film."""

    def axis_slices(size_multi: int, size_single: int, offset: int):
        start = max(0, offset)
        stop = min(size_multi, size_single + offset)
        if stop - start < 1:
            raise ValueError("the two scans do not overlap")
        return slice(start, stop), slice(start - offset, stop - offset)

    rows_multi, rows_single = axis_slices(multi.shape[0], single.shape[0], shift[0])
    cols_multi, cols_single = axis_slices(multi.shape[1], single.shape[1], shift[1])
    overlap = (
        (rows_multi.stop - rows_multi.start) * (cols_multi.stop - cols_multi.start)
    ) / float(multi.shape[0] * multi.shape[1])
    if overlap < _MIN_OVERLAP:
        raise ValueError("the two scans moved too far apart to compare")
    return rows_multi, cols_multi, rows_single, cols_single


def _place_knots(addresses: np.ndarray, spacing: int) -> np.ndarray:
    """Return the calibration points along the CCD that cover ``addresses``."""
    low = int(np.floor(addresses.min() / spacing + 0.5))
    high = int(np.floor(addresses.max() / spacing + 0.5))
    return np.arange(low, high + 1, dtype=np.int64) * spacing


def _fill(response: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Fill every unmeasured cell from its measured neighbours.

    Along the signal level the nearest measured levels are joined by straight
    lines in log signal and held flat past the last one. A straight-line model
    run past the data swings far off in the darks. Along the CCD the same is
    done between measured places.
    """

    filled = response.copy()
    channels, period, places, levels = response.shape
    level_axis = np.log(_SIGNAL_KNOTS)
    measured_place = np.zeros((channels, places), dtype=bool)
    for channel in range(channels):
        for place in range(places):
            good = samples[channel, place] > 0
            if not np.any(good):
                continue
            measured_place[channel, place] = True
            for position in range(period):
                filled[channel, position, place] = np.interp(
                    level_axis, level_axis[good], response[channel, position, place, good]
                )
        good_places = np.flatnonzero(measured_place[channel])
        if good_places.size == 0:
            filled[channel] = 0.0
            continue
        for place in range(places):
            if measured_place[channel, place]:
                continue
            for position in range(period):
                for level in range(levels):
                    filled[channel, position, place, level] = np.interp(
                        place, good_places, filled[channel, position, good_places, level]
                    )
    return filled - filled.mean(axis=1, keepdims=True)


def calibrate_banding_pair(
    multi_line: np.ndarray,
    super_fine: np.ndarray,
    geometry: CcdGeometry,
) -> BandingCalibration:
    """Learn one correction from a multi-line scan and a Super Fine scan.

    Both scans must show the same frame at the same position and exposure.
    ``geometry`` is nkscan's CCD record of the multi-line scan. The function
    finds the registration from the pixels, then measures each line of the
    block at each place along the CCD and each signal level.
    """

    _validate_image(multi_line, "multi-line scan")
    _validate_image(super_fine, "Super Fine scan")
    _validate_geometry(multi_line, geometry, "multi-line scan")
    if multi_line.dtype != super_fine.dtype:
        raise ValueError("the two scans must use the same pixel type")
    if geometry.ccd_rows < 2:
        raise ValueError("this scan read one CCD row, so it has no line pattern")

    shift = _registration(multi_line, super_fine)
    rows_m, cols_m, rows_s, cols_s = _overlap(multi_line, super_fine, shift)
    scale = _signal_scale(multi_line)
    floor = _log_floor(multi_line)
    low = _SIGNAL_EDGES[0] * scale
    high = _CLIP_FRACTION * scale
    period = geometry.period
    levels = _SIGNAL_KNOTS.size

    width = cols_m.stop - cols_m.start
    positions = geometry.positions(cols_m.start, width)
    addresses = geometry.addresses(0, multi_line.shape[0])
    knots = _place_knots(addresses[rows_m], _ADDRESS_SPACING)
    place_of_row = np.clip(
        np.floor((addresses - knots[0]) / _ADDRESS_SPACING + 0.5).astype(np.int64),
        0, knots.size - 1,
    )
    cells = knots.size * period * levels

    height = rows_m.stop - rows_m.start
    step = max(1, int(np.ceil(height * width / _MAX_CALIBRATION_SAMPLES)))
    response = np.zeros((_CHANNELS, period, knots.size, levels), dtype=np.float64)
    samples = np.zeros((_CHANNELS, knots.size, levels), dtype=np.int64)
    for channel in range(_CHANNELS):
        keys, values = [], []
        for first in range(0, height, _STRIP_ROWS * step):
            rows = np.arange(first, min(height, first + _STRIP_ROWS * step), step)
            mc = multi_line[rows + rows_m.start, cols_m, channel].astype(np.float64)
            sc = super_fine[rows + rows_s.start, cols_s, channel].astype(np.float64)
            valid = (mc > low) & (sc > low) & (mc < high) & (sc < high)
            ratio = np.log(np.maximum(mc, floor)) - np.log(np.maximum(sc, floor))
            # Bin by the multi-line value. That is the value the correction sees.
            level = np.searchsorted(_SIGNAL_EDGES, mc / scale, side="right") - 1
            valid &= (level >= 0) & (level < levels)
            place = place_of_row[rows + rows_m.start][:, None]
            key = (place * period + positions[None, :]) * levels + level
            keys.append(key[valid].astype(np.int32))
            values.append(ratio[valid].astype(np.float32))
        key = np.concatenate(keys)
        value = np.concatenate(values)
        del keys, values
        if value.size:
            center = float(np.median(value))
            keep = np.abs(value - center) < _OUTLIER_LOG
            key, value = key[keep], value[keep]
        order = np.lexsort((value, key))
        key, value = key[order], value[order]
        del order
        counts = np.bincount(key, minlength=cells)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        has = counts > 0
        median = np.full(cells, np.nan)
        lower = starts[has] + (counts[has] - 1) // 2
        upper = starts[has] + counts[has] // 2
        median[has] = 0.5 * (value[lower].astype(np.float64) + value[upper].astype(np.float64))
        median = median.reshape(knots.size, period, levels)
        counts = counts.reshape(knots.size, period, levels)
        enough = np.all(counts >= _MIN_CELL_SAMPLES, axis=1)
        if not np.any(enough):
            raise ValueError("the pair has too few usable pixels in one color")
        relative = median - median.mean(axis=1, keepdims=True)
        response[channel] = np.where(enough[:, None, :], relative, 0.0).transpose(1, 0, 2)
        samples[channel] = np.where(enough, counts.min(axis=1), 0)

    return _calibration(
        geometry.ccd_rows, geometry.lines_per_row, geometry.row_curves,
        knots, _fill(response, samples), samples, shift,
    )


def _calibration(
    ccd_rows, lines_per_row, row_curves, knots, response, samples, registration
) -> BandingCalibration:
    calibration = BandingCalibration(
        ccd_rows=int(ccd_rows),
        lines_per_row=int(lines_per_row),
        row_curves=bool(row_curves),
        address_spacing=_ADDRESS_SPACING,
        address_knots=tuple(int(item) for item in knots),
        signal_knots=tuple(float(item) for item in _SIGNAL_KNOTS),
        log_response=tuple(
            tuple(tuple(tuple(float(v) for v in curve) for curve in place) for place in pos)
            for pos in response
        ),
        samples=tuple(
            tuple(tuple(int(v) for v in curve) for curve in channel) for channel in samples
        ),
        registration=tuple(int(item) for item in registration),
    )
    _validate_calibration(calibration)
    return calibration


def merge_banding_calibrations(
    new: BandingCalibration, previous: Optional[BandingCalibration]
) -> BandingCalibration:
    """Return ``new`` with the cells it did not measure taken from ``previous``.

    A cell that ``new`` measured always comes from ``new``, because it is the
    scanner as it is now. ``previous`` fills the rest: signal levels the new
    frame does not reach, and places along the CCD outside its window. A
    ``previous`` from another CCD layout or row curve setting is dropped.
    """

    if previous is None or (
        previous.ccd_rows,
        previous.lines_per_row,
        previous.row_curves,
        previous.address_spacing,
        previous.signal_knots,
    ) != (
        new.ccd_rows,
        new.lines_per_row,
        new.row_curves,
        new.address_spacing,
        new.signal_knots,
    ):
        return new
    knots = np.union1d(new.address_knots, previous.address_knots)
    spacing = new.address_spacing
    if np.any(np.diff(knots) % spacing):
        return new
    knots = np.arange(knots[0], knots[-1] + spacing, spacing, dtype=np.int64)
    levels = len(new.signal_knots)
    response = np.zeros((_CHANNELS, new.period, knots.size, levels))
    samples = np.zeros((_CHANNELS, knots.size, levels), dtype=np.int64)
    for source in (previous, new):
        index = np.searchsorted(knots, source.address_knots)
        measured = source.samples_array() > 0
        source_response = source.response_array()
        for channel in range(_CHANNELS):
            for column, place in enumerate(index):
                take = measured[channel, column]
                response[channel][:, place, take] = source_response[channel][:, column, take]
                samples[channel, place, take] = source.samples_array()[channel, column, take]
    return _calibration(
        new.ccd_rows, new.lines_per_row, new.row_curves,
        knots, _fill(response, samples), samples, new.registration,
    )


def _correction_table(
    size: int,
    scale: float,
    knots: np.ndarray,
    response: np.ndarray,
) -> np.ndarray:
    """Return the log response of every stored value, one row per position."""
    source = np.arange(size, dtype=np.float64) / scale
    signal = np.clip(source, knots[0], knots[-1])
    return np.stack([
        np.interp(np.log(signal), np.log(knots), curve) for curve in response
    ]).astype(np.float32)


def apply_banding_correction(
    image: np.ndarray,
    calibration: BandingCalibration,
    geometry: CcdGeometry,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a saved correction to the first three channels.

    ``geometry`` is nkscan's CCD record of ``image``. The result is written to
    ``out`` when it is given, which may be ``image`` itself. Other channels,
    such as infrared, are copied unchanged.
    """

    _validate_image(image, "scan")
    _validate_geometry(image, geometry, "scan")
    _validate_calibration(calibration)
    if not calibration.accepts(geometry):
        raise ValueError(
            "the banding calibration was measured with another CCD layout"
        )
    if out is None:
        out = image.copy()
    elif out.shape != image.shape or out.dtype != image.dtype:
        raise ValueError("the output must match the scan shape and type")
    elif out is not image:
        out[...] = image
    scale = _signal_scale(image)
    signal_knots = np.asarray(calibration.signal_knots, dtype=np.float64)
    response = calibration.response_array()
    places = np.asarray(calibration.address_knots, dtype=np.float64)
    integer_source = np.issubdtype(image.dtype, np.unsignedinteger)
    table_size = int(scale) + 1 if integer_source else 0
    use_table = integer_source and table_size <= _MAX_TABLE_ENTRIES

    positions = geometry.positions(0, image.shape[1])
    addresses = geometry.addresses(0, image.shape[0]).astype(np.float64)
    # Rows between two calibration points blend the two. Rows past the end
    # take the end point.
    where = np.interp(addresses, places, np.arange(places.size, dtype=np.float64))
    lower = np.minimum(np.floor(where).astype(np.int64), places.size - 1)
    upper = np.minimum(lower + 1, places.size - 1)
    blend = (where - lower)[:, None]

    for channel in range(_CHANNELS):
        tables = {}

        def table(place: int) -> np.ndarray:
            if place not in tables:
                if len(tables) > 2:
                    tables.pop(next(iter(tables)))
                tables[place] = _correction_table(
                    table_size, scale, signal_knots, response[channel, :, place, :]
                )
            return tables[place]

        strips = [
            group[first:first + _STRIP_ROWS]
            for group in (np.flatnonzero(lower == place) for place in np.unique(lower))
            for first in range(0, group.size, _STRIP_ROWS)
        ]
        for rows in strips:
            place, next_place = int(lower[rows[0]]), int(upper[rows[0]])
            source = out[rows, :, channel]
            weight = blend[rows]
            if use_table:
                # Each corrected value depends only on the stored value, the
                # position and the place, so a table per place replaces the
                # interpolation for every pixel. The tables hold 32-bit
                # values, so a pixel can differ from the direct formula by
                # one step.
                index = source.astype(np.intp)
                log_gain = (
                    (1.0 - weight) * table(place)[positions[None, :], index]
                    + weight * table(next_place)[positions[None, :], index]
                )
            else:
                values = np.clip(
                    source.astype(np.float64) / scale, signal_knots[0], signal_knots[-1]
                )
                log_values = np.log(values)
                log_gain = np.empty(values.shape, dtype=np.float64)
                for position in range(calibration.period):
                    columns = positions == position
                    v = log_values[:, columns]
                    low_curve = np.interp(
                        v, np.log(signal_knots), response[channel, position, place]
                    )
                    high_curve = np.interp(
                        v, np.log(signal_knots), response[channel, position, next_place]
                    )
                    log_gain[:, columns] = (1.0 - weight) * low_curve + weight * high_curve
            corrected = source.astype(np.float64) * np.exp(-log_gain)
            if integer_source:
                corrected = np.clip(np.rint(corrected), 0.0, scale)
            out[rows, :, channel] = corrected.astype(image.dtype, copy=False)
    return out


__all__ = [
    "BandingCalibration",
    "CCD_RECORD_FORMAT",
    "CcdGeometry",
    "apply_banding_correction",
    "calibrate_banding_pair",
    "ccd_record_path",
    "merge_banding_calibrations",
]
