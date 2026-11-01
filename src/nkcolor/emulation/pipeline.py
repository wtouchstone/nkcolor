"""Pixels-only Nikon Scan approximation.

This is the previous fitted approach. It does not use meter pixels, scanner
state, a captured builder, or Nikon color management.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import tifffile

from .curve import apply_curve_u16, load_curve, placement
from .density import normalize_density, to_density
from .io import detect_bit_layout, read_scan


DEFAULT_CURVE = (
    Path(__file__).resolve().parents[1]
    / "assets"
    / "emulation"
    / "nikon-ls50-negative-cmsoff.json"
)


def emulate_pixels(
    pixels: np.ndarray,
    effective_bits: Optional[int] = None,
    curve_path: Path = DEFAULT_CURVE,
) -> np.ndarray:
    """Invert scanner pixels with the pixels-only model and return 16-bit RGB."""
    if pixels.ndim != 3 or pixels.shape[2] < 3:
        raise ValueError("the scan must have at least three color channels")
    source = np.asarray(pixels[..., :3])
    if not np.issubdtype(source.dtype, np.integer):
        raise TypeError("the scan must contain integer pixels")
    layout = detect_bit_layout(source, effective_bits)
    bits = layout.effective_bits
    linear = source.astype(np.float32) / np.float32(layout.full_scale)
    density, _ = normalize_density(to_density(linear, effective_bits=bits))
    curve = load_curve(str(curve_path))
    anchors = placement(density, curve, applied_crop=0.0)
    return apply_curve_u16(density, curve, anchors)


def emulate_tiff(
    source: Path,
    destination: Path,
    effective_bits: Optional[int] = None,
    curve_path: Path = DEFAULT_CURVE,
) -> None:
    """Invert one scanner TIFF with the earlier pixels-only model."""
    scan = read_scan(str(source), effective_bits=effective_bits)
    density, _ = normalize_density(
        to_density(scan.linear, effective_bits=scan.layout.effective_bits)
    )
    curve = load_curve(str(curve_path))
    anchors = placement(density, curve, applied_crop=0.0)
    output = apply_curve_u16(density, curve, anchors)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(destination, output, photometric="rgb", metadata=None)
