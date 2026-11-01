from pathlib import Path

import numpy as np
import tifffile

from nkcolor.emulation.pipeline import emulate_tiff


def test_pixels_only_emulation_writes_rgb16(tmp_path: Path):
    y, x = np.mgrid[0:32, 0:48]
    image = np.stack(
        (
            5000 + x * 100 + y * 30,
            4000 + x * 80 + y * 40,
            3000 + x * 60 + y * 50,
        ),
        axis=-1,
    ).astype(np.uint16)
    source = tmp_path / "negative.tiff"
    destination = tmp_path / "positive.tiff"
    tifffile.imwrite(source, image, photometric="rgb")
    emulate_tiff(source, destination, effective_bits=14)
    result = tifffile.imread(destination)
    assert result.shape == image.shape
    assert result.dtype == np.uint16
    assert result.max() > result.min()
