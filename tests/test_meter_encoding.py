import numpy as np

from nkcolor.nikon.pipeline import FS14, FS16


def test_native_14_bit_meter_codes_expand_to_full_16_bit_range():
    source = np.asarray((0, FS14), dtype=np.float64)
    expanded = np.rint(source * FS16 / FS14).astype(np.uint16)
    assert expanded.tolist() == [0, FS16]
