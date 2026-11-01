from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

import nkcolor.acquire as acquire_module
from nkcolor.cli import main
from nkcolor.packed_tiff import is_packed_tiff


def _write_nkscan_result(command) -> None:
    basename = Path(command[command.index("--basename") + 1])
    tifffile.imwrite(
        basename.with_name(basename.name + "_1.tiff"),
        np.ones((8, 10, 3), dtype=np.uint16),
        photometric="rgb",
    )
    tifffile.imwrite(
        basename.with_name(basename.name + "_1_meter_1.tiff"),
        np.ones((281, 413, 3), dtype=np.uint16),
        photometric="rgb",
    )
    basename.with_name(basename.name + "_1_meter.txt").write_text(
        "format=nkscan-meter-v2\n"
        "method=nikon-negative\n"
        "startup=red:10,green:20,blue:30\n"
        "pass=1 dpi=285 rows=281 cols=413 bits=14 channels=[1, 2, 3] "
        "complete=true exposures=red:16,green:80,blue:161\n"
        "selected=red:100,green:200,blue:300\n"
    )


def test_acquire_produces_only_packed_tiffs(tmp_path, monkeypatch):
    class Process:
        def __init__(self, command, **_kwargs):
            _write_nkscan_result(command)
            self.stdout = iter(())

        def wait(self):
            return 0

    monkeypatch.setattr(acquire_module.subprocess, "Popen", Process)
    monkeypatch.setattr(
        acquire_module.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="nkscan test\n"),
    )
    destination = tmp_path / "roll"

    outputs = acquire_module.acquire(destination)

    assert outputs == [destination / "frame-0001.tiff"]
    assert is_packed_tiff(outputs[0])
    assert list(destination.iterdir()) == outputs


def test_cli_rejects_a_capture_folder(tmp_path):
    with pytest.raises(ValueError, match="only packed TIFF"):
        main(["validate", str(tmp_path)])
