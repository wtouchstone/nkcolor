"""Run nkscan and package its output for the Nikon reconstruction."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import List, Optional, Sequence

from .capture import package_nkscan_frame
from .packed_tiff import pack_capture_tiff


def _version(executable: str) -> Optional[str]:
    result = subprocess.run(
        [executable, "--version"], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip().splitlines()[0] if result.stdout.strip() else None


def acquire(
    destination: Path,
    nkscan: str = "nkscan",
    device: Optional[str] = None,
    frames: Sequence[int] = (),
    dpi: Optional[int] = None,
    samples: int = 1,
    focus: Optional[Sequence[float]] = None,
    focus_position: Optional[int] = None,
    no_eject: bool = False,
) -> List[Path]:
    """Acquire one or more frames with nkscan and write packed TIFF files."""
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"output folder is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="nkcolor-acquire-"))
    basename = staging / "scan"

    command = [
        nkscan,
        "scan",
        "--basename",
        str(basename),
        "--film",
        "negative",
        "--meter",
        "--nikon-meter",
        "--samples",
        str(samples),
    ]
    if device:
        command.append(device)
    if frames:
        command.extend(("--frames", ",".join(str(value) for value in frames)))
    if dpi is not None:
        command.extend(("--dpi", str(dpi)))
    if focus is not None:
        command.extend(("--focus", str(focus[0]), str(focus[1])))
    if focus_position is not None:
        command.extend(("--focus-position", str(focus_position)))
    if no_eject:
        command.append("--no-eject")

    (staging / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    log_path = staging / "nkscan.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        result = process.wait()
    if result != 0:
        raise subprocess.CalledProcessError(result, command)

    frame_numbers = []
    for path in staging.glob("scan_*.tiff"):
        match = re.fullmatch(r"scan_(\d+)\.tiff", path.name)
        if match:
            frame_numbers.append(int(match.group(1)))
    if not frame_numbers:
        raise RuntimeError(f"nkscan wrote no full scans under {staging}")

    version = _version(nkscan)
    captures = []
    try:
        for number in sorted(frame_numbers):
            frame_dir = staging / f"frame-{number:04d}"
            package_nkscan_frame(staging, frame_dir, "scan", number, version)
            output = destination / f"frame-{number:04d}.tiff"
            pack_capture_tiff(frame_dir, output)
            captures.append(output)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return captures
