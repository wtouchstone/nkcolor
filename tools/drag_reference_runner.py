"""Run Nikon's original DRAGNKL1.dll on saved inputs and save its outputs.

This helper runs in the project `.venv` (Python 3.8), which holds Unicorn and
`pefile`. It does not import nkcolor. `enhancement_ab.py` calls it in a
separate process.

Usage::

    .venv/bin/python nkcolor/tools/drag_reference_runner.py JOB.json

The job file names an input `.npz` file, an output folder, and a list of
cases. Each case gives an input array name and the raw DLL record fields:

- `kind`: `dee` or `roc_gem`;
- `sb`, `gt`, `dh`: the three DEE bytes (record `+0x110` to `+0x112`);
- `roc`: the raw ROC field (record `+0x100`), or null for off;
- `grain`: the raw grain field (record `+0x108`), or null for off;
- `resolution`: the 16-bit resolution word (record `+0x10`), or null for the
  legacy oracle value.

`NikonScan4.ds` writes record `+0x10` as a 16-bit word from a rounded double
(`0x1001953a` and `0x10019a25`). It passes record `+0x108` straight from the
processor field `+0x3c` (`0x10019ab1`), and `DRAGNKL1.dll` hands that byte to
`SetGrainResidue` unchanged (`0x1000415f`).

The runner writes `<case id>.npy` for each case. It skips a case whose output
already exists, so an interrupted sweep can continue.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "nikonscan4" / "re"))

from drag_oracle import PixelDragOracle  # noqa: E402


class RecordOracle(PixelDragOracle):
    """The checked oracle with raw record fields set as Nikon Scan sets them.

    It also sets the x87 control word to 0x27F, the Microsoft C runtime
    default that Nikon Scan's process runs with (53-bit precision, round to
    nearest, exceptions masked). Unicorn starts with 0, which rounds every
    x87 result to 24 bits. The DLL's own runtime checks for 0x27F (`pow` at
    `0x10053c79`).
    """

    resolution = None
    roc_raw = None
    grain_raw = None
    control_word = 0x27F
    nikon_source_layout = True

    def read_pixels(self, arguments):
        if self.nikon_source_layout and arguments[2] == self.SOURCE_CONTEXT:
            right, left, top, bottom = self._rectangle(arguments[0])
            if right <= left or bottom <= top or bottom > self.height or right > self.width:
                return -1
            self.uc.mem_write(arguments[1], self._planar_bytes(self.source[top:bottom, left:right]))
            return 0
        if arguments[2] == self.RESULT_CONTEXT:
            # GEM writes its first pass to the result buffer and reads it back
            # (2026-10-09 trace). The base oracle served the source instead
            # and refused the padded rectangle, so DRAGProcess failed with -16.
            right, left, top, bottom = self._rectangle(arguments[0])
            if right <= left or bottom <= top or bottom > self.padded_result.shape[0] \
                    or right > self.padded_result.shape[1]:
                return -1
            self.uc.mem_write(arguments[1], self._planar_bytes(self.padded_result[top:bottom, left:right]))
            return 0
        return super().read_pixels(arguments)

    def __init__(self, *arguments, **options):
        super().__init__(*arguments, **options)
        if self.control_word is not None:
            from unicorn.x86_const import UC_X86_REG_FPCW

            self.uc.reg_write(UC_X86_REG_FPCW, self.control_word)

    def _base_info(self, phase, revelation):
        image = super()._base_info(phase, revelation)
        if self.resolution is not None:
            self.write_u32(image + 0x10, int(self.resolution) & 0xFFFF)
        return image

    def _phase_one_info(self, *, roc_hundredths=None, grain_residue=None, dee_values=None):
        image = super()._phase_one_info(dee_values=dee_values)
        if self.nikon_source_layout:
            # NikonScan4.ds 0x10019a6a..0x10019b9a: the source descriptor is
            # the unpadded image (W x H, region right=W left=0 top=0 bottom=H);
            # only the result buffer carries the 24-pixel border.
            for offset, value in ((0x80, self.width), (0x84, self.height), (0x8C, self.width),
                                  (0x90, 0), (0x94, 0), (0x98, self.height)):
                self.write_u32(image + offset, value)
        if self.roc_raw is not None:
            self.write_u32(image + 0xFC, 1)
            self.write_u32(image + 0x100, int(self.roc_raw))
        if self.grain_raw is not None:
            self.write_u32(image + 0x104, 1)
            self.write_u32(image + 0x108, int(self.grain_raw))
        return image


def run_case(arguments):
    job, case = arguments
    target = Path(job["output"]) / (case["id"] + ".npy")
    if target.exists():
        return case["id"], "cached", 0.0
    started = time.time()
    try:
        with np.load(job["input"]) as inputs:
            pixels = np.ascontiguousarray(inputs[case["input"]])
        oracle = RecordOracle(pixels, instruction_limit=int(case.get("limit", 4_000_000_000)))
        oracle.resolution = case.get("resolution")
        if case["kind"] == "dee":
            result = oracle.run_dee_reference(
                int(case.get("drag_type", 10)),
                sb=int(case["sb"]),
                gt=int(case["gt"]),
                dh=int(case["dh"]),
            )
        elif case["kind"] == "roc_gem":
            oracle.roc_raw = case.get("roc")
            oracle.grain_raw = case.get("grain")
            if oracle.roc_raw is None and oracle.grain_raw is None:
                raise ValueError("a combined case needs ROC or grain")
            result = oracle._run_reference(int(case.get("drag_type", 5)), {})
        else:
            raise ValueError("unknown case kind " + str(case["kind"]))
    except Exception as error:  # report every failure; do not stop the sweep
        detail = "".join(traceback.format_exception_only(type(error), error)).strip()
        (Path(job["output"]) / (case["id"] + ".error.txt")).write_text(detail + "\n")
        return case["id"], "error: " + detail, time.time() - started
    temporary = target.with_suffix(".partial.npy")
    np.save(temporary, result)
    temporary.replace(target)
    return case["id"], "done", time.time() - started


def main(argv):
    job = json.loads(Path(argv[1]).read_text())
    Path(job["output"]).mkdir(parents=True, exist_ok=True)
    work = [(job, case) for case in job["cases"]]
    processes = max(1, int(job.get("processes", 1)))
    if processes == 1:
        results = map(run_case, work)
    else:
        pool = Pool(processes)
        results = pool.imap_unordered(run_case, work)
    for case_id, status, seconds in results:
        print("%s %s %.1fs" % (case_id, status, seconds), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
