"""The nkcolor command-line application."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from .acquire import acquire
from .emulation.pipeline import emulate_tiff
from .nikon.pipeline import render_capture
from .packed_reader import PackedTiffReader
from .packed_tiff import is_packed_tiff


def _require_packed_tiff(path: Path) -> Path:
    path = Path(path)
    if not path.is_file() or not is_packed_tiff(path):
        raise ValueError(f"nkcolor accepts only packed TIFF files: {path}")
    return path


def _emulate(args: argparse.Namespace) -> int:
    emulate_tiff(_require_packed_tiff(args.input), args.output, effective_bits=args.bits)
    print(f"wrote {args.output}")
    return 0


def _nikon_render(args: argparse.Namespace) -> int:
    capture = _require_packed_tiff(args.capture)
    receipt = render_capture(capture, args.output, cms=args.cms)
    print(f"wrote {args.output}")
    if not receipt["exposures_match"]:
        print("warning: rebuilt exposure values differ from the captured values")
    return 0


def _nikon_acquire(args: argparse.Namespace) -> int:
    captures = acquire(
        args.output,
        nkscan=args.nkscan,
        device=args.device,
        frames=args.frames,
        dpi=args.dpi,
        samples=args.samples,
        focus=args.focus,
        focus_position=args.focus_position,
        no_eject=args.no_eject,
    )
    for capture in captures:
        print(f"wrote {capture}")
    return 0


def _validate(args: argparse.Namespace) -> int:
    PackedTiffReader.open(_require_packed_tiff(args.capture)).verify_all()
    print(f"valid capture: {args.capture}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nkcolor",
        description="Nikon color-negative reconstruction and pixels-only emulation.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    emulate = commands.add_parser(
        "emulate", help="invert one TIFF with the earlier pixels-only model"
    )
    emulate.add_argument("input", type=Path)
    emulate.add_argument("-o", "--output", type=Path, required=True)
    emulate.add_argument("--bits", type=int)
    emulate.set_defaults(func=_emulate)

    nikon = commands.add_parser("nikon", help="run the reconstructed Nikon pipeline")
    nikon_commands = nikon.add_subparsers(dest="nikon_command", required=True)

    render = nikon_commands.add_parser(
        "render", help="render an nkcolor packed TIFF"
    )
    render.add_argument("capture", type=Path)
    render.add_argument("-o", "--output", type=Path, required=True)
    render.add_argument("--cms", choices=("off", "nikon-srgb"), default="off")
    render.set_defaults(func=_nikon_render)

    scan = nikon_commands.add_parser(
        "acquire", help="run nkscan and save packed TIFF files"
    )
    scan.add_argument("output", type=Path)
    scan.add_argument("--nkscan", default="nkscan", help="path to the nkscan executable")
    scan.add_argument("--device")
    scan.add_argument("--frames", type=int, nargs="*", default=())
    scan.add_argument("--dpi", type=int)
    scan.add_argument("--samples", type=int, default=1)
    focus = scan.add_mutually_exclusive_group()
    focus.add_argument("--focus", type=float, nargs=2, metavar=("X", "Y"))
    focus.add_argument("--focus-position", type=int)
    scan.add_argument("--no-eject", action="store_true")
    scan.set_defaults(func=_nikon_acquire)

    validate = commands.add_parser("validate", help="verify a packed TIFF and its hashes")
    validate.add_argument("capture", type=Path)
    validate.set_defaults(func=_validate)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
