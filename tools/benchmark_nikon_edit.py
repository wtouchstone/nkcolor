#!/usr/bin/env python3
"""Measure exact Nikon table builds and preview renders."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from statistics import mean
from time import perf_counter

from nkcolor.nikon.edit import EditSettings, NikonEditSession


def elapsed_ms(function):
    started = perf_counter()
    result = function()
    return result, (perf_counter() - started) * 1000.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--cms", action="store_true")
    args = parser.parse_args()

    session, load_ms = elapsed_ms(lambda: NikonEditSession(args.capture))
    settings = EditSettings.from_mapping({"cms": args.cms})
    _cold, cold_ms = elapsed_ms(lambda: session._build(settings))
    cached = [elapsed_ms(lambda: session._build(settings))[1] for _ in range(args.repeats)]
    (image, metadata), preview_ms = elapsed_ms(lambda: session.render(settings, "display"))

    print(f"load_ms={load_ms:.3f}")
    print(f"builder_cold_ms={cold_ms:.3f}")
    print(f"builder_cached_mean_ms={mean(cached):.3f}")
    print(f"preview_ms={preview_ms:.3f}")
    print(f"preview_sha256={hashlib.sha256(image.tobytes()).hexdigest()}")
    print(f"final_exposures={metadata['final_exposures']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
