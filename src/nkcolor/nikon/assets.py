"""Shared immutable Nikon tables, loaded once for each scanner profile."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Callable, Dict, Optional

import numpy as np

from . import builder
from .profiles import ASSETS, FS16, ScannerPipeline


def _readonly(value: np.ndarray) -> np.ndarray:
    output = np.ascontiguousarray(value).copy()
    output.setflags(write=False)
    return output


def gamma_lut(gamma: float = 2.2) -> np.ndarray:
    """Build the exact 16-bit table used by the Nikon render path."""
    nodes = np.round(FS16 * np.power(np.arange(256) / 255.0, 1.0 / gamma)).astype(np.int64)
    scale = np.arange(257, dtype=np.int64) * 255
    table = np.empty(FS16 + 1, dtype=np.int64)
    for index in range(255):
        start = index * 257
        table[start : start + 257] = nodes[index] + (
            (nodes[index + 1] - nodes[index]) * scale
        ) // FS16
    table[FS16] = nodes[-1]
    return np.clip(table, 0, FS16).astype(np.uint16)


@dataclass(frozen=True)
class NikonAssets:
    master: np.ndarray
    templates: np.ndarray
    fixed: np.ndarray
    gamma: np.ndarray

    def __post_init__(self) -> None:
        for name in ("master", "templates", "fixed", "gamma"):
            object.__setattr__(self, name, _readonly(getattr(self, name)))

    @property
    def nbytes(self) -> int:
        return int(sum(value.nbytes for value in (
            self.master,
            self.templates,
            self.fixed,
            self.gamma,
        )))


def load_assets(profile: ScannerPipeline) -> NikonAssets:
    master, templates = builder.load_characteristic_resource(
        ASSETS / profile.characteristic_file,
        expected_sha256=profile.characteristic_sha256,
    )
    fixed = builder.load_fixed_output_table(
        ASSETS / profile.fixed_output_file,
        expected_sha256=profile.fixed_output_sha256,
    )
    return NikonAssets(master, templates, fixed, gamma_lut())


class NikonAssetCache:
    """Share one immutable asset set for every scanner family."""

    def __init__(self, loader: Optional[Callable[[ScannerPipeline], NikonAssets]] = None):
        self._loader = load_assets if loader is None else loader
        self._values: Dict[str, NikonAssets] = {}
        self._lock = threading.Lock()

    def get(self, profile: ScannerPipeline) -> NikonAssets:
        with self._lock:
            value = self._values.get(profile.name)
            if value is None:
                value = self._loader(profile)
                self._values[profile.name] = value
            return value


DEFAULT_ASSET_CACHE = NikonAssetCache()
