"""Preview arrays that are read from disk on first use.

A folder open prepares every frame, but only the selected frame reads its
preview pixels. Opening each saved array was a quarter of the prepare time on
the Windows server (2026-11-12 profile). ``LazySources`` keeps one loader per
name and reads an array the first time something asks for it.
"""

from __future__ import annotations

from collections.abc import MutableMapping
import threading
from typing import Callable, Dict, Iterator, Mapping, Optional

import numpy as np


class LazySources(MutableMapping):
    """A mapping of name to array. Each array is loaded on first access.

    ``check(name, array)`` runs once on each loaded array and returns the
    array to keep; it raises when the array is not valid. Arrays that are
    set directly are kept as given. ``shapes`` gives the known shape of each
    array, so ``shape`` can answer without reading it.
    """

    def __init__(
        self,
        loaders: Mapping[str, Callable[[], np.ndarray]],
        check: Optional[Callable[[str, np.ndarray], np.ndarray]] = None,
        shapes: Optional[Mapping[str, tuple]] = None,
    ):
        self._loaders: Dict[str, Callable[[], np.ndarray]] = dict(loaders)
        self._shapes = {name: tuple(int(v) for v in shape) for name, shape in (shapes or {}).items()}
        self._values: Dict[str, np.ndarray] = {}
        self._check = check
        self._lock = threading.Lock()

    def with_check(self, check: Callable[[str, np.ndarray], np.ndarray]) -> "LazySources":
        """The same loaders with one more check after this mapping's own."""
        own = self._check

        def combined(name: str, value: np.ndarray) -> np.ndarray:
            return check(name, value if own is None else own(name, value))

        result = LazySources({}, combined, self._shapes)
        with self._lock:
            result._loaders = dict(self._loaders)
            result._values = {name: check(name, value) for name, value in self._values.items()}
        return result

    def loaded(self, name: str) -> bool:
        with self._lock:
            return name in self._values

    def shape(self, name: str) -> tuple:
        """The array's shape, read from ``shapes`` while it is not loaded."""
        with self._lock:
            if name in self._values:
                return tuple(self._values[name].shape)
            if name in self._loaders and name in self._shapes:
                return self._shapes[name]
        return tuple(self[name].shape)

    def __getitem__(self, name: str) -> np.ndarray:
        with self._lock:
            if name in self._values:
                return self._values[name]
            loader = self._loaders[name]
            value = loader()
            if self._check is not None:
                value = self._check(name, value)
            self._values[name] = value
            return value

    def __setitem__(self, name: str, value: np.ndarray) -> None:
        with self._lock:
            self._loaders.pop(name, None)
            self._shapes.pop(name, None)
            self._values[name] = value

    def __delitem__(self, name: str) -> None:
        with self._lock:
            found = self._values.pop(name, None) is not None
            found = self._loaders.pop(name, None) is not None or found
        if not found:
            raise KeyError(name)

    def __contains__(self, name: object) -> bool:
        with self._lock:
            return name in self._values or name in self._loaders

    def _names(self) -> list:
        with self._lock:
            return list(dict.fromkeys([*self._values, *self._loaders]))

    def __iter__(self) -> Iterator[str]:
        return iter(self._names())

    def __len__(self) -> int:
        return len(self._names())


__all__ = ["LazySources"]
