"""Persistent, selective materialization of packed TIFF members.

The cache runs in the native library (2026-11-11, ``native/src/formats``),
with the same keys and files as the Python reference in
``member_cache_reference``. A test can select the reference with
``native_core.python_reference_for_tests()``.
"""

from __future__ import annotations

from pathlib import Path

from . import native_formats
from .native_formats import MEMBER_CACHE
from . import member_cache_reference as _reference

__all__ = ["PackedTiffMemberCache"]


class PackedTiffMemberCache:
    """Materialize verified packed members under an external cache root."""

    def __init__(self, root: Path):
        if native_formats.native_for(MEMBER_CACHE) is None:
            self._reference = _reference.PackedTiffMemberCache(root)
            self.root = self._reference.root
            return
        self._reference = None
        answer, _data = native_formats.call(
            MEMBER_CACHE, "cache_root", {"root": native_formats.path_text(root)}
        )
        self.root = Path(answer["path"])

    def _reference_cache(self, reader) -> "_reference.PackedTiffMemberCache":
        """The Python reference for a Python reader or a test that selects it."""
        if self._reference is None:
            self._reference = _reference.PackedTiffMemberCache(self.root)
        return self._reference

    def _native(self, reader) -> bool:
        return (
            self._reference is None
            and getattr(reader, "_native_state", None) is not None
            and native_formats.native_for(MEMBER_CACHE) is not None
        )

    def target_path(self, reader, name: str) -> Path:
        """Return the deterministic target for one packed member."""
        if not self._native(reader):
            return self._reference_cache(reader).target_path(reader, name)
        answer, _data = native_formats.call(
            MEMBER_CACHE,
            "member_target",
            {"root": str(self.root), "state": reader._native_state, "name": str(name)},
        )
        return Path(answer["path"])

    def materialize(self, reader, name: str) -> Path:
        """Return one complete, hash-matching member as a local file."""
        if not self._native(reader):
            return self._reference_cache(reader).materialize(reader, name)
        answer, _data = native_formats.call(
            MEMBER_CACHE,
            "materialize",
            {"root": str(self.root), "state": reader._native_state, "name": str(name)},
        )
        return Path(answer["path"])
