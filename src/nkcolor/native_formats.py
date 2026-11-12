"""The boundary to the native packed TIFF code (2026-11-11).

The packed TIFF reader and writer, the member cache and the verification
receipts run in the native library (``nkcolor/native/src/formats``). This
module sends one request to it and turns its answer, or its error, into the
Python values and the Python exceptions that the reference modules
(``packed_tiff_reference``, ``packed_reader_reference``,
``member_cache_reference``, ``verification_cache_reference``) give.

A request and an answer have the same frame: a little-endian 64-bit length,
that many bytes of JSON, then binary data that the JSON points into with
``[offset, length]`` pairs.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import struct
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import zlib

from .native_core import get_native_core, register_step


#: The steps of this boundary, for ``native_core.native_status``.
PACKED_TIFF = register_step(
    "packed_tiff", "Reads, checks and writes packed TIFF files."
).name
MEMBER_CACHE = register_step(
    "packed_member_cache", "Copies the Nikon data in a packed TIFF to the member cache."
).name
VERIFICATION_RECEIPTS = register_step(
    "verification_receipts", "Keeps the receipts of finished packed TIFF checks."
).name
CAPTURE_FILES = register_step(
    "capture_files", "Checks the file hashes of a capture folder."
).name


class _Deferred(Exception):
    """The native code reached an error that Python raised before the call."""

    def __init__(self, index: int) -> None:
        super().__init__(index)
        self.index = index


def native_for(step: str):
    """The native core for ``step``, or None when a test selects the Python
    reference. Raises ``NativeCoreUnavailable`` when the library is missing."""
    return get_native_core(step)


def _frame(document: Dict[str, Any], blob: bytes = b"") -> bytes:
    text = json.dumps(document, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(text)) + text + blob


def _unframe(data: bytes) -> Tuple[Any, bytes]:
    (length,) = struct.unpack_from("<Q", data)
    return json.loads(data[8 : 8 + length]), data[8 + length :]


def _os_error(error: Dict[str, Any]) -> BaseException:
    message = str(error.get("message", ""))
    filename = error.get("filename")
    number = error.get("errno")
    if number is None:
        return OSError(message) if filename is None else OSError(None, message, filename)
    number = int(number)
    if sys.platform == "win32":
        return OSError(None, ctypes.FormatError(number).strip(), filename, number)
    return OSError(number, os.strerror(number), filename)


def _exception(
    error: Dict[str, Any], deferred: Sequence[Optional[BaseException]] = ()
) -> BaseException:
    kind = str(error.get("kind", "RuntimeError"))
    message = str(error.get("message", ""))
    if kind == "Deferred":
        index = int(error.get("errno", -1))
        if 0 <= index < len(deferred) and deferred[index] is not None:
            return deferred[index]
        return _Deferred(index)
    if kind == "KeyError":
        return KeyError(error.get("key", message))
    if kind in ("FileExistsError", "FileNotFoundError") and "path_argument" in error:
        exception_type = FileExistsError if kind == "FileExistsError" else FileNotFoundError
        return exception_type(Path(error["path_argument"]))
    if kind in (
        "OSError",
        "FileNotFoundError",
        "FileExistsError",
        "PermissionError",
        "NotADirectoryError",
        "IsADirectoryError",
    ):
        return _os_error(error)
    simple = {
        "ValueError": ValueError,
        "TypeError": TypeError,
        "RuntimeError": RuntimeError,
        "NotImplementedError": NotImplementedError,
        "AttributeError": AttributeError,
        "RecursionError": RecursionError,
        "IndexError": IndexError,
        "OverflowError": OverflowError,
        "zlib.error": zlib.error,
        "struct.error": struct.error,
    }
    return simple.get(kind, RuntimeError)(message)


_PROGRESS = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p, ctypes.c_size_t
)


def call(
    step: str,
    op: str,
    document: Dict[str, Any],
    blob: bytes = b"",
    *,
    progress: Optional[Callable[[float, str], None]] = None,
    deferred: Sequence[Optional[BaseException]] = (),
) -> Tuple[Any, bytes]:
    """Run ``op`` in the native library and return its JSON answer and data.

    An exception that ``progress`` raises stops the operation and is raised
    here, as in the Python reference.
    """
    native = get_native_core(step)
    if native is None:
        raise RuntimeError(f"the step {step} runs its Python reference")
    raised: List[BaseException] = []
    callback = None
    if progress is not None:

        def report(_context, value, text, length):
            try:
                progress(float(value), ctypes.string_at(text, length).decode("utf-8"))
            except BaseException as error:  # noqa: BLE001 - raised after the call
                raised.append(error)
                return 1
            return 0

        callback = _PROGRESS(report)
    status, answer = native.formats_call(op, _frame(document, blob), callback)
    if raised:
        raise raised[0]
    data, rest = _unframe(answer)
    if status == 0:
        return data, rest
    if status == 1:
        raise _exception(data, deferred)
    raise RuntimeError(f"the native file-format call {op} failed with status {status}")


def files(listing: Sequence[Sequence[Any]], blob: bytes) -> Dict[str, bytes]:
    """The files of an answer: ``[name, offset, length]`` into ``blob``."""
    return {
        str(name): bytes(blob[int(offset) : int(offset) + int(length)])
        for name, offset, length in listing
    }


def path_text(path: Any) -> str:
    """``str(Path(path))``, the path text that Python passes on."""
    return str(Path(path))
