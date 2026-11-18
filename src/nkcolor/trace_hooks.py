"""Optional performance trace hooks for the colour library.

The web UI's trace (``nkcolor_webui.perf_trace``) installs its ``span`` and
``event`` here when it starts (user request, 2026-11-18: "add more advanced
tracing. we will be perf optimizing the dickens out of this"). Without a
trace every hook is a no-op, so the library never depends on the web UI.
"""

from __future__ import annotations

from contextlib import contextmanager
import threading
import time
from typing import Callable, Optional

_SPAN: Optional[Callable] = None
_EVENT: Optional[Callable] = None
#: A lock wait at least this long is written as an event.
LOCK_WAIT_MS = 2.0


def install(span: Optional[Callable], event: Optional[Callable]) -> None:
    """Set the trace's span and event functions, or None for no trace."""
    global _SPAN, _EVENT
    _SPAN, _EVENT = span, event


def active() -> bool:
    return _SPAN is not None


@contextmanager
def span(name: str, /, **fields):
    """Time one step when a trace is on. Yields a dict for result fields."""
    hook = _SPAN
    if hook is None:
        yield {}
        return
    with hook(name, **fields) as result:
        yield result if result is not None else {}


def event(name: str, /, **fields) -> None:
    hook = _EVENT
    if hook is not None:
        hook(name, **fields)


class TracedLock:
    """A lock that writes how long a thread waited for it, when a trace is on."""

    def __init__(self, name: str):
        self.name = name
        self._lock = threading.Lock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if _EVENT is None:
            return self._lock.acquire(blocking, timeout)
        started = time.perf_counter()
        got = self._lock.acquire(blocking, timeout)
        waited = (time.perf_counter() - started) * 1000.0
        if waited >= LOCK_WAIT_MS:
            event("lock.wait", lock=self.name, ms=round(waited, 1))
        return got

    def release(self) -> None:
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_exc) -> None:
        self.release()


__all__ = ("LOCK_WAIT_MS", "TracedLock", "active", "event", "install", "span")
