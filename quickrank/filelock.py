"""Exclusive locks and crash-safe file writes, shared by the Streamlit demo's first-start code.

`exclusive(path)` serialises work between threads of one process (Streamlit serves each visitor on a thread)
and, where `fcntl` exists (Linux, macOS), between processes too. `atomic_write(path, write)` lets `write`
fill a temporary file in the same directory and renames it into place only after it is complete and
flushed, so a reader either sees the whole file or no file.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:          # Windows: in-process locking only
    fcntl = None

_GUARD = threading.Lock()
_LOCAL: dict[str, threading.Lock] = {}


@contextmanager
def exclusive(path: str | Path, on_wait: Callable[[], None] | None = None) -> Iterator[None]:
    """Hold an exclusive lock on `path` (created if missing). `on_wait` runs once if someone else holds it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _GUARD:
        local = _LOCAL.setdefault(str(path.resolve()), threading.Lock())
    if not local.acquire(blocking=False):
        if on_wait:
            on_wait()
            on_wait = None
        local.acquire()
    try:
        with open(path, "a+") as f:
            if fcntl:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if on_wait:
                        on_wait()
                    fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl:
                    fcntl.flock(f, fcntl.LOCK_UN)
    finally:
        local.release()


def tmp_name(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def atomic_write(path: str | Path, write: Callable[[Path], None]) -> None:
    """Call write(tmp) then rename tmp over `path`. On any failure `path` is untouched and tmp is removed."""
    path = Path(path)
    tmp = tmp_name(path)
    try:
        write(tmp)
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def remove_stale_tmp(directory: str | Path) -> int:
    """Delete `.*.<pid>.<tid>.tmp` files left by processes that no longer exist (killed mid-write)."""
    n = 0
    for p in Path(directory).glob(".*.tmp"):
        try:
            pid = int(p.name.rsplit(".", 3)[-3])
        except (ValueError, IndexError):
            continue
        if pid == os.getpid():
            continue
        try:
            os.kill(pid, 0)
            continue                       # owner still alive
        except ProcessLookupError:
            pass
        except PermissionError:
            continue
        p.unlink(missing_ok=True)
        n += 1
    return n
