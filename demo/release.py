"""First-start download of the model release for the Streamlit demo, safe against crashes and concurrency.

`ensure_release` downloads the release tarball once, extracts the wanted folders into a private staging
directory while hashing the stream, checks the SHA-256, writes the `.verified` marker inside the staging
directory and only then renames it to its final place. So the final directory is either absent or a
complete, verified copy, whatever happens mid-way (network drop, checksum mismatch, the app being killed).
Concurrent callers (visitor threads, or another process) wait on one lock; whoever arrives second finds
the verified copy and does not download again.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import urllib.request
from collections.abc import Callable
from pathlib import Path

from quickrank.filelock import exclusive

PREFIXES = ("quickcommerce/", "catalog/", "esci/")


class ChecksumError(RuntimeError):
    pass


class _HashingReader:
    def __init__(self, raw):
        self.raw, self.h, self.n = raw, hashlib.sha256(), 0

    def read(self, size=-1):
        b = self.raw.read(size)
        self.h.update(b)
        self.n += len(b)
        return b


def is_verified(dest: Path, sha256: str) -> bool:
    m = Path(dest) / ".verified"
    return m.exists() and m.read_text().strip() == sha256


def ensure_release(dest: str | Path, url: str, sha256: str, prefixes: tuple[str, ...] = PREFIXES,
                   on_wait: Callable[[], None] | None = None,
                   on_download: Callable[[], None] | None = None) -> dict:
    """Make `dest` a verified copy of the release. Returns {"downloaded": bool, "bytes": int}."""
    dest = Path(dest)
    if is_verified(dest, sha256):
        return {"downloaded": False, "bytes": 0}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(dest.parent / f".{dest.name}.lock", on_wait=on_wait):
        if is_verified(dest, sha256):                 # another visitor finished while we waited
            return {"downloaded": False, "bytes": 0}
        for old in dest.parent.glob(f".{dest.name}.staging-*"):   # left by a killed start; we hold the lock
            shutil.rmtree(old, ignore_errors=True)
        if on_download:
            on_download()
        staging = dest.parent / f".{dest.name}.staging-{os.getpid()}"
        staging.mkdir()
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                src = _HashingReader(r)
                with tarfile.open(fileobj=src, mode="r|gz") as tar:
                    for m in tar:
                        if m.name.startswith(prefixes):
                            tar.extract(m, staging, filter="data")
                while src.read(1 << 20):              # hash any bytes after the end-of-archive marker
                    pass
            if src.h.hexdigest() != sha256:
                raise ChecksumError(f"release checksum {src.h.hexdigest()} != expected {sha256}")
            (staging / ".verified").write_text(sha256)
            if dest.exists():                         # an older or unverified copy
                shutil.rmtree(dest)
            os.replace(staging, dest)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    return {"downloaded": True, "bytes": src.n}
