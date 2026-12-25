"""First-start download for the Streamlit demo: one download however many visitors arrive at once, and
never a half-installed release after a dropped connection, a bad checksum or a killed process."""
import hashlib
import http.client
import http.server
import io
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.release import ChecksumError, ensure_release, is_verified  # noqa: E402


def make_tarball() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in [("catalog/a.bin", os.urandom(300_000)), ("quickcommerce/b.txt", b"stock"),
                           ("esci/report.json", b"{}"), ("other/skip.txt", b"not wanted")]:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tar.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


BLOB = make_tarball()
SHA = hashlib.sha256(BLOB).hexdigest()


class Server:
    """Serves BLOB slowly (so concurrent downloads would overlap), counts requests, can cut a transfer."""

    def __init__(self):
        self.requests = 0
        self.cut_after = None
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                outer.requests += 1
                self.send_response(200)
                self.send_header("Content-Length", str(len(BLOB)))
                self.end_headers()
                limit = outer.cut_after or len(BLOB)
                for i in range(0, limit, 32_768):
                    self.wfile.write(BLOB[i:min(i + 32_768, limit)])
                    time.sleep(0.02)
                if outer.cut_after:
                    self.connection.close()           # drop mid-transfer

            def log_message(self, *a):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/release.tar.gz"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture
def server():
    s = Server()
    yield s
    s.httpd.shutdown()


def check_installed(dest: Path):
    assert is_verified(dest, SHA)
    assert (dest / "catalog/a.bin").stat().st_size == 300_000
    assert (dest / "quickcommerce/b.txt").read_bytes() == b"stock"
    assert not (dest / "other").exists()
    assert not list(dest.parent.glob(f".{dest.name}.staging-*"))


def test_concurrent_visitors_download_once(tmp_path, server):
    dest = tmp_path / "artifacts-v2"
    results, waited, errors = [], [], []

    def visitor():
        try:
            results.append(ensure_release(dest, server.url, SHA, on_wait=lambda: waited.append(1)))
        except Exception as e:                       # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=visitor) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert server.requests == 1
    assert sum(r["downloaded"] for r in results) == 1
    assert len(waited) >= 1                           # the others were told to wait
    check_installed(dest)


def _proc_visitor(dest, url, sha, q):
    sys.path.insert(0, str(ROOT))
    from demo.release import ensure_release as er
    q.put(er(dest, url, sha)["downloaded"])


def test_concurrent_processes_download_once(tmp_path, server):
    dest = tmp_path / "artifacts-v2"
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_proc_visitor, args=(str(dest), server.url, SHA, q)) for _ in range(2)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(60)
    assert [p.exitcode for p in ps] == [0, 0]
    assert sorted(q.get() for _ in ps) == [False, True]
    assert server.requests == 1
    check_installed(dest)


def test_dropped_connection_leaves_nothing_then_recovers(tmp_path, server):
    dest = tmp_path / "artifacts-v2"
    server.cut_after = len(BLOB) // 2
    with pytest.raises((OSError, EOFError, tarfile.TarError, http.client.HTTPException)):
        ensure_release(dest, server.url, SHA)
    assert not dest.exists() and not list(tmp_path.glob(".*staging*"))
    server.cut_after = None
    assert ensure_release(dest, server.url, SHA)["downloaded"]
    check_installed(dest)


def test_checksum_mismatch_is_refused(tmp_path, server):
    dest = tmp_path / "artifacts-v2"
    with pytest.raises(ChecksumError):
        ensure_release(dest, server.url, "0" * 64)
    assert not dest.exists() and not list(tmp_path.glob(".*staging*"))


def test_unverified_old_copy_is_replaced(tmp_path, server):
    dest = tmp_path / "artifacts-v2"
    (dest / "catalog").mkdir(parents=True)
    (dest / "catalog/a.bin").write_bytes(b"truncated")      # what an interrupted older start could leave
    ensure_release(dest, server.url, SHA)
    check_installed(dest)


def test_killed_start_leaves_no_partial_release(tmp_path, server):
    dest = tmp_path / "artifacts-v2"
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
            "from demo.release import ensure_release\n"
            f"ensure_release({str(dest)!r}, {server.url!r}, {SHA!r})")
    p = subprocess.Popen([sys.executable, "-c", code])
    deadline = time.time() + 20
    while not list(tmp_path.glob(".*staging*")) and time.time() < deadline:   # wait until it is mid-download
        time.sleep(0.02)
    time.sleep(0.1)
    p.send_signal(signal.SIGKILL)
    p.wait()
    assert not is_verified(dest, SHA)
    assert list(tmp_path.glob(".*staging*"))                 # the killed start's leftovers
    ensure_release(dest, server.url, SHA)                    # next start cleans them and installs
    check_installed(dest)
