"""BatchWriter shutdown: the connection may only close once no thread is still writing through it."""
import asyncio
import threading
import time

from quickrank.serving.inventory import BatchWriter


class FakeConn:
    def __init__(self):
        self.closed, self.active, self.rows = False, 0, []
        self.lock = threading.Lock()

    def write(self, items):
        with self.lock:
            assert not self.closed, "write after close"
            self.active += 1
            assert self.active == 1, "two flushes at once on one connection"
        time.sleep(0.3)                       # a slow write, still running when shutdown starts
        self.rows += items
        with self.lock:
            self.active -= 1


def test_shutdown_waits_for_a_running_flush_and_loses_nothing():
    conn = FakeConn()

    async def main():
        w = BatchWriter(conn, lambda c, items: c.write(items), "t", flush_s=0.01)
        w.start()
        for i in range(5):
            w.offer(i)
        await asyncio.sleep(0.1)              # the first batch is now being written in a thread
        for i in range(5, 8):
            w.offer(i)
        await w.drain_and_stop()
        assert conn.active == 0                # nothing still writing: closing is safe now
        conn.closed = True

    asyncio.run(main())
    assert sorted(conn.rows) == list(range(8))
