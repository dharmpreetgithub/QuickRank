"""Real-time inventory: in-memory stock matrix fed by an async event stream, persisted write-behind.

Write path   POST /v1/inventory/events -> validate -> apply to memory (visible to the very
             next search) -> enqueue -> background task batches events into one SQLite
             transaction per flush (idempotency keys make redelivery harmless).
Read path    search reads `qty[store] > 0`, an O(n_products) vector op, no I/O.

If persistence falls behind, the queue is bounded: producers get back-pressure
(HTTP 503) instead of the process growing without limit.
"""
from __future__ import annotations

import asyncio
import logging
import sqlite3
from dataclasses import dataclass

import numpy as np

from quickrank.storage import db

log = logging.getLogger("quickrank.inventory")


@dataclass
class StockEvent:
    store_id: int
    product_id: int
    quantity: int
    idempotency_key: str | None = None


class InventoryStore:
    def __init__(self, qty: np.ndarray, version: np.ndarray):
        self.qty = qty
        self.version = version.copy()
        self._seen: set[str] = set()

    @property
    def n_stores(self) -> int:
        return self.qty.shape[0]

    def in_stock(self, store: int) -> np.ndarray:
        return self.qty[store] > 0

    def apply(self, ev: StockEvent) -> tuple[bool, int]:
        """Returns (applied, delta). Duplicate idempotency keys are ignored."""
        if ev.idempotency_key:
            if ev.idempotency_key in self._seen:
                return False, 0
            self._seen.add(ev.idempotency_key)
            if len(self._seen) > 200_000:   # bounded memory; DB UNIQUE constraint is the durable guard
                self._seen.clear()
        delta = int(ev.quantity) - int(self.qty[ev.store_id, ev.product_id])
        self.qty[ev.store_id, ev.product_id] = ev.quantity
        self.version[ev.store_id] += 1
        return True, delta


class BatchWriter:
    """Background task that drains a bounded queue into SQLite in batches, via `flush_fn(conn, items)`.
    Used for inventory events and for online search logs."""

    def __init__(self, conn: sqlite3.Connection, flush_fn=db.apply_inventory_events, name: str = "inventory",
                 max_queue: int = 50_000, batch: int = 500, flush_s: float = 0.2, metrics=None):
        self.conn, self.flush_fn, self.name = conn, flush_fn, name
        self.queue: asyncio.Queue = asyncio.Queue(max_queue)
        self.batch, self.flush_s, self.metrics = batch, flush_s, metrics
        self._task: asyncio.Task | None = None
        self.persisted = 0

    def start(self):
        self._task = asyncio.create_task(self._run(), name=f"{self.name}-writer")

    def offer(self, item) -> bool:
        try:
            self.queue.put_nowait(item)
            return True
        except asyncio.QueueFull:
            return False

    async def _run(self):
        while True:
            first = await self.queue.get()
            items = [first]
            deadline = asyncio.get_running_loop().time() + self.flush_s
            while len(items) < self.batch:
                timeout = deadline - asyncio.get_running_loop().time()
                if timeout <= 0:
                    break
                try:
                    items.append(await asyncio.wait_for(self.queue.get(), timeout))
                except asyncio.TimeoutError:
                    break
            await self._flush(items)

    async def _flush(self, items):
        for attempt in range(3):
            try:
                await asyncio.to_thread(self.flush_fn, self.conn, items)
                self.persisted += len(items)
                if self.metrics:
                    self.metrics.inc("writer_items_persisted_total", len(items), writer=self.name)
                return
            except sqlite3.Error as e:
                log.warning("batch flush failed", extra={"fields": {"writer": self.name, "attempt": attempt,
                                                                    "error": str(e)}})
                await asyncio.sleep(0.05 * 2 ** attempt)
        log.error("dropping batch after retries", extra={"fields": {"writer": self.name, "n": len(items)}})
        if self.metrics:
            self.metrics.inc("writer_items_dropped_total", len(items), writer=self.name)

    async def drain_and_stop(self, timeout: float = 5.0):
        """Graceful shutdown: flush whatever is queued, then cancel."""
        items = []
        while not self.queue.empty():
            items.append(self.queue.get_nowait())
        if items:
            await asyncio.wait_for(self._flush(items), timeout)
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
