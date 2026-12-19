"""SQLite access layer: schema migration, bulk loads and the queries the service needs.

SQLite runs in WAL mode so the API's readers never block the inventory writer.
All statements are parameterised.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = Path(__file__).with_name("schema.sql")
SCHEMA_VERSION = 1


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def connect(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA.read_text())
    cur = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
    if cur is None or cur < SCHEMA_VERSION:
        conn.execute("INSERT OR REPLACE INTO schema_version VALUES (?, ?)", (SCHEMA_VERSION, now()))


def load_world(conn: sqlite3.Connection, world, stock_day: int, seed: int = 3) -> None:
    """Persist the observable part of a simulated world (no hidden truth)."""
    p = world.products
    ts = now()
    conn.execute("BEGIN")
    conn.executemany("INSERT OR REPLACE INTO stores VALUES (?,?,?)",
                     world.stores[["store_id", "name", "city"]].itertuples(index=False))
    from quickrank.data.catalog_spec import CATEGORY_DISPLAY
    conn.executemany("INSERT OR REPLACE INTO categories VALUES (?,?,?)",
                     [(i, c, CATEGORY_DISPLAY[c]) for i, c in enumerate(world.categories)])
    conn.executemany("INSERT OR REPLACE INTO product_types VALUES (?,?,?,?)",
                     [(i, t, world.type_meta[t]["display"], world.categories.index(world.type_meta[t]["cat"]))
                      for i, t in enumerate(world.types)])
    conn.executemany("INSERT OR REPLACE INTO brands VALUES (?,?)", list(enumerate(world.brands)))
    conn.executemany("INSERT OR REPLACE INTO products VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                     [(int(r.product_id), r.title, int(r.brand_id), int(r.type_id), r.variant, r.size_text,
                       float(r.size_base), r.size_unit, float(r.price), int(r.veg), ts) for r in p.itertuples()])
    conn.executemany("INSERT OR REPLACE INTO users VALUES (?,?)",
                     world.users[["user_id", "home_store"]].astype(int).itertuples(index=False))
    rng = np.random.default_rng(seed)
    rows = []
    for s in world.stores.store_id.values:
        st = world.in_stock(stock_day, int(s))
        carried = np.flatnonzero(world.assortment[s])
        qty = np.where(st[carried], rng.integers(1, 40, len(carried)), 0)
        rows.extend((int(s), int(pid), int(q), 0, ts) for pid, q in zip(carried, qty))
    conn.executemany("INSERT OR REPLACE INTO inventory VALUES (?,?,?,?,?)", rows)
    conn.execute("COMMIT")


def write_logs(conn: sqlite3.Connection, sessions: pd.DataFrame, impressions: pd.DataFrame, policy: str) -> None:
    conn.execute("BEGIN")
    conn.executemany("INSERT OR REPLACE INTO search_sessions VALUES (?,?,?,?,?,?,?)",
                     [(int(r.session_id), int(r.day), int(r.user_id), int(r.store_id), r.query, policy,
                       int(r.randomized)) for r in sessions.itertuples()])
    conn.executemany("INSERT OR REPLACE INTO impressions VALUES (?,?,?,?,?)",
                     impressions[["session_id", "rank", "product_id", "clicked", "purchased"]]
                     .astype(int).itertuples(index=False))
    conn.execute("COMMIT")


def read_products(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        """SELECT p.product_id, p.title, p.brand_id, b.name AS brand, p.type_id, t.display AS type_display,
                  t.key AS type_key, t.category_id AS cat_id, c.key AS category, c.display AS category_display,
                  p.variant, p.size_text, p.size_base, p.size_unit, p.price_inr AS price, p.is_veg AS veg
           FROM products p JOIN brands b USING (brand_id) JOIN product_types t USING (type_id)
           JOIN categories c ON c.category_id = t.category_id ORDER BY p.product_id""", conn)


def read_logs(conn: sqlite3.Connection, day_from: int, day_to: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = pd.read_sql_query("SELECT * FROM search_sessions WHERE day BETWEEN ? AND ? ORDER BY session_id", conn,
                          params=(day_from, day_to))
    i = pd.read_sql_query(
        """SELECT i.* FROM impressions i JOIN search_sessions s USING (session_id)
           WHERE s.day BETWEEN ? AND ? ORDER BY i.session_id, i.rank""", conn, params=(day_from, day_to))
    return s, i


def read_inventory(conn: sqlite3.Connection, n_stores: int, n_products: int) -> tuple[np.ndarray, np.ndarray]:
    qty = np.zeros((n_stores, n_products), dtype=np.int32)
    ver = np.zeros(n_stores, dtype=np.int64)
    for s, p, q, v in conn.execute("SELECT store_id, product_id, quantity, version FROM inventory"):
        qty[s, p] = q
        ver[s] = max(ver[s], v)
    return qty, ver


def apply_inventory_events(conn: sqlite3.Connection, events: list[tuple[str | None, int, int, int, int]]) -> None:
    """events: (idempotency_key, store_id, product_id, delta, quantity_after). One transaction per batch."""
    ts = now()
    conn.execute("BEGIN")
    try:
        for key, s, p, d, q in events:
            cur = conn.execute("INSERT OR IGNORE INTO inventory_events(idempotency_key, store_id, product_id, delta,"
                               " quantity_after, received_at) VALUES (?,?,?,?,?,?)", (key, s, p, d, q, ts))
            if cur.rowcount == 0:
                continue   # duplicate delivery
            conn.execute("""INSERT INTO inventory(store_id, product_id, quantity, version, updated_at)
                            VALUES (?,?,?,1,?)
                            ON CONFLICT(store_id, product_id) DO UPDATE SET
                              quantity = excluded.quantity, version = inventory.version + 1,
                              updated_at = excluded.updated_at""", (s, p, q, ts))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def write_online_searches(conn: sqlite3.Connection, items: list[tuple]) -> None:
    """items: (session_id, user_id, store_id, query, policy, [product ids shown]). Clicks arrive later."""
    conn.execute("BEGIN")
    try:
        for sid, uid, store, q, policy, shown in items:
            conn.execute("INSERT OR IGNORE INTO search_sessions VALUES (?,?,?,?,?,?,?)",
                         (sid, -1, uid, store, q, policy, 0))
            conn.executemany("INSERT OR IGNORE INTO impressions VALUES (?,?,?,0,0)",
                             [(sid, k + 1, int(p)) for k, p in enumerate(shown)])
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
