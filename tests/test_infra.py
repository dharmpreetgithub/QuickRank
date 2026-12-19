import asyncio
import shutil
import socket
import subprocess
import time

import numpy as np
import pytest

from quickrank.retrieval.hybrid import Candidates
from quickrank.serving.auth import TokenIssuer, create_client, verify_client
from quickrank.serving.cache import CandidateCache, CircuitBreaker, LocalTTLCache, decode_candidates, encode_candidates
from quickrank.serving.ratelimit import TokenBucket
from quickrank.serving.resp import AsyncRedis, RedisError
from quickrank.storage import db


def _cand(n=5):
    r = np.random.default_rng(0)
    return Candidates(np.arange(n), r.random(n), r.random(n), np.arange(n), r.random(n), np.arange(n),
                      r.random(8).astype(np.float32))


def test_candidate_codec_roundtrip():
    c = _cand()
    d = decode_candidates(encode_candidates(c))
    for f in ("ids", "rrf", "bm25", "bm25_rank", "dense", "dense_rank", "qvec"):
        np.testing.assert_array_equal(getattr(c, f), getattr(d, f))
    with pytest.raises(ValueError):
        decode_candidates(b"nope" + b"\0" * 20)


def test_lru_ttl_cache():
    c = LocalTTLCache(max_items=2, ttl_s=0.05)
    c.set("a", 1); c.set("b", 2); c.get("a"); c.set("c", 3)
    assert c.get("b") is None and c.get("a") == 1      # b was least recently used
    time.sleep(0.06)
    assert c.get("a") is None


def test_circuit_breaker_opens_and_half_opens():
    b = CircuitBreaker(threshold=2, cooldown_s=0.05)
    b.failure(); assert b.allow()
    b.failure(); assert not b.allow() and b.state == "open"
    time.sleep(0.06); assert b.state == "half_open" and b.allow()
    b.failure(); assert b.state == "open"
    time.sleep(0.06); b.success(); assert b.state == "closed"


def test_token_bucket():
    tb = TokenBucket(rate_per_s=1, burst=2)
    assert tb.allow("u", 0.0)[0] and tb.allow("u", 0.0)[0]
    ok, wait = tb.allow("u", 0.0)
    assert not ok and wait == pytest.approx(1.0)
    assert tb.allow("u", 1.01)[0]
    assert tb.allow("other", 0.0)[0]


def test_jwt_issue_verify_and_reject():
    import jwt
    iss = TokenIssuer("x" * 40, ttl_s=60)
    tok = iss.issue({"client_id": "c", "scopes": ["search:read"], "user_id": 3})
    claims = iss.verify(tok)
    assert claims["uid"] == 3 and claims["scope"] == "search:read"
    with pytest.raises(jwt.InvalidTokenError):
        TokenIssuer("y" * 40).verify(tok)                                  # wrong key
    expired = TokenIssuer("x" * 40, ttl_s=-10).issue({"client_id": "c", "scopes": []})
    with pytest.raises(jwt.ExpiredSignatureError):
        iss.verify(expired)
    none_alg = jwt.encode({"sub": "c", "exp": 2 ** 31, "iat": 0, "iss": "quickrank"}, key=None, algorithm="none")
    with pytest.raises(jwt.InvalidTokenError):
        iss.verify(none_alg)
    with pytest.raises(ValueError):
        TokenIssuer("short")


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    db.migrate(c)
    c.execute("INSERT INTO stores VALUES (0,'s0','x')")
    c.execute("INSERT INTO categories VALUES (0,'c','C')")
    c.execute("INSERT INTO product_types VALUES (0,'t','T',0)")
    c.execute("INSERT INTO brands VALUES (0,'b')")
    c.execute("INSERT INTO products VALUES (0,'b milk',0,0,'v','1 l',1000,'ml',50,1,'now')")
    return c


def test_client_secret_hashing(conn):
    secret = create_client(conn, "app", ["search:read"], None)
    stored = conn.execute("SELECT secret_hash FROM api_clients").fetchone()[0]
    assert secret.encode() not in stored
    assert verify_client(conn, "app", secret)["scopes"] == ["search:read"]
    assert verify_client(conn, "app", "wrong") is None
    assert verify_client(conn, "ghost", secret) is None


def test_inventory_events_idempotent_and_versioned(conn):
    db.apply_inventory_events(conn, [("k1", 0, 0, 5, 5), ("k1", 0, 0, 5, 5), ("k2", 0, 0, -5, 0)])
    q, v = conn.execute("SELECT quantity, version FROM inventory").fetchone()
    assert q == 0 and v == 2
    assert conn.execute("SELECT COUNT(*) FROM inventory_events").fetchone()[0] == 2


def test_schema_constraints(conn):
    import sqlite3
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO products VALUES (1,'x',0,0,'v','1',1,'ml',-5,1,'now')")   # negative price
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO inventory VALUES (0, 999, 1, 0, 'now')")                # FK violation


# -------------------------------------------------------------- real Redis
@pytest.fixture(scope="module")
def redis_port():
    if not shutil.which("redis-server"):
        pytest.skip("redis-server not installed")
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    p = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"],
                         stdout=subprocess.DEVNULL)
    time.sleep(0.3)
    yield port
    p.terminate(); p.wait()


def test_resp_client_against_real_redis(redis_port):
    async def go():
        r = AsyncRedis("127.0.0.1", redis_port, timeout=0.5)
        assert await r.ping()
        await r.set("k", b"\x00\x01binary\r\n", ex=10)
        assert await r.get("k") == b"\x00\x01binary\r\n"
        assert await r.get("missing") is None
        assert await r.delete("k") == 1
        with pytest.raises(RedisError):
            await r.execute("NOPE")
        assert await r.ping()          # reconnects after the error
        await r.close()
    asyncio.run(go())


def test_two_tier_cache_with_redis_and_failover(redis_port):
    async def go():
        c1 = CandidateCache("v1", AsyncRedis("127.0.0.1", redis_port, timeout=0.5))
        await c1.set("milk", _cand())
        c2 = CandidateCache("v1", AsyncRedis("127.0.0.1", redis_port, timeout=0.5))  # fresh L1, shared L2
        got = await c2.get("milk")
        assert got is not None and list(got.ids) == list(range(5))
        dead = CandidateCache("v1", AsyncRedis("127.0.0.1", 1, timeout=0.05))      # nothing listens on port 1
        for _ in range(6):
            assert await dead.get("x") is None
        assert dead.breaker.state == "open"
        await dead.set("y", _cand())                                               # L1 still works
        assert await dead.get("y") is not None
    asyncio.run(go())
