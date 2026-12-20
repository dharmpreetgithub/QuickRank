"""Client-credentials auth: scrypt-hashed secrets in the DB, short-lived HS256 JWTs, scope checks."""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
import time

import jwt

SCRYPT = dict(n=2 ** 14, r=8, p=1, dklen=32)


def hash_secret(secret: str, salt: bytes | None = None) -> tuple[bytes, bytes]:
    salt = salt or os.urandom(16)
    return hashlib.scrypt(secret.encode(), salt=salt, **SCRYPT), salt


def create_client(conn: sqlite3.Connection, client_id: str, scopes: list[str], user_id: int | None = None,
                  secret: str | None = None) -> str:
    secret = secret or secrets.token_urlsafe(24)
    h, salt = hash_secret(secret)
    conn.execute("INSERT OR REPLACE INTO api_clients(client_id, secret_hash, salt, scopes, user_id, disabled)"
                 " VALUES (?,?,?,?,?,0)", (client_id, h, salt, " ".join(sorted(scopes)), user_id))
    return secret


def verify_client(conn: sqlite3.Connection, client_id: str, secret: str) -> dict | None:
    row = conn.execute("SELECT secret_hash, salt, scopes, user_id, disabled FROM api_clients WHERE client_id=?",
                       (client_id,)).fetchone()
    if row is None:
        hash_secret(secret, b"\0" * 16)        # equalise timing for unknown clients
        return None
    h, salt, scopes, user_id, disabled = row
    cand, _ = hash_secret(secret, salt)
    if disabled or not hmac.compare_digest(cand, h):
        return None
    return {"client_id": client_id, "scopes": scopes.split(), "user_id": user_id}


class TokenIssuer:
    def __init__(self, secret: str, ttl_s: int = 900, issuer: str = "quickrank"):
        if len(secret) < 32:
            raise ValueError("JWT secret must be at least 32 characters")
        self.secret, self.ttl, self.issuer = secret, ttl_s, issuer

    def issue(self, principal: dict) -> str:
        now = int(time.time())
        claims = {"sub": principal["client_id"], "scope": " ".join(principal["scopes"]), "iat": now,
                  "exp": now + self.ttl, "iss": self.issuer}
        if principal.get("user_id") is not None:
            claims["uid"] = int(principal["user_id"])
        return jwt.encode(claims, self.secret, algorithm="HS256")

    def verify(self, token: str) -> dict:
        """Raises jwt.InvalidTokenError on any problem (signature, expiry, issuer, algorithm)."""
        return jwt.decode(token, self.secret, algorithms=["HS256"], issuer=self.issuer,
                          options={"require": ["exp", "iat", "sub"]})
