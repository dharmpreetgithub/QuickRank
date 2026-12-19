-- QuickRank relational schema (SQLite dialect; types and constraints map 1:1 to PostgreSQL).
-- Catalog and inventory are the system of record; search logs feed training.
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS stores (
    store_id   INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE,
    city       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS categories (
    category_id INTEGER PRIMARY KEY,
    key         TEXT NOT NULL UNIQUE,
    display     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS product_types (
    type_id     INTEGER PRIMARY KEY,
    key         TEXT NOT NULL UNIQUE,
    display     TEXT NOT NULL,
    category_id INTEGER NOT NULL REFERENCES categories(category_id)
);

CREATE TABLE IF NOT EXISTS brands (
    brand_id INTEGER PRIMARY KEY,
    name     TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS products (
    product_id INTEGER PRIMARY KEY,
    title      TEXT NOT NULL,
    brand_id   INTEGER NOT NULL REFERENCES brands(brand_id),
    type_id    INTEGER NOT NULL REFERENCES product_types(type_id),
    variant    TEXT NOT NULL,
    size_text  TEXT NOT NULL,
    size_base  REAL NOT NULL CHECK (size_base > 0),
    size_unit  TEXT NOT NULL CHECK (size_unit IN ('ml', 'g', 'pc')),
    price_inr  REAL NOT NULL CHECK (price_inr > 0),
    is_veg     INTEGER NOT NULL CHECK (is_veg IN (0, 1)),
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_products_type ON products(type_id);
CREATE INDEX IF NOT EXISTS idx_products_brand ON products(brand_id);

-- Per dark-store stock. `version` is a monotonically increasing counter used for
-- optimistic concurrency and for invalidating store-scoped caches.
CREATE TABLE IF NOT EXISTS inventory (
    store_id   INTEGER NOT NULL REFERENCES stores(store_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    quantity   INTEGER NOT NULL CHECK (quantity >= 0),
    version    INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (store_id, product_id)
) WITHOUT ROWID;

-- Append-only audit trail of stock changes received from the warehouse system.
CREATE TABLE IF NOT EXISTS inventory_events (
    event_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT UNIQUE,
    store_id       INTEGER NOT NULL REFERENCES stores(store_id),
    product_id     INTEGER NOT NULL REFERENCES products(product_id),
    delta          INTEGER NOT NULL,
    quantity_after INTEGER NOT NULL,
    received_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inv_events_store ON inventory_events(store_id, received_at);

CREATE TABLE IF NOT EXISTS users (
    user_id    INTEGER PRIMARY KEY,
    home_store INTEGER NOT NULL REFERENCES stores(store_id)
);

-- Service credentials. Secrets are stored as scrypt hashes, never in clear text.
CREATE TABLE IF NOT EXISTS api_clients (
    client_id   TEXT PRIMARY KEY,
    secret_hash BLOB NOT NULL,
    salt        BLOB NOT NULL,
    scopes      TEXT NOT NULL,
    user_id     INTEGER REFERENCES users(user_id),
    disabled    INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS search_sessions (
    session_id INTEGER PRIMARY KEY,
    day        INTEGER NOT NULL,
    user_id    INTEGER REFERENCES users(user_id),
    store_id   INTEGER NOT NULL REFERENCES stores(store_id),
    query      TEXT NOT NULL,
    policy     TEXT NOT NULL,
    randomized INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_sessions_day ON search_sessions(day);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON search_sessions(user_id, day);

CREATE TABLE IF NOT EXISTS impressions (
    session_id INTEGER NOT NULL REFERENCES search_sessions(session_id),
    rank       INTEGER NOT NULL CHECK (rank >= 1),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    clicked    INTEGER NOT NULL CHECK (clicked IN (0, 1)),
    purchased  INTEGER NOT NULL CHECK (purchased IN (0, 1)),
    PRIMARY KEY (session_id, rank)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_impressions_product ON impressions(product_id);

CREATE TABLE IF NOT EXISTS model_registry (
    model_id     TEXT PRIMARY KEY,
    kind         TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    artifact_sha TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    is_active    INTEGER NOT NULL DEFAULT 0
);
