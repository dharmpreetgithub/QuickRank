# Data model

## Relational schema (`quickrank/storage/schema.sql`)

SQLite in WAL mode, so readers never block the inventory writer. The types and constraints are portable to
PostgreSQL. All writes are parameterised.

```mermaid
erDiagram
  categories ||--o{ product_types : contains
  product_types ||--o{ products : "is type of"
  brands ||--o{ products : makes
  stores ||--o{ inventory : stocks
  products ||--o{ inventory : "stocked as"
  stores ||--o{ inventory_events : receives
  stores ||--o{ users : "home store of"
  users ||--o{ search_sessions : searches
  search_sessions ||--o{ impressions : shows
  products ||--o{ impressions : "shown as"
  users ||--o{ api_clients : "acts for"

  products { int product_id PK
             text title
             int brand_id FK
             int type_id FK
             text variant
             real size_base "CHECK > 0, canonical ml/g/pc"
             real price_inr "CHECK > 0"
             int is_veg }
  inventory { int store_id PK
              int product_id PK
              int quantity "CHECK >= 0"
              int version "optimistic concurrency" }
  inventory_events { int event_id PK
                     text idempotency_key "UNIQUE"
                     int delta
                     int quantity_after }
  search_sessions { int session_id PK
                    int day
                    text query
                    text policy "v0 / v1 / online:model:ranker"
                    int randomized "propensity slice" }
  impressions { int session_id PK
                int rank PK
                int product_id FK
                int clicked
                int purchased }
  api_clients { text client_id PK
                blob secret_hash "scrypt"
                text scopes }
  model_registry { text model_id PK
                   text artifact_sha
                   text metrics_json
                   int is_active }
```

| Table | Written by | Read by | Why it exists |
|---|---|---|---|
| `products`, `brands`, `product_types`, `categories` | catalog load | engine startup | the catalog is the system of record |
| `inventory` | inventory write-behind | startup (stock matrix) | durable stock per (store, product); `version` bumps per change |
| `inventory_events` | inventory write-behind | audits, replay | append-only; `UNIQUE(idempotency_key)` makes redelivery harmless |
| `search_sessions`, `impressions` | simulator logging, online search log | training pipeline | the click logs the ranker is trained on |
| `api_clients` | `scripts/create_client.py` | `/v1/auth/token` | service credentials, never stored in plain text |
| `model_registry` | pipeline | ops | artifact hash and metrics for each trained model; one marked active |

## In-memory serving state

| Structure | Shape | Updated by | Read by |
|---|---|---|---|
| stock matrix | `int32[n_stores, n_products]` | inventory events (O(1) per event) | every search (`qty[store] > 0`) |
| behaviour stats | per-product debiased CTR/CVR, per-user brand/category affinity | pipeline replay (point-in-time) | ranking features |
| candidate cache | normalised query → candidate arrays (binary codec) | retrieval on miss | search; L1 in-process LRU/TTL, L2 Redis |

## ESCI (real-data track) tables

| File | Rows | Contents |
|---|---|---|
| `data/esci/task1.parquet` | 601,354 pairs, 29,844 queries | official Task 1 (US, small version) pairs + product text + `subset` (train / val / test) |
| `data/esci/corpus.parquet` | 1,215,854 products | every US product: id, title, brand, colour |
| `artifacts/catalog/*` | — | deployable index: BM25 matrices, FAISS IVF, two-tower weights, serving ranker |

The validation split is 10% of official-train queries, chosen by hashing the query id, so it is
deterministic and query-disjoint. The official test split is used only for reported numbers.
