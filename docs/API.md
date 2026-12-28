# API reference

The service publishes an OpenAPI 3 document at `/openapi.json` and interactive docs at `/docs`. This page
gives the contract and the reasons behind it.

## Authentication

| Flow | Endpoint | Who uses it | Scopes granted |
|---|---|---|---|
| Client credentials | `POST /v1/auth/token` | backend services, the warehouse system | as stored for the client (`search:read`, `inventory:write`) |
| Demo token | `POST /v1/demo/token` | the public demo page | `search:read`, `inventory:demo` (demo store only) |

Tokens are HS256 JWTs. They expire after 15 minutes, carry `sub`, `scope`, `iat`, `exp`, `iss`, and an
optional `uid` (shopper id, used for personalisation). The algorithm is pinned on verification, and
`alg: none` is rejected. Client secrets are stored as scrypt hashes and compared in constant time. Demo
tokens are rate-limited per client IP (burst 10, 1 per second).

```bash
curl -s -X POST localhost:8000/v1/auth/token -H 'content-type: application/json' \
     -d '{"client_id":"app","client_secret":"..."}'
# {"access_token":"eyJ...","token_type":"Bearer","expires_in":900}
```

## Errors

Every error has the same shape. Status codes: 401 (missing or invalid token), 403 (missing scope), 404,
422 (validation), 429 (rate limited, with `Retry-After`), 503 (queue full, with `Retry-After`).

```json
{"error": {"code": "rate_limited", "message": "too many requests"}}
```

## Quick-commerce search

`GET /v1/search?q=&store_id=&limit=20&ranker=ltr&debug=false` (scope `search:read`)

| Parameter | Rule | Notes |
|---|---|---|
| `q` | 1-100 chars | free text; Hinglish, typos and pack sizes are handled |
| `store_id` | existing dark store | stock is applied per store |
| `limit` | 1-50 | |
| `ranker` | `ltr` (default) or `hybrid` | `hybrid` = first-stage RRF order, for side-by-side comparison |
| `debug` | bool | adds per-stage timings and the candidate count |

Response (abridged):
```json
{
  "search_id": 10000123, "query": "doodh 1 litre", "store_id": 3, "ranker": "ltr",
  "results": [{"product_id": 51, "title": "Lalpure Toned Milk 1 l", "brand": "Lalpure", "category": "dairy",
               "price_inr": 54.0, "size": "1 l", "veg": true, "in_stock": true, "score": 1.83}],
  "unavailable_matches": [{"product_id": 49, "title": "...", "in_stock": false, "substitutes": [ ... ]}],
  "query_understanding": {"rewritten": "milk", "corrections": {}, "size": {"value": 1000.0, "unit": "ml"},
                          "brands": [], "category": null},
  "cache_hit": false, "degraded": null,
  "timings_ms": {"query_understanding": 0.03, "retrieval": 0.6, "features": 0.9, "model": 0.15, "total": 3.1}
}
```
`degraded` is `ranking_skipped_budget`, `timeout` or `ranking_error` when a fallback path served the request.
The request still succeeds, with in-stock results in first-stage order.

`GET /v1/products/{id}/substitutes?store_id=` returns in-stock alternatives of the same product type,
ordered by embedding similarity with penalties for pack-size and price distance.

## Inventory stream

`POST /v1/inventory/events` (scope `inventory:write`, or `inventory:demo` for store 0 only) returns 202.

```json
{"events": [{"store_id": 2, "product_id": 51, "quantity": 0, "idempotency_key": "wms-88123"}]}
```
- Up to 1000 events per call. Each one applies to the in-memory stock matrix at once, so the next search
  reflects it.
- Persistence is write-behind: batched, retried, and made idempotent by the `UNIQUE` idempotency key.
- A duplicate key is counted in `duplicates` and not applied again.
- When the persistence queue is full the API returns 503 with `Retry-After`, so the producer backs off
  instead of losing data.
- Demo-token changes stay in memory only and are reset by `POST /v1/demo/reset`.

## Real-catalog search (Amazon ESCI)

`GET /v1/catalog/search?q=&k=20` (scope `search:read`). This returns 404 when the deployment has no
catalog index loaded.

```json
{"query": "wireless earbuds for running", "n_candidates": 371, "model": "lightgbm_lambdamart",
 "timings_ms": {"bm25": 21.0, "dense": 3.1, "fuse": 0.4, "rerank": 6.2, "total": 31.0},
 "results": [{"product_id": "B08...", "title": "...", "brand": "...", "color": "...", "score": 2.4,
              "retrieved_by": ["bm25", "dense"]}]}
```

## Shopping assistant

Scope `search:read`. A conversation belongs to the token's client; another client gets 404 for it. Each
conversation has a demo cart (nothing is ordered or charged) and reads live inventory, so stock events posted
above are seen on the next message. Design and evaluation: [ASSISTANT.md](ASSISTANT.md).

| endpoint | body | returns |
|---|---|---|
| `POST /v1/assistant/conversations` | `{"store_id": 4}` | `201 {"conversation_id", "store_id", "store", "planner", "note"}` |
| `POST /v1/assistant/conversations/{id}/messages` | `{"text": "breakfast for 4 under 300"}` (1–300 chars); optional `"confirmation": "cnf-…"` confirms only that proposal (a Yes button) | `{"reply", "products", "proposal", "cart", "plan", "trace", "grounding", "usage", "ms"}` |
| `GET /v1/assistant/conversations/{id}/cart` | | `{"items", "count", "subtotal", "delivery_fee", "total", "to_free"}` |
| `GET /v1/assistant/tools` | | the tools with descriptions and JSON input schemas (`propose_cart_change` is the only one that mutates, and only with a token; `add_to_cart` is its older add-only name) |

```bash
CID=$(curl -s -X POST $API/v1/assistant/conversations -H "authorization: Bearer $TOKEN" \
      -H 'content-type: application/json' -d '{"store_id": 4}' | jq -r .conversation_id)
curl -s -X POST $API/v1/assistant/conversations/$CID/messages -H "authorization: Bearer $TOKEN" \
     -H 'content-type: application/json' -d '{"text": "add the first one"}' | jq '.proposal, .trace'
# -> a proposal with a confirmation token; nothing is in the cart until the next message is "yes"
```

`trace` lists every tool call (`tool`, `args`, `ok`, `ms`, `summary` or `error`); `grounding.grounded` is
false only if the reply could not be verified, in which case `reply` is a safe fallback message.

## Operations

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | liveness: the process is serving |
| `GET /readyz` | readiness: model loaded, DB reachable, Redis circuit-breaker state; 503 if not ready |
| `GET /metrics` | Prometheus: request counts and latency histograms by route, per-stage search latency, cache hit/miss by layer, degradations, rate-limit rejections, write-behind queue depth and drops |
| `GET /v1/meta` | public demo metadata: stores, personas (no user ids), bundled evaluation reports |

Every response carries `x-request-id` (taken from the request header if present) and `server-timing`.
Logs are JSON lines that include the request id.
