# How QuickRank works

One page per component: what it is, how it is built here, and where the evidence is. Real-data results
(Amazon ESCI) and simulated results (the dark-store world) are kept apart throughout; see
[EVALUATION.md](EVALUATION.md) for every number with its confidence interval and [DESIGN.md](DESIGN.md) for the
trade-offs.

```mermaid
flowchart TB
  subgraph Offline["Offline (GitHub Actions 'artifacts' workflow)"]
    ESCI[(Amazon ESCI<br/>1.2M products, human labels)] --> TR1[BM25 index · two-tower encoders · FAISS IVF · LightGBM LambdaMART]
    SIM[dark-store simulator<br/>3,355 SKUs · 24 stores · 4,000 shoppers] --> LOG[position-biased click logs] --> TR2[query classifier · encoder · IPW LambdaMART]
    TR1 & TR2 --> REL[(release artifacts-v2<br/>checksummed tarball)]
  end
  subgraph Online["Online"]
    U[shopper] --> SF[storefront<br/>Streamlit, public]
    U -.-> API[FastAPI service<br/>Docker, CI-tested, not public]
    SF & API --> ENG[SearchEngine: query understanding → hybrid retrieval → features → LambdaMART → stock rules]
    SF & API --> AS[shopping assistant: NLU → dialogue state → typed tools → grounded reply]
    AS --> ENG
    AS --> SHOP[Shop: stores, stock, cart, bill]
    REL --> ENG
  end
```

## Query understanding

Quick-commerce queries are short, transliterated and misspelt ("pyaaz 1kg", "amul buter 500g"). The query
pipeline normalises text, corrects spelling with a small SymSpell over the catalogue vocabulary, rewrites
Hinglish through a curated lexicon (pyaaz → onion, doodh → milk), parses pack sizes and brands, and predicts
the product type with a classifier trained on the simulated click logs. Code: `quickrank/text/`.

## Hybrid retrieval: BM25, a two-tower encoder, FAISS, RRF

- **BM25.** A lexical index (`quickrank/retrieval/bm25.py` for the store catalogue, `sparse_bm25.py`
  vectorised for 1.2M documents). It is custom on scikit-learn's `CountVectorizer` because ranking also needs
  pairwise BM25 scores as features; it is checked against a brute-force reference in the tests.
- **Two-tower embeddings.** Each tower embeds hashed word 1–2-grams and character 3–5-grams
  (`quickrank/models/featurizer.py`) with a sparse `EmbeddingBag`, then a small MLP head, into a 128-d unit
  vector (`quickrank/models/two_tower.py`). Training is a softmax over in-batch negatives plus a mined hard
  negative, with a learned temperature. No pretrained weights were available, so it learns from the labelled
  queries alone. Two encoders exist on the real track because the jobs differ: one for **re-ranking** features
  (cross-fitted to avoid stacking leakage) and one trained on 6x more queries for **full-corpus retrieval**.
- **FAISS.** Product vectors live in an IVF index; at nprobe 32 it returns 90% of the exact top 100 in about
  0.6 ms over 1.2M vectors (exact search: about 39 ms).
- **Fusion.** BM25 and dense candidates (plus a category channel in the store engine) are merged by reciprocal
  rank fusion, because their raw scores are on different, query-dependent scales; the raw scores still reach the
  ranker as features. Hybrid Recall@100 on ESCI is 0.4945 against 0.4554 for BM25 (+0.039, p < 0.001).

## Ranking: LightGBM LambdaMART

- **Real data.** LightGBM `lambdarank` over 25 features (per-field BM25, query coverage and phrase/brand/number
  matches, the cross-fitted two-tower cosine, lengths, and each score's gap and percentile within the query's
  list) scores 0.8448 NDCG on
  the 8,956 ESCI test queries (official KDD Cup metric; BM25: 0.8210). A from-scratch LambdaMART
  (`quickrank/ranking/`) scores 0.8442 on identical features (difference not significant), which validates the
  implementation.
- **Simulated clicks.** Click logs are position-biased. 5% of traffic is randomised to estimate the examination
  propensity (fitted exponent 0.998 against a simulator truth of 1.0), and the from-scratch LambdaMART trains
  on inverse-propensity-weighted pairs, which LightGBM's objective cannot do per pair. Personalisation features
  come from each shopper's history.
- **Stock is a rule, not a feature.** After scoring, anything the shopper's dark store cannot deliver is removed;
  an out-of-stock exact match comes back with in-stock substitutes. Out-of-stock items in the top 10 fall from 31%
  to 0% (simulated).

## The dark-store simulation

`quickrank/data/simulator.py` builds a seeded world: a catalogue of 3,355 SKUs over 66 product types with brands,
variants, pack sizes and prices (`pricing.py` prices packs per unit with a per-piece size table), 24 stores with
stock, and 4,000 shoppers with brand loyalty and some vegetarian. Shoppers search with realistic query forms
(typos, Hinglish, sizes, brand-only), see a ranked list, and click under a position-based examination model with
a hidden relevance gain. The protocol is temporal: days 0–9 train the query classifier and encoder, days 10–21
the ranker, days 22–23 validate, days 24–29 (5,000 sessions) are held out and never logged. It validates
*methods* (stock rules, debiasing, personalisation) under known assumptions, not real-world effect sizes. Known
data issues are caught by `quickrank/data/catalog_checks.py`: a pack-pricing units bug in release v2 (80 SKUs,
hidden by the storefront) and 24 non-veg "Chicken Instant Noodles" flagged vegetarian. A title guard withdraws
their veg flag at serving time, and the simulator is fixed for future releases. The guard is a consistency check,
not a classifier: it only withdraws flags, and it cannot see non-veg ingredients that a title doesn't name.

## The grounded shopping assistant

Details: [ASSISTANT.md](ASSISTANT.md). In short:

1. **NLU** (`understanding.py`, `planner.py`): the message becomes a validated `Plan`: intent, constraints and
   dialogue cues. The default planner is deterministic (rules over QuickRank's query understanding); an optional
   LLM planner may only return the same `Plan` JSON.
2. **Dialogue state tracking** (`agent.py`, `_resolve`): the plan is read against the conversation: the pending
   proposal, the last search/basket as executed, the lists shown, the last product proposed, a standing
   veg-only preference. "make it 400" re-runs the last basket with a new budget; "no I meant the other one"
   swaps the proposed product; "remove the milk" targets the cart.
3. **Typed tools** (`tools.py`): pydantic-validated functions over the engine and the shop. Only one mutates:
   `propose_cart_change` returns a proposal and a single-use **confirmation token** and changes nothing; only
   redeeming that token, on a turn that is a yes to that proposal, applies exactly those lines. Any other message
   withdraws the proposal; a Yes button carries its own proposal's token.
4. **Grounded replies** (`grounding.py`): replies are templates over tool results, then checked: every rupee
   amount and product title must come from the tools, and no unsupported attribute (protein, ratings, offers)
   may be asserted. A failing reply is never shown, and its proposal is withdrawn.

## Evaluation methodology

- **Real track (ESCI):** official split; query-disjoint validation by hashing; the test split scored once;
  official NDCG plus NDCG@10, MRR, recall; 95% bootstrap CIs and paired bootstrap tests
  (`quickrank/ranking/metrics.py`, verified against scikit-learn in `tests/test_metrics.py`).
- **Simulated track:** temporal split as above; every model compared on identical held-out sessions with paired
  bootstrap.
- **Assistant:** development sets kept apart from blind sets written by a separate agent from a brief and
  committed unread; the first run of a blind set is the generalisation number, scored for conversation
  correctness, request understanding, wrong products and cart safety ([ASSISTANT_EVAL.md](ASSISTANT_EVAL.md)).
- **Product:** a scripted browser journey (search → product page → cart → store switch → assistant → demo
  checkout) at desktop and mobile widths, in CI (`scripts/storefront_e2e.py`) and on the deployed app.

## Deployment architecture

- **Releases.** Models and reports are built by a manual GitHub Actions workflow and published as a checksummed
  release (`artifacts-v2`); code never trains in production.
- **Public demo.** Streamlit Community Cloud serves `demo/streamlit_app.py` from `main`: it downloads the release
  on first start, verifies its SHA-256, caches it, and serves the storefront and assistant with a torch-free
  engine (same models, NumPy inference). Measured on the deployed app: about 0.5–0.65 GB resident after full
  journeys, 1.3 GB peak during start-up, under a 3 GB container limit.
- **FastAPI service.** `quickrank/serving/app.py`: JWT scopes, rate limits, an L1/Redis candidate cache, an
  inventory event stream with idempotency keys, write-behind SQLite, Prometheus metrics, and the assistant under
  `/v1/assistant/*`. It is built into a Docker image and smoke-tested in CI on every push, but **not publicly
  deployed**: no free host without a payment card has the ~3.7 GB it needs ([DEPLOYMENT.md](DEPLOYMENT.md)).

## Limitations and simulated data

- Everything about stock, stores, shoppers, prices, delivery and orders is simulated, and labelled so in the UI;
  no payment or order happens. Only the ESCI catalogue and its relevance labels are real, and ESCI has no prices
  or images.
- No pretrained language models were used; the published ESCI leaders (0.90+) use large transformers.
- The assistant's rule planner fully handled about half of genuinely new conversations on its first blind run;
  the LLM planner is implemented but not evaluated.
- The demo is one worker with in-memory state; conversations and demo carts do not survive a restart.
