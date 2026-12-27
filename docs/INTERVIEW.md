# Explaining QuickRank in an interview

Every number here is from a report in the repository or the published `artifacts-v2` release. Simulated parts
are called simulated.

## The two-minute version

QuickRank is product search for quick commerce: a shopper types "doodh 1 litre" or "amul buter 500g" and gets
products that are relevant, **in stock at their dark store**, and ordered for them. Two parts:

1. **Real data.** On the Amazon Shopping Queries (ESCI) dataset (1.2M products, human relevance labels) I
   built hybrid retrieval (BM25 + a two-tower encoder over a FAISS IVF index, fused with RRF) and a LightGBM
   LambdaMART re-ranker. On the official ESCI ranking task (8,956 test queries) it scores NDCG 0.8448 vs
   0.8210 for BM25; end to end over the full catalogue, re-ranking lifts NDCG@10 from 0.1961 to 0.2357.
2. **A simulated dark-store world** for what ESCI lacks (stock, users, position-biased clicks): 24 stores,
   3,355 SKUs, 4,000 shoppers, 84,000 search sessions. A LambdaMART ranker trained on clicks with inverse
   propensity weighting, plus stock filtering, takes NDCG@10 from 0.5097 (stock-blind production baseline,
   31% out-of-stock in the top 10) to 0.8228, against a ceiling of 0.8688 for the same features on true labels.

Around it: a FastAPI service (JWT scopes, rate limits, Redis candidate cache, Prometheus metrics, write-behind
inventory stream; CI-tested in Docker, not publicly hosted), a public Streamlit storefront running the same
models without PyTorch, and a grounded, tool-using shopping assistant.

## The pipeline, end to end

```mermaid
flowchart LR
    Q[query] --> QU[query understanding<br/>spelling, Hinglish aliases,<br/>pack size, brand, category]
    QU --> B[BM25F]
    QU --> D[two-tower encoder<br/>-> FAISS IVF]
    B --> F[RRF fusion<br/>top 100]
    D --> F
    F --> S[stock at the shopper's store]
    S --> X[features: retrieval scores, query-type<br/>classifier, CTR/CVR, price, size/brand<br/>match, personal history]
    X --> L[LambdaMART<br/>IPW-trained on clicks]
    L --> R[results + substitutes for<br/>out-of-stock exact matches]
```

## Questions you should expect

**Why LambdaMART and not a neural ranker?** The features that matter here are heterogeneous (retrieval
scores, counts, ratios, user history) and gradient-boosted trees handle them well with little data and
fast CPU inference. On ESCI my own LambdaMART (0.8442) matches LightGBM's (0.8448), which is a useful check
that the implementation is correct. The obvious next step for relevance is a cross-encoder over the top 20;
I didn't have pretrained transformers in the build environment, and I say so in the README.

**Why hybrid retrieval?** Recall@100 over 1.2M products: BM25 0.4554, dense alone 0.3626, hybrid 0.4945.
They fail on different queries (BM25 on paraphrases, dense on exact model numbers and rare tokens), so fusing
them recovers both. I used RRF because it needs no score calibration between the two systems.

**How did you handle position bias?** Clicks on rank 1 are partly just rank 1. 5% of simulated traffic is
randomised, which gives an unbiased estimate of examination by rank; the estimated exponent is 0.998
against a true 1.0. Training pairs are weighted by inverse propensity. Measured effect: IPW beats the naive
click-trained ranker by +0.0098 NDCG@10 (p = 0.0005, paired bootstrap on 5,000 held-out sessions).

**The personalisation gain is only +0.0023. Is it worth it?** It's statistically significant but small,
because the simulator's shoppers mostly differ in brand loyalty and diet, and the query already carries most
of the intent. I report it rather than inflate it. The bigger wins are stock awareness (+0.3131 over the
stock-blind baseline) and the learned ranker over hybrid retrieval (+0.0294).

**How do you know the simulator results mean anything?** They validate the method under known assumptions,
not real-world effect sizes, and the docs say so. Two things keep them honest: models only see logged data
(queries, impressions, clicks, purchases); the hidden truth is used only to generate clicks and to score the
test days. And the real-data half (ESCI) carries the relevance claims.

**Tell me about a bug you found.** Testing the live storefront, I sorted "onion" by price and the top item was
"Apple 1 kg" at Rs 25,546. The simulator priced bigger packs by size ratio, comparing grams with pieces (1 kg
vs "4 pc" = x250). I fixed the conversion (explicit piece weights; mixing units without one raises an error),
wrote a catalogue validator (80 bad SKUs in the release, 0 after) and put it in CI, then retrained and compared
on identical sessions: 0.8228 → 0.8232, no regression. The surprising part: removing the price features
*improves* NDCG slightly (0.8237), because simulated shoppers never consider price. So the fix was about data
correctness and what shoppers see, not ranking metrics, and a claim of price-aware ranking would need
price-sensitive shoppers in the simulator first.

**How would you evaluate a new ranking model before deploying it?** Offline first: the same held-out sessions,
a paired bootstrap per system (that's what `scripts/compare_models.py` does), and guardrails beyond NDCG:
out-of-stock rate in the top 10, latency, data checks on the artifacts. Then shadow traffic (score both, serve
the old one) to compare feature distributions and latency. Then interleaving or an A/B test on a small share,
with a pre-registered metric (add-to-cart or orders per search) and a rollback plan: the release is versioned,
and switching back is two constants.

**What does "stock-aware" do exactly?** The shipped policy filters to in-stock items at the shopper's store,
after retrieval and before ranking features. Exact matches that are out of stock are reported separately with
substitutes: same type, nearest in embedding space, penalised for pack-size and price distance.

**How fast is it?** In-process dark-store search: p50 0.93 ms, p95 1.7 ms. The 1.2M-product catalogue search
in the live demo answers in 31–46 ms. The Streamlit demo serves memory-mapped indexes with NumPy encoders and
no PyTorch: 431 MB RSS.

**Why is the public demo Streamlit and not the FastAPI service?** No free host without a payment card could
run the 3.7 GB API image. I built a torch-free engine that returns the same results as the API's (checked
query by query, `scripts/compare_lite.py`) and deployed that. The API is tested in CI in Docker; I don't claim
it is publicly deployed.

**Where is the GenAI?** A shopping assistant that plans requests like "breakfast for 4 under Rs 300" or
"ingredients for paneer butter masala", follows the conversation ("make it 400", "no eggs, veg only", "no I
meant the other one", "remove the milk") and carries requests out with typed tools over the real engine and
cart. The design choice I'd defend: the LLM only *plans* (returns a validated JSON intent and constraints); it
never writes product facts. Replies are built from tool results and checked: every rupee amount and product
name must come from the tools, and claims about nutrition or health are blocked because the data has none.
The cart changes only through a single-use confirmation token after the shopper says yes to that proposal.

**How does it follow a conversation?** It's a classic NLU → dialogue state tracking → policy pipeline. The
planner turns each message into intent, constraints and *dialogue cues* (a budget change, a diet change, "the
other one", "bigger pack", a swap, a cart operation). A resolver then reads them against state: the pending
proposal, the last search or basket as executed, the lists shown and a standing veg-only preference. So "make
it 400" re-runs the last basket with a new budget; "bread 2 kar do" proposes a quantity change to the bread in
the cart. It's deterministic, and the resolved plan is in the trace, so every rewrite is inspectable.

**What does "explicit confirmation" mean exactly?** The proposal is answered by the very next message; anything
else withdraws it. Only a yes confirms ("haan", "ok", "theek hai, add kar do"). "add karo" alone could be a new
request, so it repeats the proposal and waits. The Yes button carries its own proposal's token, so it can't
confirm a newer one, and a typed or "pre-approved" token confirms nothing.

**But is it actually using an LLM?** By default, no: the default planner is deterministic and costs nothing,
and the LLM planner is optional, behind a provider-independent interface (Anthropic or any OpenAI-compatible
server), with validation, a retry, a timeout, a fallback to rules and token accounting. It's unit-tested with
a fake provider but hasn't been evaluated on a real model, because that needs an API key. I'd present it as
"LLM-ready, evaluated offline", not as an LLM product.

**How do you evaluate the assistant?** I separate development sets from **blind** sets. Blind sets are written
by a separate agent from a one-page brief, with no access to the code or the other sets, and committed unread
before they're run; the first run is the generalisation number. The scorer reports conversation correctness,
request-level understanding (intent + constraints + right products), wrong products, and cart safety (changed
without a confirmation, confirmation that changed nothing, cart contents after each turn). The latest blind set (53
conversations, 180 turns, weighted to diet conflicts, cart safety and quantities) was written after I froze the
code and run once: 28/53 conversations fully correct and 84.4% of requests understood, against 4/53 for `main`.
Once a shopper's veg setting was on, it held against every conflicting request. But three ways of saying "we're
vegetarian" weren't recognised at all, which caused all six dietary violations and the one unsafe change (an
egg-curry basket the shopper then said "ok" to). I report that rather than tune on the set, and I report scorer
fixes separately from the official number.

**Why not just tune until everything passes?** Because then the number measures the test, not the system. Every
blind set is used once for measurement and then becomes development data; the honest figure is always the first
run, and the next measurement needs a new set.

**Why does the corrected price data matter if it doesn't improve NDCG?** Because ranking metrics aren't the
only thing prices drive. Shoppers see prices, unit prices, budget filters, price sorting, basket totals, free-
delivery thresholds and the assistant's budget fitting; a Rs 25,546 apple pack broke all of them. Substitutes
penalise price distance, so wrong prices made wrong substitutes for those SKUs. And a model trained on a
distorted feature would carry that distortion into any future world where price does matter. The simulator
not modelling price-sensitive shoppers is itself the finding: it's why the fix can't move NDCG here.

**What would you do next?** A cross-encoder re-ranker for relevance; price-sensitive shoppers in the simulator
so price features can be evaluated; an LLM planner evaluated on a fresh blind set (the rule planner still fully handles only about half of new
conversations);
multi-worker serving with shared inventory (DESIGN §8).
