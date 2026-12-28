# M3: search and recommendation intelligence, measured against the v2 baseline

Everything here runs on release `artifacts-v2` with no retraining. The baseline is the shipped system
("quickrank": hybrid retrieval + IPW LambdaMART + stock filter) on the same 5,000 held-out simulated sessions
(seed 0, test days 24-29) and the same hidden labels as `quickrank/evaluate.py`: NDCG@10 0.8228. These are
simulated shoppers. The results show whether a change helps under the simulator's assumptions, not how real
shoppers would respond.

## Shipped: romanisation variants in query understanding (+0.0045 NDCG@10)

Romanised Hindi has no fixed spelling. The query "dudh" means doodh (milk), "jira" means jeera, "baisan"
means besan. The lexicon only knew one spelling, and the spelling corrector then "fixed" the others into
unrelated words: baisan became bartan, chini became tea, tooth paste became milk pasta.

The change (`quickrank/text/query_understanding.py`) has two parts:

- **Spelling variants.** A token that isn't in the catalogue vocabulary is rewritten using up to two common
  romanisation substitutions (oo/u, ee/i, aa/a, ai/e, w/v, ph/f, dh/d and similar). The rewrite is kept only if
  it produces a known word. Lexicon words come first, then fewer substitutions. Known words are never touched.
- **Split words.** Two adjacent tokens are joined when the joined form is a catalogue word and the parts are not
  both catalogue words: "tooth paste" becomes toothpaste, "dish wash" becomes dishwash.

| Sessions | Baseline | With variants | Δ (95% CI) | p |
|---|---|---|---|---|
| test days 24-29, all 5,000 | 0.8228 | **0.8273** | +0.0045 (+0.0029 to +0.0063) | 0.0005 |
| … unseen Hinglish spellings (399) | 0.6989 | **0.7553** | +0.0564 (+0.0368 to +0.0779) | 0.0005 |
| … every other query form | unchanged | unchanged | 0.0000 | |
| days 0-9, all 5,000 (check) | 0.8227 | 0.8264 | +0.0037 (+0.0024 to +0.0053) | 0.0005 |
| … unseen Hinglish spellings (389) | 0.6990 | 0.7467 | +0.0477 (+0.0307 to +0.0679) | |

Latency is unchanged: about 0.9 ms p50 for understanding, retrieval and ranking together, on this 2-vCPU machine.

**Caveat.** I chose the substitution rules after looking at failing queries from the test days. They are general
romanisation rules, not a word list, and the gain repeats on days 0-9, which I had not looked at. But the
simulator's unseen spellings were also written by hand, and real shoppers misspell in more ways, so read the
+0.056 on unseen spellings as an upper estimate. A real deployment would measure it on its own query logs.

Raw numbers: `docs/ROMANIZATION_EVAL_TEST_DAYS.json`, `docs/ROMANIZATION_EVAL_DAYS_0_9.json`. To reproduce:
`scripts/eval_search_variant.py --romanize` (add `--days 0 9` for the check).

## Not shipped: larger candidate sets for category queries

Category-style queries ("snacks", "dairy products", "kirana") are the weakest segment, at NDCG@10 0.575. I tested
query-time changes on them only:

| Variant (category queries only) | Candidate recall | NDCG@10 | Δ (95% CI) |
|---|---|---|---|
| baseline: 60 category candidates, re-rank top 60 | 0.634 | 0.5751 | |
| re-rank top 200 | 0.634 | 0.5751 | 0.0000 |
| 300 category candidates | 0.696 | 0.5725 | −0.0026 (−0.0052 to 0.0000) |
| 300 category candidates, 300 out, re-rank 200 | 0.857 | 0.5726 | −0.0025 (−0.0050 to +0.0001) |

More candidates raise recall from 0.63 to 0.86 but do not move NDCG@10. A category query has 100–300 equally
relevant products, and what separates them is each shopper's hidden brand and diet preference. Even
LambdaMART trained on the true labels reaches only 0.623 on these queries, so the possible gain is about
+0.05 and would need retraining, not a query-time change. Nothing was shipped here.

## Not shipped: co-purchase and buy-again recommendations

`quickrank/recommend/copurchase.py` (item and type co-occurrence, cosine-normalised) was evaluated on
held-out days of the simulated logs. Baskets are shopper-days; the report is `docs/COPURCHASE_EVAL.md` and
the script `scripts/eval_copurchase.py`. Hit@10, leaving one item out:

| | Any product | Other types only ("frequently bought together") |
|---|---|---|
| popularity | 0.042 | 0.039 |
| **same type, by popularity** (what the product page's "More … in stock" shelf already does) | **0.370** | 0.039 |
| item co-purchase | 0.228 | 0.021 |
| same type, re-ordered by co-purchase | 0.371 (Δ +0.002, CI −0.006 to +0.009) | |
| type co-purchase | 0.015 | 0.052 (Δ vs popularity +0.013, CI −0.001 to +0.028) |

A "buy again" shelf (the shopper's most-bought products) gets hit@10 0.036, against 0.095 for popularity.

So the simulated shoppers buy several products of one type but have no complementary baskets or repeat
purchases. A "frequently bought together" or "buy again" shelf would show noise as if it were insight. The
storefront keeps the two recommenders that measure well: same-type popularity on the product page, and the
personalised LambdaMART "Picked for you" on the home page. The module and the evaluation stay in the repository
so they can be re-run on logs that do have basket structure.

## Shipped: Amazon results cached per query

Re-sorting, filtering or re-opening a search used to query the 1.2M-product Amazon catalogue again, about
8 ms warm on this machine. The engine is deterministic, so the storefront now keeps results for the 256 most
recent queries (`Shop.amazon`). The ranking is the same; repeated queries just skip the second search.

| Storefront search, 20 common queries, this machine | p50 | p95 |
|---|---|---|
| dark store only | 1.1 ms | 1.5 ms |
| Amazon catalogue, warm | 7.8 ms | 9.6 ms |
| both, including the first, cold query of each term (memory-mapped index pages loading) | 12.5 ms | 1,515 ms |
| a repeated Amazon query (now cached) | ~0 ms | |
