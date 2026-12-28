# Co-purchase recommender: offline evaluation

Baskets are shopper-days. Days 0-15 train, days 16-19 validate (pick λ, ε on the 'any' task), then the model is refit
on days 0-19 and scored once on days 20-23. In every test basket of 2+ products one product is held out
(seeded) and the rest is the query. Two tasks:
  * any: the held-out product can be anything (other products of the same type count too);
  * cross-type: only baskets where the held-out product's type is not in the query, and recommendations
    exclude the query's types, as the storefront's "frequently bought together" shelf does.
Metrics: hit@10 and MRR@10, 95% bootstrap CIs over baskets, paired bootstrap against popularity and against
the same-type baseline.
Results are about simulated shoppers, not real ones.

Chosen on validation days: λ = 4.0, ε = 0.01, α = 0.25.

## Task: any (3,055 test baskets)

| System | hit@10 (95% CI) | MRR@10 |
|---|---|---|
| popularity | 0.0419 (0.0347-0.0491) | 0.0169 |
| same type, by popularity | 0.3696 (0.3525-0.3859) | 0.1604 |
| same type + item co-purchase (α=0.25) | 0.3712 (0.3542-0.3879) | 0.1634 |
| type co-purchase only | 0.0154 (0.0111-0.0200) | 0.0052 |
| item co-purchase only | 0.2282 (0.2134-0.2435) | 0.0897 |
| co-purchase (item + type) | 0.2259 (0.2111-0.2416) | 0.0898 |

| vs popularity | Δ hit@10 | 95% CI | p |
|---|---|---|---|
| same type, by popularity | +0.3277 | +0.3110 to +0.3437 | 0.0000 |
| same type + item co-purchase (α=0.25) | +0.3293 | +0.3123 to +0.3457 | 0.0000 |
| type co-purchase only | -0.0265 | -0.0337 to -0.0193 | 0.0000 |
| item co-purchase only | +0.1863 | +0.1715 to +0.2016 | 0.0000 |
| co-purchase (item + type) | +0.1840 | +0.1692 to +0.1993 | 0.0000 |

| vs same type, by popularity | Δ hit@10 | 95% CI | p |
|---|---|---|---|
| same type + item co-purchase (α=0.25) | +0.0016 | -0.0059 to +0.0092 | 0.7230 |
| type co-purchase only | -0.3542 | -0.3715 to -0.3375 | 0.0000 |
| item co-purchase only | -0.1414 | -0.1588 to -0.1247 | 0.0000 |
| co-purchase (item + type) | -0.1437 | -0.1607 to -0.1270 | 0.0000 |

## Task: cross-type (823 test baskets)

| System | hit@10 (95% CI) | MRR@10 |
|---|---|---|
| popularity | 0.0389 (0.0267-0.0522) | 0.0161 |
| same type, by popularity | 0.0389 (0.0267-0.0522) | 0.0161 |
| same type + item co-purchase (α=0.25) | 0.0389 (0.0267-0.0522) | 0.0160 |
| type co-purchase only | 0.0522 (0.0365-0.0680) | 0.0184 |
| item co-purchase only | 0.0207 (0.0122-0.0316) | 0.0059 |
| co-purchase (item + type) | 0.0279 (0.0182-0.0401) | 0.0081 |

| vs popularity | Δ hit@10 | 95% CI | p |
|---|---|---|---|
| same type, by popularity | +0.0000 | +0.0000 to +0.0000 | 1.0000 |
| same type + item co-purchase (α=0.25) | +0.0000 | +0.0000 to +0.0000 | 1.0000 |
| type co-purchase only | +0.0134 | -0.0012 to +0.0279 | 0.0880 |
| item co-purchase only | -0.0182 | -0.0340 to -0.0024 | 0.0360 |
| co-purchase (item + type) | -0.0109 | -0.0279 to +0.0061 | 0.2470 |

| vs same type, by popularity | Δ hit@10 | 95% CI | p |
|---|---|---|---|
| same type + item co-purchase (α=0.25) | +0.0000 | +0.0000 to +0.0000 | 1.0000 |
| type co-purchase only | +0.0134 | -0.0012 to +0.0279 | 0.0880 |
| item co-purchase only | -0.0182 | -0.0340 to -0.0024 | 0.0360 |
| co-purchase (item + type) | -0.0109 | -0.0279 to +0.0061 | 0.2470 |
