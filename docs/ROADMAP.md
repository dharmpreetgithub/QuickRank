# Product roadmap: from search demo to a complete quick-commerce storefront

Started 28 Dec 2026 from `main` at `ea04f28`. Every milestone is its own pull request into `main` and stays
unmerged until the owner approves it. The live app keeps serving `main` and release `artifacts-v2` throughout;
`artifacts-v3` is not published; no paid service or LLM provider is added.

## Audit (Phase 1)

### What already worked (verified on the live app, desktop and mobile)

| Area | Existing |
|---|---|
| Home | bestsellers, "Picked for you" (personalised LambdaMART), budget picks, 12 category shelves; switcher for 24 simulated stores and 3 demo shoppers |
| Search | typo, Hinglish and pack-size understanding; BM25F + two-tower hybrid retrieval, IPW LambdaMART, stock-aware ranking; substitutes for sold-out exact matches; suggestions; recent searches; 4 sorts; veg / in stock / brand / type / under ₹100 filters; real Amazon ESCI results (view only) |
| Category, product | type rail with filters; product page with unit price, stock line, other stores, substitutes, similar items |
| Cart, checkout | stock-capped steppers, swap for items unavailable at the store, free delivery from ₹199, one-screen demo checkout |
| Assistant | rule-based planner, typed tools, exact-proposal confirmation, dietary safety, blind-evaluated |

### Gaps, by priority

| P | Gap | Milestone |
|---|---|---|
| P0 | only the last order was kept: no history, tracking, reorder or cancel | M1 |
| P0 | ordering did not change stock (buy the last 2 units, still "2 left") | M1 |
| P0 | a reload lost the cart, store, recent items | M1 |
| P0 | no wishlist, no recently viewed products | M1 |
| P0 | no offers; checkout had no delivery slot or address | M1 |
| P0 | changing page on a long page kept the old scroll position (Streamlit scrolls its main section, not the window) | M1 (found by the new browser test) |
| P1 | no subcategory rail on category pages beyond types, no collections, price filter fixed at ₹100, no other pack sizes on the product page | M2 |
| P1 | no co-purchase recommendations | M3 |
| P1 | weakest query segment: category-style queries, NDCG@10 0.575 vs 0.823 overall (sim); no storefront latency benchmark | M3 |
| P2 | assistant: quantity/pack-size phrasing is the largest error class (23 turns, blind set 5); mid-conversation diet statements re-run the last search without an acknowledgement; no wishlist, reorder or order-status tools | M4 |
| P2 | event validation spread over one handler; the CI browser test covered the original storefront only (correction: the first version of this audit said there were no browser tests in CI, but `scripts/storefront_e2e.py` already ran there) | M5 |

### Data integrity rules for all milestones

- The dark-store catalogue is fully simulated (fictional brands, prices, stock, shoppers). The Amazon catalogue is
  real but has no prices or images. Neither has photos, ingredients, nutrition or reviews, so none are shown.
- Offers are rule-based demo coupons written for this project and labelled simulated. There are no per-product
  discounts or "MRP" strike-through prices, because there is no MRP data to compare against.
- ML changes are benchmarked on the held-out simulated sessions against the current baseline, with paired bootstrap,
  and use `artifacts-v2` at query or serve time (no retraining, no new release).

## Milestones

| | Scope | Estimate | Status |
|---|---|---|---|
| M1 Commerce core | wishlist, recently viewed, order history, simulated tracking, cancel, reorder, stock taken by orders, simulated coupons, delivery slots, demo addresses, visit saved across reloads | ~1 day | done, PR open |
| M2 Discovery | collections, type counts on the subcategory rail, price bands, other pack sizes, category / collection / popular suggestions | 0.5–1 day | done, PR open (stacked on M1) |
| M3 Intelligence | romanisation variants in query understanding (shipped, +0.0045 NDCG@10), category-query and co-purchase experiments (measured, not shipped), latency benchmark, Amazon result cache | ~1 day | done, PR open (stacked on M2); [docs/M3_INTELLIGENCE.md](M3_INTELLIGENCE.md) |
| M4 Assistant | diet acknowledgements, order-status / reorder / wishlist through the existing confirmation, accurate answer on discounts; quantity phrasing and a new blind set not done | ~1 day | done (partly), PR open (stacked on M3) |
| M5 Hardening | commerce and discovery browser tests added to CI; browser filters validated (`clean_filters`, M2); restore input fuzzed (M1); state caps on wishlist, viewed, orders, recent searches | ~0.5 day | done, PR open (stacked on M4) |

## M1 Commerce core: what changed

- **Orders** (`quickrank/storefront/orders.py`). A demo order keeps its items, bill, address and slot. Tracking is a
  fixed timeline from the order time (express: packed at +2 min, out at +5, delivered at +10) or from the booked
  slot. The browser shows the stage "now" is in and moves on by itself. An order can be cancelled until it is out
  for delivery; "Order these again" adds what the store still has. The newest 10 orders are kept.
- **Stock.** A demo order takes its items out of that visitor's view of the store (`Shop.left`, `Shop.stock_left`);
  cancelling puts them back. The shared stock array is never written, so one visitor cannot change another's store.
  The storefront, search ranking, substitutes and the assistant's tools all read the same per-visitor stock.
- **Offers** (`quickrank/storefront/offers.py`): WELCOME50 (₹50 off a first demo order of ₹249+), SAVE10 (10% off
  ₹499+, up to ₹75), FRESH15 (15% off fruits & vegetables worth ₹149+, up to ₹40). Each offer shows why it does or
  doesn't apply and how much more to add. The bill is items − coupon + delivery fee; free delivery is judged on the
  items total.
- **Checkout**: two fixed demo addresses in the store's city (the demo never asks for a real one), express or one of
  the next three hourly slots (validated again when the order is placed), offers, bill, and a sticky pay bar on
  phones.
- **Wishlist and recently viewed**: a heart on every card and on the product page; a wishlist page; a "Recently
  viewed" shelf on home and product pages.
- **Saved visit.** The browser keeps a snapshot (cart, wishlist, recently viewed, recent searches, store, shopper,
  coupon, orders) in `localStorage`. On a new session it is sent to Python once, and Python treats it as untrusted.
  Products and stores must exist and be listed, quantities are capped by stock, and order bills are recomputed from
  the catalogue: a coupon is kept only if its rule holds for those items. A 200-case fuzz test feeds random
  structures. Chat history and assistant proposals are never saved, so a reload cannot carry a confirmation token.
  "Forget this visit" in the shopper menu clears it.
- **Scroll fix**: opening a page now starts at the top. Before, Streamlit's scrolling section kept the old position.

Validation: 545 unit and integration tests pass, including 17 new commerce tests (one runs 200 random restore snapshots).
`scripts/commerce_e2e.py` runs 32 browser checks at 1280 px and 390 px, and `scripts/storefront_e2e.py` runs 56,
all with no JavaScript errors. Payload overhead for a session with 10 orders of 30 lines is under 1 ms.

## M2 Discovery: what changed

- **Collections**: six editorial groups of product types written for this demo, for example "Breakfast table"
  and "Dal-chawal pantry" (`COLLECTIONS` in `shop.py`). They are labelled as demo collections, not catalogue
  data. A collection page shows the in-stock products of its types, most bought first in the simulated logs. It
  has the same type rail, filters and sorts as a category.
- **Subcategory rail** on category and collection pages: each type shows how many are in stock at this store.
- **Price bands**: Any, under ₹50, ₹50–100, ₹100–200, ₹200–500 and over ₹500, next to the existing "Under ₹100"
  chip. Filters from the browser now go through `clean_filters`, which keeps only known keys with values of the
  right type.
- **Pack sizes** on the product page: the same product in its other sizes (same brand, type and variant; 1,204
  of the 2,014 product groups have more than one size), with price and unit price. Each opens that size.
- **Suggestions**: matching categories and collections open directly. The empty search box shows the 8 most
  frequent queries of the simulated search logs, labelled as simulated, beside the existing examples.

Validation: 552 tests pass, including 7 new discovery tests. `scripts/discovery_e2e.py` (12 checks),
`scripts/commerce_e2e.py` (32) and `scripts/storefront_e2e.py` (56) all pass at 1280 px and 390 px with no
JavaScript errors.

## M4 Assistant: what changed

- **Order status, reorder, wishlist.** Two read-only tools, `get_orders` and `get_wishlist`, back three intents:
  "where is my order" / "mera order kahan hai" (status, with simulated tracking), "order it again" / "reorder" /
  "pichla order dobara", and "show my wishlist" / "add my wishlist to cart". Reordering and adding the wishlist
  are ordinary proposals: capped by stock, checked against the veg setting, and nothing changes until "yes".
  A stale token from an earlier reorder changes nothing.
- **Diet changes mid-conversation are said out loud.** "(Noted: vegetarian only from now on.)" or "(OK: non-veg
  products are included again.)" comes before the last request runs again. Right after a non-veg search,
  "main veg hu" is just acknowledged; it no longer runs an egg search that finds nothing. "No actually, non veg
  bhi chalega" is a diet change, not a no to the proposal.
- **Discounts.** The assistant used to say the store had no coupons. It now says products have no discounts
  and names the simulated demo coupons at checkout.

**Regression.** All 12 assistant benchmark sets score exactly as before, including all five final blind sets:
final5 31/50, 0 unsafe cart changes, 0 diet violations. 565 tests pass, including 10 new assistant tests. The
browser commerce test has 3 new assistant checks: status names the order, reorder only proposes, and "no"
changes nothing (35 checks at 1280 and 390 px).

**Not done.** Quantity and pack-size phrasing is still the largest error class (23 turns in final5). The new
intents have not been through an independent blind set. Earlier rounds used a separate agent to write those
sets, and that needs your go-ahead.

## M5 Hardening

- The CI `demo` job already ran `scripts/storefront_e2e.py` in headless Chrome against the real release, at desktop and
  phone widths. It now also runs `scripts/commerce_e2e.py` and `scripts/discovery_e2e.py` at both widths, so every
  new flow is browser-tested on every pull request.
- Input from the browser is now checked in these places: filters (`clean_filters`), product ids (`Shop._pid`),
  coupon codes, delivery slots (checked again when the order is placed), addresses, order ids, and the saved-visit
  snapshot (`Shop.restore`, fuzzed with 200 random structures).
- State caps: wishlist 50, recently viewed 12, demo orders 10, recent searches 8, chat 40 messages, snapshot 64 kB.
