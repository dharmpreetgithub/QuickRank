# Demo walkthrough (2–3 minutes)

A script for recording a screen walkthrough of the live demo,
https://quickrank-wfs3g7tokmfmh7wiwxq2kp.streamlit.app. No video is committed to the repository; this is
the plan for one. Open the app a few minutes beforehand so it is awake. Times are approximate.

| Time | Do | Say |
|---|---|---|
| 0:00–0:15 | Show the homepage | "QuickRank is search and ranking for 10-minute grocery delivery. The store, prices, stock and orders here are simulated; the models and rankings are real, and one search box also covers 1.2 million real Amazon products." |
| 0:15–0:40 | Search `pyaaz 1kg`, then `mlik` | "People type in Hinglish and with typos. The query is rewritten to onion, 1 kg, or corrected to milk, before retrieval. Candidates come from BM25 and a two-tower model over FAISS, fused with reciprocal-rank fusion." |
| 0:40–1:00 | Search `eggs`, scroll to "Not available at this store" | "Only what this dark store can deliver is shown first. Exact matches that are out of stock are listed separately, with in-stock substitutes of the same product type." |
| 1:00–1:20 | Switch the shopper (profile menu) between regular and vegetarian and search `chicken` or open a shelf | "The ranker is LambdaMART trained on simulated clicks, reweighted by inverse propensity to undo position bias, with per-shopper features." |
| 1:20–1:35 | Search `wireless earbuds for running`, scroll to "From the Amazon catalogue" | "This part is real data: the Amazon ESCI dataset, BM25 plus dense retrieval, re-ranked by LightGBM. On the ESCI ranking task it scores 0.8448 NDCG." |
| 1:35–2:05 | Add a few items, open the cart, checkout, apply `WELCOME50`, place the demo order, show tracking | "Checkout, coupons and tracking are simulated and say so on the page. Nothing is ordered or charged." |
| 2:05–2:35 | Open Ask, type `I am vegetarian`, then `breakfast for 2 under 300`, point at "Yes, add 5 items" | "The assistant is a rule-based planner, not an LLM. It calls the same search and stock tools, every product and price comes from those tools, and the cart only changes when you say yes to this specific proposal." |
| 2:35–2:50 | Open "How QuickRank works" | "The numbers here come from the evaluation reports in the repository. Simulator results show the method works under known assumptions; they are not real-traffic results." |

Recording tips:
- Use a 1280 × 800 browser window, zoom 100%.
- If a search is slow the first time, that is the catalogue engine warming up; search once before recording.
- Don't show the browser's developer tools or any account pages.
