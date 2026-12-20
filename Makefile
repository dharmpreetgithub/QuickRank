PY ?= python3
ART ?= artifacts
ESCI_RAW ?= data/esci_raw
ESCI ?= data/esci

.PHONY: help test lint serve artifacts quickcommerce esci-data esci-ranking esci-retrieval-encoder esci-retrieval catalog figures bench
help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'
test:            ## unit + API tests (~2 min; builds a small simulated world)
	$(PY) -m pytest
lint:
	ruff check quickrank tests scripts
serve:           ## run the API + demo UI on :8000 (needs QR_JWT_SECRET)
	QR_ARTIFACTS=$(ART)/quickcommerce QR_CATALOG_ARTIFACTS=$(ART)/catalog \
	uvicorn quickrank.serving.app:create_app --factory --port 8000

quickcommerce:   ## simulated dark-store world: logs, rankers, held-out evaluation (~20 min)
	$(PY) -m quickrank.pipeline --out $(ART)/quickcommerce
	$(PY) -m quickrank.evaluate --art $(ART)/quickcommerce
esci-data:       ## verify checksums and prepare ESCI (US) tables from $(ESCI_RAW)
	$(PY) -m quickrank.esci.data --raw $(ESCI_RAW) --out $(ESCI)
esci-ranking:    ## Task 1 re-ranking on real labels: two-tower, LightGBM, baselines, ablations (~15 min)
	$(PY) -m quickrank.esci.ranking --data $(ESCI) --out $(ART)/esci
esci-retrieval-encoder:  ## two-tower trained for corpus recall on large-version train (test/val queries excluded)
	$(PY) -m quickrank.esci.retrieval_encoder --raw $(ESCI_RAW) --data $(ESCI) --out $(ART)/esci
esci-retrieval:  ## full-corpus retrieval over 1.2M products, for both encoders: BM25, FAISS exact/IVF/HNSW, hybrid
	$(PY) -m quickrank.esci.retrieval --data $(ESCI) --art $(ART)/esci --encoder two_tower.pt --tag _rerank_encoder --no-hnsw
	$(PY) -m quickrank.esci.retrieval --data $(ESCI) --art $(ART)/esci --encoder retrieval_two_tower.pt
catalog:         ## deployable catalog index + serving ranker, then end-to-end evaluation (separate processes: memory)
	$(PY) -m quickrank.esci.build_serving --data $(ESCI) --models $(ART)/esci --out $(ART)/catalog --n-e2e 0
	$(PY) -m quickrank.esci.build_serving --data $(ESCI) --models $(ART)/esci --out $(ART)/catalog --e2e-only
figures:
	$(PY) scripts/make_figures.py --art $(ART)
bench:
	$(PY) scripts/benchmark.py --art $(ART)/quickcommerce
artifacts: quickcommerce esci-data esci-ranking esci-retrieval-encoder esci-retrieval catalog figures   ## everything, from raw data
