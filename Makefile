PY ?= python3
ART ?= artifacts

.PHONY: train evaluate test serve bench figures all
train:      ## simulate, log, learn, train all rankers (~25 min on 2 vCPU)
	$(PY) -m quickrank.pipeline --out $(ART)
evaluate:   ## held-out evaluation vs baselines, with bootstrap CIs
	$(PY) -m quickrank.evaluate --art $(ART)
test:       ## unit + API integration tests (API tests build a small artifact set, ~90 s)
	$(PY) -m pytest
serve:      ## needs QR_JWT_SECRET
	QR_ARTIFACTS=$(ART) uvicorn quickrank.serving.app:create_app --factory --port 8000
bench:
	$(PY) scripts/benchmark.py --art $(ART)
figures:
	$(PY) scripts/make_figures.py --art $(ART)
all: train evaluate bench figures test
