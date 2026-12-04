SHELL := /bin/bash
PY ?= python
# The synthetic sample and the real catalog are built into separate folders, so a sample run
# can never leak into real results.
SAMPLE_ART ?= $(CURDIR)/artifacts/sample
REAL_ART ?= $(CURDIR)/artifacts/real
export MPR_ARTIFACTS ?= $(REAL_ART)
# Paths are quoted: the repo may live in a folder with spaces ("Application Support").
SAMPLE_ENV := MPR_ARTIFACTS="$(SAMPLE_ART)" MPR_ENCODER=hash MPR_IMAGE_CACHE="$(CURDIR)/data/image_cache_sample"
SAMPLE_LLM ?= rule
OPENAI_MODEL ?= gpt-4o-mini
OLLAMA_MODEL ?= qwen2.5:7b
# Each eval target sets provider, model and endpoint itself, so settings left over from
# another provider in the shell cannot leak into a run.
OPENAI_ENV := MPR_LLM_PROVIDER=openai MPR_LLM_MODEL=$(OPENAI_MODEL) MPR_LLM_BASE_URL=https://api.openai.com/v1
OLLAMA_ENV := MPR_LLM_PROVIDER=ollama MPR_LLM_MODEL=$(OLLAMA_MODEL) MPR_LLM_BASE_URL=http://localhost:11434

.PHONY: help install install-light lint test sample run-sample rerun-sample broken-demo \
        results-sample eval-sample ask-sample app-sample download real smoke-real results eval \
        eval-ollama eval-no-guard ask api app status clean

help: ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-15s %s\n", $$1, $$2}'

install: ## install with CLIP (torch, transformers), the app and dev tools
	$(PY) -m pip install -e ".[clip,app,dev]" -c constraints.txt

install-light: ## install without torch: enough for the tests and the sample run
	$(PY) -m pip install -e ".[app,dev]" -c constraints.txt

lint: ## ruff lint + format check
	ruff check . && ruff format --check .

test: ## pytest (builds its own sample index in a temp dir)
	$(PY) -m pytest

# ---- synthetic sample (artifacts/sample, hash encoder, no API key) ----

sample: ## write the deterministic synthetic catalog to data/sample
	mpr sample --out data/sample

run-sample: sample ## sample -> quarantine, embeddings, FAISS -> retrieval benchmark
	$(SAMPLE_ENV) mpr build --catalog data/sample/catalog.csv
	$(SAMPLE_ENV) mpr results --out out/sample-results

rerun-sample: ## build the same file again: skipped, nothing re-encoded
	$(SAMPLE_ENV) mpr build --catalog data/sample/catalog.csv

broken-demo: ## a catalog in another layout is rejected with exit code 3
	mpr sample --broken --out data/broken
	@set +e; $(SAMPLE_ENV) MPR_ARTIFACTS="$(CURDIR)/artifacts/broken" mpr build --catalog data/broken/catalog.csv; \
	  code=$$?; set -e; echo "mpr build exit code: $$code"; test $$code -eq 3

results-sample: ## sample retrieval benchmark to out/sample-results (not committed)
	$(SAMPLE_ENV) mpr results --out out/sample-results

eval-sample: ## sample end-to-end run (rule-based stand-in unless SAMPLE_LLM=openai|ollama)
	$(SAMPLE_ENV) MPR_LLM_PROVIDER=$(SAMPLE_LLM) mpr eval --out out/sample-results

ask-sample: ## make ask-sample Q="How much is the Kestrel PowerBlend 600 Countertop Blender?"
	$(SAMPLE_ENV) MPR_LLM_PROVIDER=$(SAMPLE_LLM) mpr ask "$(Q)" $(if $(IMAGE),--image $(IMAGE))

app-sample: ## chat UI on the sample index, http://localhost:8501
	$(SAMPLE_ENV) MPR_LLM_PROVIDER=$(SAMPLE_LLM) streamlit run app/streamlit_app.py

# ---- real catalog (artifacts/real, CLIP) ----

download: ## Amazon Product Dataset 2020 from Kaggle into data/raw (needs a Kaggle token)
	mpr download --out data/raw

real: download ## build the real index (downloads ~10k product images into data/image_cache)
	MPR_ENCODER=clip mpr build --raw-dir data/raw

smoke-real: ## first 300 catalog rows with CLIP into artifacts/smoke: checks the setup in minutes
	MPR_ENCODER=clip mpr build --raw-dir data/raw --limit 300 --force --artifacts artifacts/smoke
	MPR_LLM_PROVIDER=rule mpr ask --artifacts artifacts/smoke "toy kitchen set"

results: ## retrieval benchmark + guard calibration -> docs/results (writes calibration.json)
	mpr results --out docs/results

eval: ## end-to-end with OpenAI (OPENAI_API_KEY; OPENAI_MODEL=gpt-4o-mini) -> docs/results
	$(OPENAI_ENV) mpr eval --out docs/results

eval-ollama: ## end-to-end with a local model: make eval-ollama OLLAMA_MODEL=qwen2.5:7b
	$(OLLAMA_ENV) mpr eval --out docs/results

eval-no-guard: ## ablation: the model sees every retrieval, even "not in the catalog" ones
	$(OPENAI_ENV) mpr eval --out docs/results --no-guard

ask: ## make ask Q="..." [IMAGE=path/to/photo.jpg]
	mpr ask "$(Q)" $(if $(IMAGE),--image $(IMAGE))

api: ## HTTP API on http://localhost:8000 (POST /api/chat)
	mpr serve

app: ## chat UI on the real index, http://localhost:8501
	streamlit run app/streamlit_app.py

status: ## index manifest and calibration of the real index
	mpr status

clean: ## remove generated samples, indexes and outputs (keeps data/raw and image caches)
	rm -rf artifacts out data/sample data/broken
