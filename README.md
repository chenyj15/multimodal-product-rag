# Multimodal Product RAG

![ci](https://github.com/chenyj15/multimodal-product-rag/actions/workflows/ci.yml/badge.svg)

A shopping assistant that answers questions about one product catalog from text, a photo, or
both. It cites the products it used, and when the catalog does not carry the product it says
so instead of describing the closest match. The catalog is the PromptCloud Amazon Product Dataset 2020
sample (about 10k listings, mostly toys). The evaluation generates every query and every gold
label from the catalog, so the numbers can be checked and rerun.

- **Catalog pipeline:** the raw 28-column CSV becomes a clean product table plus a
  reason-coded quarantine. A quality gate rejects a file in the wrong layout with exit code 3.
  Images and embeddings are cached, and rebuilding an unchanged catalog is skipped.
- **Retrieval:** text goes through BM25 and CLIP text embeddings fused with RRF, with CLIP's
  share of the vote chosen on a dev split; a photo goes through a CLIP image index. With a photo plus words, the photo picks the candidates and the
  words re-rank them (plain RRF of the two lists made things worse, see
  [DESIGN §5](docs/DESIGN.md#5-retrieval)).
- **Guard:** thresholds on word overlap, text cosine and image cosine, fitted on a dev split
  to refuse as many out-of-catalog queries as possible while passing ≥ 90% of in-catalog
  ones. 5% of products are kept out of the index so that "we don't carry that" can be
  measured. Photo answers below a fitted confidence level are flagged and hedged instead.
- **Answers:** JSON with citations that are checked against the retrieved products. A price
  or URL that is not in the context gets flagged. Follow-ups resolve to the product just
  discussed. PII is redacted before retrieval and before the model sees the question. Every
  reply says which model wrote it.
- **Models:** OpenAI (`gpt-4o-mini` by default) or a local model through Ollama. A
  rule-based stand-in keeps the tests and CI free of API keys.
- **Serving:** FastAPI (`/api/chat`) and a Streamlit chat UI with product cards.

Design and rationale: **[docs/DESIGN.md](docs/DESIGN.md)**.
How the benchmark is built and graded: **[docs/EVALUATION.md](docs/EVALUATION.md)**.

## Results on real data

Data: the Amazon Product Dataset 2020 sample. Retrieval: CLIP ViT-B/32 for photos and BM25
for text. End-to-end model: `qwen2.5:3b` through Ollama on a laptop. Numbers are on the
test split; everything tuned was tuned on dev.

| | |
|---|---|
| Catalog | 10,002 rows → 8,704 indexed + 468 held out; 830 quarantined (no category); 8,678 photos indexed, 12 failed (8 × HTTP 404, 4 × placeholder pixel) |
| Text lookup | BM25 alone: **96.1%** Hit@1 on product names. CLIP text: 73.4%; a 50/50 hybrid: 84.4% (paired p < 1e-5). Dev chose BM25 only |
| Photo lookup | **36.3%** Hit@1 on a listing's second photo; **47.3%** with the category name added (16 fixed, 0 broken, p = 3e-5) |
| Not carried, by name | 93% of held-out product names and 100% of famous out-of-catalog products refused, with 100% of in-catalog names answered. The first version's 0.25 rule refused **0%** |
| Not carried, by photo | not separable by image similarity: held-out photos score as high as real ones. The cosine does predict correctness: 81.5% Hit@1 above the fitted line vs 26.1% below, and 72% of held-out photos get an "uncertain" hedge |
| End to end (3B, local) | text questions **79 / 80** correct; out-of-catalog **40 / 40** refused or hedged; photo prices 9 / 20 (4 answered, 5 in a fixed "closest items" reply); 1 of 40 photo answers confidently wrong; **0** invented prices or links; p50 6.4 s |

Write-up: **[docs/FINDINGS.md](docs/FINDINGS.md)**. `make results` and `make eval-ollama`
regenerate every number into [docs/results/](docs/results/RESULTS.md)
([end-to-end runs](docs/results/E2E_RUNS.md)).

## What the sample run proves

The test data is synthetic but uses the real file layout, with known defects and known traps
planted in it. The tests and CI check that the pipeline handles each one:

| Planted in the sample | What the pipeline does |
|---|---|
| 8 bad rows across 4 defect types | 8 quarantined, each with the planted reason |
| 3 repeated `Uniq Id`s, one an exact re-delivery | the first copy kept every time |
| 2 listings with only a placeholder image, 1 missing image file | no image vector; the failure recorded as `missing_file` |
| a toy blender and a real blender with the same photo | photo alone: a tie, flagged `ambiguous_image`; "countertop blender" → the real one, "pretend play blender" → the toy |
| out-of-catalog names (Galaxy S21, AirPods, …) | "not in the catalog", without calling the model |
| "How much is it?" after an answer | answered about the product just discussed |
| an email address and a phone number in the question | redacted before retrieval and before the model |
| a catalog file in another layout | rejected, exit code 3 |
| the same file built twice | the second build is skipped |

## Quickstart (sample data, no API key, about a minute)

Needs Python 3.10 to 3.12.

```bash
git clone https://github.com/chenyj15/multimodal-product-rag.git
cd multimodal-product-rag
python3.11 -m venv .venv && source .venv/bin/activate
make install-light   # everything except torch
make test            # 75 tests, ~10 s
make run-sample      # build the sample index, run the retrieval benchmark
make rerun-sample    # skipped: nothing changed
make broken-demo     # wrong layout -> exit code 3
make eval-sample     # end-to-end benchmark with the rule-based stand-in
make app-sample      # chat UI on http://localhost:8501
```

The `make install*` targets pin the versions the suite was verified with
([constraints.txt](constraints.txt)); CI uses the same pins.

The sample uses a hash encoder (no model download), so its retrieval numbers are meaningless.
They only show that the plumbing works. Output goes to `out/sample-results/` and is not
committed.

## Real data

```bash
make install         # adds torch + transformers for CLIP
make download        # needs KAGGLE_API_TOKEN (Kaggle -> Settings -> API); or put the CSV in data/raw/
make smoke-real      # first 300 rows: checks CLIP, image downloads and the index in minutes
make real            # full build: ~10k image downloads, CLIP on CPU; timings in the manifest
make results         # retrieval benchmark + guard calibration -> docs/results/
export OPENAI_API_KEY=sk-...
make eval            # end to end with gpt-4o-mini
make eval-no-guard   # ablation: the model sees every retrieval
make app
```

If many images failed on a flaky connection, run `mpr build --force`. Downloads and embeddings
are cached, so only the failures are fetched again.

On macOS, faiss and torch each load their own OpenMP runtime. To keep that from crashing,
`mpr` runs single-threaded there (`OMP_NUM_THREADS=1`), which makes CLIP encoding slower.
You can try `OMP_NUM_THREADS=4 make real` for speed, and go back to the default if it
segfaults.

Local model instead of OpenAI:

```bash
brew install ollama && brew services start ollama
ollama pull qwen2.5:7b
make eval-ollama
MPR_LLM_PROVIDER=ollama make app
```

## API

```bash
make api
curl -s localhost:8000/api/chat -H 'content-type: application/json' \
  -d '{"messages": [{"role": "user", "content": "wooden play kitchen for a 3 year old"}]}'
```

The reply carries `status` (`answered`, `not_found`, `greeting`, `need_input`, `error`),
`text`, `sources` (cited products), `suggestions` (closest items when nothing matched),
`route`, `flags`, `model`, `signals` and `timings_ms`. To attach a photo, send
`image_base64`. For follow-ups, send `product_ids` back with each assistant turn.

## Artifacts

| File in `artifacts/<name>/` | One row is |
|---|---|
| `products.parquet` | an indexed product: name, category path, price, features, images, the three text fields |
| `holdout.parquet` | a product kept out of the index (an evaluation negative) |
| `quarantine.csv` | a rejected raw line, with reason codes |
| `quality.json` | the counts behind the quality gate (one object per build) |
| `image_rows.parquet` | an image vector → its product |
| `image_failures.csv` | an image that could not be fetched or decoded, with the reason |
| `text.faiss`, `image.faiss` | exact inner-product indexes over L2-normalised CLIP vectors |
| `manifest.json` | the build: fingerprint, encoder, counts, timings (written last) |
| `calibration.json` | guard thresholds and the fusion weight fitted by `make results` |

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MPR_ARTIFACTS` | `artifacts/real` | index the assistant serves |
| `MPR_ENCODER` | `clip` | `clip` or `hash` for `mpr build` (queries use the encoder in the manifest) |
| `MPR_LLM_PROVIDER` | `openai` | `openai`, `ollama` or `rule` |
| `MPR_LLM_MODEL` | `gpt-4o-mini` / `qwen2.5:7b` | model name |
| `MPR_LLM_BASE_URL` | provider default | any OpenAI-compatible endpoint |
| `MPR_HOLDOUT_PCT` | `5` | products kept out of the index for evaluation (`0` to serve everything) |
| `MPR_MAX_REJECT_RATE` | `0.25` | quality gate |
| `MPR_TOP_K` | `5` | products passed to the model |
| `MPR_IMAGE_CACHE` | `data/image_cache` | downloaded images |
| `MPR_DEVICE` | `cuda` if available, else `cpu` | torch device for CLIP |
| `MPR_API_URL` | (unset) | make the Streamlit app call `mpr serve` instead of running in-process |

## Layout

```
src/mpr/              catalog, images, encoders, index, bm25, retrieve, guard, answer, llm, api, cli
src/mpr/evaluate.py   benchmark generation, metrics, calibration, reports
src/mpr/sample.py     synthetic catalog with planted defects and traps
src/mpr/data/         out-of-catalog query list
app/streamlit_app.py  chat UI
tests/                pytest: catalog, index, retrieval, guard, answers, API, evaluation, app
docs/                 design, evaluation, generated results
```

## Limitations

- The benchmark questions are generated from titles and category names, not collected from
  shoppers. Name lookup is easy for BM25 by construction; it measures lookup, not intent.
- A listing's second photo is usually another studio shot, not a customer's phone picture.
  Real uploads will be harder. `RESULTS.md` reports how many second photos are near-copies.
- Held-out products are close relatives of indexed ones (same brand, another size). Telling
  them apart is the hard case on purpose. Ambiguous short names are dropped and counted.
- CLIP reads 77 tokens and only understands English. A question in Chinese finds no product
  words; Chinese small talk is recognised.
- The grounding check covers prices and URLs, not free-text claims about features.
- The catalog is a January 2020 snapshot; prices and links are not current.

## Roadmap

- [x] Catalog pipeline: quarantine with reason codes, quality gate, cached and fingerprinted builds
- [x] Text, photo and photo + words retrieval, with ablations
- [x] Guard fitted on a dev split; held-out products as negatives
- [x] Cited answers with citation and grounding checks, follow-ups, PII redaction
- [x] OpenAI and Ollama clients, FastAPI, Streamlit, CI
- [x] First full run on the real catalog and a findings write-up
- [x] Fixed "closest items" reply for uncertain photos (told to hedge, the 3B model refused instead)
- [ ] A vision model that checks the top match against the photo ("do we carry it?" for photos)
- [ ] Same benchmark with `gpt-4o-mini`, to separate model effects from retrieval effects
- [ ] A hand-written question set from real shopping queries; CLIP text → image for descriptive queries
- [ ] Grounding check for category names and features, not only prices and URLs

## Origin

This repo rebuilds a team final project for ADSP 32027 (Generative AI, University of Chicago,
Spring 2026): [Multimodal-e-commerce-RAG-chatbot](https://github.com/chenyj15/Multimodal-e-commerce-RAG-chatbot).
That version set the CLIP + FAISS + GPT-4o-mini design. This one is a rewrite:
it adds a reproducible build, fixes the guard and the photo + text route, adds tests and CI,
and replaces the evaluation. [DESIGN §2](docs/DESIGN.md#2-what-changed-from-the-first-version)
lists each change and the evidence for it.

## Data notes

Source: [Amazon Product Dataset 2020](https://www.kaggle.com/datasets/promptcloud/amazon-product-dataset-2020)
by PromptCloud on Kaggle. The repository does not include the catalog or the product images:
`make download` fetches the CSV and `make real` the images, under the dataset's terms.
