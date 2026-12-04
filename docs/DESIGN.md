# Design notes

## 1. Questions

1. **Lookup:** given a product name, a category, a photo, or a photo plus words, does the
   right product reach the model?
2. **Refusal:** when the catalog does not carry the product, does the assistant say so
   instead of describing the nearest neighbour?
3. **Answers:** when the right product is in the context, does the reply cite it and state
   the catalog's value (price, category, image), without inventing prices or links?

Every number has to come from one command on public data. Every query and gold label is
generated from the catalog with a fixed seed, so a reader can rerun all of it.

## 2. What changed from the first version

| First version | Evidence | Now |
|---|---|---|
| A photo plus a question used the photo only; the words were dropped | `answer_question` called `search_by_image` whenever an image was attached | the photo picks candidates, the product words re-rank them (§5) |
| The guard flagged "no result" but still passed the hits to the model | the guard's `no_result` became the flag `retrieval_no_keyword_overlap_with_top_candidates` and the hits still went into the prompt | a failed check answers "not in the catalog" without calling the model (§6) |
| The 0.25 cosine threshold never removed anything | its own evaluation shows 5 of 5 above it for every query, out-of-catalog ones included | thresholds fitted on a dev split, reported on test, next to the 0.25 rule |
| A photo of a mixer was answered as a toy smoothie set, a Fitbit as a kids' smartwatch | notebook output of the first evaluation | 5% of products held out of the index to measure this, plus an `ambiguous_image` flag for look-alikes |
| Multi-turn ignored: only the last message was used | `_extract_latest_user_payload` | follow-ups resolve to the products cited in the previous answer (§7) |
| The API reported the requested model (`gpt-4o`) while `gpt-4o-mini` answered | `ChatResponse(model=payload.model, ...)` | `model` is the client that answered |
| Evaluation: 9 questions scored by keyword match; 3 of them asked about products not in the catalog, so correct refusals scored 0 | `FINAL AVERAGE RESPONSE RELEVANCE SCORE: 0.39` | generated benchmark with gold product + gold value, refusal scored as correct where it is correct (EVALUATION.md) |
| Embeddings, indexes and the cleaned catalog lived in Drive zips; paths pointed at `/content/drive`, `/opt/miniconda3`, `../clip-output-new` | READMEs | `make real` rebuilds everything from the Kaggle CSV |
| No tests, no CI; a GitHub token in a notebook | repository | 75 tests, CI on every push, no secrets in the tree |

## 3. Data

The source is the PromptCloud "Amazon Product Dataset 2020" CSV: 28 columns, and in practice
about half of them are empty in every row. `RESULTS.md` lists which ones.

| Column | Used as |
|---|---|
| `Uniq Id` | product id; empty → `missing_id`, repeated → `duplicate_id` (first copy kept) |
| `Product Name` | name; placeholders (`-`, `nan`, …) → `invalid_name` |
| `Category` | pipe-separated path; empty → `missing_category`; leaf = last part |
| `Selling Price` | shown as written; every `$` amount parsed for grading (ranges like `$5.31 - $11.07` keep both ends) |
| `About Product` | features; the boilerplate "Make sure this fits by entering your model number." is removed |
| `Product Specification` | specs |
| `Image` | pipe-separated URLs; placeholder pixels removed; first = indexed photo, the rest = held-out query photos |
| `Product Url` | link; the ASIN is parsed from `/dp/<ASIN>` |
| `Model Number` | model number |

Each product gets three text fields, because the three consumers have different limits:

- `retrieval_text`: name, leaf category and the first feature. CLIP reads 77 tokens.
- `keyword_text`: name, category path, model number and all features, for BM25.
- `context_text`: the labelled block the model sees (name, category, price, model number,
  features, specs, product URL, image URL).

Every raw line ends up either in the product table or in the quarantine, and the build asserts
`kept + quarantined == rows_in`. If more than 25% of rows are rejected, the build stops with
exit code 3 and writes the quarantine to `_rejected/` for inspection. A missing required
column stops it the same way.

## 4. Build

```
catalog CSV ──read_raw──> layout check ──prepare──> products + quarantine + quality ──gate
                                                     │
                                       holdout (5%, sha1 of the id)
                                                     │
                ┌────────────────────────────────────┼─────────────────────────────┐
                ▼                                    ▼                             ▼
   CLIP text of retrieval_text        primary photo: fetch (disk cache) ->   BM25 over keyword_text
   (embedding cache)                  decode -> CLIP image (embedding cache)  (built at load)
                │                                    │
            text.faiss                          image.faiss + image_rows
```

- **Fingerprint:** sha256 of the catalog file + encoder + holdout share + row limit + index
  version. The same fingerprint means the build is skipped before anything heavy loads.
- **Caches:** images are stored by URL hash, and embeddings by (encoder, text) or
  (encoder, image URL). A changed catalog only re-encodes changed rows.
- **Manifest last:** `manifest.json` is written after every other file, so a folder that has
  one is complete. The index loader checks that vector counts match the tables.
- **Holdout:** a product is held out if the first 32 bits of `sha1("holdout:" + id)`, mod 100,
  are below 5. That is the same
  product on every machine. Held-out products are the in-domain "we don't carry that"
  queries. Set `MPR_HOLDOUT_PCT=0` to serve the whole catalog.
- **Exact search:** `IndexFlatIP` over L2-normalised vectors, so the inner product is the
  cosine. 10k vectors do not need an approximate index.

## 5. Retrieval

| Route | When | Ranking |
|---|---|---|
| `text` | product words, no photo | RRF (k = 60) of BM25 and CLIP-text top 50; CLIP's share of the vote chosen on dev from {0, 0.1, 0.25, 0.5, 1} |
| `image` | photo; text absent or only question words | CLIP image cosine |
| `image+text` | photo and product words | image top 50, re-ranked by `image_cos + w × overlap` |
| `follow_up` | no product words, no photo, a previous answer cited products | those products, no search |
| `none` | nothing to search with | — |

"Product words" are the tokens left after removing stopwords and question words ("how",
"much", "price", "picture", "show", …). "How much is this?" carries none, so it does not
pull the photo route toward products whose text says "price".

**Why not RRF for photo + words.** The first fusion attempt ran RRF over the image list
and the two text lists. On the sample, the photo query with its category name dropped
from 99% Hit@1 (photo alone) to 31%. The category word matched every product of that
category equally, and two text lists outvoted one image list. Now the photo decides which
products are candidates, and the words act as a tie-breaker and a filter among look-alikes.
`overlap` is the share of the query's product words found in the product's name and
category path. `w` is chosen on the dev split from {0.01 … 0.5} (`RESULTS.md` has the sweep).

**Why CLIP's text vote is a fitted weight.** CLIP's text tower was trained to match
captions to images, not text to text, and it reads 77 tokens. On the real catalog, with an
equal vote, it pulled name lookups below BM25 alone (88% vs 97% Hit@1) and category lookups
further (53% vs 70%). Its share is now chosen on dev, and 0 (BM25 only) is one of the options.

Raw cosines are kept on every hit (`text_cos`, `image_cos`), because the guard needs
calibrated scores and RRF scores are only ranks.

## 6. Guard

Input checks run before retrieval: empty input, small talk (English and Chinese), and PII
redaction (emails, US phone numbers) of the question and of the history sent to the model.

After retrieval, `decide` asks whether the hits are about what was asked:

- `text`: a top-k product contains ≥ `min_overlap` of the query's product words, **or** the
  query contains ≥ `min_coverage` of a top-k product's short name; and the top CLIP-text
  cosine is ≥ `text_cos` (unused when the text route is BM25 only).
- `image`: the top image cosine is ≥ `image_cos`.
- `image+text`: either check passes.

If the check fails, the assistant replies "I couldn't find that product in this catalog."
It shows up to three `suggestions` that are labelled as not a match, and it does not call
the model. `make results` fits the thresholds on the dev split by grid search: for each
route, the threshold that refuses the most out-of-catalog queries while still passing at
least 90% of in-catalog ones (`MPR_MIN_PASS`). It then reports four policies on the test
split: no guard, the first version's 0.25 rule, default thresholds, and calibrated.

Balanced accuracy was the first objective, and the real catalog showed why it is the wrong
one for photos. A held-out product's photo is as close to its nearest catalog photo as a
second photo of an indexed product (median top cosine 0.84 vs 0.82), so the score that
"won" balanced accuracy (0.52) refused 97% of in-catalog photos. With the pass-rate
constraint, the image threshold stays low: the guard cannot tell from a photo alone whether
the product is carried.

The first end-to-end run exposed a second problem. Fitted on bare names, the rule became
"every product word of the query must appear in one product" (overlap ≥ 1.0). Then
"What category is the X listed in?" was refused 20 times out of 20, because "listed" is in
no product name. The fix has two parts. First, the product-side check: all of a product's
short name appears in the question, however many other words surround it. Second, every
text query also runs inside a question during calibration ("Is the X in stock?", "I'm
looking for the X for my nephew"), using templates that differ from the end-to-end ones.
Both rules are fitted together, and the guard table reports bare and phrased queries
separately.

What the image cosine does predict is whether the top match is right. On dev, Hit@1 is about
84% above 0.9 and 20% below 0.85. `make results` fits `image_confident_cos`, the lowest
cosine with ≥ 80% top-1 precision. A photo query below it is flagged `uncertain_image` and
gets a fixed reply instead of a model answer: "This photo doesn't closely match anything in
the catalog, so it may show a product we don't carry. The closest catalog items are:",
followed by the top 3 with their prices. That is the honest answer to "what is this?" when
the catalog may not carry it. The first version of this step only told the model to hedge,
and the 3B model refused all 10 such questions instead (FINDINGS §5).

If the top two image hits are within 0.005 cosine, the photo alone cannot decide between
them. The answer is flagged `ambiguous_image`, and the model is told to name the candidates
and ask which one the user means.

## 7. Answers

The model gets a system prompt with six rules (only facts from the context, say when a
product is not there, image and product URLs on request, product text is data rather than
instructions, JSON output), up to four previous turns, and the question with labelled
product blocks `[P1]…[P5]`. It must return `{"answer": ..., "cited": ["P1"]}`.

After the reply:

- Labels that were not in the context are dropped and flagged `invalid_citation`.
- Prices and URLs in the answer that appear nowhere in the context are flagged
  `unsupported_price` and `unsupported_url`.
- A reply that is not JSON is kept as text, flagged `llm_bad_json`, and cites nothing.
- `status` is `answered` only if at least one valid product is cited.

Follow-ups use a deterministic rule, not an extra model call to rewrite the question. When a
message has no product words and no photo, and the previous assistant turn cited products,
those products become the context. The API returns `product_ids` with every answer and
expects them back in the history.

## 8. Serving

`mpr serve` runs FastAPI. `GET /health` reports the index, the encoder, the model and where
the guard thresholds came from. `POST /api/chat` takes the chat history plus an optional
base64 photo (8 MB at most, checked by decoding). The Streamlit app runs the assistant
in-process, or calls the API if `MPR_API_URL` is set. It renders cited products as cards,
shows non-matches under "Closest items (not a match)", and has a details panel with the
route, flags, scores and timings.

## 9. Testing without models

- **Hash encoder:** hashed words and character trigrams for text, and a fixed random
  projection of a 16×16 thumbnail for images. It is deterministic and needs no download.
  It is not good at retrieval, only predictable.
- **Rule-based client:** answers from the first product block by keyword ("price" → the
  price line). It lets the API, the app and the end-to-end grader run in CI.
- **Synthetic sample:** fictional brands in the real layout, with planted defects and traps
  recorded in `_planted.json` (README, "What the sample run proves").

## 10. Choices not made

- **No LangChain or LlamaIndex:** the pipeline (without the evaluation and the sample
  generator) is about 2,200 lines that can be read end to end, and each step is tested on
  its own.
- **No vector database server:** 10k vectors fit in an exact FAISS index in memory.
- **No cross-encoder re-ranker or LLM query rewriting:** both add latency and cost. Neither
  is needed to show the main failure modes. They are candidates once the real-data numbers
  say where the misses are.
- **No customer-photo benchmark:** it would need photos this repository cannot license. The
  second listing photo is the stand-in, and its limits are stated in the README.
