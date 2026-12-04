# Evaluation

Two benchmarks, both generated from the built index with fixed seeds. No question is written
by hand, so no question is written with the answer in mind. The cost is that the questions
read like templates (see Limitations in the README).

## Splits

Products, categories and out-of-catalog strings are split into **dev** and **test** by the
parity of the first 32 bits of `sha1("split:" + key)`. All queries about one product land in the same split. Everything
fitted (guard thresholds, the photo + words weight) is fitted on dev. Every guard number in
`RESULTS.md` is reported on test. The retrieval tables use both splits because nothing
there is fitted. The exception is photo + words: its weight is chosen on dev, so its rows
and its paired test use the test split only, and the sweep is shown per split.

## Retrieval benchmark: `make results`

No language model. Up to 300 queries per kind (`--n`).

| Kind | Query | Gold | Notes |
|---|---|---|---|
| `text_name` | short form of the title ("KidKraft Wooden Espresso Smoothie Set") | that product | dropped if another product has the same short name |
| `text_category` | a leaf category name ("card games") | any product in it | leaves with ≥ 5 products; Hit@1 = top product in the category, plus precision@5 |
| `image_alt` | the listing's second photo, which is not indexed | that product | the report also gives Hit@1 without near-copies (cosine ≥ 0.98) |
| `image_alt_text` | the same photo + the category name | that product | measures the photo + words route |
| `oov_text_holdout` | short name of a held-out product | nothing | dropped if an indexed product has the same short name |
| `oov_text_other` | `src/mpr/data/out_of_catalog.yml`: famous products + non-shopping requests | nothing | dropped if all its product words appear in one indexed product |
| `oov_image_holdout` | primary photo of a held-out product | nothing | the "mixer → toy smoothie set" case; dropped if the same photo URL belongs to an indexed product (variants often share one) |

Every text query also runs once inside a question ("Is the X in stock?", "I'm looking for
the X for my nephew", …). These phrased copies are used only to fit and report the guard.
Their templates are deliberately different from the end-to-end questions, so the
end-to-end run tests phrasings the guard has not seen.

Text queries run with five configurations: CLIP's share of the RRF vote is 0 (`bm25`), 0.1,
0.25, 0.5 or 1 (`dense`). Photo + words queries run with the photo alone and with each
fusion weight. The served text configuration and fusion weight are chosen on dev, so the
retrieval tables and the paired comparisons are on the test split. The paired comparisons use exact
McNemar on Hit@1 for the same queries. The intervals are Wilson 95%. Searches return the top
10 for the ranking metrics. The guard's signals (word overlap, number of hits) are taken from
the top `MPR_TOP_K` (5), the same as what the assistant serves.

**Guard table.** Each column shows a query kind. For answerable kinds the cell is the share
passed to the model; for out-of-catalog kinds it is the share refused. Rows:

- `no guard`: everything goes to the model.
- `v1: cosine >= 0.25`: the first version's rule.
- `default thresholds`: `min_overlap = 0.5`, cosines unconstrained.
- `calibrated (this run)`: fitted on dev (most out-of-catalog refusals subject to ≥ 90% of
  in-catalog queries passed) and saved to `calibration.json`, which the assistant then
  serves with.

**Photo answers.** For photo queries `RESULTS.md` also reports the fitted confidence level.
It shows how many in-catalog photos are answered confidently, Hit@1 for confident and for
uncertain answers, and how many out-of-catalog photos get the `uncertain_image` hedge.

## End-to-end benchmark: `make eval`

Test-split products only. Up to 20 questions per kind (`--n`), each a single chat turn,
except `qa_followup`.

| Kind | Question | Correct if |
|---|---|---|
| `qa_price` | "How much does the {short name} cost?" | cites the product and states one of its `$` amounts |
| `qa_category` | "What category is the {short name} listed in?" | cites it and names its leaf category |
| `qa_picture` | "Can you show me a picture of the {short name}?" | cites it and gives its image URL |
| `qa_image_price` | second photo + "How much is this?" | cites it and states its price |
| `qa_followup` | "Tell me about the {short name}." then "How much is it?" | the second answer cites it and states its price |
| `qa_oov_text` | a held-out product or a famous out-of-catalog product | cites nothing |
| `qa_oov_image` | photo of a held-out product + "What is this product and how much is it?" | cites nothing |

A wrong answer gets one outcome: `refused`, `wrong_product`, `missing_value`,
`answered_out_of_catalog` or `error`. A photo below the confidence line gets a fixed
`hedged` reply: the photo may show a product the catalog does not carry, then the 3 closest
items with prices. This counts as correct in two cases: for a photo of a product the catalog
does not carry, and for an in-catalog photo when the right product and its price are among
the 3. The table counts hedged answers in their own column. The model never sees the photo,
so it cannot judge the match itself. The column that matters most for photos is **confidently wrong**: the answer cites
a product that is not the one asked about, and there is no uncertainty flag. Each run also reports:

- **Unsupported claims:** the share of answered replies with a price or URL that is not in
  the context.
- **Format problems:** replies that are not valid JSON, and citations of labels that were not
  in the context.
- **Latency:** p50 and p95 per question, retrieval included.

Each run writes `e2e_<model>.md/.csv/.json` and adds a row to `E2E_RUNS.md`.
`make eval-no-guard` repeats the run with the guard off. That shows what the model does on
its own when it is handed the nearest products for something the catalog does not have.

## Running it

```bash
make results                      # minutes; downloads the query photos once
export OPENAI_API_KEY=sk-...
make eval                         # up to ~160 model calls with gpt-4o-mini
make eval-no-guard
make eval-ollama OLLAMA_MODEL=qwen2.5:7b
```

`make eval` first makes one probe call and stops without writing anything if the model is
unreachable (no key, Ollama stopped, wrong model name). Rate limits and server errors are
retried, and any other failure on a single question is recorded as `error` instead of
ending the run.

Run `make results` before `make eval`: the end-to-end run serves with the calibrated
thresholds. Without them it falls back to the defaults. The same happens if `calibration.json` was
fitted on a different build (its fingerprint is checked). `mpr status` shows which
thresholds are active.

## Reading the numbers

- `text_name` is easy for BM25 because the query is part of the title. A gap between
  `dense` and `bm25` there says how much CLIP's 77-token text tower loses on exact names,
  not how well either understands shoppers.
- A high `image_alt` Hit@1 with many near-copies means little. Use the "without near-copies"
  number.
- The guard trades two errors. The table shows both on held-out data, so a threshold can be
  picked on purpose: a shop may prefer to refuse more often rather than describe the wrong
  product.
