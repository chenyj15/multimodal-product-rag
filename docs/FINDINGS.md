# Findings

Setup:

- **Catalog:** the PromptCloud Amazon Product Dataset 2020 sample.
- **Retrieval:** CLIP ViT-B/32 for photos and BM25 for text.
- **Model:** `qwen2.5:3b` through Ollama on a laptop, for the end-to-end run.

The numbers come from [results/RESULTS.md](results/RESULTS.md) (`make results`) and
[results/e2e_ollama-qwen2.5-3b.md](results/e2e_ollama-qwen2.5-3b.md) (`make eval-ollama`).
They are on the test split unless a line says otherwise; everything that was tuned was
tuned on dev. Every query and every gold label is generated from the catalog, so the
benchmark measures lookup and refusal. It does not measure how real shoppers phrase things
(§6).

## 1. The catalog

- 10,002 raw rows became 9,172 products. All 830 rejected rows have no category, and one of
  them also has a placeholder name. 13 of the 28 columns are empty in every row.
- 73% of the products are toys (6,662 of 9,172). The rest are mostly Home & Kitchen,
  Clothing and Sports.
- 8,704 products are indexed and 468 (5%) are held out as "we don't carry that" queries.
- 8,678 primary photos are indexed. 12 photo links failed: 8 return HTTP 404, and 4 are
  1×1 placeholder images that the 32-pixel minimum rejects.
- 764 indexed products share their short name with another product, mostly MightySkins
  decals that differ only in colour. They are left out of the name benchmark because no
  query could tell them apart.

## 2. Text lookup: BM25 beats CLIP

| | name Hit@1 | category Hit@1 |
|---|---|---|
| BM25 only (served) | **96.1%** | **71.4%** |
| hybrid, CLIP 10% of the vote | 92.9% | 71.4% |
| hybrid, 50/50 | 84.4% | 54.5% |
| CLIP text only | 73.4% | 21.4% |

On product names, BM25 beats CLIP on 38 queries and loses on 3 (p = 1e-8). It also beats
the 50/50 hybrid 18 to 0 (p = 8e-6). For category names, CLIP text is close to useless
(21%). CLIP's text tower learned to match captions to images, not text to text, and
product titles and category names are lexical. On dev the best CLIP share was 0, so the
assistant serves BM25 only. Text queries now skip CLIP entirely: they take 0.4 ms at the
median against 37 ms for a photo.

The test favours BM25, because the queries come from titles. Descriptive queries ("a gift
for a 3-year-old who likes trucks") were not tested, and neither was CLIP's text → image
direction, which is its real strength.

## 3. Photo lookup is the weak spot

The query photo is the second photo of a listing, which is not indexed. With it, the right
product comes first 36.3% of the time and is in the top 5 46.6% of the time. Only 1% of
those second photos are near-copies of the indexed one; the rest show the packaging, the
back of the box, or the product in use.

Adding the category name helps: Hit@1 rises to **47.3%**, with 16 queries fixed and none
broken (p = 3e-5). That uses photo-anchored re-ranking, `image cosine + 0.2 × word
overlap`, with the weight chosen on dev. Plain RRF of the photo and text lists had made
things worse: on the sample, Hit@1 fell from 99% to 31%.

## 4. "Do we carry it?": answerable from text, not from a photo

| test split | in-catalog passed | held-out names refused | famous products refused | held-out photos refused |
|---|---|---|---|---|
| first version: CLIP cosine ≥ 0.25 | 100% | **0%** | **0%** | 0% |
| calibrated guard | 100% | 93.3% | 100% | 4.5% |

The first version's threshold never refused anything. The calibrated guard is fitted to
refuse as many out-of-catalog queries as possible while passing at least 90% of in-catalog
ones on dev.

**Text.** A query passes if a top-5 product contains all of its product words, or if it
contains all of a top-5 product's short name. When text queries are wrapped in a question
("Is the … in stock?"):
- names still pass 100% of the time, and held-out names are refused 95.7% of the time;
- category browsing inside a question passes only 56.5% of the time. This is the cost of a
  strict rule; partly it comes from awkward templates ("Is the card games in stock?").

**Photos.** Image similarity cannot tell whether a product is carried. A held-out product's
photo is as close to its nearest catalog photo as a second photo of a carried product is
(median top cosine on dev: 0.84 vs 0.82), because held-out products have indexed relatives with
the same studio look.

Fitting the threshold for balanced accuracy chose 0.955. That would have refused 97% of
genuine photo queries on test, for a dev balanced accuracy of 0.52, so I dropped that objective.
Under the pass-rate constraint, the photo threshold is 0.663 and refuses 4.5%.

What the cosine does predict is whether the top match is right. Above 0.880 (fitted on dev
for ≥ 80% precision), Hit@1 is **81.5%**; below it, 26.1%. Only 18.5% of in-catalog
photos clear that line, and 72.1% of held-out photos fall below it. A photo below the
line is flagged `uncertain_image` and gets a fixed reply, not a model answer: "This photo
doesn't closely match anything in the catalog, so it may show a product we don't carry.
The closest catalog items are: …", followed by the top 3 with their prices.

## 5. End to end with a 3B local model

| | n | correct |
|---|---|---|
| price of a named product | 20 | 100% |
| category of a named product | 20 | 95% |
| picture of a named product | 20 | 100% |
| "Tell me about X", then "How much is it?" | 20 | 100% |
| named product not in the catalog | 20 | 100% refused |
| photo + "How much is this?" | 20 | **45%** (4 answered by the model, 5 hedged with the right product and price among the 3) |
| photo of a product not in the catalog | 20 | 100% (7 refused, 13 hedged) |

- **Text questions:** 79 of 80 right. The miss is a faithfulness error: the model shortened
  "Pool Rafts & Inflatable Ride-ons" to "Pool Rafts & Inflatables". The grounding check
  covers prices and URLs, not category names, so it did not catch this.
- **No made-up details:** no invented prices or links, no invalid JSON, no citation outside
  the context.
- **Confident photo matches:** 7 of the 20. The model answered 4 correctly and refused 2,
  and 1 named the wrong product. That one is the only confidently wrong answer among 40
  photo questions (2.5%). It is the failure that started the rewrite: a mixer photo
  answered as a toy smoothie set.
- **Uncertain photo matches:** 10 of the 20. All got the fixed reply. 5 list the right
  product with its price; the other 5 list three wrong items, but say that the match is not
  close.
- **Photos refused by the guard:** 3 of the 20 (2 below the image threshold, 1 near-tie).
- **Before the fixed reply:** in the run before it, the 3B model was told to hedge on the
  uncertain photos. It refused all 10 of them instead ("could not find it"), and photo
  prices scored 20%.
- **Latency:** 6.4 s at the median and 11.2 s at the 95th percentile. Almost all of it is
  the model; retrieval takes under 40 ms, and the fixed reply needs no model call.

The first end-to-end run, before two fixes, scored 0 of 20 on both category questions and
photo prices:
- the fitted guard refused "What category is the X **listed** in?" because "listed"
  appears in no product name;
- the prompt never told the model which product the photo had matched.
[DESIGN §6](DESIGN.md#6-guard) describes both fixes. They are why the guard is now fitted
on phrased queries too, using templates the end-to-end run does not use.

## 6. Limits and next steps

- **Generated questions:** they show whether lookup and refusal work, not how people phrase
  things. Next: a hand-written set of shopper queries, including descriptive ones where
  CLIP text might help.
- **Photos of products not carried:** a vision model that sees the photo and the top match
  could check identity, which CLIP ranking cannot.
- **Bigger model:** run the same benchmark with `gpt-4o-mini` (`make eval`), to separate
  what is due to the 3B model from what is due to retrieval.
- **Grounding:** extend the check from prices and URLs to category names and features.
