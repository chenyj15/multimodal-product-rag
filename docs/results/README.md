# Generated results

The pipeline writes everything in this folder; nothing here is edited by hand.

- `make results` writes `RESULTS.md`, `summary.json` and one CSV per table: per-query
  retrieval results, metrics, paired comparisons, the fusion-weight sweep, and the guard on
  the test split.
- `make eval`, `make eval-no-guard` and `make eval-ollama` write `e2e_<model>.md/.csv/.json`
  and add a row to `E2E_RUNS.md`.

The committed files come from the real catalog (Amazon Product Dataset 2020 sample) with
CLIP ViT-B/32 and, for the end-to-end run, `qwen2.5:3b` through Ollama. The write-up is
[../FINDINGS.md](../FINDINGS.md). The sample run writes to `out/sample-results/` instead,
which is not committed.
