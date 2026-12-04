# Generated results

The pipeline writes everything in this folder; nothing here is edited by hand.

- `make results` writes `RESULTS.md`, `summary.json` and one CSV per table: per-query
  retrieval results, metrics, paired comparisons, the fusion-weight sweep, and the guard on
  the test split.
- `make eval`, `make eval-no-guard` and `make eval-ollama` write `e2e_<model>.md/.csv/.json`
  and add a row to `E2E_RUNS.md`.

The real-catalog results get committed here after the first full run. Until then this folder
holds only this note. The sample run writes to `out/sample-results/` instead, which is not
committed.
