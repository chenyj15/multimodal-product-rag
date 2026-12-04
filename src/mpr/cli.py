"""Command line entry point: `mpr <command>`. Run `mpr -h` for the list."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from mpr import config


def _artifacts(args) -> Path:
    return Path(args.artifacts) if args.artifacts else config.artifacts_dir()


def cmd_sample(args) -> int:
    from mpr import sample

    if args.broken:
        print(f"wrote {sample.write_broken(args.out)}")
        return 0
    planted = sample.generate(args.out, seed=args.seed)
    print(
        f"wrote {planted['rows_in']} catalog rows ({planted['kept']} valid) and images to {args.out}"
    )
    return 0


def cmd_download(args) -> int:
    from mpr import download

    try:
        print(download.download(args.out))
    except download.DownloadError as exc:
        print(f"download failed: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_build(args) -> int:
    from mpr import catalog, download, index

    path = Path(args.catalog) if args.catalog else download.find_catalog(Path(args.raw_dir))
    if path is None:
        print(f"no catalog CSV in {args.raw_dir}; run `make download` first", file=sys.stderr)
        return 1
    try:
        result = index.build(
            path, _artifacts(args), args.encoder or config.encoder_name(), config.image_cache_dir(),
            holdout_pct=config.holdout_pct() if args.holdout_pct is None else args.holdout_pct,
            max_reject_rate=config.max_reject_rate(), limit=args.limit, force=args.force,
        )  # fmt: skip
    except (catalog.LayoutError, catalog.QualityGateError) as exc:
        print(f"REJECTED {path.name}: {exc}", file=sys.stderr)
        return config.EXIT_REJECTED
    c = result.manifest["counts"]
    if result.status == "skipped":
        print(f"{path.name}: skipped (index in {_artifacts(args)} is up to date, fingerprint "
              f"{result.manifest['fingerprint']})")  # fmt: skip
    else:
        print(
            f"{path.name}: built {c['rows_in']:,} rows -> {c['products_indexed']:,} indexed "
            f"(+{c['products_held_out']:,} held out), {c['quarantined']:,} quarantined, "
            f"{c['images_indexed']:,} images ({c['image_failures']:,} failed), "
            f"{c['text_newly_encoded']:,} texts encoded, {result.manifest['timings_s']['total']}s"
        )
    return 0


def cmd_status(args) -> int:
    from mpr.guard import Thresholds
    from mpr.index import Index, IndexNotBuilt

    try:
        idx = Index(_artifacts(args))
    except IndexNotBuilt as exc:
        print(exc, file=sys.stderr)
        return 2
    m = idx.manifest
    print(json.dumps({k: m[k] for k in ("created_at", "catalog_file", "encoder", "fingerprint",
                                         "counts", "timings_s")}, indent=2))  # fmt: skip
    print(f"guard: {Thresholds.load(idx.dir)}")
    return 0


def _assistant(args, use_guard: bool = True):
    from mpr.answer import Assistant
    from mpr.index import Index
    from mpr.llm import client_from_env

    return Assistant(
        Index(_artifacts(args)), client_from_env(), k=config.top_k(), use_guard=use_guard
    )


def cmd_ask(args) -> int:
    from mpr import images
    from mpr.index import IndexNotBuilt

    try:
        assistant = _assistant(args)
    except IndexNotBuilt as exc:
        print(exc, file=sys.stderr)
        return 2
    image = images.open_rgb(args.image) if args.image else None
    ans = assistant.ask(" ".join(args.question), image)
    if args.json:
        print(json.dumps(ans.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(ans.text)
    for s in ans.sources:
        print(f"  [{s['label']}] {s['name']} | {s['price'] or 'no price'} | {s['url']}")
    for s in ans.suggestions:
        print(f"  (closest, not a match) {s['name']}")
    print(f"route={ans.route} status={ans.status} model={ans.model or '-'} flags={ans.flags}")
    return 0 if ans.status != "error" else 1


def cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("mpr.api:app", host=args.host, port=args.port)
    return 0


def cmd_results(args) -> int:
    from mpr import evaluate
    from mpr.index import Index

    summary = evaluate.run_results(
        Index(_artifacts(args)), Path(args.out), config.image_cache_dir(), n=args.n,
        write_guard=not args.no_write_guard,
    )  # fmt: skip
    print(f"wrote {args.out}/RESULTS.md ({summary['runtime_s']}s); guard: {summary['guard']}")
    return 0


def cmd_eval(args) -> int:
    from mpr import evaluate
    from mpr.llm import ModelUnavailable

    assistant = _assistant(args, use_guard=not args.no_guard)
    try:  # one probe call, so a missing key or a stopped Ollama never writes a bogus run
        assistant.llm.complete([{"role": "user", "content": 'Reply with the JSON {"ok": true}.'}])
    except ModelUnavailable as exc:
        print(f"model check failed, nothing written: {exc}", file=sys.stderr)
        return 1
    items = evaluate.build_qa(assistant.index, n=args.n)
    print(
        f"{len(items)} questions, model {assistant.llm.name}, guard {'on' if not args.no_guard else 'off'}"
    )
    df = evaluate.run_e2e(assistant, items, config.image_cache_dir())
    summary = evaluate.write_e2e(df, Path(args.out), assistant.llm.name, not args.no_guard,
                                 assistant.index.encoder_name)  # fmt: skip
    print(json.dumps({k: summary[k] for k in ("answerable_correct", "out_of_catalog_refused",
                                               "unsupported_claim_rate", "latency_p50_ms")}, default=float))  # fmt: skip
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mpr", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sample", help="write the synthetic sample catalog and images")
    p.add_argument("--out", default="data/sample")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--broken", action="store_true", help="write a file in the wrong layout")
    p.set_defaults(fn=cmd_sample)

    p = sub.add_parser("download", help="download the Amazon catalog from Kaggle")
    p.add_argument("--out", default="data/raw")
    p.set_defaults(fn=cmd_download)

    def with_artifacts(p):
        p.add_argument("--artifacts", default=None, help="index folder (default $MPR_ARTIFACTS)")
        return p

    p = with_artifacts(sub.add_parser("build", help="catalog -> quarantine, embeddings, FAISS"))
    p.add_argument("--catalog", default=None, help="catalog CSV (default: the one in --raw-dir)")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--encoder", default=None, help="clip | hash (default $MPR_ENCODER or clip)")
    p.add_argument("--holdout-pct", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="only the first N rows (smoke tests)")
    p.add_argument("--force", action="store_true", help="rebuild even if up to date")
    p.set_defaults(fn=cmd_build)

    p = with_artifacts(sub.add_parser("status", help="index manifest and guard thresholds"))
    p.set_defaults(fn=cmd_status)

    p = with_artifacts(sub.add_parser("ask", help="ask one question"))
    p.add_argument("question", nargs="*")
    p.add_argument("--image", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("serve", help="HTTP API on :8000")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve)

    p = with_artifacts(sub.add_parser("results", help="retrieval benchmark + guard calibration"))
    p.add_argument("--out", default="docs/results")
    p.add_argument("--n", type=int, default=300, help="queries per kind")
    p.add_argument("--no-write-guard", action="store_true")
    p.set_defaults(fn=cmd_results)

    p = with_artifacts(sub.add_parser("eval", help="end-to-end answers with the configured model"))
    p.add_argument("--out", default="docs/results")
    p.add_argument("--n", type=int, default=20, help="questions per kind")
    p.add_argument("--no-guard", action="store_true", help="ablation: always call the model")
    p.set_defaults(fn=cmd_eval)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    for noisy in ("faiss", "httpx", "httpx2", "httpcore", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
