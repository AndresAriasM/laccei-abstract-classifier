"""Command line: laccei-clf <stage> [options]."""
from __future__ import annotations

import argparse
import logging


def main() -> None:
    ap = argparse.ArgumentParser(prog="laccei-clf", description="LACCEI abstract classifier pipeline")
    sub = ap.add_subparsers(dest="stage", required=True)
    ex = sub.add_parser("extract", help="PDFs -> data/03_primary/abstracts.csv (+ QA reports)")
    ex.add_argument("--limit", type=int, default=None, help="dry run on the first N PDFs; writes nothing")
    ex.add_argument("--workers", type=int, default=8)
    sub.add_parser("language", help="add language columns to abstracts.csv (XLM-R + lingua)")
    cl = sub.add_parser("classify", help="predict the frozen eval set -> data/07_model_output")
    cl.add_argument("--method", choices=["keywords", "zeroshot", "scibert"], required=True)
    sub.add_parser("train-scibert", help="fine-tune SciBERT on the train pool (track labels) -> data/06_models")
    sub.add_parser("llm-prompts", help="write Gemini prompt files + manifest + empty response files")
    sub.add_parser("llm-ingest", help="parse pasted Gemini responses -> data/07_model_output")
    sub.add_parser("evidence", help="build the CAP 6640 evidence workbook -> deliverables/")
    sub.add_parser("evaluate", help="score all predictions vs gold -> data/08_reporting")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.stage == "extract":
        from .extract.run import run
        run(limit=args.limit, workers=args.workers)
    elif args.stage == "language":
        from .language import run
        run()
    elif args.stage == "classify":
        _classify(args.method)
    elif args.stage == "train-scibert":
        _train_scibert()
    elif args.stage == "llm-prompts":
        from .classifiers.llm import write_prompt_files
        print(write_prompt_files().to_string(index=False))
    elif args.stage == "llm-ingest":
        from .classifiers.llm import ingest_responses
        for f, st in ingest_responses().items():
            print(f"{st:>6}  {f}" if not st.startswith("ERROR") else f"{f}\n        {st}")
    elif args.stage == "evidence":
        from .report import build
        print(build())
    elif args.stage == "evaluate":
        from .evaluate import run
        print(run().to_string(index=False))


def _classify(method: str) -> None:
    import pandas as pd

    from .config import path
    ev = pd.read_csv(path("model_input") / "eval_set.csv", dtype=str)
    if method == "keywords":
        from .classifiers.keywords import keyword_label
        pred = pd.DataFrame({"id": ev.id, "pred": ev.abstract.map(keyword_label)})
        name = "keyword_preds.csv"
    elif method == "scibert":
        from .classifiers.scibert import predict
        pred = predict(ev.abstract.tolist())
        pred.insert(0, "id", ev.id)
        name = "scibert_preds.csv"
    else:
        from .classifiers.zeroshot import classify
        pred = classify(ev.abstract.tolist())
        pred.insert(0, "id", ev.id)
        name = "deberta_zeroshot_preds.csv"
    pred.to_csv(path("model_output") / name, index=False)
    logging.getLogger(__name__).info("wrote %s (%d rows)", name, len(pred))


if __name__ == "__main__":
    main()


def _train_scibert() -> None:
    import pandas as pd

    from .classifiers.scibert import train
    from .config import path
    from .sampling import train_pool
    a = pd.read_csv(path("primary") / "abstracts.csv", dtype=str)
    a = a[a.lang == "en"]
    frozen = pd.concat([pd.read_csv(path("model_input") / f, dtype=str)
                        for f in ("eval_set.csv", "fewshot_examples.csv")])
    tr = train_pool(a, frozen)
    tr.to_csv(path("model_input") / "train_pool.csv", index=False)
    hist, _ = train(tr)
    hist.to_csv(path("reporting") / "scibert_training_history.csv", index=False)
    print(hist.to_string(index=False))
