#!/usr/bin/env python3
"""Score saved MMQA predictions using official List EM/F1 (no live requests)."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarking import sha256_file, write_json, write_jsonl
from src.mmqa_dataset import read_jsonl
from src.mmqa_eval import evaluate, load_predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Official qid-to-answer JSON or qid/answers JSONL")
    parser.add_argument("--gold", type=Path, required=True,
                        help="Prepared gold.jsonl or original MMQA dev/train JSONL(.gz)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    summary, records = evaluate(load_predictions(args.predictions), list(read_jsonl(args.gold)))
    summary["input_files"] = {name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
                              for name, path in (("predictions", args.predictions), ("gold", args.gold))}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "summary.json", summary)
    write_jsonl(args.output / "scores.jsonl", records)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
