#!/usr/bin/env python3
"""Prepare a reproducible MMQA subset; never upload or mutate source resources."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mmqa_dataset import MODALITY_GROUPS, prepare_bundle


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "train"), default="dev")
    parser.add_argument("--per-group", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--groups", choices=MODALITY_GROUPS, nargs="+", default=list(MODALITY_GROUPS))
    parser.add_argument("--table-chunk-chars", type=int, default=2048)
    args = parser.parse_args(argv)
    manifest = prepare_bundle(**vars(args))
    print(json.dumps({key: manifest[key] for key in (
        "question_count", "group_counts", "resource_counts", "corpus_artifact_count",
        "largest_table_artifact_chars", "oversized_table_artifacts")}, ensure_ascii=False, indent=2))
    print(f"Prepared bundle: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
