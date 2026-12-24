#!/usr/bin/env python3
"""Download a pinned Hugging Face model into a persistent volume."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download
from loguru import logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True, help="Hugging Face model ID")
    parser.add_argument(
        "--revision",
        required=True,
        help="Immutable model commit SHA or a pinned release tag",
    )
    parser.add_argument("--output", required=True, help="Target model directory")
    parser.add_argument(
        "--allow-pattern",
        action="append",
        default=[],
        help="Glob pattern to retain from the snapshot; repeat as needed",
    )
    args = parser.parse_args()
    if args.revision.strip().lower() in {"", "main", "master", "latest"}:
        parser.error("--revision must be an immutable commit SHA or pinned tag")
    return args


def main() -> None:
    args = parse_args()
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Downloading model {} at revision {} to {}",
        args.model_id,
        args.revision,
        output,
    )
    download_args = {
        "repo_id": args.model_id,
        "revision": args.revision,
        "local_dir": output,
    }
    if args.allow_pattern:
        download_args["allow_patterns"] = args.allow_pattern
    snapshot_download(**download_args)
    (output / ".ragbench-model-revision").write_text(
        f"{args.model_id}\n{args.revision}\n", encoding="utf-8"
    )
    logger.info("Model download completed")


if __name__ == "__main__":
    main()
