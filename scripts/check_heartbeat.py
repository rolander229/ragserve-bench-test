#!/usr/bin/env python3
"""Exit successfully when a worker heartbeat is recent."""

import argparse
import time
from pathlib import Path


def heartbeat_is_recent(path: str, max_age_seconds: float) -> bool:
    heartbeat = Path(path)
    if not heartbeat.is_file():
        return False
    return time.time() - heartbeat.stat().st_mtime <= max_age_seconds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--max-age-seconds", type=float, default=30)
    args = parser.parse_args()
    if not heartbeat_is_recent(args.path, args.max_age_seconds):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
