#!/usr/bin/env python3
"""Exit successfully when a RAGBench gRPC service reports SERVING."""

import argparse
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rpc.clients import check_target, check_target_reachable


async def check(target: str, connect_only: bool = False) -> None:
    checker = check_target_reachable if connect_only else check_target
    await checker(target, timeout=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--connect-only", action="store_true")
    args = parser.parse_args()
    asyncio.run(check(args.target, args.connect_only))


if __name__ == "__main__":
    main()
