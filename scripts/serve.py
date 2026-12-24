#!/usr/bin/env python3
"""Start the online retrieval service.

Usage:
    python scripts/serve.py
    python scripts/serve.py --host 0.0.0.0 --port 8000 --workers 2
    python scripts/serve.py --reload
"""

import argparse
import sys
from pathlib import Path

# Ensure project root is in sys.path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import uvicorn

from config.settings import Settings


def main():
    settings = Settings()

    parser = argparse.ArgumentParser(description="Start RAG retrieval service")
    parser.add_argument("--host", default=settings.host, help="Bind host")
    parser.add_argument(
        "--port", type=int, default=settings.port, help="Bind port"
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Number of workers"
    )
    parser.add_argument(
        "--reload", action="store_true", help="Enable auto-reload for dev"
    )
    args = parser.parse_args()

    uvicorn.run(
        "src.serving.app:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
