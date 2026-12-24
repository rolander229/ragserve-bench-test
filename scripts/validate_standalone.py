"""Validate rendered standalone manifests before cluster installation."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml


def main(path: str) -> int:
    docs = list(yaml.safe_load_all(Path(path).read_text()))
    images: list[str] = []
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        for container in doc.get("spec", {}).get("template", {}).get("spec", {}).get("containers", []):
            images.append(container.get("image", ""))
    errors = []
    if not any("milvus" in image for image in images):
        errors.append("rendered output has no Milvus image")
    for image in images:
        if not image.startswith("registry.example.com/"):
            errors.append(f"non-Harbor image: {image}")
        if "@sha256:" not in image:
            errors.append(f"image digest missing: {image}")
    if errors:
        print("standalone preflight failed:")
        print("\n".join(f"- {error}" for error in errors))
        return 1
    print(f"standalone preflight passed ({len(images)} container images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
