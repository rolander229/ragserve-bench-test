#!/usr/bin/env python3
"""Add resumable image title/description vectors without touching original images."""
import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.contracts import ExecutionContext
from src.image_text_retrieval import image_index_text
from src.mmqa_ingest import document_ids_for_resources
from src.rpc.clients import GrpcEmbedder
from src.vectorstore.milvus_store import MilvusVectorStore


async def run(args):
    registry = json.loads((args.bundle / "registry.json").read_text())
    resources = [json.loads(line) for line in (args.bundle / "resources.jsonl").read_text().splitlines()]
    original = MilvusVectorStore(uri=args.milvus_uri, collection_name=args.collection, dim=args.dim)
    auxiliary = MilvusVectorStore(uri=args.milvus_uri, collection_name=args.collection + "_image_text", dim=args.dim)
    # Read only resources, never questions/answers/supporting-context labels.
    originals = original.client.query(collection_name=args.collection, filter='modality == "image"',
                                     output_fields=["id", "metadata", "source", "document_id"], limit=16384)
    by_document = {}
    for row in originals:
        by_document.setdefault(row["document_id"], row)
    existing = auxiliary.client.query(collection_name=auxiliary.collection_name, filter='id >= 0',
                                      output_fields=["metadata"], limit=16384)
    signatures = {json.loads(row["metadata"]).get("index_signature") for row in existing}
    encoder = GrpcEmbedder(args.embedding_target)
    counts = {"images": 0, "documents": 0, "indexed": 0, "reused": 0, "missing": 0}
    plans = {}
    for resource in resources:
        if resource["modality"] != "image":
            continue
        counts["images"] += 1
        documents = document_ids_for_resources(registry, [resource["id"]])
        row = next((by_document[d] for d in documents if d in by_document), None)
        if row is None:
            counts["missing"] += 1
            continue
        plan = plans.setdefault(row["document_id"], {"row": row, "titles": set(), "resources": []})
        if resource.get("title"):
            plan["titles"].add(resource["title"])
        plan["resources"].append(resource["id"])
    counts["documents"] = len(plans)
    try:
        for plan in plans.values():
            row = plan["row"]
            metadata = json.loads(row["metadata"])
            text = image_index_text("; ".join(sorted(plan["titles"])), metadata)
            if not text:
                raise ValueError(f"Image {row['document_id']} has no title or derived text")
            signature = hashlib.sha256((str(row["id"]) + "\n" + text).encode()).hexdigest()
            if signature in signatures:
                counts["reused"] += 1
                continue
            vectors = await encoder.encode_documents([text], modalities=["text"],
                                                     context=ExecutionContext.with_timeout(120000))
            # Replacements affect only the sidecar. A rerun repairs interrupted writes.
            auxiliary.delete_by_document_id(row["document_id"])
            auxiliary.insert(vectors, [{"document_id": row["document_id"], "type": "image",
                "source": row["source"], "original_chunk_id": int(row["id"]),
                "resource_ids": plan["resources"], "index_text": text,
                "index_signature": signature}])
            signatures.add(signature)
            counts["indexed"] += 1
            if counts["indexed"] % 10 == 0:
                print(json.dumps(counts), flush=True)
        auxiliary.client.flush(collection_name=auxiliary.collection_name)
    finally:
        await encoder.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts), flush=True)
    if counts["missing"]:
        raise RuntimeError("Some image resources have no original vector; see summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--milvus-uri", required=True)
    parser.add_argument("--collection", default="multimodal_docs_v2")
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--embedding-target", required=True, help="Existing text embedding gRPC service")
    parser.add_argument("--output", type=Path, default=Path("results/image-text-backfill/summary.json"))
    asyncio.run(run(parser.parse_args()))
