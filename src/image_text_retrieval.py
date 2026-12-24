"""Image-sidecar text construction and resource-aware reciprocal-rank fusion."""
from __future__ import annotations
import json


def attach_image_text(metadata: dict, text: str) -> dict:
    """Carry sidecar text across RPC without exceeding the metadata budget."""
    result = dict(metadata)
    text = text[:12000]
    while text:
        result['image_index_text'] = text
        if len(json.dumps(result, ensure_ascii=False).encode('utf-8')) <= 62000:
            return result
        text = text[:len(text) // 2]
    result.pop('image_index_text', None)
    return result


def image_index_text(title: str, metadata: dict) -> str:
    """Use resource metadata only; questions and gold labels are never inputs."""
    sections = [f"Title: {title.strip()}"] if title.strip() else []
    seen = set()
    for key in ("caption", "ocr", "derived_text"):
        value = " ".join(str(metadata.get(key) or "").split())
        if value and value not in seen:
            sections.append(value)
            seen.add(value)
    return "\n".join(sections)[:12000]


def fuse_image_routes(visual_hits: list[dict], text_hits: list[dict], limit: int) -> list[dict]:
    """Equal-weight RRF, deduplicated per image document before budgeting."""
    entries, scores, routes = {}, {}, {}
    for route, hits in (("visual", visual_hits), ("image_text", text_hits)):
        seen = set()
        for rank, hit in enumerate(hits, 1):
            meta = hit.get("metadata") or {}
            key = (("image", meta.get("document_id") or hit["id"])
                   if hit.get("modality") == "image" else ("chunk", hit["id"]))
            if key in seen:
                continue
            seen.add(key)
            entries.setdefault(key, hit)
            scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
            routes.setdefault(key, []).append(route)
    result = []
    for key in sorted(entries, key=lambda k: -scores[k])[:limit]:
        hit = dict(entries[key])
        hit["metadata"] = {**hit["metadata"], "retrieval_routes": routes[key]}
        hit["score"] = hit["retrieval_score"] = scores[key]
        result.append(hit)
    return result
