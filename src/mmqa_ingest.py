"""Map prepared MultimodalQA resources onto serving document IDs.

A prepared bundle names its evidence with MMQA-native resource IDs, while the
serving stack names ingested content with its own document IDs. One original
table is stored as several row-group artifacts, so those artifacts must stay
attached to the same resource. This module builds the upload plan for a bundle,
records the registry produced by an ingest run, and answers both directions of
the mapping so later retrieval can be restricted to a question's candidates.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable, Sequence

import httpx

from src.benchmarking import sha256_file, utc_now, write_json
from src.mmqa_dataset import read_jsonl


REGISTRY_VERSION = "ragbench-mmqa-registry/v1"
RESOURCE_MODALITIES = ("text", "table", "image")
UPLOAD_EXTENSIONS = frozenset({".md", ".txt", ".jpg", ".jpeg", ".png"})


@dataclass(frozen=True)
class Artifact:
    """One uploadable file of an original MMQA resource."""

    resource_id: str
    modality: str
    source: str
    filename: str
    sha256: str
    byte_size: int
    path: Path

    @property
    def key(self) -> str:
        return f"{self.modality}/{self.resource_id}/{self.source}"


def artifact_filename(resource_id: str, modality: str, source: str) -> str:
    """Return the deterministic upload filename for one artifact."""
    suffix = Path(source).suffix.lower()
    if suffix not in UPLOAD_EXTENSIONS:
        raise ValueError(f"unsupported upload extension for {source}")
    if modality == "text":
        return f"mmqa-text-{resource_id}{suffix}"
    if modality == "table":
        return f"mmqa-table-{resource_id}-{Path(source).stem}{suffix}"
    if modality == "image":
        return f"mmqa-image-{resource_id}{suffix}"
    raise ValueError(f"unsupported modality: {modality}")


def read_resources(bundle: Path) -> list[dict]:
    return list(read_jsonl(bundle / "resources.jsonl"))


def _entries(bundle: Path, row: dict) -> list[dict]:
    if row["modality"] == "image":
        return [{"source": row["path"], "path": Path(row["path"]),
                 "sha256": row["sha256"], "byte_size": row["byte_size"]}]
    entries = [{"source": entry["path"], "path": bundle / entry["path"],
                "sha256": entry["sha256"], "byte_size": None}
               for entry in row.get("artifacts", [])]
    if not entries:
        raise ValueError(f"{row['id']}: resource has no artifacts")
    return entries


def build_artifacts(bundle: Path, *, resources: Sequence[dict] | None = None,
                    modalities: Iterable[str] = RESOURCE_MODALITIES) -> list[Artifact]:
    """Expand bundle resources into upload items, verifying content checksums."""
    selected = tuple(modalities)
    if not selected or not set(selected) <= set(RESOURCE_MODALITIES):
        raise ValueError("modalities must be a non-empty subset of text/table/image")
    rows = list(resources) if resources is not None else read_resources(bundle)
    seen: set[str] = set()
    artifacts: list[Artifact] = []
    for row in rows:
        identifier, modality = row["id"], row["modality"]
        if modality not in RESOURCE_MODALITIES:
            raise ValueError(f"{identifier}: unsupported modality {modality!r}")
        if identifier in seen:
            raise ValueError(f"duplicate resource ID: {identifier}")
        seen.add(identifier)
        if modality not in selected:
            continue
        for entry in _entries(bundle, row):
            path = entry["path"]
            if not path.is_file():
                raise FileNotFoundError(f"{identifier}: missing artifact {entry['source']}")
            digest = sha256_file(path)
            if digest != entry["sha256"]:
                raise ValueError(f"{identifier}: checksum mismatch for {entry['source']}")
            size = path.stat().st_size
            if entry["byte_size"] is not None and size != entry["byte_size"]:
                raise ValueError(f"{identifier}: byte size mismatch for {entry['source']}")
            artifacts.append(Artifact(
                resource_id=identifier, modality=modality, source=str(entry["source"]),
                filename=artifact_filename(identifier, modality, str(entry["source"])),
                sha256=digest, byte_size=size, path=path,
            ))
    order = {modality: index for index, modality in enumerate(RESOURCE_MODALITIES)}
    artifacts.sort(key=lambda item: (order[item.modality], item.resource_id, item.source))
    return artifacts


def plan_summary(artifacts: Sequence[Artifact]) -> dict:
    counts = {modality: 0 for modality in RESOURCE_MODALITIES}
    for artifact in artifacts:
        counts[artifact.modality] += 1
    return {
        "resources": len({artifact.resource_id for artifact in artifacts}),
        "artifacts": len(artifacts),
        "artifact_counts": counts,
        "bytes": sum(artifact.byte_size for artifact in artifacts),
    }


async def document_ready(client: httpx.AsyncClient, base_url: str, document_id: str) -> bool:
    """Report whether a document ID of a previous run is still retrievable."""
    response = await client.get(f"{base_url}/api/v1/documents/{document_id}")
    if response.status_code == 404:
        return False
    response.raise_for_status()
    return response.json().get("status") == "ready"


async def upload_artifact(client: httpx.AsyncClient, artifact: Artifact, *,
                          base_url: str, poll_interval_seconds: float,
                          timeout_seconds: float) -> dict:
    """Upload one artifact and wait until its document is ready for retrieval."""
    started = perf_counter()
    record = {
        "key": artifact.key, "resource_id": artifact.resource_id,
        "modality": artifact.modality, "path": artifact.source,
        "filename": artifact.filename, "sha256": artifact.sha256,
        "byte_size": artifact.byte_size, "document_id": None, "job_id": None,
        "chunks": None, "status": None, "stage": None, "document_status": None,
        "reused": False, "success": False, "error": None, "error_code": None,
    }

    async def lifecycle() -> None:
        with artifact.path.open("rb") as handle:
            response = await client.post(
                f"{base_url}/api/v1/documents",
                files={"document": (artifact.filename, handle,
                                    mimetypes.guess_type(artifact.filename)[0]
                                    or "application/octet-stream")},
            )
        response.raise_for_status()
        accepted = response.json()
        record["document_id"] = accepted["document_id"]
        record["job_id"] = accepted["job_id"]
        if accepted.get("status") == "completed":
            record["reused"] = True
        else:
            while True:
                response = await client.get(f"{base_url}/api/v1/jobs/{record['job_id']}")
                response.raise_for_status()
                job = response.json()
                record["status"], record["stage"] = job.get("status"), job.get("stage")
                if job["status"] in {"failed", "cancelled"}:
                    record.update(error=job.get("error") or job["status"],
                                  error_code=job.get("error_code") or job["status"])
                    return
                if job["status"] == "completed":
                    record["chunks"] = job.get("chunks")
                    if not isinstance(record["chunks"], int) or record["chunks"] <= 0:
                        record.update(error="completed job produced no chunks",
                                      error_code="empty_document")
                        return
                    break
                await asyncio.sleep(poll_interval_seconds)
        response = await client.get(f"{base_url}/api/v1/documents/{record['document_id']}")
        response.raise_for_status()
        record["document_status"] = response.json().get("status")
        if record["document_status"] != "ready":
            record.update(error=f"document is {record['document_status']}",
                          error_code="document_not_ready")
            return
        record["success"] = True

    try:
        await asyncio.wait_for(lifecycle(), timeout=timeout_seconds)
    except (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException) as exc:
        record.update(error=f"{type(exc).__name__}: ingestion deadline exceeded",
                      error_code="ingestion_timeout", timed_out=True)
    except httpx.HTTPStatusError as exc:
        record.update(error=str(exc) or f"HTTP {exc.response.status_code}",
                      error_code="http_error", status_code=exc.response.status_code)
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        record.update(error=str(exc) or type(exc).__name__, error_code=type(exc).__name__)
    record["elapsed_ms"] = (perf_counter() - started) * 1000
    return record


def finalize_registry(registry: dict) -> dict:
    """Rebuild the document index and counts from the recorded resources."""
    documents: dict[str, dict] = {}
    failures: list[dict] = []
    for resource_id, resource in registry["resources"].items():
        resource["artifacts"].sort(key=lambda item: item["path"])
        for entry in resource["artifacts"]:
            if not entry.get("success"):
                failures.append({"resource_id": resource_id, "path": entry["path"],
                                 "error": entry.get("error") or "upload failed",
                                 "error_code": entry.get("error_code")})
            document_id = entry.get("document_id")
            if not entry.get("success") or not document_id:
                continue
            document = documents.setdefault(document_id, {"resource_ids": [], "modalities": [],
                                                          "artifacts": []})
            if resource_id not in document["resource_ids"]:
                document["resource_ids"].append(resource_id)
            if resource["modality"] not in document["modalities"]:
                document["modalities"].append(resource["modality"])
            document["artifacts"].append(f"{resource['modality']}/{resource_id}/{entry['path']}")
    for document in documents.values():
        document["resource_ids"].sort()
        document["modalities"].sort()
        document["artifacts"].sort()
    registry["documents"] = documents
    registry["failures"] = failures
    registry["counts"] = {
        "resources": len(registry["resources"]),
        "artifacts": sum(len(resource["artifacts"]) for resource in registry["resources"].values()),
        "documents": len(documents), "failed_artifacts": len(failures),
        "shared_documents": sum(len(document["resource_ids"]) > 1
                                for document in documents.values()),
    }
    return registry


def build_registry(*, bundle: Path, gateway_url: str, artifacts: Sequence[Artifact],
                   records: dict[str, dict], require_complete: bool = True) -> dict:
    """Record resource-to-document mappings for the artifacts of a bundle.

    ``require_complete=False`` records only the artifacts already present in
    ``records``, so a long-running ingest can persist partial progress without
    claiming the remaining artifacts failed.
    """
    missing = [artifact.key for artifact in artifacts if artifact.key not in records]
    if missing and require_complete:
        raise ValueError(f"missing ingest records for artifacts: {missing[:3]}")
    artifacts = [artifact for artifact in artifacts if artifact.key in records]
    resources: dict[str, dict] = {}
    for artifact in artifacts:
        record = records[artifact.key]
        entry = {
            "path": artifact.source, "filename": artifact.filename,
            "sha256": artifact.sha256, "byte_size": artifact.byte_size,
            "success": bool(record.get("success")),
            "document_id": record.get("document_id"), "job_id": record.get("job_id"),
            "chunks": record.get("chunks"), "reused": bool(record.get("reused")),
            "resumed": bool(record.get("resumed")),
        }
        if not entry["success"]:
            entry["error"] = record.get("error") or record.get("error_code") or "upload failed"
            entry["error_code"] = record.get("error_code")
        resource = resources.setdefault(artifact.resource_id,
                                        {"modality": artifact.modality, "artifacts": []})
        resource["artifacts"].append(entry)
    registry = {
        "schema_version": REGISTRY_VERSION,
        "created_at": utc_now(),
        "gateway_url": gateway_url,
        "bundle": {"path": str(bundle.resolve()),
                   "resources_sha256": sha256_file(bundle / "resources.jsonl")},
        "resources": resources,
    }
    return finalize_registry(registry)


def merge_registries(previous: dict, current: dict) -> dict:
    """Union two registries, preferring the entry recorded by the newer run."""
    resources = {resource_id: {"modality": resource["modality"],
                               "artifacts": list(resource["artifacts"])}
                 for resource_id, resource in previous.get("resources", {}).items()}
    for resource_id, resource in current["resources"].items():
        target = resources.setdefault(resource_id, {"modality": resource["modality"],
                                                    "artifacts": []})
        entries = {entry["path"]: entry for entry in target["artifacts"]}
        entries.update({entry["path"]: entry for entry in resource["artifacts"]})
        target["modality"] = resource["modality"]
        target["artifacts"] = list(entries.values())
    merged = {**previous, **current, "resources": resources,
              "created_at": previous.get("created_at", current["created_at"]),
              "updated_at": current["created_at"]}
    return finalize_registry(merged)


def write_registry(path: Path, registry: dict) -> None:
    write_json(path, registry)


def load_registry(path: Path) -> dict | None:
    if not path.is_file():
        return None
    registry = json.loads(path.read_text(encoding="utf-8"))
    if registry.get("schema_version") != REGISTRY_VERSION:
        raise ValueError(f"unsupported registry schema: {registry.get('schema_version')}")
    return registry


def registry_records(registry: dict) -> dict[str, dict]:
    """Return the stored ingest records keyed by artifact key."""
    records = {}
    for resource_id, resource in registry.get("resources", {}).items():
        for entry in resource["artifacts"]:
            key = f"{resource['modality']}/{resource_id}/{entry['path']}"
            records[key] = {"key": key, "resource_id": resource_id,
                            "modality": resource["modality"], "path": entry["path"],
                            "filename": entry.get("filename"), "sha256": entry["sha256"],
                            "byte_size": entry.get("byte_size", 0),
                            "document_id": entry.get("document_id"),
                            "job_id": entry.get("job_id"), "chunks": entry.get("chunks"),
                            "reused": bool(entry.get("reused")), "success": bool(entry.get("success")),
                            "error": entry.get("error"), "error_code": entry.get("error_code")}
    return records


def document_ids_for_resources(registry: dict, resource_ids: Iterable[str]) -> list[str]:
    """Map original MMQA resource IDs to the serving document IDs that hold them."""
    wanted = {str(value) for value in resource_ids}
    return sorted(document_id for document_id, document in registry.get("documents", {}).items()
                  if wanted & set(document["resource_ids"]))


def resources_for_documents(registry: dict, document_ids: Iterable[str]) -> list[str]:
    """Map serving document IDs back to the original MMQA resource IDs."""
    documents = registry.get("documents", {})
    found = set()
    for document_id in document_ids:
        found.update(documents.get(str(document_id), {}).get("resource_ids", []))
    return sorted(found)


def summarize_ingest(records: Sequence[dict]) -> dict:
    success = [record for record in records if record.get("success")]
    summary = {
        "artifacts": len(records), "successful_artifacts": len(success),
        "failed_artifacts": len(records) - len(success),
        "reused_artifacts": sum(bool(record.get("reused")) for record in records),
        "resumed_artifacts": sum(bool(record.get("resumed")) for record in records),
        "documents": len({record["document_id"] for record in success
                          if record.get("document_id")}),
        "chunks": sum(record.get("chunks") or 0 for record in success),
        "bytes": sum(record.get("byte_size") or 0 for record in success),
    }
    for modality in RESOURCE_MODALITIES:
        group = [record for record in records if record["modality"] == modality]
        summary[f"{modality}_artifacts"] = len(group)
        summary[f"{modality}_successful_artifacts"] = sum(
            bool(record.get("success")) for record in group)
    return summary
