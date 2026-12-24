"""Prepare a fixed MMQA workload with runtime inputs separate from labels."""

from __future__ import annotations

import gzip
import json
import platform
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from PIL import Image

from src.benchmarking import sha256_file, utc_now, write_json, write_jsonl


MODALITY_GROUPS = ("image", "image+table", "image+text", "table", "table+text", "text")
SINGLE_HOP_TYPES = {"TextQ", "TableQ", "ImageQ", "ImageListQ"}
BUNDLE_VERSION = "ragbench-mmqa-bundle/v1"


def read_jsonl(path: Path) -> Iterable[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number}: expected a JSON object")
                yield row


def resource_id(value) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"invalid resource ID: {value!r}")
    return value


def candidate_context(question: dict) -> dict[str, list[str]]:
    metadata = question["metadata"]
    return {
        "text": sorted(set(metadata["text_doc_ids"])),
        "table": [metadata["table_id"]],
        "image": sorted(set(metadata["image_doc_ids"])),
    }


def table_artifacts(record: dict, *, max_chars: int) -> list[dict]:
    """Group complete rows, repeat headers, retain original row/column indices.

    A single oversized row is never split. The manifest reports the largest
    artifact so a downstream character chunker can be configured accordingly.
    """
    table = record["table"]
    headers = [str(column["column_name"]) for column in table["header"]]
    if not headers:
        raise ValueError(f"table {record['id']} has no columns")

    def cell(value):
        return str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|")

    prefix = (
        f"# {record['title']}\n\nTable: {table.get('table_name', '')}\n"
        f"Resource ID: {record['id']}\nSource: {record['url']}\n\n"
        + "| " + " | ".join(cell(header) for header in headers) + " |\n"
        + "| " + " | ".join("---" for _ in headers) + " |\n"
    )
    result = []
    pending_rows = []
    pending_text = ""

    def emit():
        result.append({"content": prefix + pending_text,
                       "row_indices": list(pending_rows),
                       "column_indices": list(range(len(headers))),
                       "oversized": len(prefix + pending_text) > max_chars})

    for index, row in enumerate(table["table_rows"]):
        if len(row) != len(headers):
            raise ValueError(f"table {record['id']} row {index}: column count mismatch")
        text = "| " + " | ".join(cell(item["text"]) for item in row) + " |\n"
        if pending_rows and len(prefix + pending_text + text) > max_chars:
            emit()
            pending_rows, pending_text = [], ""
        pending_rows.append(index)
        pending_text += text
    if pending_rows:
        emit()
    else:
        raise ValueError(f"table {record['id']} has no rows")
    return result


def prepare_bundle(*, dataset_dir: Path, images_dir: Path, output: Path,
                   split: str = "dev", per_group: int = 10, seed: int = 0,
                   groups=MODALITY_GROUPS, table_chunk_chars: int = 2048) -> dict:
    if split not in {"dev", "train"}:
        raise ValueError("only dev/train carry the gold labels required for stratification")
    if per_group < 1 or table_chunk_chars < 1:
        raise ValueError("per-group and table-chunk-chars must be positive")
    if not groups or len(set(groups)) != len(groups) or not set(groups) <= set(MODALITY_GROUPS):
        raise ValueError("groups must be distinct supported modality combinations")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    dataset_dir, images_dir = dataset_dir.resolve(), images_dir.resolve()
    source_paths = {name: dataset_dir / f"MMQA_{name}.jsonl.gz"
                    for name in (split, "texts", "tables", "images")}
    for path in source_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)

    # Hold full image metadata, but only IDs for the much larger text/table corpora.
    image_records = {}
    for record in read_jsonl(source_paths["images"]):
        identifier = resource_id(record["id"])
        if identifier in image_records:
            raise ValueError(f"duplicate image ID: {identifier}")
        image_records[identifier] = record
    known_ids = {"image": set(image_records)}
    for modality, plural in (("text", "texts"), ("table", "tables")):
        identifiers = set()
        for record in read_jsonl(source_paths[plural]):
            identifier = resource_id(record["id"])
            if identifier in identifiers:
                raise ValueError(f"duplicate {modality} ID: {identifier}")
            identifiers.add(identifier)
        known_ids[modality] = identifiers

    image_paths = {}
    image_errors = []
    for identifier, record in sorted(image_records.items()):
        path = (images_dir / record["path"]).resolve()
        if not path.is_relative_to(images_dir):
            raise ValueError(f"image path escapes resource directory: {record['path']}")
        if not path.is_file() or path.stat().st_size == 0:
            image_errors.append({"id": identifier, "path": record["path"],
                                 "reason": "missing_or_empty"})
        else:
            image_paths[identifier] = path

    eligible = defaultdict(list)
    excluded = []
    seen_qids = set()
    for question in read_jsonl(source_paths[split]):
        qid = resource_id(question["qid"])
        if qid in seen_qids:
            raise ValueError(f"duplicate question ID: {qid}")
        seen_qids.add(qid)
        candidates = candidate_context(question)
        supporting = question.get("supporting_context", [])
        reason = None
        if not question.get("question", "").strip() or not question.get("answers") or not supporting:
            reason = "missing_question_or_labels"
        elif any(identifier not in known_ids[modality]
                 for modality, identifiers in candidates.items() for identifier in identifiers):
            reason = "missing_candidate_metadata"
        elif any(item["doc_part"] not in candidates
                 or item["doc_id"] not in candidates[item["doc_part"]] for item in supporting):
            reason = "support_outside_candidate_context"
        elif any(identifier not in image_paths for identifier in candidates["image"]):
            reason = "missing_or_empty_candidate_image"
        if reason:
            excluded.append({"qid": qid, "reason": reason})
            continue
        group = "+".join(sorted({item["doc_part"] for item in supporting}))
        if group not in MODALITY_GROUPS:
            excluded.append({"qid": qid, "reason": "unsupported_modality_combination"})
            continue
        eligible[group].append(question)

    rng = random.Random(seed)
    selected = []
    for group in sorted(groups):
        pool = sorted(eligible[group], key=lambda row: row["qid"])
        if len(pool) < per_group:
            raise ValueError(f"{group}: need {per_group} eligible questions, found {len(pool)}")
        selected.extend(rng.sample(pool, per_group))
    required = {modality: set() for modality in ("text", "table", "image")}
    for question in selected:
        for modality, identifiers in candidate_context(question).items():
            required[modality].update(identifiers)

    selected_resources = {"image": {identifier: image_records[identifier] for identifier in required["image"]}}
    for modality, plural in (("text", "texts"), ("table", "tables")):
        selected_resources[modality] = {record["id"]: record for record in read_jsonl(source_paths[plural])
                                        if record["id"] in required[modality]}
    # Decode selected images, not just headers. Failure prevents releasing a bundle.
    image_details = {}
    for identifier in sorted(required["image"]):
        path = image_paths[identifier]
        try:
            with Image.open(path) as image:
                image.load()
                image_details[identifier] = {"width": image.width, "height": image.height,
                                             "format": image.format}
        except Exception as exc:
            raise ValueError(f"selected image cannot be decoded: {path}") from exc

    tables = {identifier: table_artifacts(record, max_chars=table_chunk_chars)
              for identifier, record in selected_resources["table"].items()}
    output.mkdir(parents=True, exist_ok=False)
    resources = []
    for modality in ("text", "table", "image"):
        for identifier, record in sorted(selected_resources[modality].items()):
            entry = {"id": identifier, "modality": modality,
                     "title": record["title"], "url": record["url"], "artifacts": []}
            if modality == "image":
                path = image_paths[identifier]
                entry.update(path=str(path), sha256=sha256_file(path),
                             byte_size=path.stat().st_size, **image_details[identifier])
            elif modality == "text":
                relative = Path("corpus/text") / f"{identifier}.md"
                content = (f"# {record['title']}\n\nResource ID: {identifier}\n"
                           f"Source: {record['url']}\n\n{record['text']}\n")
                path = output / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
                entry["artifacts"].append({"path": str(relative), "sha256": sha256_file(path)})
            else:
                relative = Path("structured_tables") / f"{identifier}.json"
                (output / relative).parent.mkdir(parents=True, exist_ok=True)
                write_json(output / relative, record)
                entry["structured_path"] = str(relative)
                for index, artifact in enumerate(tables[identifier]):
                    relative = Path("corpus/table") / identifier / f"rows-{index:04d}.md"
                    path = output / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(artifact["content"], encoding="utf-8")
                    entry["artifacts"].append({"path": str(relative), "sha256": sha256_file(path),
                                                **{key: value for key, value in artifact.items() if key != "content"}})
            resources.append(entry)

    runtime = [{"qid": question["qid"], "question": question["question"],
                "candidate_context": candidate_context(question)} for question in selected]
    gold = []
    for question in selected:
        modalities = sorted({item["doc_part"] for item in question["supporting_context"]})
        gold.append({"qid": question["qid"], "answers": question["answers"],
                     "supporting_context": question["supporting_context"],
                     "question_type": question["metadata"]["type"],
                     "required_modalities": modalities,
                     "modality_group": "+".join(modalities),
                     "answer_modalities": sorted({item["modality"] for item in question["answers"]}),
                     "hop_type": "Single-hop" if question["metadata"]["type"] in SINGLE_HOP_TYPES else "Multi-hop"})
    write_jsonl(output / "questions.jsonl", runtime)
    write_jsonl(output / "gold.jsonl", gold)
    write_jsonl(output / "resources.jsonl", resources)
    table_lengths = [len(artifact["content"]) for artifacts in tables.values() for artifact in artifacts]
    manifest = {
        "schema_version": BUNDLE_VERSION, "created_at": utc_now(),
        "dataset": "MultimodalQA", "split": split, "seed": seed, "per_group": per_group,
        "sampling_algorithm": "sorted-qid/random.Random.sample",
        "python_version": platform.python_version(),
        "groups": sorted(groups), "question_count": len(selected),
        "selected_qids": [question["qid"] for question in selected],
        "group_counts": dict(sorted(Counter(record["modality_group"] for record in gold).items())),
        "resource_counts": {key: len(value) for key, value in required.items()},
        "corpus_artifact_count": sum(len(record["artifacts"]) for record in resources),
        "source_files": {name: {"path": str(path), "sha256": sha256_file(path)}
                         for name, path in source_paths.items()},
        "images_dir": str(images_dir), "image_checks": {
            "metadata_count": len(image_records), "missing_or_empty": image_errors,
            "selected_decoded": len(image_details)},
        "excluded_questions": excluded,
        "table_chunk_chars": table_chunk_chars,
        "largest_table_artifact_chars": max(table_lengths, default=0),
        "oversized_table_artifacts": sum(artifact["oversized"] for artifacts in tables.values() for artifact in artifacts),
        "runtime_inputs": ["questions.jsonl", "resources.jsonl", "corpus/", "structured_tables/"],
        "scoring_only": ["gold.jsonl"],
    }
    manifest["bundle_files"] = {name: sha256_file(output / name)
                                for name in ("questions.jsonl", "gold.jsonl", "resources.jsonl")}
    write_json(output / "manifest.json", manifest)
    return manifest
