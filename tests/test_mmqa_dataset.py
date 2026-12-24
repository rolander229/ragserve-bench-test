import gzip
import json
from pathlib import Path

import pytest
from PIL import Image

from src.mmqa_dataset import MODALITY_GROUPS, prepare_bundle, read_jsonl, table_artifacts


def source_corpus(tmp_path):
    data = tmp_path / "dataset"
    images = tmp_path / "images"
    data.mkdir()
    images.mkdir()
    Image.new("RGB", (16, 10), "red").save(images / "image1.png")
    table = {"id": "table1", "title": "Example", "url": "https://example.org/table", "table": {
        "table_name": "Entries", "header": [{"column_name": "Name"}, {"column_name": "Value"}],
        "table_rows": [[{"text": f"entry-{i}"}, {"text": str(i)}] for i in range(3)]}}
    questions = []
    for group in MODALITY_GROUPS:
        questions.append({
            "qid": group.replace("+", "-"), "question": f"Question about {group}",
            "answers": [{"answer": "SECRET_GOLD", "modality": group.split("+")[-1], "type": "string"}],
            "supporting_context": [{"doc_id": f"{modality}1", "doc_part": modality}
                                   for modality in group.split("+")],
            "metadata": {"text_doc_ids": ["text1", "text2"], "image_doc_ids": ["image1"],
                         "table_id": "table1", "type": "TextQ" if group == "text" else "Compose(TextQ,TableQ)",
                         "intermediate_answers": ["SECRET_INTERMEDIATE"]},
        })
    anomaly = dict(questions[0], qid="anomaly", supporting_context=[{"doc_id": "other", "doc_part": "image"}])
    records = {
        "dev": questions + [anomaly], "tables": [table],
        "texts": [{"id": identifier, "title": identifier, "url": "https://example.org/text", "text": "Paragraph"}
                  for identifier in ("text1", "text2")],
        "images": [{"id": "image1", "title": "Red square", "url": "https://example.org/image", "path": "image1.png"}],
    }
    for name, rows in records.items():
        with gzip.open(data / f"MMQA_{name}.jsonl.gz", "wt") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    return data, images, table


def test_bundle_is_reproducible_keeps_distractors_and_isolates_labels(tmp_path):
    data, images, table = source_corpus(tmp_path)
    first, second = tmp_path / "first", tmp_path / "second"
    manifest = prepare_bundle(dataset_dir=data, images_dir=images, output=first, per_group=1)
    prepare_bundle(dataset_dir=data, images_dir=images, output=second, per_group=1)
    assert manifest["question_count"] == 6
    assert manifest["resource_counts"] == {"text": 2, "table": 1, "image": 1}
    assert manifest["excluded_questions"] == [{"qid": "anomaly", "reason": "support_outside_candidate_context"}]
    for filename in ("questions.jsonl", "gold.jsonl", "resources.jsonl"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
    questions = list(read_jsonl(first / "questions.jsonl"))
    assert all(set(row) == {"qid", "question", "candidate_context"} for row in questions)
    assert all("text2" in row["candidate_context"]["text"] for row in questions)
    for filename in ("questions.jsonl", "resources.jsonl"):
        assert "SECRET_GOLD" not in (first / filename).read_text()
        assert "SECRET_INTERMEDIATE" not in (first / filename).read_text()
    resource = next(row for row in read_jsonl(first / "resources.jsonl") if row["modality"] == "table")
    assert json.loads((first / resource["structured_path"]).read_text()) == table
    for row in read_jsonl(first / "resources.jsonl"):
        for artifact in row["artifacts"]:
            assert (first / artifact["path"]).is_file()


def test_table_rows_are_not_split_and_coordinates_survive(tmp_path):
    _, _, table = source_corpus(tmp_path)
    table["table"]["table_rows"][0][0]["text"] = "a|b\n" + "x" * 500
    artifacts = table_artifacts(table, max_chars=200)
    assert [index for artifact in artifacts for index in artifact["row_indices"]] == [0, 1, 2]
    assert artifacts[0]["oversized"] is True
    assert "x" * 500 in artifacts[0]["content"]
    assert "a\\|b " in artifacts[0]["content"]
    assert all("| Name | Value |" in artifact["content"] for artifact in artifacts)
    assert all(artifact["column_indices"] == [0, 1] for artifact in artifacts)


def test_existing_bundle_is_never_overwritten(tmp_path):
    data, images, _ = source_corpus(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(FileExistsError):
        prepare_bundle(dataset_dir=data, images_dir=images, output=output, per_group=1)


def test_missing_candidate_image_rejects_question_before_sampling(tmp_path):
    data, images, _ = source_corpus(tmp_path)
    (images / "image1.png").write_bytes(b"")
    with pytest.raises(ValueError, match="eligible questions"):
        prepare_bundle(dataset_dir=data, images_dir=images, output=tmp_path / "output", per_group=1)
    assert not (tmp_path / "output").exists()


def test_corrupt_selected_image_prevents_bundle_release(tmp_path):
    data, images, _ = source_corpus(tmp_path)
    (images / "image1.png").write_bytes(b"invalid image")
    with pytest.raises(ValueError, match="cannot be decoded"):
        prepare_bundle(dataset_dir=data, images_dir=images, output=tmp_path / "output", per_group=1)
    assert not (tmp_path / "output").exists()
