#!/usr/bin/env python3
"""Convert HotpotQA (distractor) into the project's multi-hop eval format.

Produces two things under ``--output``:

* ``corpus/<slug>-<n>.md`` — the union of every selected question's context
  paragraphs, one file per paragraph.  Taking the union (instead of testing each
  question against only its own ten paragraphs) makes retrieval non-trivial, so
  the second hop is actually required.
* ``questions.jsonl`` — one record per question in the shape consumed by
  ``src/multihop_eval.py``: ``question / gold_answer / bridge_marker /
  answer_marker``.

Only ``type == "bridge"`` questions are kept: the eval scores answers by
substring, which is meaningless for comparison (yes/no) questions.

This script needs the ``datasets`` package, which is *not* compatible with the
project venv's ``transformers`` pin.  Run it from a separate environment:

    uv venv work/hotpot-venv --python 3.10
    uv pip install --python work/hotpot-venv/bin/python datasets
    work/hotpot-venv/bin/python scripts/make_hotpot_eval.py --num 200
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def normalize(text: object) -> str:
    """Case- and whitespace-insensitive form, matching src/multihop_eval.py."""
    return "".join(str(text or "").lower().split())


def slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return (slug or "doc")[:80]


def supporting_sentences(row: dict) -> list[str]:
    """The gold sentences named by supporting_facts, in order."""
    titles = row["context"]["title"]
    sent_lists = row["context"]["sentences"]
    by_title = {title: sents for title, sents in zip(titles, sent_lists)}
    sentences: list[str] = []
    facts = row["supporting_facts"]
    for title, sent_id in zip(facts["title"], facts["sent_id"]):
        sents = by_title.get(title)
        if sents and 0 <= sent_id < len(sents):
            sentences.append(sents[sent_id])
    return sentences


def build_question(row: dict) -> dict | None:
    support = supporting_sentences(row)
    answer = str(row.get("answer") or "").strip()
    if not support or not answer:
        return None
    answer_sentence = next(
        (sentence for sentence in support if normalize(answer) in normalize(sentence)),
        support[-1],
    )
    return {
        "id": str(row["id"]),
        "question": row["question"],
        "gold_answer": answer,
        # Hop 1 should surface the bridging sentence; hop 2 the answer sentence.
        "bridge_marker": support[0],
        "answer_marker": answer_sentence,
        "supporting_titles": sorted({str(t) for t in row["supporting_facts"]["title"]}),
        "type": row.get("type"),
        "level": row.get("level"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num", type=int, default=200, help="how many questions")
    parser.add_argument("--split", default="validation", help="HotpotQA split")
    parser.add_argument(
        "--output", type=Path, default=Path("data/hotpot"), help="output directory"
    )
    args = parser.parse_args()

    from datasets import load_dataset  # imported here so --help works without it

    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split=args.split)
    dataset = dataset.filter(lambda row: row["type"] == "bridge")
    if len(dataset) < args.num:
        raise SystemExit(
            f"only {len(dataset)} bridge questions in {args.split}, asked for {args.num}"
        )
    dataset = dataset.select(range(args.num))

    corpus_dir = args.output / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    questions: list[dict] = []
    seen_paragraphs: set[tuple[str, str]] = set()
    for row in dataset:
        question = build_question(row)
        if question is None:
            continue
        questions.append(question)
        for title, sentences in zip(
            row["context"]["title"], row["context"]["sentences"]
        ):
            text = " ".join(sentences).strip()
            if not text or (title, text) in seen_paragraphs:
                continue
            seen_paragraphs.add((title, text))
            filename = f"{slugify(title)}-{len(seen_paragraphs):05d}.md"
            (corpus_dir / filename).write_text(
                f"# {title}\n\n{text}\n", encoding="utf-8"
            )

    questions_path = args.output / "questions.jsonl"
    questions_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in questions),
        encoding="utf-8",
    )
    print(
        f"questions: {len(questions)} -> {questions_path}\n"
        f"paragraphs: {len(seen_paragraphs)} -> {corpus_dir}/"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
