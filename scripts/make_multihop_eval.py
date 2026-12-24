#!/usr/bin/env python3
"""Generate the synthetic multi-hop evaluation corpus and question set.

Each case is a deliberate two-hop chain:

1. a *bridge* document binds a project code to a person;
2. an *answer* document states a fact about that person, and never mentions the
   project code — so hop 1 cannot reach it;
3. a *decoy* document binds the same code to a different role, so a question
   about the wrong role must not resolve.

The answer document shares only the generic attribute words with the question,
which keeps the chain from being solvable in a single hop.  Whether that holds
for a real embedding model is not assumed: the eval runner reports
``single_hop_solvable`` so the corpus can be made harder when needed.

Usage:
    python scripts/make_multihop_eval.py
    python scripts/make_multihop_eval.py --output data/eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REVIEW_MONTH = "2026 年 3 月"
ARCHIVE_NOTE = "此档案由行政组维护。"


# (project code, acceptance owner, attribute phrase, attribute question,
#  delivery owner used as the role decoy)
CASES: list[tuple[str, str, str, str, str]] = [
    ("ZEPHYR-9042", "林默涵", "内线分机是 8241", "内线分机是多少", "陈以宁"),
    ("KESTREL-1180", "陈以宁", "工位号是 4-27", "工位号是多少", "周砚辞"),
    ("HALCYON-3307", "赵敏行", "门禁卡号是 K-7712", "门禁卡号是多少", "林默涵"),
    ("NIMBUS-5521", "周砚辞", "常驻楼层是 9 层", "常驻楼层是几层", "沈望舒"),
    ("ARGENT-2264", "沈望舒", "报销审批额度是 4.8 万元", "报销审批额度是多少", "何知遥"),
    ("VESPER-7739", "何知遥", "邮箱别名是 hzy-ops", "邮箱别名是什么", "顾清和"),
    ("TALON-4415", "顾清和", "应急联系人编号是 EC-330", "应急联系人编号是多少", "苏未晞"),
    ("SOLARIS-6612", "苏未晞", "值班组别是 丙组", "值班组别是哪个", "郑既明"),
    ("MARLOW-8890", "郑既明", "差旅标准是 B 档", "差旅标准是哪一档", "许听澜"),
    ("PELLUCID-1174", "许听澜", "设备序列号尾号是 4471", "设备序列号尾号是多少", "邓怀瑾"),
    ("ORACLE-3358", "邓怀瑾", "培训批次是 2026-T3", "培训批次是哪一期", "方岐"),
    ("FENRIR-9903", "方岐", "直线上级工号是 G-2043", "直线上级工号是多少", "赵敏行"),
]


def normalize(text: str) -> str:
    """Case- and whitespace-insensitive form used for marker matching."""
    return "".join(str(text).lower().split())


def _bridge_document(code: str, person: str) -> str:
    return (
        f"# 验收信息\n\n"
        f"代号 {code} 的验收负责人是 {person}。\n\n"
        f"该结论已在 {REVIEW_MONTH} 的交付评审会上确认。\n"
    )


def _answer_document(person: str, attribute: str) -> str:
    return (
        f"# 人员档案\n\n"
        f"{person} 的{attribute}。\n\n"
        f"{ARCHIVE_NOTE}\n"
    )


def _decoy_document(code: str, decoy_person: str) -> str:
    return (
        f"# 交付分工\n\n"
        f"代号 {code} 的交付负责人是 {decoy_person}，与验收工作分开记录。\n\n"
        f"交付负责人不参与验收结论，请勿混淆两个角色。\n"
    )


def build(output: Path) -> tuple[int, int]:
    corpus_dir = output / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for index, (code, person, attribute, question_tail, decoy_person) in enumerate(
        CASES, 1
    ):
        stem = f"case_{index:02d}"
        files = {
            "bridge": f"{stem}_bridge.md",
            "answer": f"{stem}_answer.md",
            "decoy": f"{stem}_decoy.md",
        }
        (corpus_dir / files["bridge"]).write_text(
            _bridge_document(code, person), encoding="utf-8"
        )
        (corpus_dir / files["answer"]).write_text(
            _answer_document(person, attribute), encoding="utf-8"
        )
        (corpus_dir / files["decoy"]).write_text(
            _decoy_document(code, decoy_person), encoding="utf-8"
        )
        records.append(
            {
                "id": f"mh-{index:02d}",
                "question": f"{code} 的验收负责人，{question_tail}？",
                "gold_answer": normalize(attribute.split("是", 1)[-1]),
                "bridge_marker": normalize(f"代号 {code} 的验收负责人是 {person}"),
                "answer_marker": normalize(f"{person} 的{attribute}"),
                "bridge_document": files["bridge"],
                "answer_document": files["answer"],
                "decoy_document": files["decoy"],
            }
        )

    questions_path = output / "multihop_questions.jsonl"
    questions_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return len(records), len(list(corpus_dir.glob("*.md")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/eval")
    args = parser.parse_args()
    cases, documents = build(args.output)
    print(f"wrote {cases} questions and {documents} documents to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
