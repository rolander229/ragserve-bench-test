"""Reduce a prose RAG answer to the short answer list MMQA actually scores.

The official MMQA scorer compares a *list of short answers*.  The served
pipeline is a RAG assistant: it answers in prose, so scoring that prose
directly reports ``list_em`` 0 for answers that plainly contain the gold
string.  This module is a deterministic, dataset-agnostic reduction, so the
official metric can be reported on a comparable footing.  The raw score is
always reported next to the extracted one; nothing here replaces it.

Precedence, strongest signal first:

1. an explicit answer cue on the last line (``**Answer:** tie``);
2. the last emphasised span (``... is **Mamadou Barry** (who ...)``) -- the
   generator bolds the entity it wants read as the answer;
3. the last sentence, as a last resort.

Every rule is a reduction of text the model already produced; none of them
looks at the gold answer.
"""

from __future__ import annotations

import re

EXTRACTOR_VERSION = "mmqa-answer-extract/v1"

# ``**Answer:** x`` / ``Answer: x`` / ``the final answer is x``.
_CUE = re.compile(
    r"(?:final\s+|the\s+)?answer\s*(?:is|:|\uff1a|-|\u2013)\s*",
    re.IGNORECASE,
)
# Markdown emphasis, including the bold-label form ``**Answer:**``.
_EMPHASIS = re.compile(r"\*\*(.+?)\*\*|__(.+?)__", re.DOTALL)
_LABELS = {"answer", "final answer", "the answer", "answers", "note", "summary"}
_MAX_CHARS = 160


def _strip_emphasis(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), text, flags=re.DOTALL)


def _clean(text: str) -> str:
    text = re.sub(r"`{1,3}", "", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*\u2022]\s+", "", text, flags=re.MULTILINE)
    text = _strip_emphasis(text)
    # Emphasis markers left unpaired by a split (``**Answer:** tie``).
    text = text.replace("**", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip().strip("\u201c\u201d\"'").strip()


def _trim_clause(text: str) -> str:
    """Drop a trailing aside: ``tie (or necktie)`` -> ``tie``."""
    text = re.split(r"\s+\((?:\s*(?:or|aka|i\.e\.|e\.g\.)\b|[A-Z0-9])", text, maxsplit=1)[0]
    text = text.split(" -- ")[0]
    return text.strip().rstrip(".,;:").strip()


def _last_sentence(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text)
    for candidate in reversed(parts):
        if len(candidate.strip()) >= 2:
            return candidate
    return text


def _last_emphasis(text: str) -> str | None:
    spans: list[str] = []
    for match in _EMPHASIS.finditer(text):
        span = (match.group(1) or match.group(2) or "").strip()
        if span:
            spans.append(span)
    for span in reversed(spans):
        plain = _clean(span).strip(".,;:").strip()
        if not plain or plain.lower() in _LABELS:
            continue
        if len(plain.split()) > 8 or len(plain) > _MAX_CHARS:
            continue
        return plain
    return None


def extract_short_answer(answer: str) -> str:
    """Best-effort short answer for one generated answer; never raises."""
    if not isinstance(answer, str) or not answer.strip():
        return ""
    cues = list(_CUE.finditer(answer))
    if cues:
        tail = _clean(answer[cues[-1].end():])
        tail = _trim_clause(tail)
        if 0 < len(tail) <= _MAX_CHARS:
            return tail
    emphasised = _last_emphasis(answer)
    if emphasised:
        return emphasised
    cleaned = _clean(_last_sentence(_strip_emphasis(answer)))
    return _trim_clause(cleaned)[:_MAX_CHARS]


def extract_answers(value: object) -> list[str] | None:
    """``[prose]`` -> ``[short]``; ``None`` when there is nothing to reduce."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value:
        return None
    extracted = [extract_short_answer(item) for item in value if isinstance(item, str)]
    extracted = [item for item in extracted if item]
    return extracted or None
