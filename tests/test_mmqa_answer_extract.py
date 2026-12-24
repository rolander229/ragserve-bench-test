"""The prose -> short-answer reduction used before official MMQA scoring."""

import pytest

from src.mmqa_answer_extract import (
    EXTRACTOR_VERSION,
    extract_answers,
    extract_short_answer,
)


def test_explicit_answer_cue_wins():
    text = "The man in the grey suit is Vijay Amritraj. **Answer:** tie (or necktie)"
    assert extract_short_answer(text) == "tie"


def test_bold_entity_in_a_sentence_is_reduced():
    text = ("The African player who left South China AA during the 2013-14 season is "
            "**Mamadou Barry** (who transferred to Terengganu on a free transfer).")
    assert extract_short_answer(text) == "Mamadou Barry"


def test_bold_label_alone_is_not_an_answer():
    text = "**Answer:** Miedź Legnica"
    assert extract_short_answer(text) == "Miedź Legnica"


def test_last_sentence_is_the_fallback():
    text = "The context mentions several clubs.  The one that fits is Warta Poznań."
    # No cue and no emphasis: the extractor stays conservative and hands back
    # the whole last sentence rather than guessing a noun phrase out of it.
    assert extract_short_answer(text) == "The one that fits is Warta Poznań"


def test_nothing_to_reduce_returns_empty_string():
    assert extract_short_answer("") == ""
    assert extract_short_answer("   ") == ""
    assert extract_short_answer(None) == ""


def test_extract_answers_maps_lists_and_rejects_junk():
    assert extract_answers(["**tie**"]) == ["tie"]
    assert extract_answers("**tie**") == ["tie"]
    assert extract_answers([]) is None
    assert extract_answers([1]) is None
    assert extract_answers(["   "]) is None


def test_very_long_bold_span_is_not_treated_as_an_answer():
    text = ("**Mamadou Barry** is the player.  "
            "**He left South China AA in 2014 and joined Terengganu on a free transfer.**")
    assert extract_short_answer(text) == "Mamadou Barry"


def test_extractor_version_is_recorded_with_the_scores():
    assert EXTRACTOR_VERSION.startswith("mmqa-answer-extract/")
