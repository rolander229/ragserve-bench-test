"""Step 1 tests for the deterministic multi-hop retrieval loop."""

import re
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core import (
    ExecutionContext,
    LlmNextHopPlanner,
    MultiHopOrchestrator,
    PlanOutcome,
    QueryOrchestrator,
    evaluate_confidence,
    rank_evidence,
)
from src.core.contracts import Candidate, GenerationResult
from src.core.errors import DeadlineExceeded, InvalidArgument
from src.core.multihop import EvidenceEntry, EvidencePool, evidence_key


def _hit(identifier: int, score: float, content: str) -> dict:
    return {
        "id": identifier,
        "score": score,
        "source": f"source-{identifier}.txt",
        "modality": "text_chunk",
        "metadata": {"content": content},
    }


def _pipeline(responses: list[list[dict]], *, answer: str = "answer"):
    embedder = MagicMock()
    embedder.encode_queries = AsyncMock(return_value=[[0.1, 0.2]])
    retriever = MagicMock()
    calls = {"count": 0}

    async def search(*args, **kwargs):
        index = min(calls["count"], len(responses) - 1)
        calls["count"] += 1
        return responses[index]

    retriever.search = AsyncMock(side_effect=search)
    generator = MagicMock()
    generator.generate = AsyncMock(
        return_value=GenerationResult(answer, "fake", {"total_tokens": 1})
    )
    return embedder, retriever, generator


def _context() -> ExecutionContext:
    return ExecutionContext(request_id="request", trace_id="trace")


@pytest.mark.asyncio
async def test_max_rounds_one_is_identical_to_single_round_pipeline():
    hits = [_hit(1, 0.9, "alpha"), _hit(2, 0.7, "beta")]

    embedder, retriever, single_generator = _pipeline([hits])
    single = await QueryOrchestrator(embedder, retriever, single_generator).execute(
        "question", top_k=3, context=_context()
    )

    embedder, retriever, multi_generator = _pipeline([hits])
    multi = await MultiHopOrchestrator(embedder, retriever, multi_generator).execute(
        "question", top_k=3, context=_context()
    )

    assert multi.hop_trace == []
    assert multi.answer == single.answer
    assert multi.model == single.model
    assert [c.id for c in multi.candidates] == [c.id for c in single.candidates]
    assert [c.id for c in multi.citations] == [c.id for c in single.citations]
    assert (
        multi_generator.generate.await_args.kwargs["context"]
        == single_generator.generate.await_args.kwargs["context"]
    )


@pytest.mark.asyncio
async def test_repeated_hop_converges_and_dedupes_evidence():
    hits = [_hit(1, 0.9, "alpha"), _hit(2, 0.7, "beta")]
    embedder, retriever, generator = _pipeline([hits, hits])

    result = await MultiHopOrchestrator(embedder, retriever, generator).execute(
        "question", top_k=5, max_rounds=2, context=_context()
    )

    assert [record.hop for record in result.hop_trace] == [1, 2]
    assert [record.new_unique_ids for record in result.hop_trace] == [2, 0]
    assert [record.stop_reason for record in result.hop_trace] == [None, "converged"]
    assert [c.id for c in result.candidates] == [1, 2]
    assert retriever.search.await_count == 2
    generator.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_new_evidence_on_last_hop_reports_budget_stop():
    embedder, retriever, generator = _pipeline(
        [
            [_hit(1, 0.9, "alpha"), _hit(2, 0.7, "beta")],
            [_hit(3, 0.8, "gamma")],
        ]
    )

    result = await MultiHopOrchestrator(embedder, retriever, generator).execute(
        "question", top_k=5, max_rounds=2, context=_context()
    )

    assert [record.new_unique_ids for record in result.hop_trace] == [2, 1]
    assert result.hop_trace[-1].stop_reason == "max_rounds"
    assert [c.id for c in result.candidates] == [1, 2, 3]


@pytest.mark.asyncio
async def test_hop_trace_records_retrieved_and_new_ids():
    """retrieved_ids = every id this hop returned; new_ids = first sightings only."""
    embedder, retriever, generator = _pipeline(
        [
            [_hit(1, 0.9, "alpha"), _hit(2, 0.7, "beta")],
            [_hit(3, 0.8, "gamma"), _hit(2, 0.7, "beta")],
        ]
    )

    result = await MultiHopOrchestrator(embedder, retriever, generator).execute(
        "question", top_k=5, max_rounds=2, context=_context()
    )

    assert result.hop_trace[0].retrieved_ids == [1, 2]
    assert result.hop_trace[0].new_ids == [1, 2]
    # Hop 2 re-surfaces id 2 but only id 3 is new to the pool.
    assert result.hop_trace[1].retrieved_ids == [3, 2]
    assert result.hop_trace[1].new_ids == [3]
    # as_dict must carry the fields so the HTTP hop_trace exposes them.
    assert result.hop_trace[1].as_dict()["retrieved_ids"] == [3, 2]
    assert result.hop_trace[1].as_dict()["new_ids"] == [3]


@pytest.mark.asyncio
async def test_dedup_uses_id_and_content_hash_not_id_alone():
    embedder, retriever, generator = _pipeline(
        [
            [_hit(1, 0.9, "alpha")],
            [
                _hit(1, 0.5, "beta"),   # same id, changed body: new evidence
                _hit(2, 0.8, "alpha"),  # different id, identical body: new evidence
            ],
        ]
    )

    result = await MultiHopOrchestrator(embedder, retriever, generator).execute(
        "question", top_k=5, max_rounds=2, context=_context()
    )

    assert [record.new_unique_ids for record in result.hop_trace] == [1, 2]
    assert len(result.candidates) == 3


def test_evidence_key_separates_changed_content():
    from src.core.contracts import Candidate

    first = Candidate(1, 0.9, "s", "text_chunk", {"content": "alpha"})
    same = Candidate(1, 0.9, "s", "text_chunk", {"content": "alpha"})
    changed = Candidate(1, 0.9, "s", "text_chunk", {"content": "beta"})
    other_id = Candidate(2, 0.9, "s", "text_chunk", {"content": "alpha"})

    assert evidence_key(first) == evidence_key(same)
    assert evidence_key(first) != evidence_key(changed)
    assert evidence_key(first) != evidence_key(other_id)


@pytest.mark.asyncio
async def test_generation_context_is_labelled_per_hop():
    embedder, retriever, generator = _pipeline(
        [[_hit(1, 0.9, "alpha")], [_hit(2, 0.8, "beta")]]
    )

    await MultiHopOrchestrator(embedder, retriever, generator).execute(
        "question", top_k=5, max_rounds=2, context=_context()
    )

    context = generator.generate.await_args.kwargs["context"]
    assert "[Hop 1]" in context
    assert "[Hop 2]" in context
    assert "alpha" in context and "beta" in context


@pytest.mark.asyncio
async def test_generation_context_follows_cross_hop_rank_not_hop_order():
    """The context must present evidence in the same order as the citations.

    Hop 2 often carries the answer.  Rendering hop 1 first (the old behaviour)
    pushed a well-ranked hop-2 hit behind lower-ranked hop-1 evidence, so the
    budget truncated the answer evidence first.
    """
    embedder, retriever, generator = _pipeline(
        [
            [_hit(1, 0.9, "alpha"), _hit(2, 0.5, "beta"), _hit(3, 0.4, "gamma")],
            [_hit(4, 0.9, "delta"), _hit(5, 0.5, "epsilon")],
        ]
    )

    result = await MultiHopOrchestrator(embedder, retriever, generator).execute(
        "question", top_k=5, max_rounds=2, context=_context()
    )

    context = generator.generate.await_args.kwargs["context"]
    assert [candidate.id for candidate in result.citations] == [1, 4, 2, 5, 3]
    assert [int(found) for found in re.findall(r"candidate id=(\d+) ", context)] == [
        1, 4, 2, 5, 3,
    ]


@pytest.mark.asyncio
async def test_generation_context_budget_keeps_the_best_evidence():
    """Truncation must drop the least relevant evidence, not the last hop."""
    embedder, retriever, generator = _pipeline(
        [
            [_hit(1, 0.9, "A" * 400), _hit(2, 0.5, "B" * 400)],
            [_hit(3, 0.9, "C" * 400)],
        ]
    )

    await MultiHopOrchestrator(
        embedder, retriever, generator, context_max_chars=500
    ).execute("question", top_k=5, max_rounds=2, context=_context())

    context = generator.generate.await_args.kwargs["context"]
    assert "id=1 " in context
    assert "id=3 " in context
    assert "id=2 " not in context


@pytest.mark.asyncio
async def test_stub_planner_repeats_the_original_query():
    embedder, retriever, generator = _pipeline(
        [[_hit(1, 0.9, "alpha")], [_hit(2, 0.8, "beta")], [_hit(3, 0.7, "gamma")]]
    )

    result = await MultiHopOrchestrator(embedder, retriever, generator).execute(
        "Orion-7 的验收同事是谁？", top_k=5, max_rounds=3, context=_context()
    )

    assert [record.query for record in result.hop_trace] == [
        "Orion-7 的验收同事是谁？",
        "Orion-7 的验收同事是谁？",
        "Orion-7 的验收同事是谁？",
    ]
    assert embedder.encode_queries.await_count == 3


@pytest.mark.asyncio
async def test_deadline_interrupts_before_the_next_hop(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr("src.core.contracts.monotonic", lambda: clock["now"])

    embedder, retriever, generator = _pipeline([[_hit(1, 0.9, "alpha")]])

    class AdvancingPlanner:
        async def plan(self, *, query, question, current_query, evidence, round_index):
            clock["now"] += 5.0
            return PlanOutcome(query=current_query)

    orchestrator = MultiHopOrchestrator(
        embedder, retriever, generator, planner=AdvancingPlanner()
    )
    context = _context()
    context.deadline_at = 102.0

    with pytest.raises(DeadlineExceeded):
        await orchestrator.execute("question", top_k=5, max_rounds=3, context=context)


@pytest.mark.asyncio
async def test_max_rounds_must_be_positive():
    embedder, retriever, generator = _pipeline([[_hit(1, 0.9, "alpha")]])
    orchestrator = MultiHopOrchestrator(embedder, retriever, generator)

    with pytest.raises(InvalidArgument):
        await orchestrator.execute("question", max_rounds=0, context=_context())


def test_evidence_pool_merge_reports_only_new_entries():
    from src.core.contracts import Candidate

    pool = EvidencePool()
    first = Candidate(1, 0.9, "s", "text_chunk", {"content": "alpha"})

    assert pool.merge([first], hop=1) == 1
    assert pool.merge([first], hop=2) == 0
    assert pool.entries()[0].hops == [1, 2]
    assert len(pool) == 1


class RecordingPlanner:
    """Deterministic planner that returns scripted sub-queries in order."""

    def __init__(self, queries: list[str]):
        self.queries = list(queries)
        self.rounds: list[int] = []

    async def plan(self, *, query, question, current_query, evidence, round_index):
        self.rounds.append(round_index)
        return PlanOutcome(query=self.queries[round_index])


@pytest.mark.asyncio
async def test_planned_query_drives_the_second_hop():
    embedder, retriever, generator = _pipeline(
        [[_hit(1, 0.9, "alpha")], [_hit(2, 0.8, "beta")]]
    )
    planner = RecordingPlanner(["Orion-7 验收 负责人 姓名"])

    result = await MultiHopOrchestrator(
        embedder, retriever, generator, planner=planner
    ).execute("Orion-7 的验收同事是谁？", top_k=5, max_rounds=2, context=_context())

    assert [record.query for record in result.hop_trace] == [
        "Orion-7 的验收同事是谁？",
        "Orion-7 验收 负责人 姓名",
    ]
    assert [record.new_unique_ids for record in result.hop_trace] == [1, 1]
    assert result.hop_trace[-1].stop_reason == "max_rounds"
    assert planner.rounds == [0]
    assert [
        call.args[0] for call in embedder.encode_queries.await_args_list
    ] == [["Orion-7 的验收同事是谁？"], ["Orion-7 验收 负责人 姓名"]]


@pytest.mark.asyncio
async def test_degraded_planner_falls_back_and_is_observable():
    embedder, retriever, generator = _pipeline([[_hit(1, 0.9, "alpha")]])

    async def failing_complete(prompt: str) -> str:
        raise RuntimeError("planner backend down")

    context = _context()
    result = await MultiHopOrchestrator(
        embedder,
        retriever,
        generator,
        planner=LlmNextHopPlanner(failing_complete),
    ).execute("question", top_k=5, max_rounds=2, context=context)

    assert result.hop_trace[0].planner_degraded is True
    assert result.hop_trace[-1].stop_reason == "converged"
    assert any(
        error["operation"] == "planner.llm" for error in context.backend_errors
    )


@pytest.mark.asyncio
async def test_llm_planner_returns_parsed_sub_query():
    prompts: list[str] = []

    async def complete(prompt: str) -> str:
        prompts.append(prompt)
        return '{"next_sub_query": "Orion-7 验收 负责人 姓名"}'

    pool = EvidencePool()
    pool.merge([Candidate(1, 0.9, "s", "text_chunk", {"content": "alpha"})], hop=1)
    outcome = await LlmNextHopPlanner(complete).plan(
        query="Orion-7 的验收同事是谁？",
        question="Orion-7 的验收同事是谁？",
        current_query="Orion-7 的验收同事是谁？",
        evidence=pool,
        round_index=0,
    )

    assert outcome.query == "Orion-7 验收 负责人 姓名"
    assert outcome.degraded is False
    assert "Orion-7 的验收同事是谁？" in prompts[0]
    assert "[Hop 1] alpha" in prompts[0]


@pytest.mark.asyncio
async def test_planner_sees_evidence_in_cross_hop_rank_order():
    """The planner's snippet budget must follow RRF, not hop order.

    At the second planner call the pool holds two hops of evidence.  Hop 1's
    rank-2 candidate (``beta``) is worse than hop 2's rank-1 (``gamma``), so
    showing them in insertion order would spend the budget on the weaker one.
    """
    embedder, retriever, generator = _pipeline(
        [
            [_hit(1, 0.9, "alpha"), _hit(2, 0.5, "beta")],
            [_hit(3, 0.9, "gamma")],
            [_hit(4, 0.9, "delta")],
        ]
    )
    prompts: list[str] = []

    async def complete(prompt: str) -> str:
        prompts.append(prompt)
        return '{"next_sub_query": "next"}'

    await MultiHopOrchestrator(
        embedder, retriever, generator, planner=LlmNextHopPlanner(complete)
    ).execute("question", top_k=5, max_rounds=3, context=_context())

    assert len(prompts) == 2
    second = prompts[1]
    assert (
        second.index("alpha") < second.index("gamma") < second.index("beta")
    )


@pytest.mark.asyncio
async def test_llm_planner_tolerates_fenced_json():
    async def complete(prompt: str) -> str:
        return '```json\n{"next_sub_query": "next query"}\n```'

    outcome = await LlmNextHopPlanner(complete).plan(
        query="q", question="q", current_query="q",
        evidence=EvidencePool(), round_index=0
    )

    assert outcome.query == "next query"
    assert outcome.degraded is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        "抱歉，我无法生成查询。",
        '{"next_sub_query": "   "}',
        '{"unexpected": "field"}',
        '{"next_sub_query": 42}',
    ],
)
async def test_llm_planner_degrades_on_unusable_reply(reply):
    async def complete(prompt: str) -> str:
        return reply

    outcome = await LlmNextHopPlanner(complete).plan(
        query="q", question="q", current_query="original",
        evidence=EvidencePool(), round_index=0
    )

    assert outcome.query == "original"
    assert outcome.degraded is True
    assert outcome.detail


def test_cross_hop_ranking_uses_rrf_not_raw_scores():
    entry_a = EvidenceEntry(
        Candidate(1, 1.0, "s", "text_chunk", {"content": "a"}),
        hops=[1], hop_ranks={1: 1},
    )
    entry_b = EvidenceEntry(
        Candidate(2, 1.0, "s", "text_chunk", {"content": "b"}),
        hops=[1, 2], hop_ranks={1: 2, 2: 1},
    )
    entry_c = EvidenceEntry(
        Candidate(3, 1.0, "s", "text_chunk", {"content": "c"}),
        hops=[1], hop_ranks={1: 3},
    )
    entry_d = EvidenceEntry(
        # A huge (but per-query, hence incomparable) rerank score must not
        # promote a candidate that only one hop surfaced near the top.
        Candidate(4, 1.0, "s", "text_chunk", {"content": "d"}, rerank_score=99.0),
        hops=[2], hop_ranks={2: 2},
    )

    ranked = rank_evidence(
        [entry_a, entry_b, entry_c, entry_d], k0=60, top_k=3
    )

    assert [candidate.id for candidate in ranked] == [2, 1, 4]


# --- Step 3: L2 confidence rules and L3 LLM judge -------------------------


def _pipeline_with_rerank(responses, scores_per_hop):
    """Pipeline whose reranker assigns scripted scores per hop."""
    embedder, retriever, generator = _pipeline(responses)
    reranker = MagicMock()
    calls = {"count": 0}

    async def rerank(query, candidates, top_k):
        index = min(calls["count"], len(scores_per_hop) - 1)
        calls["count"] += 1
        scores = scores_per_hop[index]
        reranked = [
            Candidate(
                candidate.id,
                float(score),
                candidate.source,
                candidate.modality,
                dict(candidate.metadata),
                retrieval_score=candidate.retrieval_score,
                rerank_score=float(score),
            )
            for candidate, score in zip(candidates, scores)
        ]
        reranked.sort(key=lambda item: -item.rerank_score)
        return reranked[:top_k]

    reranker.rerank = AsyncMock(side_effect=rerank)
    return embedder, retriever, generator, reranker


def test_evaluate_confidence_rules():
    assert (
        evaluate_confidence(
            [0.9], round_index=1, saturation_threshold=0.8, drift_threshold=None
        )
        == "score_saturation"
    )
    # Saturation is not allowed on the first hop unless explicitly enabled.
    assert (
        evaluate_confidence(
            [0.9], round_index=0, saturation_threshold=0.8, drift_threshold=None
        )
        is None
    )
    assert (
        evaluate_confidence(
            [0.9],
            round_index=0,
            saturation_threshold=0.8,
            drift_threshold=None,
            saturation_from_first_round=True,
        )
        == "score_saturation"
    )
    assert (
        evaluate_confidence(
            [0.1, 0.2], round_index=0, saturation_threshold=None, drift_threshold=0.5
        )
        == "drift_detected"
    )
    assert (
        evaluate_confidence(
            [], round_index=0, saturation_threshold=0.1, drift_threshold=0.9
        )
        is None
    )
    assert (
        evaluate_confidence(
            [0.5], round_index=1, saturation_threshold=None, drift_threshold=None
        )
        is None
    )


@pytest.mark.asyncio
async def test_l2_saturation_stops_on_a_later_hop():
    embedder, retriever, generator, reranker = _pipeline_with_rerank(
        [[_hit(1, 0.9, "alpha")], [_hit(2, 0.8, "beta")]],
        [[0.5], [9.0]],
    )

    result = await MultiHopOrchestrator(
        embedder, retriever, generator, reranker, saturation_threshold=5.0
    ).execute("q", top_k=5, max_rounds=3, context=_context())

    assert [record.stop_reason for record in result.hop_trace] == [
        None,
        "score_saturation",
    ]
    assert result.hop_trace[1].top_rerank_score == 9.0
    assert retriever.search.await_count == 2


@pytest.mark.asyncio
async def test_l2_does_not_saturate_on_the_first_hop_by_default():
    scores = [[9.0], [9.0]]
    responses = [[_hit(1, 0.9, "alpha")], [_hit(1, 0.9, "alpha")]]

    embedder, retriever, generator, reranker = _pipeline_with_rerank(responses, scores)
    default = await MultiHopOrchestrator(
        embedder, retriever, generator, reranker, saturation_threshold=5.0
    ).execute("q", top_k=5, max_rounds=2, context=_context())
    assert default.hop_trace[0].stop_reason is None
    assert default.hop_trace[-1].stop_reason == "converged"

    embedder, retriever, generator, reranker = _pipeline_with_rerank(responses, scores)
    eager = await MultiHopOrchestrator(
        embedder,
        retriever,
        generator,
        reranker,
        saturation_threshold=5.0,
        saturation_from_first_round=True,
    ).execute("q", top_k=5, max_rounds=2, context=_context())
    assert len(eager.hop_trace) == 1
    assert eager.hop_trace[0].stop_reason == "score_saturation"


@pytest.mark.asyncio
async def test_l2_drift_stops_on_low_scores():
    embedder, retriever, generator, reranker = _pipeline_with_rerank(
        [[_hit(1, 0.9, "alpha"), _hit(2, 0.8, "beta")]],
        [[0.3, 0.2]],
    )

    result = await MultiHopOrchestrator(
        embedder, retriever, generator, reranker, drift_threshold=1.0
    ).execute("q", top_k=5, max_rounds=3, context=_context())

    assert len(result.hop_trace) == 1
    assert result.hop_trace[0].stop_reason == "drift_detected"
    assert result.hop_trace[0].top_rerank_score == 0.3


class ScriptedJudge:
    """Planner double that returns scripted L3 verdicts."""

    def __init__(self, outcomes: list[PlanOutcome]):
        self.outcomes = list(outcomes)

    async def plan(self, *, query, question, current_query, evidence, round_index):
        return self.outcomes[min(round_index, len(self.outcomes) - 1)]


def test_plan_outcome_allows_empty_query_only_when_answer_is_sufficient():
    assert PlanOutcome(query="", can_answer=True).query == ""
    with pytest.raises(InvalidArgument):
        PlanOutcome(query="")
    with pytest.raises(InvalidArgument):
        PlanOutcome(query="q", can_answer="yes")


@pytest.mark.asyncio
async def test_l3_judge_stops_when_evidence_is_sufficient():
    embedder, retriever, generator = _pipeline([[_hit(1, 0.9, "alpha")]])
    judge = ScriptedJudge([PlanOutcome(query="", can_answer=True)])

    result = await MultiHopOrchestrator(
        embedder, retriever, generator, planner=judge, use_llm_judge=True
    ).execute("q", top_k=5, max_rounds=3, context=_context())

    assert len(result.hop_trace) == 1
    assert result.hop_trace[0].stop_reason == "evidence_sufficient"
    assert retriever.search.await_count == 1
    generator.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_l3_judge_continues_with_its_query():
    embedder, retriever, generator = _pipeline(
        [[_hit(1, 0.9, "alpha")], [_hit(2, 0.8, "beta")]]
    )
    judge = ScriptedJudge([PlanOutcome(query="follow-up", can_answer=False)])

    result = await MultiHopOrchestrator(
        embedder, retriever, generator, planner=judge, use_llm_judge=True
    ).execute("q", top_k=5, max_rounds=2, context=_context())

    assert [record.query for record in result.hop_trace] == ["q", "follow-up"]
    assert result.hop_trace[-1].stop_reason == "max_rounds"


@pytest.mark.asyncio
async def test_l3_verdict_is_ignored_when_the_judge_is_disabled():
    embedder, retriever, generator = _pipeline([[_hit(1, 0.9, "alpha")]])
    judge = ScriptedJudge([PlanOutcome(query="", can_answer=True)])

    result = await MultiHopOrchestrator(
        embedder, retriever, generator, planner=judge, use_llm_judge=False
    ).execute("q", top_k=5, max_rounds=2, context=_context())

    # Empty query with the judge disabled: keep the current query and let L1
    # converge on the repeated hop instead of querying on an empty string.
    assert len(result.hop_trace) == 2
    assert result.hop_trace[-1].stop_reason == "converged"


@pytest.mark.asyncio
async def test_llm_planner_parses_can_answer():
    for reply, expected in (
        ('{"can_answer": true, "next_sub_query": ""}', True),
        ('{"can_answer": "false", "next_sub_query": "next"}', False),
        ('{"next_sub_query": "next"}', None),
    ):
        async def complete(prompt: str, _reply: str = reply) -> str:
            return _reply

        outcome = await LlmNextHopPlanner(complete).plan(
            query="q", question="q", current_query="q",
            evidence=EvidencePool(), round_index=0
        )

        assert outcome.can_answer is expected
        assert outcome.degraded is False


@pytest.mark.asyncio
async def test_query_only_prompt_does_not_ask_for_a_verdict():
    prompts: list[str] = []

    async def complete(prompt: str) -> str:
        prompts.append(prompt)
        return '{"next_sub_query": "next"}'

    await LlmNextHopPlanner(complete, ask_can_answer=False).plan(
        query="q", question="q", current_query="q",
        evidence=EvidencePool(), round_index=0
    )

    assert "can_answer" not in prompts[0]


@pytest.mark.asyncio
async def test_planner_prompt_keeps_the_original_question_across_hops():
    """The rewritten query must not displace the user's own words.

    ``current_query`` is overwritten every hop, so a prompt that renders it as
    "用户问题" silently drops the original request from hop 2 onward.
    """
    prompts: list[str] = []
    question = "KESTREL-1180 的验收负责人，工位号是多少？"

    async def complete(prompt: str) -> str:
        prompts.append(prompt)
        return '{"next_sub_query": "陈以宁 工位号"}'

    embedder, retriever, generator, reranker = _pipeline_with_rerank(
        [[_hit(1, 0.9, "alpha")], [_hit(2, 0.8, "beta")], [_hit(3, 0.7, "gamma")]],
        [[0.5], [0.6], [0.7]],
    )

    await MultiHopOrchestrator(
        embedder,
        retriever,
        generator,
        reranker,
        planner=LlmNextHopPlanner(complete),
    ).execute(question, top_k=5, max_rounds=3, context=_context())

    assert len(prompts) >= 2
    # Hop 1 plans from the user's question itself.
    assert f"用户问题：\n{question}" in prompts[0]
    # Hop 2 keeps the original question *and* shows the rewritten query.
    assert f"用户问题：\n{question}" in prompts[1]
    assert "本跳使用的检索查询：\n陈以宁 工位号" in prompts[1]
    # Regression guard: the rewrite must not be presented as the user's question.
    assert "用户问题：\n陈以宁 工位号" not in prompts[1]


@pytest.mark.asyncio
async def test_l2_uses_model_confidence_instead_of_dual_view_rank_score():
    embedder, retriever, generator = _pipeline([[_hit(1, 0.9, 'alpha')]])
    reranker = MagicMock()

    async def rerank(query, candidates, top_k):
        c = candidates[0]
        return [Candidate(c.id, 0.04, c.source, c.modality,
            {**c.metadata, 'rerank_strategy': 'dual_view_rrf_v1', 'rerank_model_score': 0.95},
            retrieval_score=c.retrieval_score, rerank_score=0.04)]

    reranker.rerank = AsyncMock(side_effect=rerank)
    result = await MultiHopOrchestrator(embedder, retriever, generator, reranker,
        saturation_threshold=0.8, saturation_from_first_round=True).execute(
            'q', top_k=5, max_rounds=2, context=_context())
    assert len(result.hop_trace) == 1
    assert result.hop_trace[0].stop_reason == 'score_saturation'
    assert result.hop_trace[0].top_rerank_score == pytest.approx(0.95)
