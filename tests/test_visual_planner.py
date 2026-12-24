"""Planner images must reach the model, match evidence IDs and fail visibly."""
import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from PIL import Image

from src.core.contracts import Candidate, ExecutionContext
from src.core.multihop import EvidencePool, GenerationCompleter, LlmNextHopPlanner, MultiHopOrchestrator
from src.serving.generation import OpenAICompatibleAdapter


@pytest.mark.asyncio
async def test_visual_planner_sends_bounded_images_and_records_usage():
    requests = []
    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content":
            '{"can_answer":false,"next_sub_query":"identified club stadium"}'}}],
            "usage": {"total_tokens": 42}})
    adapter = OpenAICompatibleAdapter('http://test/v1', 'vision',
        transport=httpx.MockTransport(handler), max_tokens=100,
        extra_body={"thinking": {"type": "disabled"}})
    loader = MagicMock()
    loader.load.return_value = Image.new('RGB', (64, 64), 'red')
    complete = GenerationCompleter(adapter, ExecutionContext(), visual_loader=loader,
                                   enable_vision=True)
    pool = EvidencePool()
    pool.merge([Candidate(i, 1/i, f'{i}.png', 'image',
        {'image_index_text': f'Title: club {i}'}) for i in range(1, 4)], hop=1)
    result = await LlmNextHopPlanner(complete, evidence_max_candidates=2).plan(
        query='club?', question='club stadium?', current_query='club?',
        evidence=pool, round_index=0)
    assert not result.degraded and result.query == 'identified club stadium'
    content = requests[0]['messages'][0]['content']
    assert len(content) == 3
    assert 'Title: club 1' in content[0]['text'] and 'Title: club 3' not in content[0]['text']
    assert 'candidate id=1' in content[0]['text']
    assert complete.calls[0]['candidate_ids'] == [1, 2]
    assert complete.calls[0]['usage']['total_tokens'] == 42
    assert requests[0]['max_tokens'] == 100
    assert requests[0]['thinking'] == {"type": "disabled"}


@pytest.mark.asyncio
async def test_planner_cannot_silently_replace_unloadable_image_with_caption():
    loader = MagicMock()
    loader.load.side_effect = ValueError('missing image')
    complete = GenerationCompleter(MagicMock(), visual_loader=loader, enable_vision=True)
    pool = EvidencePool()
    pool.merge([Candidate(1, 1, 'missing.png', 'image', {'caption': 'red'})], hop=1)
    result = await LlmNextHopPlanner(complete).plan(query='q', question='q',
        current_query='q', evidence=pool, round_index=0)
    assert result.degraded and 'missing image' in result.detail
    complete.generator.generate.assert_not_called()


def test_extra_body_cannot_override_messages():
    with pytest.raises(ValueError):
        OpenAICompatibleAdapter('http://test', 'model', extra_body={'messages': []})


@pytest.mark.asyncio
async def test_visual_plan_drives_second_hop_in_production_loop():
    def handler(request):
        body = json.loads(request.content)
        assert body['messages'][0]['content'][1]['type'] == 'image_url'
        return httpx.Response(200, json={'choices': [{'message': {'content':
            '{"can_answer":false,"next_sub_query":"identified club stadium"}'}}]})
    adapter = OpenAICompatibleAdapter('http://test', 'vision', transport=httpx.MockTransport(handler))
    loader = MagicMock()
    loader.load.return_value = Image.new('RGB', (64, 64), 'red')
    execution = ExecutionContext.with_timeout(5000)
    complete = GenerationCompleter(adapter, execution, visual_loader=loader, enable_vision=True)
    embedder = MagicMock(encode_queries=AsyncMock(return_value=[[0.1]]))
    retriever = MagicMock(search=AsyncMock(side_effect=[
        [{'id': 1, 'score': .9, 'source': 'crest.png', 'modality': 'image',
          'metadata': {'image_index_text': 'club crest'}}],
        [{'id': 2, 'score': .8, 'source': 'stadium.txt', 'modality': 'text_chunk',
          'metadata': {'content': 'The identified club plays at Example Stadium.'}}]]))
    orchestrator = MultiHopOrchestrator(embedder, retriever, adapter,
        planner=LlmNextHopPlanner(complete), use_llm_judge=True)
    _, pool, trace = await orchestrator._run_hops('crest club stadium?',
        generation_query='crest club stadium?', top_k=2, modality_filter=None,
        context=execution, policy=None, max_rounds=2)
    assert len(trace) == 2 and trace[-1].stop_reason == 'max_rounds'
    assert trace[1].query == 'identified club stadium'
    assert {c.id for c in pool.candidates()} == {1, 2}
    assert len(complete.calls) == 1
