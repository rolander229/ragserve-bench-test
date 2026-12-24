"""Small real-LLM smoke run using the production hop loop and live retrieval.

No answer generation. Gold labels are used only after retrieval, for scoring.
Original image artifacts are resolved through the ingest registry, not gold.
"""
from __future__ import annotations

import argparse
import os
import asyncio
import hashlib
import json
import sys
from pathlib import Path

import httpx
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import Settings
from src.core.contracts import ExecutionContext, RetrievalResult, candidate_from_hit
from src.core.multihop import EvidencePool, GenerationCompleter, LlmNextHopPlanner, MultiHopOrchestrator, rank_evidence
from src.mmqa_retrieval_eval import evidence_metrics, gold_support_resources
from src.serving.generation import OpenAICompatibleAdapter


class BundleVisualLoader:
    def __init__(self, bundle, registry):
        self.bundle, self.registry = bundle, registry

    def load(self, candidate):
        document_id = candidate.metadata['document_id']
        resource_ids = self.registry['documents'][document_id]['resource_ids']
        paths = [a for rid in resource_ids
                 if self.registry['resources'][rid]['modality'] == 'image'
                 for a in self.registry['resources'][rid]['artifacts']
                 if a.get('document_id') == document_id and a.get('success')]
        if len({a['path'] for a in paths}) != 1:
            raise ValueError(f'ambiguous image artifact for candidate {candidate.id}')
        artifact = paths[0]
        # The trusted local ingest registry also stores absolute shared-dataset paths.
        relative = Path(artifact['path'])
        path = relative if relative.is_absolute() else self.bundle / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != artifact['sha256']:
            raise ValueError('image checksum mismatch')
        with Image.open(path) as image:
            return image.convert('RGB')


class GatewayHopOrchestrator(MultiHopOrchestrator):
    """Reuse the production multi-hop loop; each retrieval is a live HTTP hop."""
    def __init__(self, *, client, gateway_url, **kwargs):
        super().__init__(None, None, None, **kwargs)
        self.client, self.gateway_url = client, gateway_url
        self.responses = []

    async def retrieve(self, query, *, top_k, context, **kwargs):
        remaining = context.remaining_seconds()
        response = await self.client.post(self.gateway_url + '/api/v1/query/text',
            json={'query': query, 'candidate_k': 50, 'top_k': 50,
                  'timeout_ms': min(120000, int(remaining * 1000))},
            timeout=min(135, remaining))
        response.raise_for_status()
        body = response.json()
        if body.get('backend_errors'):
            raise RuntimeError('retrieval returned backend errors')
        self.responses.append(body)
        candidates = [candidate_from_hit(x) for x in body['results']]
        return RetrievalResult(context, candidates, '', candidates[:top_k])


async def run(args):
    settings = Settings()
    if not settings.generation_api_key or not settings.generation_base_url:
        raise ValueError('Configure RAG_GENERATION_API_KEY and RAG_GENERATION_BASE_URL in .env')
    args.output.mkdir(parents=True, exist_ok=True)
    registry = json.loads((args.bundle / 'registry.json').read_text())
    gold = {x['qid']: x for x in map(json.loads, (args.bundle/'gold.jsonl').read_text().splitlines())}
    questions = list(map(json.loads, (args.bundle/'questions.jsonl').read_text().splitlines()))
    # Deterministic selection across evidence modalities; never select on success.
    selected = [next(q for q in questions if gold[q['qid']]['modality_group'] == group)
                for group in ('image+table', 'image+text', 'table+text')]
    adapter = OpenAICompatibleAdapter(settings.generation_base_url, settings.generation_model,
        settings.generation_api_key, timeout=settings.generation_timeout_seconds,
        max_tokens=settings.generation_max_tokens, extra_body=settings.generation_extra_body)
    rows = []
    # Cluster NodePort is private; macOS system proxies may return a synthetic 503.
    async with httpx.AsyncClient(trust_env=False) as client:
        for question in selected:
            execution = ExecutionContext.with_timeout(300000)
            complete = GenerationCompleter(adapter, execution,
                visual_loader=BundleVisualLoader(args.bundle, registry), enable_vision=True)
            planner = LlmNextHopPlanner(complete, evidence_max_chars=6000,
                                        evidence_max_candidates=8)
            orchestrator = GatewayHopOrchestrator(client=client, gateway_url=args.gateway_url,
                                                  planner=planner, use_llm_judge=True)
            row = {'qid': question['qid'], 'question': question['question'],
                   'modality_group': gold[question['qid']]['modality_group'],
                   'model': settings.generation_model, 'final_generation_called': False}
            try:
                if args.cached_first_hop:
                    # This validates real LLM planning only, never claims a second retrieval.
                    raw = json.loads((args.cached_first_hop/'raw'/(question['qid']+'.json')).read_text())
                    first = [candidate_from_hit(x) for x in raw['results']]
                    pool = EvidencePool()
                    pool.merge(first, hop=1)
                    outcome = await planner.plan(query=question['question'],
                        question=question['question'], current_query=question['question'],
                        evidence=pool, round_index=0)
                    row.update(success=not outcome.degraded, mode='cached-first-hop-planning-only',
                        plan={'can_answer':outcome.can_answer,'next_sub_query':outcome.query,
                              'degraded':outcome.degraded,'detail':outcome.detail},
                        second_hop_executed=False)
                    if outcome.degraded:
                        row['error'] = outcome.detail
                else:
                    await run_live(orchestrator, question, execution, registry, gold, row)
            except Exception as exc:
                row.update(success=False, error_type=type(exc).__name__, error=str(exc))
            row['planner_calls'] = complete.calls
            row['retrieval_calls'] = len(orchestrator.responses)
            rows.append(row)
            (args.output / (question['qid']+'.json')).write_text(json.dumps(
                {'result': row, 'retrieval_responses': orchestrator.responses}, ensure_ascii=False, indent=2))
            print(json.dumps({k:v for k,v in row.items() if k not in {'planner_calls','hop_trace'}},
                             ensure_ascii=False), flush=True)
    usage = {key: sum(c.get('usage', {}).get(key, 0) for r in rows for c in r['planner_calls'])
             for key in ('prompt_tokens','completion_tokens','total_tokens')}
    summary = {'questions': len(rows), 'successful': sum(r['success'] for r in rows),
               'usage': usage, 'results': rows, 'max_rounds': 2,
               'mode': 'cached-first-hop-planning-only' if args.cached_first_hop else 'live-two-hop',
               'note': 'Smoke test only; no final answers, no gold in planner input.'}
    (args.output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({'successful': summary['successful'], 'usage':usage}), flush=True)
    return 0 if summary['successful'] == len(rows) else 1


async def run_live(orchestrator, question, execution, registry, gold, row):
    _, pool, trace = await orchestrator._run_hops(question['question'],
        generation_query=question['question'], top_k=5, modality_filter=None,
        context=execution, policy=None, max_rounds=2)
    expected = gold_support_resources(gold[question['qid']])
    first = [candidate_from_hit(x) for x in orchestrator.responses[0]['results']]
    def score(candidates):
        return evidence_metrics(registry,
            [{'document_id': c.metadata['document_id']} for c in candidates], expected)
    row.update(success=not any(t.planner_degraded for t in trace),
        hop_trace=[t.as_dict() for t in trace],
        single5=score(first[:5]), single10=score(first[:10]),
        multi5=score(rank_evidence(pool.entries(), k0=60, top_k=5)),
        multi10=score(rank_evidence(pool.entries(), k0=60, top_k=10)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path('data/mmqa/dev60-v1'))
    parser.add_argument('--gateway-url', default=os.environ.get('RAGBENCH_GATEWAY_URL', 'http://localhost:30085'))
    parser.add_argument('--output', type=Path, default=Path('results/multihop-planner-smoke-20261016'))
    parser.add_argument('--cached-first-hop', type=Path,
                        help='Only test real LLM planning on saved retrieval; no live second hop')
    sys.exit(asyncio.run(run(parser.parse_args())))
