"""Paired, resumable live retrieval evaluation; LLM planning, no final answers."""
from __future__ import annotations

import argparse
import os
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
from time import perf_counter

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.smoke_multihop_planner import BundleVisualLoader, GatewayHopOrchestrator, run_live
from config.settings import Settings
from src.core.contracts import ExecutionContext, candidate_from_hit
from src.core.multihop import GenerationCompleter, LlmNextHopPlanner
from src.mmqa_retrieval_eval import evidence_metrics, gold_support_resources
from src.serving.generation import OpenAICompatibleAdapter


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def paired_summary(rows):
    """Failures stay in the denominator; paired deltas use successful pairs only."""
    n = len(rows)
    valid = [r for r in rows if r.get('success')]
    metrics = {}
    for k in (5, 10):
        for field in ('supporting_recall', 'full_coverage'):
            key = f'{field}@{k}'
            values = lambda mode, rs: [float(r.get(f'{mode}{k}', {}).get(field, 0)) for r in rs]
            deltas = [b-a for a,b in zip(values('single', valid),values('multi',valid))]
            rng = random.Random(42)
            samples = sorted(statistics.mean(rng.choices(deltas, k=len(deltas)))
                             for _ in range(5000)) if deltas else []
            metrics[key] = {
                'single_all': sum(values('single', rows))/n if n else None,
                'multi_all': sum(values('multi', rows))/n if n else None,
                'single_paired': statistics.mean(values('single', valid)) if valid else None,
                'multi_paired': statistics.mean(values('multi', valid)) if valid else None,
                'paired_delta': statistics.mean(deltas) if deltas else None,
                'paired_bootstrap_95ci': [samples[125],samples[4874]] if samples else None,
                'improved': sum(d>1e-10 for d in deltas),
                'worsened': sum(d< -1e-10 for d in deltas),
                'unchanged': sum(abs(d)<=1e-10 for d in deltas),
            }
    return {'questions': n, 'successful':len(valid), 'metrics':metrics}


def summarize(output, rows, expected):
    usage = {k:sum(c.get('usage', {}).get(k,0) for r in rows for c in r.get('planner_calls',[]))
             for k in ('prompt_tokens','completion_tokens','total_tokens',
                       'prompt_cache_hit_tokens','prompt_cache_miss_tokens')}
    successful = [r for r in rows if r.get('success')]
    latencies = sorted(r['elapsed_seconds'] for r in successful)
    summary = {'expected_questions':expected, 'completed':len(rows),
        'overall':paired_summary(rows),
        'groups':{g:paired_summary([r for r in rows if r['modality_group']==g])
                  for g in sorted({r['modality_group'] for r in rows})},
        'usage':usage, 'retrieval_calls':sum(r.get('retrieval_calls',0) for r in rows),
        'stop_reasons':dict(Counter(r['hop_trace'][-1]['stop_reason'] for r in successful)),
        'latency_seconds':{'mean':statistics.mean(latencies),
            'p50':statistics.median(latencies),
            'p95':latencies[min(len(latencies)-1,int(.95*len(latencies)))]} if latencies else {},
        'failures':[{'qid':r['qid'],'error':r.get('error'),'backend_errors':r.get('backend_errors')}
                    for r in rows if not r.get('success')]}
    write_json(output/'summary.json',summary)
    lines=['# MMQA 60 题在线两跳证据检索评估','',
        f'完成 {len(rows)}/{expected} 题；成功 {len(successful)}，失败 {len(rows)-len(successful)}。',
        'DeepSeek Flash，关闭思考；每题最多两跳，每跳 50 候选；规划最多 8 条证据、6000 字符并附原图。',
        '串行执行，LLM 可判定证据足够而提前停止；关闭 L2 阈值停止。未生成最终答案。',
        '单轮对照直接使用同题本轮第一次检索结果；不以此前 60 题结果替代。',
        '规划在本地运行生产编排循环，检索/重排调用集群 HTTP 网关；尚未部署新网关镜像。','',
        '| 组别 | 题数 | 成功 | 单轮 R@5 | 两跳 R@5 | 单轮 R@10 | 两跳 R@10 | 单轮全证据@10 | 两跳全证据@10 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g,a in [('整体',summary['overall']),*summary['groups'].items()]:
        m=a['metrics']
        vals=[m[key][mode] for key in ['supporting_recall@5','supporting_recall@10','full_coverage@10']
              for mode in ['single_all','multi_all']]
        lines.append(f'| {g} | {a["questions"]} | {a["successful"]} | '+
                     ' | '.join(f'{v:.1%}' for v in vals)+' |')
    lines+=['','失败计零纳入各方案分母；首轮成功而后续失败时仍保留该题单轮指标。',
        '另在 summary.json 中给出双方成功题的配对均值、变化题数和配对 bootstrap 95% 区间（5000 次，固定种子）。',
        '该区间只描述当前题集的抽样不确定性，未涵盖 LLM 重复运行波动。','',
        f'规划用量：输入 {usage["prompt_tokens"]}、输出 {usage["completion_tokens"]}，合计 {usage["total_tokens"]} tokens。',
        f'检索请求数：{summary["retrieval_calls"]}；停止原因：{summary["stop_reasons"]}。',
        f'成功题端到端耗时（秒）：{summary["latency_seconds"]}。','',
        '## 解释边界','',
        'dev60-v1 已参与诊断与方案设计，属于开发集评估，不是独立测试集泛化成绩。',
        '两跳最多使用两倍候选检索与重排预算。本轮衡量完整多跳策略的净效果，不能将提升全部归因于 LLM 规划。',
        '下一阶段需独立题集及匹配总计算预算的对照。Gold 仅用于事后评分，不进入规划输入。',
        'success 表示请求完成且规划未降级，不代表回答正确或证据齐全。','']
    (output/'REPORT.md').write_text('\n'.join(lines))
    return summary


async def main(args):
    settings=Settings()
    if not settings.generation_base_url or not settings.generation_api_key:
        raise ValueError('Missing generation configuration in .env')
    bundle=args.bundle
    registry=json.loads((bundle/'registry.json').read_text())
    gold={r['qid']:r for r in map(json.loads,(bundle/'gold.jsonl').read_text().splitlines())}
    questions=list(map(json.loads,(bundle/'questions.jsonl').read_text().splitlines()))
    if args.limit: questions=questions[:args.limit]
    for q in questions:
        resources=gold_support_resources(gold[q['qid']])
        if not resources or any(r not in registry['resources'] for r in resources):
            raise ValueError('Missing gold resource mappings')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'raw').mkdir(exist_ok=True)
    signature={
        'bundle':str(bundle.resolve()),'gateway_url':args.gateway_url,
        'llm_base_url':settings.generation_base_url,'model':settings.generation_model,
        'extra_body':settings.generation_extra_body,'max_output_tokens':settings.generation_max_tokens,
        'max_rounds':2,'candidate_k':50,'evidence_max_candidates':8,'evidence_max_chars':6000,
        'concurrency':1,'final_generation':False,'question_ids':[q['qid'] for q in questions],
        'bundle_hashes':{f:hashlib.sha256((bundle/f).read_bytes()).hexdigest()
                         for f in ['registry.json','questions.jsonl','gold.jsonl']},
        'source_hashes':{f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in
            ['scripts/eval_multihop_planner.py','scripts/smoke_multihop_planner.py',
             'src/core/multihop.py','src/serving/generation.py']}}
    manifest=args.output/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['configuration']!=signature:
            raise ValueError('Run configuration changed; use a new output directory')
    else:
        write_json(manifest,{'created_at':datetime.now(timezone.utc).isoformat(),
                            'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                            'configuration':signature})
    rows=[]
    for q in questions:
        path=args.output/'raw'/(q['qid']+'.json')
        if path.exists(): rows.append(json.loads(path.read_text())['result'])
    done={r['qid'] for r in rows}
    adapter=OpenAICompatibleAdapter(settings.generation_base_url,settings.generation_model,
        settings.generation_api_key,timeout=settings.generation_timeout_seconds,
        max_tokens=settings.generation_max_tokens,extra_body=settings.generation_extra_body)
    async with httpx.AsyncClient(trust_env=False) as client:
        response=await client.get(args.gateway_url+'/api/v1/health/ready',timeout=10)
        response.raise_for_status()
        for q in questions:
            if q['qid'] in done:continue
            execution=ExecutionContext.with_timeout(300000)
            complete=GenerationCompleter(adapter,execution,
                visual_loader=BundleVisualLoader(bundle,registry),enable_vision=True)
            planner=LlmNextHopPlanner(complete,evidence_max_chars=6000,evidence_max_candidates=8)
            orchestrator=GatewayHopOrchestrator(client=client,gateway_url=args.gateway_url,
                                               planner=planner,use_llm_judge=True)
            row={'qid':q['qid'],'question':q['question'],'modality_group':gold[q['qid']]['modality_group'],
                 'gold_hop_type':gold[q['qid']].get('hop_type'),'final_generation_called':False}
            started=perf_counter()
            try:
                await run_live(orchestrator,q,execution,registry,gold,row)
            except Exception as exc:
                row.update(success=False,error_type=type(exc).__name__,error=str(exc))
            # Preserve the valid first-hop baseline even if a later hop fails.
            if orchestrator.responses:
                first=[candidate_from_hit(x) for x in orchestrator.responses[0]['results']]
                for k in (5,10):
                    row[f'single{k}']=evidence_metrics(registry,
                        [{'document_id':c.metadata['document_id']} for c in first[:k]],
                        gold_support_resources(gold[q['qid']]))
            row.update(elapsed_seconds=perf_counter()-started,planner_calls=complete.calls,
                       retrieval_calls=len(orchestrator.responses),backend_errors=execution.backend_errors)
            write_json(args.output/'raw'/(q['qid']+'.json'),
                       {'result':row,'retrieval_responses':orchestrator.responses})
            rows.append(row)
            summary=summarize(args.output,rows,len(questions))
            print(json.dumps({'progress':f'{len(rows)}/{len(questions)}','qid':q['qid'],
                'group':row['modality_group'],'success':row['success'],
                'hops':row['retrieval_calls'],'elapsed_s':round(row['elapsed_seconds'],1),
                'single5':row.get('single5',{}).get('supporting_recall'),
                'multi5':row.get('multi5',{}).get('supporting_recall'),
                'llm_total_tokens':summary['usage']['total_tokens']},ensure_ascii=False),flush=True)
    summary=summarize(args.output,rows,len(questions))
    print(f'DONE {summary["overall"]["successful"]}/{len(questions)} successful',flush=True)
    return 0 if summary['overall']['successful']==len(questions) else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,default=Path('data/mmqa/dev60-v1'))
    parser.add_argument('--gateway-url', default=os.environ.get('RAGBENCH_GATEWAY_URL', 'http://localhost:30085'))
    parser.add_argument('--output',type=Path,default=Path('results/mmqa60-multihop-formal-20261016'))
    parser.add_argument('--limit',type=int)
    sys.exit(asyncio.run(main(parser.parse_args())))
