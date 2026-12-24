"""Check paired failure accounting and uncertainty reporting."""
import pytest
from scripts.eval_multihop_planner import paired_summary


def row(single, multi, success=True):
    return {'success':success, **{f'{mode}{k}':{'supporting_recall':v,'full_coverage':v==1}
        for mode,v in [('single',single),('multi',multi)] for k in (5,10)}}


def test_failed_second_hop_keeps_baseline_but_not_multi_success():
    failed={'success':False,'single5':{'supporting_recall':1,'full_coverage':True}}
    s=paired_summary([row(.5,1),failed])
    m=s['metrics']['supporting_recall@5']
    assert s['questions']==2 and s['successful']==1
    assert m['single_all']==.75 and m['multi_all']==.5
    assert m['paired_delta']==.5
    assert m['paired_bootstrap_95ci']==[.5,.5]


def test_paired_deltas_report_improvements_and_regressions():
    m=paired_summary([row(.5,1),row(1,.5),row(1,1)])['metrics']['supporting_recall@10']
    assert m['paired_delta']==pytest.approx(0)
    assert (m['improved'],m['worsened'],m['unchanged'])==(1,1,1)
    assert m['paired_bootstrap_95ci'][0]<0<m['paired_bootstrap_95ci'][1]
