#!/usr/bin/env python3
"""Summarize paired held-out metrics, independent regression, and sample coverage."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import statistics as stats
import numpy as np

ARMS=('frozen','control','direction')
PRIMARY=('max_abs_lateral_first_2m_mm','time_to_2m_s','projected_speed_mae_mm_s',
         'net_yaw_deg_per_m_steady','lateral_40s_mm')


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def flat_score(a,b,key):
    x,y=a.get(key),b.get(key)
    if x is None or y is None: return None
    if key in ('net_yaw_deg_per_m_steady','lateral_40s_mm'): return abs(x)-abs(y)
    return x-y


def primary(root,label):
    rows=[]
    for k in sorted(root.glob('*/primary_summary.json')):
        c=load(k)
        assert c['actual_solver']=='fused_cuda'
        for arm in ARMS:
            for scene,d in c['results'][arm].items():
                rows.append(dict(milestone=label,seed=c['seed'],scene=scene,
                                 floor=round(c['scene_metadata'][scene]['floor_mu'],5),arm=arm,**d))
    by={a:{(r['seed'],r['scene']):r for r in rows if r['arm']==a} for a in ARMS}
    assert [len(x) for x in by.values()]==[9]*3
    groups={a:dict(reached=sum(r['reached_2m'] for r in x.values()),guards=sum(r['failed'] for r in x.values()),
                   denominator=len(x)) for a,x in by.items()}
    comps={}
    for target,ref in (('direction','control'),('direction','frozen'),('control','frozen')):
        arr=[]
        for pair in by[target]:
            a,b=by[target][pair],by[ref][pair]
            arr.append(dict(seed=pair[0],scene=pair[1],both_reached=bool(a['reached_2m'] and b['reached_2m']),
                both_valid=not (a['failed'] or b['failed']),**{k:flat_score(a,b,k) for k in PRIMARY}))
        # Incomplete scenes remain in the denominator; condition only contrasts that require two endpoints.
        metrics={}
        for k in PRIMARY:
            z=[r[k] for r in arr if r[k] is not None]
            metrics[k]=dict(paired_n=len(z),total_pairs=9,median=stats.median(z) if z else None,
                            mean=stats.mean(z) if z else None,wins_ordered=sum(x<0 for x in z),
                            ties=sum(x==0 for x in z))
        comps[f'{target}_minus_{ref}']=dict(metrics=metrics,raw_pairs=arr)
    return dict(groups=groups,comparisons=comps),rows


def recenter_extra(directory):
    d=np.load(directory/'open_traces.npz')
    out={}
    for name in ('hard_profile_+1','hard_profile_-1'):
        lane=list(d['track_names']).index(name)
        xyz=d['plate_xyz_m']
        st=210
        end=250
        ok=d['valid'][st:end,lane]
        if not ok.all():
            out[name]=dict(valid=False)
            continue
        old=xyz[st-7:st+1,lane,-1,:2]-xyz[st-7:st+1,lane,0,:2]
        old/=np.linalg.norm(old,axis=-1,keepdims=True)
        axis=old.mean(axis=0); axis/=np.linalg.norm(axis)
        xy=xyz[st:end+1,lane,:,:2].mean(axis=1)
        ds=xy-xy[0]
        forward=ds@axis; lateral=ds@np.array([-axis[1],axis[0]])
        out[name]=dict(valid=True,forward_mm=float(forward[-1]*1000),peak_lateral_mm=float(abs(lateral).max()*1000),
            mean_forward_speed_mm_s=float(1000*forward[-1]/4.))
    return out


def regression(root):
    rows=[]; summaries={}
    pipes=('pipe_standard','pipe_offset_minus20','pipe_offset_plus20')
    for arm in ARMS:
        d=root/arm
        record=load(d/'extension_verification.json')
        assert record['actual_solver']=='fused_cuda'
        formal=load(d/'formal/open_summary.json')
        long=load(d/'long/open_summary.json')
        assert formal['plate_solver_actual']==long['plate_solver_actual']=='fused_cuda'
        ss={}
        for name,ar in (('formal_open',formal),('long_open',long)):
            for r in ar['results']:
                rows.append(dict(arm=arm,suite=name,**r))
            ss[name]=dict(failed=sum(r['failed'] for r in ar['results']),cases=len(ar['results']))
        ss['recenter_forward']=recenter_extra(d/'long')
        for label, src in [(tag,d/'formal'/tag) for tag in pipes]+[('pipe_standard_45s',d/'pipe_standard_45s')]:
            a=load(src/'eval_v6_summary.json')
            assert a['plate_solver']=='fused_cuda'
            rows.extend(dict(arm=arm,suite=label,**r) for r in a['results'])
            ss[label]=dict(full_node_pass=sum(r['exited_pipe'] for r in a['results']),cases=len(a['results']),
                         guards=sum(r['failed'] for r in a['results']))
        summaries[arm]=ss
    return summaries,rows


def coverage(root):
    out={}; rows=[]
    for a in ('control','direction'):
        history=load(root/a/'progress.json')['history']
        assert len(history)==50 and history[0]['rollout']==1201 and history[-1]['rollout']==1250
        gs=[r['ground_direction'] for r in history]
        out[a]=dict(samples=int(history[-1]['samples']-1200*196608),
                    eligible=int(sum(q['eligible_steps'] for q in gs)),valid=int(sum(q['window_steps'] for q in gs)),
                    nonzero_cost_steps=int(sum(q['nonzero_cost_steps'] for q in gs)),
                    reward_sum=sum(q['cost_sum'] for q in gs),
                    observed_mean_abs_mm_s=1000*sum(q['abs_m_s_sum'] for q in gs)/sum(q['window_steps'] for q in gs),
                    first_rollout=gs[0],latest_rollout=history[-1]['rollout'])
        for r in history:
            d=r['ground_direction']; terms=d['reward_terms_mean']
            rows.append(dict(arm=a,**{k:r[k] for k in ('rollout','samples','sps','guards','entropy_coef_actual')},
                **{k:v for k,v in d.items() if k!='reward_terms_mean'},**terms))
    return out,rows


def csv_out(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    a=p.parse_args().root
    out={}
    allp=[]
    for r in (1225,1250):
        out[str(r)],pr=primary(a/'evaluation'/f'paired-r{r}',r)
        allp.extend(pr)
    out['regression'], rr=regression(a/'evaluation/regression')
    out['training_coverage'], cr=coverage(a)
    protocol=load(a/'evaluation-protocol.json')
    f=out['1250']; c=f['comparisons']['direction_minus_control']['metrics']
    out['primary_thresholds']=dict(
        fewer_incomplete_required=False,
        completion_preserved=f['groups']['direction']['reached']>=max(f['groups'][x]['reached'] for x in ('control','frozen')),
        no_new_primary_protection=f['groups']['direction']['guards']<=min(f['groups'][x]['guards'] for x in ('control','frozen')),
        lower_pair_median_cross_track=c['max_abs_lateral_first_2m_mm']['median'] is not None
                                    and c['max_abs_lateral_first_2m_mm']['median']<0.,
        speed_difference_within_5mm_s=c['projected_speed_mae_mm_s']['mean'] is not None
           and c['projected_speed_mae_mm_s']['mean']<=protocol['primary']['maximum_increase_in_mean_speed_MAE_mm_s'])
    (a/'paired-results.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
    for filename,rows in (('primary-pairs.csv',allp),('regression-cases.csv',rr),('training-coverage.csv',cr)):
        csv_out(a/filename,rows)


if __name__=='__main__':
    main()
