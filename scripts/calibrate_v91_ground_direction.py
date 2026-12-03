#!/usr/bin/env python3
"""Calibrate the actual causal reward tracker on frozen traces, before training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from serpworm.envs.ground_direction import GroundDirectionWindow, migration_cost_rate


def read_tracks(root):
    wave=np.load(root/'steered-wave-1e7041e/wave_envelope.npz')
    spec=json.loads((root/'steered-wave-1e7041e/wave_envelope.json').read_text())
    idx=next(j for j,c in enumerate(spec['results']) if c['id']==28)
    wp=wave['plate_xyz_m'][:,idx]
    track=root/'seed7/A1000-A1200-matched-907'
    samples={}
    # Change the start phase while retaining measured preceding axes. These are
    # probes of the measurement on the original straight waveform, not episodes.
    for phase in range(60,88,3):
        cmd=np.repeat([[.07,0.,0.]],len(wp)-1,axis=0)
        cmd[:phase,2]=1.  # marks timing only; no claim the waveform itself turns
        samples[f'good_wave28_phase_{phase}']=(wp,cmd,'healthy_phase_probe')
    for model in ('A1000','A1200'):
        d=np.load(track/f'{model}-native/open_traces.npz')
        for name in ('hard_70_wz+0.00','hard_profile_+1','hard_profile_-1'):
            lane=list(d['track_names']).index(name)
            count=int(d['valid'][:,lane].sum())
            samples[f'{model}_{name}']=(d['plate_xyz_m'][:count+1,lane],d['cmd_applied'][:count,lane],
                'recenter' if 'profile' in name else ('healthy_policy' if model=='A1000' else 'drift'))
    return samples


def calculate(p,c,window,tau):
    obj=GroundDirectionWindow(1,.1,window,tau,device='cpu',dtype=torch.float64)
    p=torch.as_tensor(p,dtype=torch.float64)
    command=(c[:,0]>0.) & (c[:,1]==0.) & (c[:,2]<=.5)
    values=[]
    for i,active in enumerate(command):
        v,w,e,start=obj.update(p[i:i+1],p[i+1:i+2],torch.tensor([bool(active)]))
        values.append((v.item(),w.item(),e.item(),start.item()))
    v, valid, eligible, starts=np.asarray(values).T
    assert not (valid.astype(bool) & ~command).any()
    return v, valid.astype(bool), np.flatnonzero(starts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results_root', type=Path)
    p.add_argument('out', type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    samples=read_tracks(args.results_root)
    table=[]
    for window in (1.6,2.0,2.2,2.4,2.6,2.8,3.0,3.2):
        for tau in (.6,1.0,1.4):
            row=dict(window_s=window,axis_tau_s=tau,samples={})
            for name,(pose,cmd,group) in samples.items():
                v,ok,starts=calculate(pose,cmd,window,tau)
                ss=np.arange(len(v))
                use=ok & (ss>=60)
                if group=='recenter':
                    assert np.all(~ok[210:210+round(window/.1)-1])
                    assert 210 in starts
                row['samples'][name]=dict(group=group, valid_steps=int(use.sum()), window_while_active=int(ok.sum()),
                    post_recenter_valid_steps=int(ok[210:250].sum()) if group=='recenter' else None,
                    segment_start_s=(starts*.1).round(2).tolist(),
                    abs_median_mm_s=float(np.median(np.abs(v[use]))*1000),
                    abs_p90_mm_s=float(np.quantile(np.abs(v[use]),.9)*1000),
                    rms_mm_s=float(np.sqrt(np.mean(v[use]**2))*1000))
            ss=row['samples']
            row['healthy_p90_worst_mm_s']=max(s['abs_p90_mm_s'] for s in ss.values() if s['group'].startswith('healthy'))
            row['drift_p90_mm_s']=next(s['abs_p90_mm_s'] for s in ss.values() if s['group']=='drift')
            row['separation']=row['drift_p90_mm_s']/row['healthy_p90_worst_mm_s']
            table.append(row)
    # Prefer separation under small window changes (phase robustness).
    # Require >= 1 second of mature-window data within the original 4 s recenter phase.
    for row in table:
        row['robust_separation']=min(x['separation'] for x in table if x['axis_tau_s']==row['axis_tau_s']
                                      and abs(x['window_s']-row['window_s'])<=.201)
    chosen=max((s for s in table if s['window_s']<=3.),key=lambda s:s['robust_separation'])
    # Round up above the healthy percentile so normal body swing mostly stays in
    # Huber's gentle quadratic regime. Calibrate one marginal weight, no other change.
    scale=float(np.clip(np.ceil(chosen['healthy_p90_worst_mm_s']/2)*.002,.004,.014))
    rates={}
    for name,(pose,cmd,group) in samples.items():
        v,ok,_=calculate(pose,cmd,chosen['window_s'],chosen['axis_tau_s'])
        use=ok & (np.arange(len(v))>=60)
        rates[name]=migration_cost_rate(torch.from_numpy(v[use]),scale,1.).mean().item()
    contrast=rates['A1200_hard_70_wz+0.00']-rates['A1000_hard_70_wz+0.00']
    # A modest ~0.04 points/s differential on diagnosed drift, about 1% of A's
    # 70 mm/s per-second return. Keep a strict upper bound on the initial weight.
    assert contrast>0.
    weight=round(min(.20,.040/contrast),3)
    result=dict(window_s=chosen['window_s'],axis_tau_s=chosen['axis_tau_s'],scale_m_s=scale,weight=weight,
       loss='Huber dimensionless v_perp/scale, unit transition; points/s times policy dt',
       selected=chosen,grid=table,rate_points_s={k:v*weight for k,v in rates.items()},
       calibration_data='seed 907 frozen archives, fixed wave 28 and shifted phase probes; independently held-out training evaluations use separate scenes',
       source_poses='plate centers; no future axes, no held-fixed position error')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('window_s','axis_tau_s','scale_m_s','weight','rate_points_s')},indent=2))


if __name__=='__main__':
    main()
