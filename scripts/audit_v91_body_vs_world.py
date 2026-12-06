#!/usr/bin/env python3
"""Separate cross-track displacement caused by body-axis direction and actual sideslip."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def measure(pose, axis, begin=0, end_distance=2., telemetry=None):
    heads=pose[:,-1,:2]-pose[:,0,:2]
    heads/=np.linalg.norm(heads,axis=1,keepdims=True)
    forward=heads[1:]+heads[:-1]
    forward/=np.linalg.norm(forward,axis=1,keepdims=True)
    left=forward[:,::-1]*[-1,1]
    center=pose[:,:,:2].mean(1)
    dp=np.diff(center,axis=0)
    x=np.r_[0,np.cumsum(dp@axis)]
    normal=axis[::-1]*[-1,1]
    y=np.r_[0,np.cumsum(dp@normal)]
    vx=(dp*forward).sum(1)/.1
    vy=(dp*left).sum(1)/.1
    yaw=np.unwrap(np.arctan2(heads[:,1],heads[:,0]))
    if telemetry is not None:
        np.testing.assert_allclose(np.c_[vx,vy,np.diff(yaw)/.1],telemetry[:,:3],atol=1e-12,rtol=0)
    heading=np.r_[0,np.cumsum(vx*.1*(forward@normal))]
    slip=np.r_[0,np.cumsum(vy*.1*(left@normal))]
    np.testing.assert_allclose(y,heading+slip,atol=1e-12)
    crossings=np.flatnonzero(x>=end_distance)
    k=int(crossings[0]) if len(crossings) else len(x)-1
    if k==0: raise ValueError('no usable travel')
    frac=(end_distance-x[k-1])/(x[k]-x[k-1]) if len(crossings) else 1.
    value=lambda a: float(a[k-1]+frac*(a[k]-a[k-1]))
    sl=slice(begin,k)
    av=lambda z:float(np.mean(z[sl]))
    ref=np.arctan2(axis[1],axis[0])
    signed=lambda ang: float((np.degrees(ang)+180)%360-180)
    return dict(reached_2m=bool(len(crossings)),time_s=.1*(k-1+frac),
                cross_track_mm=1000*value(y),due_to_forward_yaw_mm=1000*value(heading),
                due_to_body_sideslip_mm=1000*value(slip),net_yaw_deg=np.degrees(value(yaw)-yaw[0]),
                start_yaw_vs_reference_deg=signed(yaw[0]-ref),end_yaw_vs_reference_deg=signed(value(yaw)-ref),
                mean_body_vx_mm_s=1000*av(vx),mean_signed_body_vy_mm_s=1000*av(vy),
                mean_body_yaw_rate_rad_s=av(np.diff(yaw)/.1),
                peak_yaw_first_4s_deg=float(np.degrees(np.abs(yaw[:41]-yaw[0]).max())) if len(yaw)>40 else None,
                abs_net_yaw_6_to_40s_deg=float(np.degrees(abs(yaw[400]-yaw[60]))) if len(yaw)>400 else None)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    args=p.parse_args()
    r=args.results
    out=r/'A1200-direction-ab'
    cases=[]
    for name,f in (
        ('A1000',r/'A1000-A1200-matched-907/A1000-native/open_traces.npz'),
        ('A1200',r/'A1000-A1200-matched-907/A1200-native/open_traces.npz'),
        ('原样1250',out/'evaluation/regression/control/long/open_traces.npz'),
        ('方向1250',out/'evaluation/regression/direction/long/open_traces.npz'),
    ):
        with np.load(f) as d:
            i=d['track_names'].tolist().index('hard_70_wz+0.00')
            n=int(d['valid'][:,i].sum())
            b=d['plate_xyz_m'][:n+1,i]
            d0=b[0,-1,:2]-b[0,0,:2]
            cases.append(dict(policy=name,scene='settled',seed=907,
                **measure(b,d0/np.linalg.norm(d0),begin=60,telemetry=d['motion'][:n,i])))
    for seed in (1907,2907,3907):
        b=out/f'evaluation/paired-r1250/{seed}'
        m=json.loads((b/'primary_summary.json').read_text())
        with np.load(b/'primary_traces.npz') as d:
            for arm,result in m['results'].items():
                for scene,rd in result.items():
                    axis=np.array(m['scene_metadata'][scene]['target_axis'])
                    v=measure(d[f'{arm}_{scene}'],axis,begin=60)
                    assert v['reached_2m']==rd['reached_2m']
                    if v['reached_2m']:
                        assert abs(v['time_s']-rd['time_to_2m_s'])<1e-8
                        assert abs(v['cross_track_mm'])<=rd['max_abs_lateral_first_2m_mm']+1e-8
                    cases.append(dict(policy=arm,scene=scene,seed=seed,**v))
    with (out/'world-vs-body-cross-track.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=cases[0].keys())
        w.writeheader();w.writerows(cases)
    for item in cases:
        if item['seed'] in (907,1907): print(item)
