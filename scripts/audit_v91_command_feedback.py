#!/usr/bin/env python3
"""Separate command response, transient motion, and steady motion on saved traces."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def audit(root):
    rows=[]
    for arm in ('frozen','control','direction'):
        path=root/'evaluation'/'regression'/arm/'long'
        ref=json.loads((path/'open_summary.json').read_text())
        d=np.load(path/'open_traces.npz')
        dt=ref['policy_dt_s']
        for i, track in enumerate(d['track_names'].tolist()):
            that=next(t for t in ref['results'] if t['track']==track)
            n=int(d['valid'][:,i].sum())
            assert d['valid'][:n,i].all()
            v,cmd=d['motion'][:n,i,:3],d['cmd_applied'][:n,i]
            if 'dynamic' not in that:
                a=int(round(6/dt))
                if len(v)<=a: continue
                targets=cmd[a:,:2]
                assert np.all(targets==targets[0])
                vx,wz=targets[0]
                rows.append(dict(arm=arm,track=track,phase='steady',command_vx_mm_s=1000*vx,
                    command_wz_rad_s=wz,mean_vx_mm_s=1000*v[a:,0].mean(),
                    signed_vx_bias_mm_s=1000*(v[a:,0]-vx).mean(),
                    signed_wz_bias_rad_s=(v[a:,2]-wz).mean(),
                    net_yaw_deg=np.degrees(v[a:,2].sum()*dt),
                    drift_first_2m_mm=that.get('max_abs_drift_first_2m_mm'),
                    reached_2m=that.get('reached_2m'),failed=that['failed']))
                continue
            for ph,row in enumerate(that['dynamic']):
                a=round(row['start_s']/dt)
                b=round(that['dynamic'][ph+1]['start_s']/dt) if ph+1<len(that['dynamic']) else n
                b=min(b,n)
                if a>=b: continue
                q=v[a:b]
                rot=np.degrees(np.cumsum((q[:,2]-row['command_wz_rad_s'])*dt))
                info=dict(arm=arm,track=track,phase=('straight','accelerate','turn','reverse','recenter','stop')[ph],
                    command_vx_mm_s=row['command_vx_mm_s'],command_wz_rad_s=row['command_wz_rad_s'],
                    valid_seconds=len(q)*dt,wz_response_s=row['wz_response_s'],
                    joint_response_s=row['joint_response_s'],net_yaw_error_deg=rot[-1],
                    peak_abs_yaw_error_deg=np.abs(rot).max(),mean_tail_wz_rad_s=q[-20:,2].mean(),
                    stop_path_mm=row['stop_path_mm'],failed=that['failed'])
                if ph in (4,5):
                    # True ground path and the evaluator's first qualifying dwell are different.
                    info['first_second_yaw_deg']=rot[min(len(q),10)-1]
                    info['planar_speed_tail_mm_s']=np.linalg.norm(q[-20:,:2],axis=1).mean()*1000
                rows.append(info)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    a=p.parse_args()
    rows=audit(a.root)
    with (a.root/'command-feedback-audit.csv').open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        wr.writeheader(); wr.writerows(rows)
    for row in rows:
        if row['phase'] in ('recenter','stop') or (row['phase']=='steady' and row['command_wz_rad_s']==0):
            print(row)
