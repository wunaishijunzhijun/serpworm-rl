#!/usr/bin/env python3
"""Offline audit of scaling only the A-arm open-hard yaw tracking loss."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

DT=.1


def filtered(vel,tau):
    output=np.empty_like(vel)
    history=np.zeros(vel.shape[1:],dtype=vel.dtype)
    alpha=1-np.exp(-DT/tau)
    for k in range(len(vel)):
        history=history+alpha*(vel[k]-history)
        output[k]=history
    return output


def original(c,vx,wz,cx,cz,stop):
    turn=(np.abs(cz)>.015)&~stop
    safe=np.maximum(cx,c['vx_progress_min_cmd_m_s'])
    gate=np.clip(vx/safe,0.,1.)
    sigma=np.maximum(c['wz_sigma_ratio']*np.abs(cz),c['wz_sigma_min_rad_s'])
    error=wz-cz
    z=(error/sigma)**2
    ceiling=c['wz_track_weight']*np.where(turn,.40+.60*gate,.20+.80*gate)
    gauss=.70*np.exp(-z)+.30*np.exp(-(.45**2)*z)
    square=c['wz_quad_weight']*np.minimum((error/.14)**2,2.5)
    loss=ceiling*(1.-gauss)+square
    direction=np.where(turn,np.clip(wz*np.sign(cz)/np.maximum(np.abs(cz),.05),-1.5,1.),0.)
    progress=c['wz_progress_weight']*direction
    track=c['vx_track_weight']*np.exp(-((vx-cx)/np.maximum(c['vx_sigma_ratio']*np.abs(cx),c['vx_sigma_min_m_s']))**2)
    fwd=c['vx_progress_weight']*np.clip(np.clip(vx,*c['vx_progress_clip_m_s'])/safe,-1.,1.)
    vscore=np.where(turn,.65+.35*np.clip(direction,0,1),1.)*(track+fwd)
    vscore-=c['vx_overshoot_weight']*np.clip(np.maximum(vx-cx,0)/safe,0.,1.5)
    return ceiling,loss,progress,vscore


def coefficients(c,vel,cmd):
    short=filtered(vel,.25)
    long=filtered(vel,1.2)
    cx,cz,stop=cmd.T
    stopping=stop>.5
    blend=c['wz_turn_short_blend']
    wz=np.where((np.abs(cz)>.015)&~stopping,blend*short[:,2]+(1-blend)*long[:,2],long[:,2])
    ceiling,loss,progress,vscore=original(c,short[:,0],wz,cx,cz,stopping)
    applied=(cx>0.)&~stopping
    return wz,ceiling,loss,progress,vscore,np.where(applied,loss,0.)


def windows(d,i,label):
    if 'profile' in label:
        for a,b,name in ((11.,15.,'turn'),(15.,21.,'reverse'),(21.,25.,'recenter'),(25.,30.,'stop')):
            yield slice(round(a/DT),round(b/DT)),name
    else:
        yield slice(round(6./DT),int(d['valid'][:,i].sum())),'steady'


def summarize(out):
    root=out/'A1200-direction-ab'
    c=json.loads((root/'old-main-stop/config.json').read_text())['reward']
    assert not c['open_yaw_tracking']
    truth=out/'A1000-A1200-matched-907/reward-audit/native/reward_inputs.npz'
    with np.load(truth) as a,np.load(out/'A1000-A1200-matched-907/A1000-native/open_traces.npz') as d:
        i=d['track_names'].tolist().index('hard_70_wz+0.00')
        _,ceiling,loss,progress,*_=coefficients(c,d['motion'][:,i,:3],d['cmd_applied'][:,i])
        np.testing.assert_allclose(DT*(ceiling-loss+progress),a['r_wz'],atol=2e-11,rtol=0)
    rows=[]
    for arm in ('frozen','control','direction'):
        with np.load(root/'evaluation/regression'/arm/'long/open_traces.npz') as d:
            for i,label in enumerate(d['track_names']):
                n=int(d['valid'][:,i].sum())
                assert d['valid'][:n,i].all()
                vel,cmd=d['motion'][:n,i,:3],d['cmd_applied'][:n,i]
                wz,_,_,_,_,debit=coefficients(c,vel,cmd)
                for k,seg in windows(d,i,label):
                    assert len(cmd[k]) and np.all(cmd[k]==cmd[k][0])
                    if seg=='stop': assert not debit[k].any()
                    rows.append(dict(case=str(label),policy=arm,phase=seg,target_yaw_rad_s=float(cmd[k][0,1]),
                        mean_measured_rad_s=float(vel[k,2].mean()),mean_abs_filtered_tracking_error_rad_s=float(np.abs(wz[k]-cmd[k,1]).mean()),
                        extra_loss_if_doubled_points_per_s=float(debit[k].mean()), seconds=len(debit[k])*DT))
    wdir=out.parent/'steered-wave-1e7041e'
    index=next(i for i,x in enumerate(json.loads((wdir/'wave_envelope.json').read_text())['results']) if x['id']==28)
    with np.load(wdir/'wave_envelope.npz') as d:
        wave=d['body_vel'][:,index]
        assert d['failed_at_step'][index]<0
    wc=np.broadcast_to([.07,0.,0.],wave.shape)
    y,_,_,_,_,debit=coefficients(c,wave,wc)
    rows.append(dict(case='wave_28',policy='fixed_wave',phase='steady',target_yaw_rad_s=0.,
        mean_measured_rad_s=float(wave[60:,2].mean()),mean_abs_filtered_tracking_error_rad_s=float(np.abs(y[60:]).mean()),
        extra_loss_if_doubled_points_per_s=float(debit[60:].mean()),seconds=len(debit[60:])*DT))
    scan=[]
    grid=np.linspace(-.32,.32,6401)
    for cz in (0.,.02,-.02,.10,-.10,.20,-.20):
        cx=np.full_like(grid,.10)
        cmd=np.full_like(grid,cz)
        ceiling,loss,progress,vs=original(c,cx,grid,cx,cmd,np.zeros(grid.shape,dtype=bool))
        for factor in (1.,2.,4.,8.):
            score=vs+ceiling+progress-factor*loss
            opt=grid[np.argmax(score)]
            ix=np.argmin(np.abs(grid-cz))
            scan.append(dict(command_rad_s=cz,factor=factor,scoring_optimum_rad_s=float(opt),
                optimum_advantage_over_exact_match_points_s=float(score.max()-score[ix])))
    path=root/'yaw-error-offline-ablation.json'
    path.write_text(json.dumps(dict(verified_A1000_original_yaw_term=True, trajectory_rows=rows,
                                      fixed_forward_speed_reward_scan=scan),indent=2),encoding='utf-8')
    with (root/'yaw-error-offline-ablation.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
    print(path)
    for r in rows:
        if r['policy'] in ('frozen','fixed_wave') and (r['case']=='hard_70_wz+0.00' or 'profile' in r['case'] or r['case']=='wave_28'):
            print(r)
    for r in scan:
        if r['factor']<=2: print(r)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed7_results',type=Path)
    summarize(p.parse_args().seed7_results)
