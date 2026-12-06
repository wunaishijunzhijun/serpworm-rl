#!/usr/bin/env python3
"""Score frozen trajectories with A and a locally sensitivity-matched two-exp option."""
import argparse
import json
from pathlib import Path

import numpy as np
from audit_v91_yaw_error_ablation import original, filtered

DT=.1
MODES=('native','swap','yaw','tendon')


def score(c,short,long,cmd,factor=1.):
    vx,cx=short[:,0],cmd[:,0]
    vy,cz=long[:,1],cmd[:,1]
    turning=np.abs(cz)>.015
    blend=c['wz_turn_short_blend']
    wz=np.where(turning,blend*short[:,2]+(1-blend)*long[:,2],long[:,2])
    ceil,loss,prog,vscore=original(c,vx,wz,cx,cz,np.zeros(len(cx),dtype=bool))
    ay=c['vy_penalty_weight']
    side=-ay*np.minimum((vy/c['vy_scale_m_s'])**2,2.)
    old_part=vscore+ceil-loss+prog+side
    a=c['vx_track_weight']+c['vx_progress_weight']
    b=c['wz_track_weight']
    sx=np.maximum(c['vx_sigma_ratio']*cx,c['vx_sigma_min_m_s'])*np.sqrt(a/c['vx_track_weight'])
    sy=c['vy_scale_m_s']*np.sqrt(a/ay)
    sz0=np.maximum(c['wz_sigma_ratio']*abs(cz),c['wz_sigma_min_rad_s'])
    sz=np.sqrt(b/(b*(.70+.30*.45**2)/sz0**2+c['wz_quad_weight']/.14**2))
    new_linear=a*np.exp(-((vx-cx)**2/sx**2+vy**2/sy**2)/factor**2)
    new_yaw=b*np.exp(-((wz-cz)/(factor*sz))**2)
    # Original is returned in separated terms to validate against target telemetry.
    return old_part,new_linear+new_yaw,(vscore,ceil-loss+prog,side)


def constant(c,vx,vy,wz,cx,cz,factor=1.):
    q=np.array([[vx,vy,wz]],dtype=float)
    cmd=np.array([[cx,cz,0]],dtype=float)
    return tuple(float(x[0]) for x in score(c,q,q,cmd,factor)[:2])


def audit(r):
    base=r/'A1000-A1200-matched-907/reward-audit'
    config=json.loads((base/'native/reward_config.json').read_text())
    c=config['config']
    assert not c['open_yaw_tracking'] and config['dt']==DT
    folds=[(6,7.2),(6,7.7),(6,10),(6,40)]
    outcomes={}
    factors=(.8,1.,1.25)
    for mode in MODES:
        d=np.load(base/mode/'reward_inputs.npz')
        inputs=d['velocity'],d['long_velocity'],d['command']
        for factor in factors:
            old,new,parts=score(c,*inputs,factor)
            np.testing.assert_allclose(parts[0]*DT,d['r_vx'],atol=2e-10,rtol=0)
            np.testing.assert_allclose(parts[1]*DT,d['r_wz'],atol=2e-10,rtol=0)
            a=d['reward_formula']
            cand=a+DT*(new-old)
            for start,end in folds:
                idx=round(start/DT); sl=slice(idx,round(end/DT))
                gamma=.994**np.arange(round((end-start)/DT))
                rows=outcomes.setdefault(str(factor),{}).setdefault(mode,{})
                rows[f'{start:g}-{end:g}']={
                    'A_total':float(a[sl].sum()),'two_exp_total':float(cand[sl].sum()),
                    'A_discounted':float(a[sl]@gamma),'two_exp_discounted':float(cand[sl]@gamma)}
    controlled={}
    for cx in (.07,.10,.13):
        for cz in (0.,.02,.10,.20):
            u=np.linspace(0.,.28,2801)
            arr=np.ones_like(u)*cx
            q=np.column_stack((arr,np.zeros_like(arr),u))
            cmds=np.column_stack((arr,np.full_like(arr,cz),np.zeros_like(arr)))
            x,y,_=score(c,q,q,cmds)
            _,_,turn_bonus,forward=original(c,arr,u,arr,np.full_like(arr,cz),np.zeros_like(arr,dtype=bool))
            # Fixed exact forward speed: no overspeed; the uncoupled forward
            # score is constant at the track+progress ceiling.
            decoupled=x-turn_bonus+(c['vx_track_weight']+c['vx_progress_weight'])-forward
            good=constant(c,cx,0,cz,cx,cz)
            none=constant(c,0,0,0,cx,cz)
            weak=constant(c,cx*.25,0,0,cx,cz)
            controlled[f'{cx}_{cz}']=dict(perfect=good,static=none,quarter_speed_no_turn=weak,
                yaw_argmax_at_exact_vx=(float(u[x.argmax()]),float(u[y.argmax()])),
                diagnostic_remove_direction_progress_and_forward_coupling_yaw_optimum=float(u[decoupled.argmax()]),
                argmax_score_advantage_over_commanded_yaw=(float(x.max()-good[0]),float(y.max()-good[1])))
    wave_dir=r.parent/'steered-wave-1e7041e'
    i=next(i for i,x in enumerate(json.loads((wave_dir/'wave_envelope.json').read_text())['results']) if x['id']==28)
    wave=np.load(wave_dir/'wave_envelope.npz')['body_vel'][:,i]
    s,l=filtered(wave,.25),filtered(wave,1.2)
    m,n,_=score(c,s,l,np.broadcast_to([.07,0.,0.],wave.shape))
    d=np.load(r/'A1200-direction-ab/evaluation/regression/frozen/long/open_traces.npz')
    j=d['track_names'].tolist().index('hard_70_wz+0.00')
    motion=d['motion'][:,j,:3]
    a,b,_=score(c,filtered(motion,.25),filtered(motion,1.2),d['cmd_applied'][:,j])
    samples=dict(fixed_straight_28=[float(m[60:].mean()),float(n[60:].mean())],
                 frozen_A1200_drifting=[float(a[60:200].mean()),float(b[60:200].mean())])
    result=dict(score_ceiling_and_local_matching='A vs two exp, same physical inputs/filters; match straight exact score and near-target smooth tracking curvature at full progression; active-turn extras intentionally differ; retain other terms in full trajectory score.',
                diagnostic_order='A then two-exp',controlled=controlled,full_paired_trajectory=outcomes,illustrative_6_to_20_s_task_points_per_s=samples)
    out=r/'A1200-direction-ab'/'two-exp-vs-A-offline.json'
    out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    for k,x in controlled.items():
        if k in ('0.07_0.0','0.1_0.02','0.1_0.1'): print(k,x)
    for f,m in outcomes.items():
        print(f,{arm:[[round(w[k],3) for k in ('A_total','two_exp_total','A_discounted','two_exp_discounted')] for tag,w in s.items() if tag in ('6-7.2','6-40')] for arm,s in m.items()})
    print(samples,out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed7',type=Path)
    audit(p.parse_args().seed7)
