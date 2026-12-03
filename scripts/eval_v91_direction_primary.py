#!/usr/bin/env python3
"""Independent paired 40 s 70 mm/s acceptance on unseen floors and entry states."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import eval_six_v91_open_yaw as native
from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.physics.pipe_geometry import make_off_pipe

ARMS=('frozen','control','direction')
SCENES=('settled','after_left','after_right')
DT=.10


def projected(poses, axis):
    center=poses[..., :2].mean(axis=1)
    disp=center-center[0]
    left=np.array([-axis[1],axis[0]])
    body=poses[:,-1,:2]-poses[:,0,:2]
    theta=np.unwrap(np.arctan2(body[:,1],body[:,0]))
    forward,lateral=disp@axis,disp@left
    return forward,lateral,theta


def metrics(poses, axis, failure):
    x,y,theta=projected(poses,axis)
    hit=np.flatnonzero(x>=2.)
    distance=float(x[-1])
    out=dict(reached_2m=bool(len(hit)), valid_s=round((len(x)-1)*DT,2),
             failed=failure is not None,failure=failure,forward_m=distance,
             time_to_2m_s=None, max_abs_lateral_first_2m_mm=None,
             net_yaw_deg_per_m_steady=None, projected_speed_mae_mm_s=None,
             final_lateral_mm=float(y[-1]*1000), lateral_40s_mm=float(y[-1]*1000) if len(x)==401 else None)
    if len(hit):
        j=int(hit[0]); w=(2.-x[j-1])/(x[j]-x[j-1]); end=y[j-1]+w*(y[j]-y[j-1])
        out.update(time_to_2m_s=(j-1+w)*DT, max_abs_lateral_first_2m_mm=float(1000*max(np.abs(y[:j]).max(),abs(end))))
    if len(x)>61:
        speed=np.diff(x[60:])/DT
        dx=x[-1]-x[60]
        out['projected_speed_mae_mm_s']=float(1000*np.abs(speed-.07).mean())
        out['net_yaw_deg_per_m_steady']=float(np.degrees(theta[-1]-theta[60])/dx) if dx>.1 else None
    return out


def verify_matched(env, lanes):
    # Check all per-lane state tensors sized by batch, including solver memory
    # and sensor/action delay state; exclude scratch and static non-lane data.
    n=env.n
    digest=hashlib.sha256()
    count=0
    diffs=[]
    pools=(('env',vars(env)),('core',vars(env.c)))
    for root,pool in pools:
        for name,a in sorted(pool.items()):
            if name=='_strip_buf' or not isinstance(a,torch.Tensor) or a.ndim==0 or a.size(0)!=n:
                continue
            b=a[lanes].contiguous().cpu().numpy()
            if not np.array_equal(b,np.broadcast_to(b[0],b.shape),equal_nan=True):
                diffs.append(f'{root}.{name}')
            digest.update(name.encode()+b[0].tobytes())
            count+=1
    if diffs:
        raise RuntimeError(f'Unequal initial state in lanes {lanes}: {diffs}')
    return dict(fields=count,sha256=digest.hexdigest())


def run(weights, urdf, seed, multiplier, out, prefix_only=False):
    torch.manual_seed(seed)
    ckpts=[torch.load(w,map_location='cpu',weights_only=False) for w in weights]
    for k in ('hardware','task','arch','wm_config','settle_ticks'):
        assert all(c[k]==ckpts[0][k] for c in ckpts),k
    models=[native.build_autonomous_model_from_ckpt(c,device='cuda') for c in ckpts]
    assert all(m.frame_size==77 and m.history_len==16 for m in models)
    hw=HardwareConfig(**ckpts[0]['hardware']); hw.mechanical_urdf=str(urdf)
    task=AutonomousTaskConfig(**dict(ckpts[0]['task'],episode_seconds=52.,command_switch_s=1e6))
    n=len(models)*len(SCENES)
    env=AutonomousPhaseEnv(n=n,hardware=hw,task=task,dr=DomainRandConfig(enabled=False),device='cuda',
                          plate_solver='fused_cuda',noise=False,lock_commands=True,forced_regime=0,
                          seed=seed,settle_ticks=ckpts[0]['settle_ticks'])
    assert env.c.plate_solver=='fused_cuda' and env.policy_dt==DT
    assert not env._is_pipe_regime().any() and not env.last_in_pipe.any()
    # Forced open lanes still receive randomized dormant pipe-reset settings.
    # Canonicalize that inactive configuration for bitwise scene pairing.
    env.c.pipe_cfg.copy_(env.c.pipe_cfg.new_tensor(make_off_pipe()).expand_as(env.c.pipe_cfg))
    env.post_pipe_soil.zero_()
    env.dr_mu_scale.fill_(multiplier)
    env._apply_terrain_ids(torch.ones(n,device='cuda',dtype=torch.bool), env.terrain_id)
    floor=(env.base_wheel_mu*env.dr_mu_scale).clamp(.35,1.25).cpu().tolist()
    forks=(0,34,47)
    phases=(0.,.15,-.15)
    ticks=max(forks)+(1 if prefix_only else 400)
    pose=env.c.x.new_empty((ticks+1,n,12,3))
    pose[0]=env.c.x[:,:12,:3]
    state_checks={}
    initial={}
    run_meta={}
    pose_end=dict()
    lives={j:True for j in range(n)}
    seed_cmd=torch.tensor([[.07,0.,0.],[.10,.15,0.],[.10,-.15,0.]]*3,device='cuda',dtype=env.dtype)
    env.cmd.copy_(seed_cmd)
    with torch.no_grad():
        *_,raw=env._read_sensors(torch.ones(n,device='cuda',dtype=torch.bool))
        env.history.copy_(env._build_frame(raw)[:,None,:])
        x,_,R,_=env._geometry()
        env.obs=env.history.clone()
        env.critic_obs=env._build_privileged(x,R)
        for k in range(ticks):
            command=[(.10,phases[j],0.) if k<forks[j] else (.07,0.,0.) for j in range(3)]
            env.cmd.copy_(env.cmd.new_tensor(command*3))
            env.history[:,-1,-3:]=env.cmd / env.cmd.new_tensor((.135,.26,1.))
            for j,t0 in enumerate(forks):
                if k==t0:
                    lanes=[j+3*i for i in range(len(models))]
                    state_checks[SCENES[j]]=verify_matched(env,lanes)
                    history=pose[max(0,k-7):k+1,j].cpu().numpy()
                    axes=history[:,-1,:2]-history[:,0,:2]
                    axes/=np.linalg.norm(axes,axis=-1,keepdims=True)
                    axis=axes.mean(axis=0); axis/=np.linalg.norm(axis)
                    initial[j]=axis
                    run_meta[SCENES[j]]=dict(fork_time_s=k*DT, target_axis=axis.tolist(),
                        floor_mu=floor[j], plate_start_m=history[-1].tolist())
            group=[]
            for i,m in enumerate(models):
                h=env.history[i*3:(i+1)*3]
                act=m.action(h)
                if i and k<max(forks):
                    mask=[j for j in range(3) if k<forks[j]]
                    if mask:
                        act[mask]=group[0][mask]
                group.append(act)
            *_,term,trunc,_term_obs,_term_priv,info=env.step(torch.cat(group))
            pose[k+1]=info['plate_xyz_m']
            if bool((term|trunc).any()):
                for lane in (term|trunc).nonzero().flatten().cpu().tolist():
                    j=lane%3
                    if not lives[lane] or k>=forks[j]+400:
                        continue
                    if k<forks[j]:
                        raise RuntimeError(f'Common prelude failed at {k}: lane {lane}')
                    why=[g for g,flag in info['guard_reasons'].items() if bool(flag[lane])]
                    if bool(trunc[lane]): why.append('unexpected_truncation')
                    pose_end[lane]=(k,why)
                    lives[lane]=False
    if prefix_only:
        print(json.dumps(state_checks),flush=True)
        return
    pp=pose.cpu().numpy()
    result={}
    traces={}
    for i,arm in enumerate(ARMS):
        result[arm]={}
        for j,scene in enumerate(SCENES):
            lane=i*3+j
            end,reason=pose_end.get(lane,(forks[j]+400,None))
            a=pp[forks[j]:end+1,lane]
            result[arm][scene]=metrics(a,initial[j],reason)
            traces[f'{arm}_{scene}']=a
    out.mkdir(parents=True,exist_ok=True)
    result=dict(seed=seed,floor_multiplier=multiplier,actual_solver='fused_cuda',
                weights=[str(w) for w in weights],state_checks=state_checks,scene_metadata=run_meta,results=result)
    (out/'primary_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    np.savez_compressed(out/'primary_traces.npz',**traces)
    print('Paired primary verified',seed,multiplier,out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',nargs=3,type=Path,required=True)
    p.add_argument('--urdf',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verify-prefix-only',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(1)
    if hashlib.sha256(a.urdf.read_bytes()).hexdigest()!=native.CAD_SHA256:
        p.error('Wrong six-segment CAD archive')
    spec=json.loads(a.protocol.read_text())['held_out']
    for seed,m in zip(spec['seeds'],spec['friction_multipliers'],strict=True):
        run(a.weights,a.urdf,seed,m,a.out/str(seed),a.verify_prefix_only)
        if a.verify_prefix_only: break


if __name__=='__main__':
    main()
