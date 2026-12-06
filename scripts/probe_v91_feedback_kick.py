#!/usr/bin/env python3
"""Compare feedback recovery to fixed-action recovery after matched yaw kicks."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import eval_six_v91_open_yaw as native
from eval_v91_direction_primary import verify_matched
from serpworm.config import HardwareConfig,DomainRandConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv,AutonomousTaskConfig
from serpworm.physics.pipe_geometry import make_off_pipe

DT=.1
KICKS=(80,89)
STRENGTH=.18
CONDS=((1,True),(-1,True),(1,False),(-1,False))
LABELS=('frozen','control','direction')


def run(paths,urdf,out):
    torch.manual_seed(907)
    w=[torch.load(p,map_location='cpu',weights_only=False) for p in paths]
    models=[native.build_autonomous_model_from_ckpt(c,'cuda') for c in w]
    hw=HardwareConfig(**w[0]['hardware']); hw.mechanical_urdf=str(urdf)
    task=AutonomousTaskConfig(**dict(w[0]['task'],episode_seconds=30.,command_switch_s=1e6))
    group=1+len(KICKS)*len(CONDS)
    n=group*len(models)
    env=AutonomousPhaseEnv(n=n,hardware=hw,task=task,dr=DomainRandConfig(enabled=False),
        device='cuda',plate_solver='fused_cuda',noise=False,lock_commands=True,forced_regime=0,seed=907,
        settle_ticks=w[0]['settle_ticks'])
    assert env.c.plate_solver=='fused_cuda'
    env.c.pipe_cfg.copy_(env.c.pipe_cfg.new_tensor(make_off_pipe()).expand_as(env.c.pipe_cfg))
    env.post_pipe_soil.zero_()
    env.cmd[:]=env.cmd.new_tensor([.07,0.,0.])
    raw=env._read_sensors(torch.ones(n,device='cuda',dtype=torch.bool))[-1]
    env.history.copy_(env._build_frame(raw)[:,None,:])
    x,_,R,_=env._geometry()
    env.obs=env.history.clone()
    env.critic_obs=env._build_privileged(x,R)
    metrics=[]; pose=[env.c.x[:,:12,:3].clone()]; actions=[]; checks={}
    with torch.no_grad():
        for k in range(max(KICKS)+80):
            groups=[]
            for i,m in enumerate(models):
                off=i*group
                a=m.action(env.history[off:off+group])
                for j,tk in enumerate(KICKS):
                    s=1+j*len(CONDS)
                    if k<=tk:
                        a[s:s+4]=a[0].clone()
                    else:
                        a[s+2:s+4]=a[0].clone()
                    if k!=tk: continue
                    lanes=[off+s+l for l in range(4)]
                    checks[f'{LABELS[i]}_{tk}']=verify_matched(env,[off,*lanes])
                    dwz=env.c.x.new_tensor([STRENGTH,-STRENGTH,STRENGTH,-STRENGTH])[:,None]
                    rc=env.c.x[lanes,:,:2]-env.c.x[lanes,:12,:2].mean(1,keepdim=True)
                    env.c.v[lanes,:,0]-=dwz*rc[:,:,1]
                    env.c.v[lanes,:,1]+=dwz*rc[:,:,0]
                    env.c.v[lanes,:,5]+=dwz
                groups.append(a)
            action=torch.cat(groups)
            _,_,_,_,term,trunc,_,_,info=env.step(action)
            if (term|trunc).any(): raise RuntimeError(f'Guard at tick {k}')
            metrics.append(info['body_vel'].clone()); pose.append(info['plate_xyz_m'].clone())
            actions.append(action.clone())
    v,p,a=(torch.stack(b).cpu().numpy() for b in (metrics,pose,actions))
    out.mkdir(exist_ok=True,parents=True)
    answers=[]
    axis=p[:,:,-1,:2]-p[:,:,0,:2]
    theta=np.unwrap(np.arctan2(axis[:,:,1],axis[:,:,0]),axis=0)
    center=p[...,:2].mean(2)
    for i, label in enumerate(LABELS):
        off=i*group
        for j,k in enumerate(KICKS):
            for m,(sign,feedback) in enumerate(CONDS):
                q=off+1+j*4+m
                peer=off+1+j*4+(m+2)%4
                np.testing.assert_array_equal(p[:k+1,q],p[:k+1,off])
                np.testing.assert_array_equal(p[k+1,q],p[k+1,peer])
                yaw=theta[k:k+81,q]-theta[k:k+81,off]
                e=v[k:k+80,q,2]-v[k:k+80,off,2]
                roll=np.convolve(e,np.ones(5)/5,'valid')
                head=axis[k,off]/np.linalg.norm(axis[k,off])
                side=np.array([-head[1],head[0]])
                dy=(center[k:k+81,q]-center[k:k+81,off])@side
                answers.append(dict(policy=label,kick_s=k*DT,kick_sign=sign,feedback=feedback,
                    first_step_yaw_offset_deg=float(np.degrees(yaw[1])),
                    peak_yaw_offset_deg=float(np.degrees(abs(yaw).max())),
                    yaw_offset_8s_deg=float(np.degrees(yaw[-1])),
                    lateral_offset_8s_mm=float(dy[-1]*1000),
                    average_rolling_abs_yawrate_delta_8s_rad_s=float(abs(roll).mean()),
                    mean_vx_mm_s=float(1000*v[k:k+80,q,0].mean()),
                    yaw_action_difference_RMS=float(np.sqrt(np.mean((a[k:k+80,q,12:]-a[k:k+80,off,12:])**2)))))
    (out/'summary.json').write_text(json.dumps(dict(rows=answers, checks=checks,perturbation_rad_s=STRENGTH,
        frames=DT, seed=907, solver=env.c.plate_solver,guard_events=0),indent=2))
    np.savez_compressed(out/'traces.npz',motion=v,pose=p,actions=a)
    print(f'{len(answers)} paired response rows, zero guards',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',nargs=3,type=Path,required=True)
    p.add_argument('--urdf',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    run(a.weights,a.urdf,a.out)
