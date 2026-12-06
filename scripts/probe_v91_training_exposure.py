#!/usr/bin/env python3
"""Measure mature command exposure with a frozen checkpoint and the training sampler."""
import argparse
import json
from pathlib import Path

import torch
import eval_six_v91_open_yaw as native
from serpworm.config import DomainRandConfig,HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv,AutonomousTaskConfig
from serpworm.envs.rewards import AutonomousRewardConfig

DURATIONS=(22,44,60,66,80)
BINS=('70_pm5','100_pm5','120_to135')


def run(ckpt,urdf,out,n,ticks):
    torch.set_num_threads(1)
    c=torch.load(ckpt,map_location='cpu',weights_only=False)
    torch.manual_seed(7)
    hw=HardwareConfig(**c['hardware']);hw.mechanical_urdf=str(urdf)
    cfg=AutonomousTaskConfig(**dict(c['task'],stage=3))
    env=AutonomousPhaseEnv(n=n,hardware=hw,task=cfg,dr=DomainRandConfig(**c['dr']),
                          reward_config=AutonomousRewardConfig(**c['reward']),device='cuda',
                          plate_solver='fused_cuda',seed=7,noise=True,settle_ticks=c['settle_ticks'])
    assert env.c.plate_solver=='fused_cuda' and cfg.command_switch_s==6.
    env.set_stage(3,dr_scale=1.)
    model=native.build_autonomous_model_from_ckpt(c,'cuda')
    obs,priv,_=env.reset(torch.ones(n,device='cuda',dtype=torch.bool))
    prev=env.cmd.new_full(env.cmd.shape,float('nan'))
    age=torch.zeros(n,device='cuda',dtype=torch.long)
    cut=torch.ones(n,device='cuda',dtype=torch.bool)
    stats=torch.zeros((len(BINS),3+2*len(DURATIONS)),device='cuda',dtype=torch.float64)
    hard=torch.zeros((),device='cuda',dtype=torch.long)
    hard_straight=torch.zeros_like(hard)
    errors=[]
    with torch.no_grad():
        for k in range(ticks):
            # Exploration uses the archived PPO policy std. No optimizer or
            # normalization updates here; these are new samples, not training history.
            action,*_=model.sample_with_mean(obs,priv)
            obs,priv,_,reward,term,trunc,_,_,info=env.step(action)
            cmd=info['cmd_applied']
            open_hard=(info['regime_id']==0)&(info['terrain_id']==0)&(~info['in_pipe'])
            straight=open_hard&(cmd[:,0]>0.)&(cmd[:,1]==0.)&(cmd[:,2]==0.)&~term
            continued=straight&~cut&(cmd==prev).all(1)
            age=torch.where(straight,torch.where(continued,age+1,1),0)
            hard.add_(open_hard.sum());hard_straight.add_(straight.sum())
            modes=((cmd[:,0]>=.065)&(cmd[:,0]<.075),(cmd[:,0]>=.095)&(cmd[:,0]<.105),
                   (cmd[:,0]>=.120)&(cmd[:,0]<=.135000001))
            for j,mode in enumerate(modes):
                m=mode&straight
                is_valid=torch.isfinite(info['body_vel']).all(1)&m
                now=[m.sum(),(m&(age==1)).sum(),is_valid.sum()]
                now.extend((m&(age>=d)).sum() for d in DURATIONS)
                now.extend((m&(age==d)).sum() for d in DURATIONS)
                stats[j].add_(torch.stack(now))
            errors.append(torch.stack(((~torch.isfinite(reward)).sum(),term.sum(),trunc.sum())))
            cut=(~straight)|term|trunc
            prev=cmd
            if (k+1)%48==0:
                print('completed',k+1,'policy steps per environment',flush=True)
    names=['steps','segments_started','valid_telemetry_steps',*[f'steps_at_age_{d}' for d in DURATIONS],
            *[f'segments_reached_age_{d}' for d in DURATIONS]]
    result=dict(scope='fresh frozen A1200, same command sampler, stage and DR/noise, no optimizer updates; not historical sample counts',
                samples=n*ticks,envs=n,ticks=ticks,stage=env.stage,dr_scale=env.dr_scale,solver=env.c.plate_solver,
                hard_steps=int(hard.item()),hard_straight_steps=int(hard_straight.item()),
                error_and_done_counts=torch.stack(errors).sum(0).cpu().tolist(),
                bins={k:dict(zip(names,[int(x) for x in vals])) for k,vals in zip(BINS,stats.cpu().tolist())})
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for f in ('ckpt','urdf','out'): p.add_argument(f'--{f}',required=True,type=Path)
    p.add_argument('--envs',type=int,default=4096)
    p.add_argument('--ticks',type=int,default=288)
    a=p.parse_args()
    run(a.ckpt,a.urdf,a.out,a.envs,a.ticks)
