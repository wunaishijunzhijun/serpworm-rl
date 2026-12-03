#!/usr/bin/env python3
"""Freeze A1200 and audit only command-sampler invariants; never update model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch


def run(args):
    torch.set_num_threads(1)
    cpu=torch.load(args.anchor,map_location='cpu',weights_only=False)
    sys.path.insert(0,str(args.source/'src'))
    from serpworm.config import DomainRandConfig, HardwareConfig
    from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
    from serpworm.envs.rewards import AutonomousRewardConfig
    from serpworm.rl.world_model import build_autonomous_model_from_ckpt

    torch.manual_seed(7)
    hw=HardwareConfig(**cpu['hardware'])
    hw.mechanical_urdf=str(args.urdf)
    task=AutonomousTaskConfig(**dict(cpu['task'],stage=3))
    if args.mode!='legacy':
        task.open_straight_pair_fraction=.5 if args.mode=='on' else 0.
    extras={} if args.mode=='legacy' else dict(audit_straight_pairs=True)
    env=AutonomousPhaseEnv(n=args.envs,hardware=hw,task=task,dr=DomainRandConfig(**cpu['dr']),
        reward_config=AutonomousRewardConfig(**cpu['reward']),device='cuda',plate_solver='fused_cuda',
        seed=7,noise=True,settle_ticks=cpu['settle_ticks'],**extras)
    assert env.c.plate_solver=='fused_cuda'
    env.set_stage(3,dr_scale=1.)
    model=build_autonomous_model_from_ckpt(cpu,'cuda')
    obs,priv,_=env.reset(torch.ones(env.n,device='cuda',dtype=torch.bool))
    names=('hard','turn','stop','fast','pipe','straight_low','straight_mid','straight_high','straight_v70',
           'full12_low','full12_mid','full12_high','full12_v70','eligible','selected','leaks','inconsistent',
           'turn_changes','stop_changes','guard','numeric')
    c=torch.zeros(len(names),device='cuda',dtype=torch.int64)
    digest=hashlib.sha256()
    prefix=hashlib.sha256()
    age=torch.zeros_like(env.step_count)
    prev=torch.zeros_like(env.cmd)
    prior_ok=torch.zeros_like(age,dtype=torch.bool)
    def moving(c):
        return (c[:,0]>0)&(c[:,1]==0)&(c[:,2]==0)
    with torch.inference_mode():
        for k in range(args.ticks):
            act,*_=model.sample_with_mean(obs,priv)
            obs,priv,_,reward,term,trunc,_,_,info=env.step(act)
            applied=info['cmd_applied']
            mark=info.get('straight_pair_boundary')
            fast=info.get('fast_straight_age',torch.zeros_like(age))>0
            hard=(info['regime_id']==0)&(info['terrain_id']==0)&~info['in_pipe']
            pipe=info['pipe_task']
            turn=(applied[:,1]!=0)&(applied[:,2]==0)
            stop=(applied[:,2]!=0)
            straight=moving(applied)&hard&~term
            same=(prev==applied).all(1)
            age=torch.where(straight,torch.where(same&prior_ok,age+1,1),0)
            v=applied[:,0]
            bins=(v<.065,(v>=.065)&(v<.105),v>=.105,(v>=.065)&(v<.075))
            full=age==120
            values=[hard.sum(),turn.sum(),stop.sum(),fast.sum(),pipe.sum(),
                    *[(straight&b).sum() for b in bins],*[(full&b).sum() for b in bins]]
            extra=[torch.zeros((),device='cuda',dtype=torch.int64)]*4
            if mark is not None:
                switch,eligible,selected,draw,final,step=mark
                should=(switch&(step.remainder(120)==60)&hard&~pipe&~env.fast_straight_episode
                        &moving(applied)&moving(draw))
                change=(draw!=final).any(1)
                correct=(torch.where(selected,applied[:,0],draw[:,0])!=final[:,0]) | ((draw[:,1:]!=final[:,1:]).any(1))
                extra=[eligible.sum(),selected.sum(),(change&~selected).sum(),((should!=eligible)|(selected&~eligible)|correct).sum()]
            c.add_(torch.stack(values+extra+[(turn&~same).sum(),(stop&~same).sum(),term.sum(),(~torch.isfinite(reward)).sum()]))
            prior_ok=straight&~(term|trunc)
            prev=applied
            if args.mode!='on' or k<59:
                for z in (applied,obs,reward,term,trunc,info['body_vel']):
                    raw=z.cpu().contiguous().numpy().tobytes()
                    if args.mode!='on': digest.update(raw)
                    if k<59: prefix.update(raw)
            if (k+1)%120==0: print(args.mode,k+1,flush=True)
    data=dict(mode=args.mode,samples=args.envs*args.ticks,counts=dict(zip(names,c.cpu().tolist())),
              trajectory_sha256=digest.hexdigest(),prefix_before_first_switch_sha256=prefix.hexdigest(),solver=env.c.plate_solver)
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False))
    print(json.dumps(data),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('legacy','off','on'),required=True)
    for n in ('anchor','source','urdf','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--envs',type=int,default=4096)
    p.add_argument('--ticks',type=int,default=480)
    run(p.parse_args())
