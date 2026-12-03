#!/usr/bin/env python3
"""Strict solver test that instrumentation leaves A rewards and physics unchanged."""
from dataclasses import replace
from pathlib import Path
import argparse
import json
import torch

import eval_six_v91_open_yaw as native
from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.envs.ground_direction import GroundDirectionWindow, migration_cost_rate
from serpworm.envs.rewards import AutonomousRewardConfig


def kinematic_checks():
    dt=.1
    g=GroundDirectionWindow(4,dt,.3,.2,device='cpu',dtype=torch.float64)
    original=torch.zeros((4,12,3),dtype=torch.float64)
    original[:, -1, 0]=1.
    all_true=torch.ones(4,dtype=torch.bool)
    vectors=torch.tensor([[.01,0.,0.],[.01,.02,0.],[.01,-.02,0.],[.01,.02,0.]],dtype=torch.float64)
    for k in range(12):
        prev=original+k*vectors[:,None]
        next_pos=prev+vectors[:,None]
        active=all_true.clone()
        if k==4: active[3]=False
        if k==8: g.reset(torch.tensor([0,0,0,1],dtype=torch.bool))
        v,valid,_,start=g.update(prev,next_pos,active)
        if k==2:
            assert valid.all() and torch.allclose(v,torch.tensor([0.,.2,-.2,.2],dtype=v.dtype))
            penalty=migration_cost_rate(v,.006,.019)
            assert penalty[0]==0 and penalty[1]==penalty[2]
        elif k in (4,5,6,8,9):
            assert not valid[3] and v[3]==0.
        elif k in (7,10):
            assert valid[3] and torch.isclose(v[3],torch.tensor(.2,dtype=v.dtype))


def main():
    p=argparse.ArgumentParser()
    for k in ('anchor','urdf','cal','out'):
        p.add_argument(f'--{k}',type=Path,required=True)
    a=p.parse_args()
    kinematic_checks()
    c=torch.load(a.anchor,map_location='cpu',weights_only=False)
    base=AutonomousRewardConfig(**c['reward'])
    params=json.loads(a.cal.read_text())
    neutral=replace(base,**{f'ground_direction_{k}':params[k] for k in ('window_s','axis_tau_s','scale_m_s')})
    weighted=replace(neutral,ground_direction_weight=params['weight'])
    device='cuda'
    hw=HardwareConfig(**c['hardware'])
    hw.mechanical_urdf=str(a.urdf)
    task=AutonomousTaskConfig(**dict(c['task'],episode_seconds=30.,command_switch_s=1e6))
    model=native.build_autonomous_model_from_ckpt(c,device=device)
    dataset=[]
    for cfg in (base,neutral,weighted):
        torch.manual_seed(817)
        env=AutonomousPhaseEnv(n=2,hardware=hw,task=task,reward_config=cfg,dr=DomainRandConfig(enabled=False),
            device=device,plate_solver='fused_cuda',noise=False,lock_commands=True,forced_regime=0,seed=817,
            settle_ticks=c['settle_ticks'])
        assert env.c.plate_solver=='fused_cuda'
        rows=[]
        with torch.inference_mode():
            for k in range(85):
                env.cmd[:,0]=.07 if k<30 else .10
                env.cmd[:,1]=0.
                if 36<=k<46: env.cmd[1,1]=.20
                env.cmd[:,2]=0.
                env.history[:,-1,-3:]=env.cmd/env.cmd.new_tensor((.135,.26,1.))
                act=model.action(env.history)
                obs,_,_,r,term,trunc,*_,info=env.step(act)
                assert not (term|trunc).any()
                g=info.get('ground_direction')
                rows.append((act,obs,r,info['plate_xyz_m'], *((x.clone() for x in g) if g is not None else ())))
        dataset.append(rows)
        del env
    plain,control,direction=dataset
    max_error=0.
    for k,(b,n,d) in enumerate(zip(plain,control,direction)):
        for i in (0,1,2,3): torch.testing.assert_close(b[i],n[i],atol=0,rtol=0)
        for i in (0,1,3,4,5,6,7): torch.testing.assert_close(n[i],d[i],atol=0,rtol=0)
        assert not n[-1].any()
        res=(n[2].double()-d[2].double()-d[-1]).abs().max().item()
        max_error=max(max_error,res)
        assert res<6e-8
        if 36<=k<46+round(params['window_s']/.1)-1: assert not d[5][1]
        if k==30: assert d[5][0] and not d[7][0]
    active=sum(int(row[5].sum()) for row in direction)
    assert active>0
    assert any(bool(row[-1].any()) for row in direction)
    result=dict(solver='fused_cuda',kinematic_checks=True,steps=85,n=2,
                original_vs_neutral_reward_and_observations_bitwise=True,weighted_only_changes_reward=True,
                valid_windows=active,max_float32_difference_error=max_error)
    a.out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
