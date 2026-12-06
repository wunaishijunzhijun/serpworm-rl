#!/usr/bin/env python3
"""Test nearby motions on a frozen policy's own gait by shifting only yaw target means."""
import argparse
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import eval_six_v91_open_yaw as native
from serpworm.envs import autonomous_env as env_module
from serpworm.envs.rewards import AutonomousRewardConfig

TRACK='hard_70_wz+0.00'
FORK=60
RAMP=20


def check_same(trace,archive,lane,end):
    for key in ('valid','plate_xyz_m','cmd_applied','motion','angle_rad','applied_actions','raw_actions'):
        if key=='plate_xyz_m':
            sample=slice(None,end+1)
        else:
            sample=slice(None,end)
        np.testing.assert_array_equal(trace[key][sample,lane],archive[key][sample,lane],err_msg=key)


def replay(checkpoint,archive,urdf,output,factor,log_value=False):
    torch.manual_seed(907)
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
    cfg=AutonomousRewardConfig(**ckpt['reward'])
    lane=list(archive['track_names']).index(TRACK)
    actions=torch.from_numpy(np.nan_to_num(archive['raw_actions'])).to('cuda',dtype=torch.float32)
    est=torch.from_numpy(np.nan_to_num(archive['estimate'])).to('cuda',dtype=torch.float32)
    y=torch.from_numpy(archive['applied_actions'][:,lane,12:]).to('cuda',dtype=torch.float64)
    # Use the late part of this exact commanded template to set an offline
    # counterfactual. This is not a deployable feedback rule.
    dc=y[80:].mean(0)
    step_scale=float(ckpt['task']['delta_step_scale'])
    assert ckpt['rollout']==1200 and not cfg.open_yaw_tracking and ckpt['task']['action_mode']=='delta'
    critic=native.build_autonomous_model_from_ckpt(ckpt,'cuda').eval() if log_value else None
    fields={}
    state={}
    src=env_module.autonomous_phase_reward
    sig=inspect.signature(src)

    def put(k,v):
        fields.setdefault(k,[]).append(v.detach().clone())

    class CaptureEnv(native.AutonomousPhaseEnv):
        def __init__(self,*a,**kw):
            super().__init__(*a,reward_config=cfg,**kw)
            state['env']=self
            assert self.n==9 and self.straight_reference_pos is None

        def step(self,a):
            if critic is not None:
                put('critic_value',critic.value(self.history,self.critic_obs)[lane])
            values=super().step(a)
            if critic is not None:
                put('critic_next_value',critic.value(values[6],values[7])[lane])
            put('reward_env',values[3][lane])
            put('terminated',values[4][lane])
            put('truncated',values[5][lane])
            return values

    class Frozen:
        est_size=ckpt['est_size']
        k=0

        def action_with_estimate(self,history):
            k=self.k
            self.k+=1
            signal=actions[k]
            ramp=min(1.,max(0.,(k-FORK+1)/RAMP))
            target=(y[k]+ramp*factor*dc).clamp(-1.,1.)
            if k>=FORK and factor:
                signal=signal.clone()
                prev=state['env'].prev_action[lane,12:]
                requested=(target-prev)/step_scale
                put('rate_clips',(requested.abs()>1.00001).sum())
                put('target_clips',((y[k]+ramp*factor*dc).abs()>1.).sum())
                signal[lane,12:]=requested.clamp(-1.,1.).float()
            put('matched_yaw_target',target)
            return signal,est[k]

    def capture(*args,**kwargs):
        r,terms=src(*args,**kwargs)
        call=sig.bind(*args,**kwargs).arguments
        assert asdict(call['config'])==asdict(cfg) and call['open_yaw'] is None
        for name,val in call.items():
            if isinstance(val,torch.Tensor):
                put(name,val[lane])
        put('reward_formula',r[lane])
        for name,v in terms.items():
            put(name,v[lane])
        return r,terms

    f=Frozen()
    with patch.object(native,'AutonomousPhaseEnv',CaptureEnv), \
         patch.object(native,'build_autonomous_model_from_ckpt',lambda *a,**kw:f), \
         patch.object(env_module,'autonomous_phase_reward',capture):
        native.evaluate_open(checkpoint,output,urdf,seed=907,device='cuda',solver='fused_cuda',
            require_solver=True,long_diagnostic=True,long_dynamic=True,archive_raw=True)
    assert f.k==400
    arrays={k:torch.stack(v).cpu().numpy() for k,v in fields.items()}
    assert not arrays['terminated'].any() and not arrays['truncated'].any() and not arrays['free_heading'].any()
    np.testing.assert_array_equal(arrays['reward_formula'].astype(np.float32),arrays['reward_env'])
    trace=np.load(output/'open_traces.npz')
    check_same(trace,archive,lane,FORK if factor else 400)
    np.testing.assert_array_equal(trace['raw_actions'][:,lane,:12],archive['raw_actions'][:,lane,:12])
    data=dict(config=asdict(cfg),dt=.1,min_clearance_m=ckpt['hardware']['wheel_clearance_min_m'],
          soft_clearance_m=ckpt['hardware']['wheel_clearance_soft_m'],factor=factor,
          template_applied_mean_deg=np.degrees(dc.cpu().numpy()*ckpt['hardware']['yaw_action_limit_deg']*np.pi/180.).tolist(),
          exact_original_prefix_steps=FORK if factor else 400,
          max_target_error_deg=float(np.max(np.abs(trace['applied_actions'][:,lane,12:]-arrays['matched_yaw_target']))
                                      *ckpt['hardware']['yaw_action_limit_deg']))
    (output/'reward_config.json').write_text(json.dumps(data,indent=2))
    np.savez_compressed(output/'reward_inputs.npz',**arrays)
    print('Verified',factor,output,data['max_target_error_deg'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','archive','urdf','out'):
        p.add_argument(f'--{key}',type=Path,required=True)
    p.add_argument('--factors',nargs='+',type=float,default=(0.,-.5,.5))
    p.add_argument('--log-value',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(1)
    assert hashlib.sha256(a.urdf.read_bytes()).hexdigest()==native.CAD_SHA256
    with np.load(a.archive) as d:
        for factor in a.factors:
            replay(a.checkpoint,d,a.urdf,a.out/f'factor{factor:+.2f}',factor,a.log_value)
