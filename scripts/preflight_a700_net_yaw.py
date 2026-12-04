"""Compare historical and candidate reward code on frozen A700 transitions."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs import autonomous_env as native
from serpworm.envs.rewards import AutonomousRewardConfig
from serpworm.rl.world_model import build_autonomous_model_from_ckpt


def same(left, right):
    return (left == right) | (torch.isnan(left) & torch.isnan(right))


def verify_reward(original, count):
    def review(*args, **kwargs):
        new, terms = original(*args, **kwargs)
        active, _ = kwargs['net_yaw']
        old, baseline = original(*args, **(kwargs | {'net_yaw':None}))
        different = ~same(new,old)
        count['changes_outside_window'] += int((different & ~active).sum())
        count['changed_reward_steps'] += int(different.sum())
        count['non_yaw_term_changes'] += sum(int((~same(value,baseline[key])).sum())
                                               for key,value in terms.items() if key!='r_wz')
        count['incorrect_reward_decomposition'] += int(((new-old-(terms['r_wz']-baseline['r_wz'])).abs()>1e-6).sum())
        return new,terms
    return review


def trace(args, config, weight, model, scripted):
    torch.manual_seed(7)
    task = native.AutonomousTaskConfig(**config['task'])
    task.stage = 3
    if scripted:
        task.open_fast_straight_fraction = 0.
    hw = HardwareConfig(**config['hardware'])
    reward = AutonomousRewardConfig(**config['reward'])
    if args.mode=='enabled':
        reward = replace(reward,net_yaw_window_s=6.,net_yaw_scale_rad_s=.045)
    dr = DomainRandConfig(**config['dr'])
    options = {'audit_net_yaw_friction':True} if args.mode=='enabled' else {}
    env = native.AutonomousPhaseEnv(n=48, hardware=hw, task=task, dr=dr,reward_config=reward,
              device='cuda',plate_solver='fused_cuda', seed=7,noise=True,settle_ticks=weight['settle_ticks'],
              forced_regime=0 if scripted else None, lock_commands=scripted,**options)
    assert env.c.plate_solver=='fused_cuda'
    env.set_stage(3,dr_scale=1.)
    motion,rewards = hashlib.sha256(),hashlib.sha256()
    counts = dict.fromkeys(('changes_outside_window','changed_reward_steps','non_yaw_term_changes',
        'incorrect_reward_decomposition','full_steps','after_speed_change_full_steps','turn_steps',
        'stop_steps','pipe_steps','nonfinite_returned_rewards','window_mismatches'),0)
    original = native.autonomous_phase_reward
    if args.mode=='enabled':
        native.autonomous_phase_reward = verify_reward(original,counts)
    age = torch.zeros(env.n,device='cuda',dtype=torch.long)
    try:
        with torch.inference_mode():
            for tick in range(156 if scripted else 81):
                if scripted:
                    cmd = ((.07,0.,0.) if tick<65 or tick>=90 else
                           (.10,0.,0.) if tick<75 else (.10,.10,0.) if tick<84 else (0.,0.,1.))
                    env.cmd.copy_(env.cmd.new_tensor(cmd).expand_as(env.cmd))
                    env.history[:,-1,-3:] = env.cmd/env.cmd.new_tensor(
                        (max(.05,task.vx_max_mm_s*.001),max(.10,task.wz_max_rad_s),1.))
                action = model.action(env.history)
                obs, _, _, got, term, trunc, _, _, info = env.step(action)
                counts['nonfinite_returned_rewards'] += int((~torch.isfinite(got)).sum())
                counts['pipe_steps'] += int(info['pipe_task'].sum())
                for tensor in (action,obs,term,trunc,info['plate_xyz_m'],info['cmd_applied']):
                    motion.update(tensor.cpu().contiguous().numpy().tobytes())
                rewards.update(got.cpu().contiguous().numpy().tobytes())
                if args.mode=='enabled':
                    active,_ = info['net_yaw_friction_audit']
                    filled,_ = info['net_yaw']
                    age = torch.where(active,age+1,0)
                    counts['window_mismatches'] += int((filled!=(age>=60)).sum())
                    counts['full_steps'] += int(filled.sum())
                    if scripted and 65<=tick<75:
                        counts['after_speed_change_full_steps'] += int(filled.sum())
                    age.masked_fill_(term|trunc,0)
                applied = info['cmd_applied']
                counts['turn_steps'] += int((applied[:,1]!=0).sum())
                counts['stop_steps'] += int((applied[:,2]>.5).sum())
    finally:
        native.autonomous_phase_reward = original
    return dict(motion_sha256=motion.hexdigest(),returned_rewards_sha256=rewards.hexdigest(),**counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('historical','disabled','enabled'),required=True)
    for name in ('anchor','config','out'):
        p.add_argument('--'+name,type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    config = json.loads(args.config.read_text())
    checkpoint = torch.load(args.anchor,map_location='cpu',weights_only=False)
    model = build_autonomous_model_from_ckpt(checkpoint,'cuda').eval()
    doc = {key:trace(args,config,checkpoint,model,scripted) for key,scripted in
           (('command_sequence',True),('historical_sampling',False))}
    args.out.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
