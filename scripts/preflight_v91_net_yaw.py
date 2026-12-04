#!/usr/bin/env python3
"""Audit full-window coverage and reward isolation with frozen A1200 on the 5090."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs import autonomous_env
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.envs.rewards import AutonomousRewardConfig
from serpworm.rl.world_model import build_autonomous_model_from_ckpt


def verify_reward(verification):
    fn = autonomous_env.autonomous_phase_reward

    def same(a, b):
        return (a == b) | (torch.isnan(a) & torch.isnan(b))

    def both(*args, **kwargs):
        new, terms = fn(*args, **kwargs)
        active, _ = kwargs['net_yaw']
        old, baseline = fn(*args, **(kwargs | {'net_yaw': None}))
        # Physical decisions and every non-yaw term must agree on the very same transition.
        different = ~same(new, old)
        verification['outside_changes'] += (different & ~active).sum()
        verification['changed_samples'] += different.sum()
        verification['same_nonfinite_raw_rewards'] += (~torch.isfinite(old) & ~different).sum()
        for name, value in terms.items():
            if name != 'r_wz':
                verification['non_yaw_changes'] += (~same(value, baseline[name])).sum()
        verification['bad_decomposition'] += ((new-old - (terms['r_wz']-baseline['r_wz'])).abs() > 1e-6).sum()
        return new, terms

    return both


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('anchor', 'urdf', 'calibration', 'baseline', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--ticks', type=int, default=180)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    saved = torch.load(args.anchor, map_location='cpu', weights_only=False)
    baseline = json.loads(args.baseline.read_text())
    cal = json.loads(args.calibration.read_text())
    assert cal['selected']['passed']
    task = AutonomousTaskConfig(**baseline['task'])
    task.stage = saved['stage']
    assert task.open_straight_pair_fraction == .5
    hw = HardwareConfig(**baseline['hardware'])
    hw.mechanical_urdf = str(args.urdf)
    reward = replace(AutonomousRewardConfig(**baseline['reward']), net_yaw_window_s=cal['window_s'],
                     net_yaw_scale_rad_s=cal['selected']['scale_rad_s'])
    env = AutonomousPhaseEnv(n=4096, hardware=hw, task=task, dr=DomainRandConfig(**baseline['dr']),
        reward_config=reward, device='cuda', plate_solver='fused_cuda', seed=7, noise=True,
        settle_ticks=saved['settle_ticks'])
    assert env.c.plate_solver == 'fused_cuda'
    env.set_stage(3, dr_scale=1.)
    model = build_autonomous_model_from_ckpt(saved, 'cuda')
    obs, priv = env.obs, env.critic_obs
    count = {key: torch.zeros((), device='cuda', dtype=torch.long) for key in (
        'outside_changes', 'changed_samples', 'non_yaw_changes', 'bad_decomposition',
        'same_nonfinite_raw_rewards', 'nonfinite_returned_rewards',
        'bad_mask', 'bad_mean', 'full_steps', 'low', 'mid', 'high', 'v70', 'full_through_speed_change',
        'eligible_steps', 'step_after_turn_or_stop', 'step_after_reset')}
    steps = env.net_yaw_window.steps
    reference = torch.zeros((steps, env.n), device='cuda', dtype=env.dtype)
    age = torch.zeros(env.n, device='cuda', dtype=torch.long)
    since_change = torch.full_like(age, steps)
    prior_speed = env.cmd[:, 0].clone()
    autonomous_env.autonomous_phase_reward = verify_reward(count)
    with torch.inference_mode():
        for tick in range(args.ticks):
            fast = env.fast_straight_episode.clone()
            action, *_ = model.sample_with_mean(obs, priv)
            obs, priv, _, returned, term, trunc, _, _, info = env.step(action)
            count['nonfinite_returned_rewards'] += (~torch.isfinite(returned)).sum()
            vx, wz, stop = info['cmd_applied'].unbind(-1)
            rate = info['body_vel'][:, 2] - wz
            active = ((info['regime_id'] == 0) & (info['terrain_id'] == 0) & ~fast
                      & ~info['in_pipe'] & (vx > 0.) & (wz == 0.) & (stop == 0.) & ~term & torch.isfinite(rate))
            reference[tick % steps] = torch.where(active, rate, 0.)
            change = active & (age > 0) & (prior_speed != vx)
            since_change = torch.where(change, 0, since_change + 1)
            age = torch.where(active, age + 1, 0)
            wants_mask = age >= steps
            have_mask, estimate = info['net_yaw']
            count['bad_mask'] += (wants_mask != have_mask).sum()
            count['bad_mean'] += ((estimate - torch.where(wants_mask, reference.mean(0), 0.)).abs() > 5e-7).sum()
            count['full_steps'] += have_mask.sum()
            count['eligible_steps'] += active.sum()
            count['full_through_speed_change'] += (have_mask & (since_change < steps - 1)).sum()
            count['step_after_turn_or_stop'] += ((wz != 0.) | (stop != 0.)).sum()
            count['step_after_reset'] += (term | trunc).sum()
            for key, band in [('low', vx < .065), ('mid', (vx >= .065) & (vx < .105)),
                              ('high', vx >= .105), ('v70', (vx >= .065) & (vx < .075))]:
                count[key] += (have_mask & band).sum()
            age.masked_fill_(term | trunc, 0)
            prior_speed = vx
            if (tick + 1) % 60 == 0:
                print(tick + 1, {k: v.item() for k, v in count.items()}, flush=True)
    counts = {k: v.item() for k, v in count.items()}
    failures = ('outside_changes', 'non_yaw_changes', 'bad_decomposition', 'bad_mask', 'bad_mean',
                'nonfinite_returned_rewards')
    passed = (not any(counts[k] for k in failures) and counts['changed_samples'] > 0
              and all(counts[k] for k in ('low', 'mid', 'high', 'v70', 'full_through_speed_change',
                                             'step_after_turn_or_stop', 'step_after_reset')))
    doc = dict(passed=passed, counts=counts, transitions=env.n*args.ticks, solver=env.c.plate_solver,
               calibration_sha256=hashlib.sha256(args.calibration.read_bytes()).hexdigest())
    args.out.write_text(json.dumps(doc, indent=2, allow_nan=False) + '\n')
    print(json.dumps(doc), flush=True)
    if not passed:
        raise SystemExit('Net yaw preflight failed')


if __name__ == '__main__':
    main()
