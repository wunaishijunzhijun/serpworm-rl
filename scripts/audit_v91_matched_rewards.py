#!/usr/bin/env python3
"""Replay archived A1000-source branches; record exact inputs of the A reward."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_six_v91_open_yaw as native
from serpworm.envs import autonomous_env as env_module
from serpworm.envs.rewards import AutonomousRewardConfig

BRANCHES = {'native': 'A1000-native', 'swap': 'A1000-swap/group0',
            'yaw': 'A1000-yaw/group0', 'tendon': 'A1000-tendon/group0'}
TRACK = 'hard_70_wz+0.00'


def capture(checkpoint, urdf, reference, output):
    path = reference/'open_traces.npz'
    archive = np.load(path)
    lane = list(archive['track_names']).index(TRACK)
    assert archive['valid'][:,lane].all() and len(archive['valid']) == 400
    torch.manual_seed(907)
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = AutonomousRewardConfig(**ckpt['reward'])
    assert not cfg.open_yaw_tracking
    steps = len(archive['valid'])

    class Frozen:
        est_size = ckpt['est_size']
        index = 0
        actions, estimates = (
            torch.as_tensor(np.nan_to_num(archive[key]), device='cuda', dtype=torch.float32)
            for key in ('raw_actions', 'estimate')
        )

        def action_with_estimate(self, history):
            k = self.index
            self.index += 1
            return self.actions[k], self.estimates[k]

    source_reward = env_module.autonomous_phase_reward
    signature = inspect.signature(source_reward)
    telemetry = {}

    def record(key, value):
        telemetry.setdefault(key, []).append(value.detach()[lane].clone())

    def capture_reward(*args, **kwargs):
        result, terms = source_reward(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        assert asdict(bound.arguments['config']) == asdict(cfg)
        assert bound.arguments['open_yaw'] is None
        for k, v in bound.arguments.items():
            if isinstance(v, torch.Tensor):
                record(k, v)
        record('reward_formula', result)
        for k, v in terms.items():
            record(k, v)
        return result, terms

    class CaptureEnv(native.AutonomousPhaseEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, reward_config=cfg, **kwargs)
            assert self.straight_reference_pos is None

        def step(self, action):
            values = super().step(action)
            record('reward_env', values[3])
            record('terminated', values[4])
            record('truncated', values[5])
            return values

    frozen = Frozen()
    with patch.object(native, 'AutonomousPhaseEnv', CaptureEnv), \
         patch.object(native, 'build_autonomous_model_from_ckpt', lambda *args, **kwargs: frozen), \
         patch.object(env_module, 'autonomous_phase_reward', capture_reward):
        result = native.evaluate_open(checkpoint, output, urdf, seed=907, device='cuda', solver='fused_cuda',
                                      require_solver=True, long_diagnostic=True, long_dynamic=True, archive_raw=True)
    assert frozen.index == steps and all(len(val) == steps for val in telemetry.values())
    data = {k: torch.stack(v).cpu().numpy() for k,v in telemetry.items()}
    assert not data['terminated'].any() and not data['truncated'].any()
    assert not data['free_heading'].any()
    np.testing.assert_array_equal(data['reward_formula'].astype(np.float32), data['reward_env'])
    rerun = np.load(output/'open_traces.npz')
    np.testing.assert_array_equal(rerun['track_names'], archive['track_names'])
    verified = {}
    for key in ('valid','plate_xyz_m','cmd_applied','motion','angle_rad','applied_actions','estimate','raw_actions'):
        np.testing.assert_array_equal(rerun[key][:,lane], archive[key][:,lane], err_msg=key)
        verified[key] = True
    np.savez_compressed(output/'reward_inputs.npz', **data)
    (output/'reward_config.json').write_text(json.dumps(dict(config=asdict(cfg), dt=result['policy_dt_s'],
        min_clearance_m=ckpt['hardware']['wheel_clearance_min_m'], soft_clearance_m=ckpt['hardware']['wheel_clearance_soft_m'],
        verified_reference=str(path), reference_equality=verified), indent=2))
    print(f'Verified {output.name}, {steps} identical steps and complete rewards',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--urdf', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--branches', nargs='+', choices=BRANCHES, default=list(BRANCHES))
    args = p.parse_args()
    for branch in args.branches:
        capture(args.checkpoint, args.urdf, args.reference/BRANCHES[branch], args.out/branch)


if __name__ == '__main__':
    main()
