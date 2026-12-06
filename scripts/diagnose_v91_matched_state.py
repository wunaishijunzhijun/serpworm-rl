#!/usr/bin/env python3
"""Paired FlexWM action and closed-loop diagnosis using identical native replay prefixes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import eval_six_v91_open_yaw as native

TRACKS = ('hard_70_wz+0.00', 'hard_profile_+1', 'hard_profile_-1')
START = (60, 210, 210)
END = (400, 250, 250)
DENSE_START = (40, 190, 190)


def fingerprint(env):
    """Bitwise compare solver state, environment buffers and controlled RNGs at a branch.

    The fused strip assembly scratch is written before it is used and can contain
    uninitialized padding. CUDA graph handles and immutable configuration objects
    are outside the value hash. The checkpoint environment configs are also checked.
    """
    out = {}

    def visit(key, value):
        if isinstance(value, torch.Generator):
            visit(key + '.rng_state', value.get_state())
        elif isinstance(value, torch.Tensor):
            data = value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy()
            header = repr((tuple(value.shape), value.dtype)).encode()
            out[key] = hashlib.sha256(header + data.tobytes()).hexdigest()
        elif isinstance(value, dict):
            for k, v in value.items():
                visit(f'{key}.{k}', v)
        elif isinstance(value, (list, tuple)):
            for k, v in enumerate(value):
                visit(f'{key}.{k}', v)
        elif isinstance(value, (int, float, str, bool, type(None))):
            out[key] = repr(value)

    for root, obj in (('env', env), ('core', env.c)):
        for k, v in vars(obj).items():
            if k != '_strip_buf':
                visit(f'{root}.{k}', v)
    visit('torch.cpu_rng', torch.get_rng_state())
    visit('torch.cuda_rng', torch.cuda.get_rng_state(env.device))
    return out


def infer(model, history, verbose=False):
    if not verbose:
        return model.action_with_estimate(history)
    moe = model.actor_moe
    captured = {}

    def expert_features(_mod, _args, y):
        captured['pre'] = y

    def actor_result(_mod, _args, y):
        captured['mean'], captured['gate'] = y

    with moe.exp_fc1.register_forward_hook(expert_features), moe.register_forward_hook(actor_result):
        act, est = model.action_with_estimate(history)
    h = F.silu(moe.exp_ln1(captured['pre'].view(len(history), moe.num_experts, moe.expert_dim)))
    expert = torch.bmm(h.transpose(0, 1), moe.w_out.to(h.dtype)).transpose(0, 1) + moe.b_out.to(h.dtype)
    pooled = (captured['gate'][..., None] * expert.float()).sum(1)
    mean = moe.mean_bound * torch.tanh(pooled / moe.mean_bound)
    torch.testing.assert_close(mean, captured['mean'], atol=0, rtol=0)
    torch.testing.assert_close(mean.tanh(), act, atol=0, rtol=0)
    return act, est, expert, captured['gate'], pooled


def infer_truth(model, history, truth):
    original = model._actor_input_from_parts

    def inject(ctx, h, z, est, future, raw_skip):
        est = est.clone()
        for lane in truth:
            est[lane, :3] = truth[lane][:3]
        return original(ctx, h, z, est, future, raw_skip)

    with patch.object(model, '_actor_input_from_parts', inject):
        return model.action_with_estimate(history)


class Replay:
    def __init__(self, donor, mode, paths, models, out, seeds, urdf, floor):
        self.donor = donor
        self.mode = mode
        self.path = paths[donor]
        self.model, self.other = models[donor], models[1-donor]
        self.out = out
        self.step = 0
        self.est_size = self.model.est_size
        self.env = None
        self.seed = seeds
        self.urdf = urdf
        self.floor = floor
        self.hashes = {}
        self.rows = []
        self.execution = []

    def action_with_estimate(self, history):
        k = self.step
        self.step += 1
        active = {self.lanes[j] for j in range(3) if START[j] <= k < END[j] and (self.mode == "native" or min(j, 1) == self.group)}
        dense = [j for j in range(3) if DENSE_START[j] <= k < min(END[j], START[j] + 180)]
        if k in START:
            self.hashes[str(k)] = fingerprint(self.env)
        truth = self.env._build_est_target() if (active or self.mode == 'native' and dense) else None
        before = (self.env.filtered_vel, self.env.yaw_targets)
        if self.mode == 'native' and dense:
            own = infer(self.model, history, True)
            other = infer(self.other, history, True)
            act, est = own[:2]
            ordered = (own, other) if self.donor == 0 else (other, own)
            a, est_value, expert, weight, pooled = [torch.stack(pair) for pair in zip(*ordered)]
            desired = torch.stack([self.env.map_action(item)[1] for item in a])
            for j in dense:
                i = self.lanes[j]
                self.rows.append((j, k, [history[i].clone(), self.env.cmd[i].clone(), truth[i].clone(),
                                         self.env.filtered_vel[i].clone(), a[:,i].clone(), est_value[:,i].clone(),
                                         expert[:,i].clone(), weight[:,i].clone(), pooled[:,i].clone(), desired[:,i].clone()]))
        else:
            act, est = infer(self.model, history)
        if active and self.mode in ('swap', 'yaw', 'tendon', 'truth', 'swap_truth'):
            if self.mode in ('truth', 'swap_truth'):
                alt, alt_est = infer_truth(self.model if self.mode == 'truth' else self.other, history, {i: truth[i] for i in active})
            else:
                alt, alt_est = infer(self.other, history)
            act, est = act.clone(), est.clone()
            ids = sorted(active)
            if self.mode == 'yaw':
                act[ids, 12:] = alt[ids, 12:]
            elif self.mode == 'tendon':
                act[ids, :12] = alt[ids, :12]
            else:
                act[ids] = alt[ids]
                est[ids] = alt_est[ids]
        if active:
            mapped = self.env.map_action(act)[1]
            for j in range(3):
                i = self.lanes[j]
                if i in active:
                    self.execution.append((j, k, [truth[i].clone(), before[0][i].clone(), before[1][i].clone(), mapped[i].clone()]))
        return act, est

    def run(self):
        cls = native.AutonomousPhaseEnv

        def make_env(*args, **kwargs):
            self.env = cls(*args, **kwargs)
            assert self.env.policy_dt == .1 and self.env.history.shape[1:] == (16, 77)
            assert self.env.action_size == 17 and self.env.n_yaw == 5
            suite = tuple(c for c in native.cases() if c.terrain == 0 and (len(c.phases) > 1 or
                    c.phases[0][2] == 0 or (c.phases[0][1] == .10 and 0 < abs(c.phases[0][2]) <= .10)))
            assert len(suite) == self.env.n == 9
            names = [c.name for c in suite]
            self.lanes = [names.index(c) for c in TRACKS]
            self.scales = (max(.05, self.env.task.vx_max_mm_s * .001), .04, max(.10, self.env.task.wz_max_rad_s))
            return self.env

        self.out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(self.seed)
        with patch.object(native, 'AutonomousPhaseEnv', make_env), patch.object(native, 'build_autonomous_model_from_ckpt', lambda *a, **kw: self):
            native.evaluate_open(self.path, self.out, self.urdf, seed=self.seed, device='cuda', solver='fused_cuda',
                                 require_solver=True, long_diagnostic=True, long_dynamic=True, archive_raw=True,
                                 holdout_floor=self.floor)
        trace_aux = dict(lanes=self.lanes, scales=self.scales, tracks=TRACKS, start=START, end=END)
        for name, rows, keys in (
            ('same_input', self.rows, ('history', 'command', 'truth', 'filtered', 'act', 'estimate', 'expert', 'weight', 'pooled', 'desired_rad')),
            ('execution', self.execution, ('truth', 'filtered', 'yaw_target_before_rad', 'desired_rad')),
        ):
            if not rows:
                continue
            trace_aux[name] = len(rows)
            np.savez_compressed(self.out/f'{name}.npz', track_idx=[r[0] for r in rows], tick=[r[1] for r in rows],
                                **{key: torch.stack([r[2][i] for r in rows]).cpu().numpy() for i, key in enumerate(keys)})
        (self.out/'state_fingerprints.json').write_text(json.dumps(self.hashes, indent=2))
        (self.out/'diagnostic_meta.json').write_text(json.dumps(trace_aux, indent=2))
        print(f'Finished seed {self.seed} A{[1000,1200][self.donor]} {self.mode}: {self.out}', flush=True)


def compare_prefix(reference, candidate, group):
    a, b = [json.loads((p/'state_fingerprints.json').read_text()) for p in (reference, candidate)]
    raw = [np.load(p/'open_traces.npz') for p in (reference, candidate)]
    differences = {}
    for j, track in enumerate(TRACKS):
        if min(j, 1) != group:
            continue
        lane = list(raw[0]['track_names']).index(track)
        k = START[j]
        if not raw[0]['valid'][:k,lane].all() or not raw[1]['valid'][:k,lane].all():
            raise RuntimeError(f'Invalid replay prefix {track}')
        for name in ('valid','plate_xyz_m','raw_actions','estimate','angle_rad','applied_actions','motion','cmd_applied'):
            stop = k + int(name == 'plate_xyz_m')
            if not np.array_equal(raw[0][name][:stop,lane], raw[1][name][:stop,lane], equal_nan=True):
                raise RuntimeError(f'Nonidentical prefix: {candidate} {track} {name}')
        # After the first branch the other lanes have diverged. Hash the same lane
        # before its own branch in a replay where only that state's group is edited.
        matches = a[str(k)] == b[str(k)]
        differences[track] = {'full_batch_fingerprint_match': matches,
                              'fingerprint_field_count': len(a[str(k)]),
                              'fingerprint_differences': [key for key in sorted(a[str(k)].keys() | b[str(k)].keys())
                                                          if a[str(k)].get(key) != b[str(k)].get(key)]}
        if not matches:
            raise RuntimeError(f'Nonidentical complete branch state: {candidate} {track} {differences[track]}')
    (candidate/'verification.json').write_text(json.dumps(differences, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a1000', type=Path, required=True)
    p.add_argument('--a1200', type=Path, required=True)
    p.add_argument('--urdf', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=907)
    p.add_argument('--holdout-floor', action='store_true')
    p.add_argument('--modes', nargs='+', choices=('native','swap','yaw','tendon','truth','swap_truth'), default=('native','swap'))
    p.add_argument('--donors', nargs='+', type=int, choices=(0,1), default=(0,1))
    p.add_argument('--groups', nargs='+', type=int, choices=(0,1), default=(0,1),
                   help='0: straight; 1: both recenter tracks')
    args = p.parse_args()
    paths = (args.a1000, args.a1200)
    ckpts = [torch.load(path, map_location='cpu', weights_only=False) for path in paths]
    for key in ('hardware','task','arch','action_size','frame_size','settle_ticks'):
        if ckpts[0][key] != ckpts[1][key]:
            raise ValueError(f'Unequal checkpoint environment configuration: {key}')
    models = tuple(native.build_autonomous_model_from_ckpt(c, device='cuda').eval() for c in ckpts)
    del ckpts
    for mode in args.modes:
        for donor in args.donors:
            target = args.out/f'A{[1000,1200][donor]}-{mode}'
            if mode == 'native':
                Replay(donor, mode, paths, models, target, args.seed, args.urdf, args.holdout_floor).run()
                continue
            for group in args.groups:
                instance = Replay(donor, mode, paths, models, target/f'group{group}', args.seed, args.urdf, args.holdout_floor)
                instance.group = group
                instance.run()
                compare_prefix(args.out/f'A{[1000,1200][donor]}-native', instance.out, group)


if __name__ == '__main__':
    main()
