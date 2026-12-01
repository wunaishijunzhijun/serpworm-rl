#!/usr/bin/env python3
"""Verify a matched checkpoint pair, including source, optimizers and experiment identity."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex

import torch


MILESTONES = (9_830_400, 29_491_200, 49_152_000)
YAW_FIELDS = {'open_yaw_tracking'}


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path: Path) -> str:
    with path.open('rb') as f:
        return sha256(f.read()).hexdigest()


def verify_launcher(run: Path, arm: str) -> dict:
    lines = (run/arm/'commands.log').read_text(encoding='utf-8').splitlines()
    commands = [shlex.split(line)[1:] for line in lines if line.strip()]
    require(commands, f'{arm}: missing command ledger')
    ignored = {'--resume', '--out', '--rollouts'}
    stable = []
    for argv in commands:
        require('--require-plate-solver' in argv and '--diverse-v8' in argv
                and '--forced-regime' not in argv and '--init-from' not in argv, f'{arm}: unmatched launch contract')
        require(('--open-yaw-tracking' in argv) == (arm=='B'), f'{arm}: unexpected reward arm')
        require(argv[argv.index('--plate-solver')+1] == 'fused_cuda', f'{arm}: wrong compiled solver')
        filtered = []
        skip = False
        for x in argv:
            if skip:
                skip = False
            elif x in ignored:
                skip = True
            elif x != '--open-yaw-tracking':
                filtered.append(x)
        stable.append(filtered)
    require(all(x == stable[0] for x in stable), f'{arm}: launch options changed')
    require('--resume' not in commands[0], f'{arm}: initial run unexpectedly resumed')
    require(all('--resume' in argv for argv in commands[1:]), f'{arm}: stage launched without resume')
    argv = stable[0]
    return dict(seed=int(argv[argv.index('--seed')+1]), initial_command=commands[0],
                common=argv, attempt_count=len(commands))


def check_finite(state, arm: str, field: str) -> int:
    checked = 0
    pending = [state]
    while pending:
        obj = pending.pop()
        if isinstance(obj, dict):
            pending.extend(obj.values())
        elif isinstance(obj, (tuple, list)):
            pending.extend(obj)
        elif isinstance(obj, torch.Tensor):
            if obj.is_floating_point() or obj.is_complex():
                require(bool(torch.isfinite(obj).all()), f'{arm}: nonfinite parameter in {field}')
            checked += 1
    require(checked > 0, f'{arm}: no tensors saved in {field}')
    return checked


def read_pair(run: Path, target: int) -> dict:
    common_keys = ('arch', 'wm_config', 'frame_size', 'history_len', 'privileged_size',
                   'est_size', 'action_size', 'include_q_err', 'hardware', 'task', 'dr', 'settle_ticks')
    arms = {}
    states = []
    torch.set_num_threads(1)
    for arm in 'AB':
        launch = verify_launcher(run, arm)
        ckpt = run/arm/'checkpoints'/f'samples_{target}.pt'
        actual = digest(ckpt)
        claimed, name = ckpt.with_suffix('.pt.sha256').read_text(encoding='utf-8').split()
        require(actual == claimed and name == ckpt.name, f'{arm}: checkpoint hash mismatch')
        s = torch.load(ckpt, map_location='cpu', weights_only=False)
        m = s['metrics']
        require(m['samples'] == target == s['samples'] and m['rollout'] == s['rollout']
                and s['stage'] == m['stage'], f'{arm}: checkpoint progress mismatch')
        require(m['plate_solver_actual'] == 'fused_cuda' and s['arch']=='flexwm'
                and s['frame_size']==77 and s['action_size']==17 and s['task']['diverse_v8'],
                f'{arm}: checkpoint physics, controller or course mismatch')
        require(bool(s['reward']['open_yaw_tracking']) == (arm=='B'), f'{arm}: checkpoint reward arm mismatch')
        sizes = {key: check_finite(s[key], arm, key) for key in ('model', 'optimizer', 'wm_optimizer')}
        states.append({k:s[k] for k in common_keys} | {
            'reward_shared':{k:v for k,v in s['reward'].items() if k not in YAW_FIELDS},
            'stage':s['stage'], 'rollout':s['rollout'],
        })
        env_model = Path(s['hardware']['mechanical_urdf'])
        model_hash = digest(env_model)
        require(model_hash == '9b4438b73013b114a323a699216fa3777e4db02a198ca73c96f1b42eeddf9d3b',
                f'{arm}: unexpected CAD hash')
        arms[arm] = {'relative_checkpoint':ckpt.relative_to(run).as_posix(), 'sha256':actual,
                     'model_sha256':model_hash, 'tensors_checked':sizes, 'actual_solver':m['plate_solver_actual'],
                     **launch}
    require(states[0]==states[1] and arms['A']['common']==arms['B']['common'],
            'A/B differ outside the enabled reward change')
    return {'samples':target, 'rollout':states[0]['rollout'], 'stage':states[0]['stage'],
            'training_source_commit': (run/'source_commit.txt').read_text(encoding='utf-8').strip(),
            'arms':arms}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('samples', type=int, choices=MILESTONES)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    result = read_pair(args.run,args.samples)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(f'{args.samples:,}: matching source contract; both checkpoint hashes and optimizer states verified')


if __name__ == '__main__':
    main()
