#!/usr/bin/env python3
"""Fit a six-segment V8 warm start from validated fixed-wave demonstrations."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('teacher', type=Path)
    parser.add_argument('template', type=Path, help='V8 checkpoint specifying hardware and network dimensions')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error('--epochs must be positive')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cfg = torch.load(args.template, map_location='cpu', weights_only=False)
    dims = ('frame_size', 'history_len', 'privileged_size', 'est_size', 'action_size')
    model = ProprioceptiveEstimatorActorCritic(**{key: cfg[key] for key in dims})

    with np.load(args.teacher, allow_pickle=False) as data:
        if (str(data['schema']) != 'six_segment_v8_delta_teacher_v1' or
                cfg['schema'] != 'serpworm_autonomous_v8' or cfg['action_size'] != 17):
            raise ValueError('Expected a six-segment V8 delta-action demonstration and checkpoint')
        for demo_key, config in (
            ('action_mode', cfg['task']['action_mode']),
            ('delta_step_scale', cfg['task']['delta_step_scale']),
            ('yaw_limit_deg', cfg['hardware']['yaw_action_limit_deg']),
            ('tendon_limit_deg', cfg['hardware']['servo_max_deg']),
            ('vx_max_mm_s', cfg['task']['vx_max_mm_s']),
            ('wz_max_rad_s', cfg['task']['wz_max_rad_s']),
        ):
            if data[demo_key].item() != config:
                raise ValueError(f'Demonstration and checkpoint disagree on {demo_key}')
        urdf = Path(cfg['hardware']['mechanical_urdf'])
        if sha256(urdf.read_bytes()).hexdigest() != str(data['urdf_sha256']):
            raise ValueError('Demonstration and checkpoint use different URDFs')
        obs, action, est = (data[key] for key in ('observation', 'action', 'est_target'))
        cycle = data['cycle']
        # A straight command has no gait label. Use one moving teacher per
        # terrain so identical commands do not teach conflicting actions.
        modes, terrains, forward = (data[key] for key in ('mode', 'terrain', 'net_forward_mm'))
        lanes = []
        for terrain in np.unique(terrains):
            stop = np.flatnonzero((terrains == terrain) & (modes == 'neutral'))
            motion = np.flatnonzero((terrains == terrain) & (modes != 'neutral'))
            lanes.extend(stop[:1])
            if len(motion):
                lanes.append(int(motion[forward[motion].argmax()]))
        teacher_modes = modes[lanes].tolist()
        if not any(mode != 'neutral' for mode in teacher_modes):
            raise ValueError('No complete forward teacher trajectory')
        obs, action, est = (value[:, lanes] for value in (obs, action, est))
        if obs.shape[2:] != (model.history_len, model.frame_size) or action.shape[-1] != model.action_size:
            raise ValueError('Unexpected teacher observation or action layout')
        if not all(np.isfinite(value).all() and value.size for value in (obs, action, est)):
            raise ValueError('No finite teacher samples')

    complete = np.flatnonzero(np.bincount(cycle) == np.bincount(cycle).max())
    if len(complete) < 4:
        raise ValueError('Need at least four full cycles for training and held-out validation')
    last = int(complete[-1])
    # Drop ramp cycle zero and leave an entire cycle between train and validation.
    def samples(mask):
        return [torch.from_numpy(value[mask].reshape(-1, *value.shape[2:])) for value in (obs, action, est)]

    x, y, z = samples((cycle > 0) & (cycle < last - 1))
    vx, vy, vz = samples(cycle == last)
    model.obs_norm.update(x[:, -1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    with torch.no_grad():
        initial_error = F.mse_loss(model.action(vx), vy).item()
    best_error, best_state = float('inf'), None
    best_est_error = None
    for _ in range(args.epochs):
        for ids in torch.randperm(len(x)).split(128):
            pred, est_pred = model.action_with_estimate(x[ids])
            loss = F.mse_loss(pred, y[ids]) + 0.1 * F.smooth_l1_loss(est_pred, z[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            pred, est_pred = model.action_with_estimate(vx)
            error = F.mse_loss(pred, vy).item()
            if error < best_error:
                best_error = error
                best_est_error = F.smooth_l1_loss(est_pred, vz).item()
                best_state = {name: value.clone() for name, value in model.state_dict().items()}

    report = dict(initial_validation_mse=initial_error, validation_mse=best_error,
                  validation_estimator_loss=best_est_error, train_samples=len(x),
                  heldout_samples=len(vx), heldout_cycle=last, epochs=args.epochs,
                  teacher_modes=teacher_modes)
    args.out.mkdir(parents=True, exist_ok=False)
    cfg.pop('optimizer', None)
    cfg.update(model=best_state, rollout=0, samples=0, metrics=report, initialization='fixed_wave_behavior_cloning')
    torch.save(cfg, args.out / 'teacher_init.pt')
    (args.out / 'behavior_cloning.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
