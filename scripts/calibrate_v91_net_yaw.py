#!/usr/bin/env python3
"""Freeze net-yaw settings from archived same-state interventions before training."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from serpworm.envs.rewards import AutonomousRewardConfig, autonomous_phase_reward

DT = .1
WINDOW_S = 6.
STEPS = round(WINDOW_S / DT)
FORK = 60


def rolling(series):
    return np.convolve(series, np.ones(STEPS) / STEPS, mode='valid')


def archived_scores(folder, scale):
    meta_path = folder / 'reward_config.json'
    input_path = folder / 'reward_inputs.npz'
    motion_path = folder / 'open_traces.npz'
    meta = json.loads(meta_path.read_text())
    cfg = AutonomousRewardConfig(**meta['config'])
    archive = np.load(input_path, allow_pickle=False)
    replay = np.load(motion_path, allow_pickle=False)
    lane = replay['track_names'].tolist().index('hard_70_wz+0.00')
    assert meta['dt'] == DT and replay['valid'][:, lane].all()
    raw = replay['motion'][:, lane, 2]
    np.testing.assert_array_equal(archive['command'], replay['cmd_applied'][:, lane])
    assert (archive['command'][:, 1:] == 0).all()
    new_error = np.zeros_like(raw)
    first = FORK + STEPS - 1
    new_error[first:] = rolling(raw[FORK:])
    active = torch.arange(len(raw)) >= first
    keys = ('velocity', 'command', 'wall_force_max', 'wall_force_mean', 'action_rate_sq', 'action_acc_sq',
            'slip', 'work_rate', 'clearance', 'yaw_activity', 'tendon_activity', 'failed', 'long_velocity',
            'upright_err', 'contact_frac', 'stop_force_max', 'edge_sat_sq', 'long_mean_yaw_sq', 'free_heading',
            'yaw_angle_sq', 'stop_tendon_sq')
    kwargs = {key: torch.from_numpy(archive[key]) for key in keys}
    kwargs.update(policy_dt=DT, clearance_min_m=meta['min_clearance_m'], clearance_soft_m=meta['soft_clearance_m'])
    old, _ = autonomous_phase_reward(**kwargs, config=cfg)
    np.testing.assert_allclose(old.numpy(), archive['reward_env'], rtol=0, atol=1e-6)
    changed, _ = autonomous_phase_reward(**kwargs, config=replace(cfg, net_yaw_scale_rad_s=scale),
                                         net_yaw=(active, torch.from_numpy(new_error)))
    torch.testing.assert_close(changed[~active], old[~active], atol=0, rtol=0)
    return old.numpy(), changed.numpy(), cfg


def fixed_wave_loss(raw, filtered, cfg, scale):
    def loss(e):
        return cfg.wz_track_weight * (1. - .7 * np.exp(-e**2) - .3 * np.exp(-(.45*e)**2)) + \
            cfg.wz_quad_weight * np.minimum((cfg.wz_sigma_min_rad_s*e/.14)**2, 2.5)
    return float(loss(filtered[STEPS-1:] / cfg.wz_sigma_min_rad_s).mean()), float(loss(rolling(raw) / scale).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.results
    source = root / 'seed7/A1200-direction-ab/learning-yaw-neighborhood'
    wave_path = root / 'steered-wave-1e7041e/wave_envelope.npz'
    with np.load(wave_path, allow_pickle=False) as wave:
        raw = wave['body_vel'][:, 28, 2].astype(float)
    alpha = 1. - np.exp(-DT / 1.2)
    filtered = np.empty_like(raw)
    previous = 0.
    for idx, rate in enumerate(raw):
        previous += alpha * (rate - previous)
        filtered[idx] = previous
    rows = []
    arms = ('factor-0.50', 'factor+0.00', 'factor+0.50')
    for scale in (.070, .055, .050, .045, .040, .035, .028):
        scores = [archived_scores(source / arm, scale) for arm in arms]
        old_gain = float((scores[0][0] - scores[1][0])[FORK:].sum())
        changed_gain = float((scores[0][1] - scores[1][1])[FORK:].sum())
        corrected, native, worsened = (row[1] for row in scores)
        sliding = [rolling((corrected-native)[120:]), rolling((native-worsened)[120:])]
        lo_order = min(float(array.min()) for array in sliding)
        old_wave, new_wave = fixed_wave_loss(raw[60:], filtered[60:], scores[0][2], scale)
        passed = old_gain > 0 and changed_gain >= 2 * old_gain and lo_order > 0 and new_wave < old_wave
        rows.append(dict(scale_rad_s=scale, old_gain=old_gain, new_gain=changed_gain,
                         lowest_6s_order_margin_per_step=lo_order, fixed_wave_old_yaw_loss_per_s=old_wave,
                         fixed_wave_new_yaw_loss_per_s=new_wave, passed=passed))
    selected = next(row for row in rows if row['passed'])
    # Independent previously archived low-friction and nominal speed-step traces.
    check_dir = root / 'seed7/verified-milestones/A600-timing-dec03'
    checks = {}
    inputs = [wave_path, *(source / arm / f for arm in arms for f in ('reward_inputs.npz', 'reward_config.json', 'open_traces.npz'))]
    for seed in (907, 1707, 2707):
        p = check_dir / f'speed-{seed}' / 'open_traces.npz'
        inputs.append(p)
        with np.load(p, allow_pickle=False) as trace:
            valid = trace['valid'][:, 0]
            cmd = trace['cmd_applied'][valid, 0]
            assert (cmd[:, 1:] == 0).all() and len(np.unique(cmd[:, 0])) == 2
            hold = rolling(trace['motion'][valid, 0, 2])
            speed_edges = np.flatnonzero(np.diff(cmd[:, 0])) + 1
            checks[str(seed)] = dict(median_abs_window_rad_s=float(np.median(np.abs(hold))),
                                     max_abs_window_rad_s=float(np.abs(hold).max()),
                                     windows_crossing_speed_changes=sum(min(int(idx), STEPS-1, len(cmd)-int(idx)) for idx in speed_edges),
                                     valid_physics_steps=int(valid.sum()))
    result = dict(window_s=WINDOW_S, selected=selected, candidates=rows, archived_speed_step_checks=checks,
                  inputs_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(selected, allow_nan=False))


if __name__ == '__main__':
    main()
