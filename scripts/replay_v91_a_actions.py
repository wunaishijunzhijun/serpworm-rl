#!/usr/bin/env python3
"""Replay archived six-segment V9.1 A targets and score isolated bias interventions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from replay_v8_r0558_actions import capture_reward_terms
from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.rl.eval_autonomous import _first_metre, _world_trajectory


TRACKS = ('hard_130_wz+0.00', 'hard_100_wz+0.00')
FRACTIONS = (0.10, 0.25, 0.50)


def read_input(path, tracks=TRACKS):
    with np.load(path) as source:
        trace = {key: source[key] for key in ('track_names', 'plate_xyz_m', 'valid', 'cmd_applied',
                                               'applied_actions', 'angle_rad', 'time_s')}
        if 'raw_actions' in source:
            trace['raw_actions'] = source['raw_actions']
    names = trace['track_names'].tolist()
    indices = [names.index(track) for track in tracks]
    assert trace['valid'].all(), 'The original batch must have a complete target sequence'
    assert np.allclose(trace['cmd_applied'], trace['cmd_applied'][0], rtol=0, atol=0)
    assert np.isfinite(trace['applied_actions']).all()
    return trace, indices


def targets_for_interventions(base, time_s):
    """Subtract a fraction of the steady signed target bias while retaining all oscillations."""
    steady = time_s > 6.0 + 1e-8
    ramp = np.clip((time_s-time_s[0]) / 2.0, 0.0, 1.0)[:, None]
    bias_yaw = base[steady, 12:].mean(axis=0)
    pulls = base[:, :12].reshape(-1, 6, 2)
    average = pulls.mean(axis=-1)
    difference = (pulls[:, :, 0] - pulls[:, :, 1])/2
    bias_difference = difference[steady].mean(axis=0)
    bound = np.minimum(average, 1.0-average)
    motions = {'original': base}
    limited = {'original': 0.0}
    for fraction in FRACTIONS:
        name = f'yaw_{fraction:.2f}'
        yaw = base[:, 12:] - fraction*ramp*bias_yaw
        target = base.copy()
        target[:, 12:] = np.clip(yaw, -1.0, 1.0)
        motions[name] = target
        limited[name] = float((np.abs(target[:, 12:]-yaw)>1e-12).mean())

        name = f'pull_{fraction:.2f}'
        delta = difference - fraction*ramp*bias_difference
        d = np.clip(delta, -bound, bound)
        target = base.copy()
        target[:, :12] = np.stack((average+d, average-d), axis=-1).reshape(-1, 12)
        motions[name] = target
        limited[name] = float((np.abs(delta-d)>1e-12).mean())
    return motions, limited, bias_yaw, bias_difference


def metrics(pose, body, time_s):
    fwd, lat, heading = _world_trajectory(pose)
    axis = pose[:, 1::2, :2] - pose[:, ::2, :2]
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True).clip(1e-12)
    mean_axis = axis.mean(axis=1)
    mean_heading = np.unwrap(np.arctan2(mean_axis[:, 1], mean_axis[:, 0]))
    seconds = float(time_s[-1]) if len(time_s) else 0.0
    steady = time_s > 6.0 + 1e-8
    distance = float(body[:, 0].sum() * (seconds/len(body))) if len(body) else 0.0
    at_metres = {f'first_{length}m_max_drift_mm': _first_metre(fwd/length, lat, heading)['max_abs_drift_first_1m_mm']
                 for length in (1, 2)}
    return dict(valid_seconds=seconds, heading_deg=float(heading[-1]),
                mean_axis_heading_deg=float(np.degrees(mean_heading[-1] - mean_heading[0])),
                steady_mean_axis_yaw_rad_s=float((mean_heading[-1]-mean_heading[steady.argmax()]) /
                                                (seconds-6.0)) if steady.any() else None,
                start_projected_m=float(fwd[-1]/1000), body_forward_m=distance,
                mean_body_forward_mm_s=float(1000*body[:, 0].mean()) if len(body) else None,
                steady_body_forward_mm_s=float(1000*body[steady, 0].mean()) if steady.any() else None,
                mean_axis_yaw_deg_per_meter=float(np.degrees(mean_heading[-1]-mean_heading[0])/distance)
                if distance >= 1.0 else None,
                max_lateral_m=float(np.abs(lat).max()/1000), **at_metres)


def replay_fit(pose, archived, applied, target, angles, expected_angles, full):
    error = np.linalg.norm(pose - archived, axis=-1)
    forward, _, yaw = _world_trajectory(pose)
    forward_ref, _, yaw_ref = _world_trajectory(archived)
    result = dict(full_duration=bool(full), initial_plate_error_m=float(error[0].max()),
                  max_plate_error_m=float(error.max()),
                  max_target_error=float(np.abs(applied-target).max()),
                  max_reached_angle_error_deg=float(np.degrees(np.abs(angles-expected_angles).max())),
                  net_yaw_difference_deg=float(yaw[-1]-yaw_ref[-1]),
                  projected_forward_difference_m=float((forward[-1]-forward_ref[-1])/1000))
    result['reproduced'] = bool(full and result['initial_plate_error_m'] <= 3e-7
                                and result['max_plate_error_m'] <= .01 and result['max_target_error'] <= 1e-7
                                and abs(result['net_yaw_difference_deg']) <= 2.
                                and abs(result['projected_forward_difference_m']) <= .02*abs(forward_ref[-1]/1000))
    return result


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    assert checkpoint['arch'] == 'flexwm' and checkpoint['action_size'] == 17
    assert not checkpoint['reward']['open_yaw_tracking']
    profile = json.loads(args.config.read_text(encoding='utf-8'))
    gamma = float(profile['train']['gamma'])
    source, indices = read_input(args.reference, args.tracks)
    time_s = source['time_s']
    originals = source['applied_actions']
    count = originals.shape[1]
    if args.intervene and 'raw_actions' not in source:
        raise ValueError('Capture the original raw actions before the causal replay')
    manifest = [(track, 'original') for track in source['track_names'].tolist()]
    specs = [(lane, 0.0) for lane in range(count)]
    settings = {}
    tracks = [originals]
    for lane in indices:
        track = manifest[lane][0]
        family, exact_limit, yaw, pull = targets_for_interventions(originals[:, lane], time_s)
        settings[track] = dict(steady_yaw_bias_normalized=yaw.tolist(),
                               steady_half_left_right_difference_normalized=pull.tolist())
        if args.intervene:
            for name, target in family.items():
                if name != 'original':
                    manifest.append((track, name))
                    specs.append((lane, exact_limit[name]))
                    tracks.append(target[:, None, :])
    requested = np.concatenate(tracks, axis=1)
    source_lanes = [lane for lane, _ in specs]

    hw = HardwareConfig(**dict(checkpoint['hardware'], mechanical_urdf=str(args.urdf)))
    task = AutonomousTaskConfig(**dict(checkpoint['task'], episode_seconds=float(time_s[-1]+5.0), command_switch_s=1e6))
    reward_config = capture_reward_terms()(**checkpoint['reward'])
    assert task.action_mode == 'delta' and hw.servo_neutral_rad == hw.servo_min_rad
    assert not (task.straight_cross_track_weight or task.straight_heading_weight)
    n = len(manifest)
    env = AutonomousPhaseEnv(n=n, hardware=hw, task=task, dr=DomainRandConfig(enabled=False), device='cuda',
                             plate_solver='fused_cuda', noise=False, lock_commands=True, forced_regime=0,
                             seed=args.seed, settle_ticks=int(checkpoint['settle_ticks']), reward_config=reward_config)
    assert env.c.plate_solver == 'fused_cuda'
    dt = env.policy_dt
    np.testing.assert_allclose(time_s, np.arange(1, len(time_s)+1)*dt, rtol=0, atol=1e-9)
    env.c.align_pose_to_ground(torch.zeros(n, device=env.device, dtype=torch.bool))
    commands = env.cmd.new_tensor(source['cmd_applied'][0, source_lanes])
    env.cmd.copy_(commands)
    _, _, _, _, sensors = env._read_sensors(torch.ones(n, device=env.device, dtype=torch.bool))
    env.history.copy_(env._build_frame(sensors)[:, None, :])
    pose = env.c.x.new_empty((len(time_s)+1, n, 12, 3))
    pose[0].copy_(env.c.x[:, :12, :3])
    np.testing.assert_allclose(pose[0].cpu().numpy(), source['plate_xyz_m'][0, source_lanes], atol=3e-7, rtol=0)
    aim = env.cmd.new_tensor(requested)
    raw_actions = env.cmd.new_tensor(source['raw_actions']) if 'raw_actions' in source else None
    applied = torch.empty_like(aim)
    physical = torch.empty_like(aim)
    actuator_targets = torch.empty_like(aim)
    body = env.cmd.new_empty((len(time_s), n, 3))
    score = env.cmd.new_empty((len(time_s), n))
    valid = torch.zeros_like(score, dtype=torch.bool)
    alive = torch.ones_like(valid[0])
    failures = [None]*n
    parts = []
    for step, target in enumerate(aim):
        delta = (target-env.prev_action) / task.delta_step_scale
        if raw_actions is not None:
            delta[:count] = raw_actions[step]
        _, _, _, reward, terminated, truncated, _, _, info = env.step(delta)
        failed = alive & (terminated | truncated)
        for lane in failed.nonzero().flatten().tolist():
            reasons = [name for name, hit in info['guard_reasons'].items() if bool(hit[lane])]
            if bool(truncated[lane]):
                reasons.append('unexpected_time_limit')
            failures[lane] = {'time_s': float(time_s[step]), 'reasons': reasons}
        alive &= ~(terminated | truncated)
        valid[step] = alive
        score[step] = reward
        parts.append(torch.stack(tuple(env.last_reward_terms.values()), dim=-1))
        applied[step] = env.prev_action
        actuator_targets[step] = torch.cat((env.servo_targets, env.yaw_targets), dim=-1)
        physical[step] = torch.cat((env.c.servo, env._geometry()[3]), dim=-1)
        body[step] = info['body_vel']
        pose[step+1] = torch.where(alive[:, None, None], info['plate_xyz_m'], pose[step])
        torch.testing.assert_close(info['cmd_applied'], commands, rtol=0, atol=0)
        if (step+1) % 100 == 0:
            print(f'{step+1}/{len(time_s)} steps; {int(alive.sum())}/{n} intact', flush=True)

    pose, body, applied, physical, actuator_targets, score, components, valid = (
        value.cpu().numpy() for value in (pose, body, applied, physical, actuator_targets, score, torch.stack(parts), valid))
    names = list(env.last_reward_terms)
    np.testing.assert_allclose(components.sum(axis=-1)[valid], score[valid], rtol=0, atol=1e-7)
    discounts = gamma**np.arange(len(time_s))
    rows = []
    for j, (track, name) in enumerate(manifest):
        lane, clipped = specs[j]
        end = int(valid[:, j].sum())
        row = dict(track=track, variant=name, failure=failures[j], **metrics(pose[:end+1, j], body[:end, j], time_s[:end]))
        end_score = end + (failures[j] is not None)
        row.update(score=float(score[:end_score, j].sum()), discounted_score=float(discounts[:end_score]@score[:end_score, j]),
                   terminal_reward=float(score[end, j]) if end_score > end else None,
                   components=dict(zip(names, components[:end, j].sum(axis=0).tolist())),
                   discounted_components=dict(zip(names, (discounts[:end]@components[:end, j]).tolist())),
                   fraction_limited_in_construction=clipped,
                   max_delta_target_error=float(np.abs(applied[:end, j]-requested[:end, j]).max()) if end else None)
        if name == 'original' and end:
            row['reference_fit'] = replay_fit(pose[:end+1, j], source['plate_xyz_m'][:end+1, lane],
                                              applied[:end, j], originals[:end, lane], physical[:end, j],
                                              source['angle_rad'][:end, lane], end == len(time_s))
        rows.append(row)

    reproduced = all(rows[lane].get('reference_fit', {}).get('reproduced') for lane in indices)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out/'traces.npz', tracks=[k[0] for k in manifest], variants=[k[1] for k in manifest],
                        time_s=time_s, pose=pose, body_velocity=body, aim_normalized=requested,
                        applied_normalized=applied, actuator_target_rad=actuator_targets, reached_angle_rad=physical,
                        reward=score, components=components, component_names=names, valid=valid)
    report = dict(reproduced=reproduced, raw_original_actions=raw_actions is not None,
                  seed=args.seed, solver=env.c.plate_solver, gamma=gamma,
                  rollout=checkpoint['rollout'], samples=checkpoint['samples'], intervention_settings=settings,
                  full_component_max_error=float(np.abs(components.sum(axis=-1)-score)[valid].max()),
                  reference=str(args.reference), reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                  checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  source=str(args.source), rows=rows)
    (args.out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    if not reproduced:
        raise SystemExit('Archived controls failed replay acceptance: intervention results are unverified')
    print(f'Reproduced {len(indices)} archived tracks; saved {len(rows)} replay lanes to {args.out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'reference', 'config', 'urdf', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--source', default='96c8c958a97c1df5cc8755ea730974c4a2038334')
    parser.add_argument('--seed', type=int, default=907)
    parser.add_argument('--tracks', nargs='+', default=TRACKS,
                        help='Archived tracks to reproduce and optionally intervene on')
    parser.add_argument('--intervene', action='store_true')
    run(parser.parse_args())
