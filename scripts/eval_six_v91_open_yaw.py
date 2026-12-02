#!/usr/bin/env python3
"""Independent six-segment V9.1 A/B replay with applied-command telemetry."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.rl.eval_autonomous import _first_metre, _tracks, _world_trajectory, evaluate_autonomous_v6
from serpworm.rl.world_model import build_autonomous_model_from_ckpt


STANDARD_PIPES = (
    'straight_tight_218', 'straight_wide_296', 'bend90_long_L', 'bend90_long_R',
    'scurve_long_L', 'scurve_long_R', 'right_angle_L_duct', 'right_angle_L_duct_R',
    'uturn_180_L', 'uturn_180_R', 'taper_308_to_220', 'double_L_Z_duct', 'double_L_Z_duct_R',
    'triple_wave_long', 'triple_wave_long_R',
)
OFFSET_PIPES = ('straight_tight_218', 'right_angle_L_duct', 'right_angle_L_duct_R', 'double_L_Z_duct', 'double_L_Z_duct_R')
CAD_SHA256 = '9b4438b73013b114a323a699216fa3777e4db02a198ca73c96f1b42eeddf9d3b'
# start time in seconds, forward m/s, yaw rad/s, stop flag
Phase = tuple[float, float, float, float]


@dataclass(frozen=True)
class Case:
    name: str
    phases: tuple[Phase, ...]
    terrain: int = 0
    ground: tuple[float, ...] | None = None
    pressure: bool = False


def cases(*, smoke: bool = False) -> tuple[Case, ...]:
    hard = tuple(
        Case(f'hard_{vx}_wz{wz:+.2f}', ((0.0, vx * 1e-3, wz, 0.0),), pressure=vx == 130 and abs(wz) == 0.20)
        for vx in (70, 100, 130) for wz in (0.0, -0.02, 0.02, -0.10, 0.10, -0.20, 0.20)
    )
    natural = tuple(
        Case(f'{p.name}_wz{wz:+.2f}', ((0.0, 0.10, wz, 0.0),), p.terrain, p.ground)
        for p in _tracks(True, False) if p.ground is not None for wz in (0.0, -0.10, 0.10)
    )
    profiles = tuple(
        Case(f'hard_profile_{sign:+d}', ((0., .07, 0., 0.), (4., .13, 0., 0.), (9., .10, sign*.20, 0.),
                                       (15., .10, -sign*.20, 0.), (21., .10, 0., 0.), (25., 0., 0., 1.)))
        for sign in (1, -1)
    )
    if smoke:
        return (hard[7], Case('smoke_stop', ((0., .10, .02, 0.), (.6, 0., 0., 1.))))
    return hard + natural + profiles


def _rolling_mean(values: np.ndarray, width: int) -> np.ndarray:
    if len(values) < width:
        return np.empty(0)
    return np.convolve(values, np.ones(width) / width, mode='valid')


def _first_confirmed_entry(ok: np.ndarray, window_steps: int, dwell_steps: int) -> int | None:
    """Samples to the first qualifying entry; require subsequent continuous dwell."""
    if len(ok) < dwell_steps:
        return None
    hits = np.flatnonzero(np.convolve(ok.astype(np.int32), np.ones(dwell_steps, dtype=np.int32),
                                     mode='valid') == dwell_steps)
    return int(hits[0]) + window_steps if len(hits) else None


def _sample_metrics(sample: np.ndarray, command: np.ndarray) -> dict:
    if not len(sample):
        return {}
    err = sample[:, :3] - np.column_stack((command[:, 0], np.zeros(len(command)), command[:, 1]))
    return {
        'mean_vx_mm_s': float(1000 * sample[:, 0].mean()),
        'vx_mae_mm_s': float(1000 * np.abs(err[:, 0]).mean()),
        'vx_overshoot_mm_s': float(1000 * np.maximum(err[:, 0], 0).mean()),
        'mean_wz_rad_s': float(sample[:, 2].mean()),
        'wz_bias_rad_s': float(err[:, 2].mean()),
        'wz_mae_rad_s': float(np.abs(err[:, 2]).mean()),
        'mean_abs_vy_mm_s': float(1000 * np.abs(sample[:, 1]).mean()),
        'mean_power_w': float(sample[:, 3].mean()),
        'mean_slip_mm_s': float(1000 * sample[:, 4].mean()),
        'peak_wall_n': float(sample[:, 5].max()),
        'energy_per_forward_m_j': float(sample[:, 3].mean() / sample[:, 0].mean()) if sample[:, 0].mean() > 0.001 else None,
    }


def _dynamic_metrics(case: Case, motion: np.ndarray, cmds: np.ndarray, xy: np.ndarray, dt: float) -> list[dict]:
    out = []
    w = max(1, round(0.5 / dt))
    dwell = w + 1  # timestamps of the first and last qualifying windows span 0.5 s
    for j, (t0, vx, wz, stop) in enumerate(case.phases):
        i0 = round(t0 / dt)
        i1 = round(case.phases[j+1][0] / dt) if j+1 < len(case.phases) else len(motion)
        sample, command = motion[i0:i1], cmds[i0:i1]
        positions = xy[i0:i0 + len(sample) + 1]
        tail_steps = min(round(2 / dt), len(sample))
        row = {
            'start_s': t0, 'valid_steps': len(sample), 'command_vx_mm_s': vx * 1000, 'command_wz_rad_s': wz,
            'stop': bool(stop), **(_sample_metrics(sample[-tail_steps:], command[-tail_steps:]) if tail_steps else {}),
            'wz_response_s': None, 'vx_response_s': None, 'joint_response_s': None,
            'extra_signed_turn_deg': None, 'stop_path_mm': None,
        }
        if len(sample):
            actual_wz = _rolling_mean(sample[:, 2], w)
            actual_vx = _rolling_mean(sample[:, 0], w)
            if stop:
                vx_ok = _rolling_mean(np.abs(sample[:, 0]), w) <= 0.003
                wz_ok = _rolling_mean(np.abs(sample[:, 2]), w) <= 0.020
                row['stop_path_mm'] = float(1000 * np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
            else:
                vx_ok = np.abs(actual_vx - vx) <= max(0.005, 0.15 * abs(vx))
                wz_ok = np.abs(actual_wz - wz) <= max(0.010, 0.15 * abs(wz))
            for name, ok in (('vx_response_s', vx_ok), ('wz_response_s', wz_ok), ('joint_response_s', vx_ok & wz_ok)):
                steps = _first_confirmed_entry(ok, w, dwell)
                row[name] = float(steps * dt) if steps is not None else None
            if len(actual_wz):
                row['yaw_overshoot_rad_s'] = float(max(0, ((actual_wz - wz) * np.sign(wz)).max())) if wz else float(np.abs(actual_wz).max())
            steps = _first_confirmed_entry(wz_ok, w, dwell)
            thru = steps if steps is not None else len(sample)
            row['extra_signed_turn_deg'] = float(np.degrees((sample[:thru, 2] - command[:thru, 1]).sum()*dt))
            row['extra_absolute_turn_deg'] = float(np.degrees(np.abs(sample[:thru, 2] - command[:thru, 1]).sum()*dt))
        out.append(row)
    return out


def evaluate_open(path: Path, out: Path, urdf: Path, *, seed: int, device: str, solver: str,
                  require_solver: bool, smoke: bool = False, long_diagnostic: bool = False,
                  long_dynamic: bool = False, archive_raw: bool = False, holdout_floor: bool = False,
                  oracle_yaw_pair: bool = False, oracle_yaw_all: bool = False, speed_step: bool = False) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt['arch'] != 'flexwm' or ckpt['action_size'] != 17 or ckpt['frame_size'] != 77:
        raise ValueError('Expected the six-segment FlexWM experiment checkpoint')
    hw = HardwareConfig(**ckpt['hardware'])
    hw.mechanical_urdf = str(urdf)
    suite = cases(smoke=smoke)
    if speed_step:
        if smoke or not long_diagnostic or oracle_yaw_pair or oracle_yaw_all:
            raise ValueError('Speed-step diagnostics require a full long replay without oracle intervention')
        suite = (
            Case('hard_100_130_100', ((0., .100, 0., 0.), (8., .130, 0., 0.), (28., .100, 0., 0.))),
            Case('hard_130_direct', ((0., .130, 0., 0.),)),
        )
    elif long_diagnostic:
        if smoke:
            raise ValueError('Smoke and long-trajectory diagnostic are separate modes')
        suite = tuple(c for c in suite if c.terrain == 0 and
                      ((len(c.phases)>1 and long_dynamic) or (len(c.phases)==1 and
                       (c.phases[0][2]==0 or (c.phases[0][1]==.10 and 0 < abs(c.phases[0][2]) <= .10)))))
    nominal_cases = len(suite)
    oracle = oracle_yaw_pair or oracle_yaw_all
    if oracle and (not long_diagnostic or holdout_floor or ckpt['reward']['open_yaw_tracking']):
        raise ValueError('The yaw-feature diagnostic requires the nominal long A suite')
    if oracle_yaw_pair:
        suite = suite + tuple(replace(c, name=f'oracle_{c.name}') for c in suite)
    seconds = 1.2 if smoke else 40.0 if long_diagnostic else 30.0
    steady_seconds = seconds if long_diagnostic else 20.0
    td = dict(ckpt['task'], episode_seconds=seconds + 5.0, command_switch_s=1e6)
    task = AutonomousTaskConfig(**td)
    n = len(suite)
    env = AutonomousPhaseEnv(n=n, hardware=hw, task=task, dr=DomainRandConfig(enabled=False),
                             device=device, plate_solver=solver, noise=False, lock_commands=True,
                             forced_regime=0, seed=seed, settle_ticks=8 if smoke else int(ckpt['settle_ticks']))
    if require_solver and env.c.plate_solver != solver:
        raise RuntimeError(f'Required solver {solver}, got {env.c.plate_solver}')
    model = build_autonomous_model_from_ckpt(ckpt, device=device)
    activate_oracle = False
    if oracle:
        original_input = model._actor_input_from_parts
        yaw_fed = env.cmd.new_empty((n,))
        replace_lanes = slice(nominal_cases if oracle_yaw_pair else 0, None)

        def yaw_feature_input(ctx_enc, h, latent, est_pred, f_wm, raw_skip):
            if activate_oracle:
                est_pred = est_pred.clone()
                est_pred[replace_lanes, 2] = env._build_est_target()[replace_lanes, 2]
            yaw_fed.copy_(est_pred[:, 2])
            return original_input(ctx_enc, h, latent, est_pred, f_wm, raw_skip)

        model._actor_input_from_parts = yaw_feature_input
    terrain = torch.tensor([c.terrain for c in suite], device=device)
    env._apply_terrain_ids(terrain != 0, terrain)
    for lane, c in enumerate(suite):
        if c.ground is not None:
            env.c.ground_geom[lane] = env.c.x.new_tensor(c.ground)
    floor_settings = None
    if holdout_floor:
        # Draw by case name so the same case receives the same floor in long and formal suites.
        hard = terrain == 0
        seeds = [int.from_bytes(hashlib.sha256(f'{seed}:{"speed_step_pair" if speed_step else c.name}'.encode()).digest()[:8], 'little')
                 for c in suite]
        multipliers = env.c.x.new_tensor([np.random.default_rng(s).uniform(.90, 1.10) for s in seeds])
        env.dr_mu_scale.copy_(torch.where(hard, multipliers, env.dr_mu_scale))
        env._apply_terrain_ids(hard, terrain)
        actual_mu = (env.base_wheel_mu*env.dr_mu_scale).clamp(.35, 1.25).cpu().tolist()
        floor_settings = {c.name: float(mu) for c, mu in zip(suite, actual_mu) if c.terrain == 0}
    env.c.align_pose_to_ground(terrain != 0)
    schedule = lambda c, t: next(p[1:] for p in reversed(c.phases) if p[0] <= t + 1e-8)
    dt = env.policy_dt
    steps = round(seconds/dt)
    planned = np.array([[schedule(c, k*dt) for c in suite] for k in range(steps)])
    cmds = env.c.x.new_tensor(planned)
    env.cmd.copy_(cmds[0])
    _, _, _, _, raw = env._read_sensors(torch.ones(n, device=device, dtype=torch.bool))
    env.history.copy_(env._build_frame(raw)[:, None, :])
    motion = env.c.x.new_full((steps, n, 7), torch.nan)
    used_cmds = torch.full_like(cmds, torch.nan)
    angles = env.c.x.new_full((steps, n, 17), torch.nan)
    efforts = torch.full_like(angles, torch.nan)
    raw_actions = torch.full_like(angles, torch.nan) if archive_raw else None
    yaw_targets = env.c.x.new_full((steps, n, 5), torch.nan) if speed_step else None
    estimate = env.c.x.new_full((steps, n, model.est_size), torch.nan)
    yaw_feature = env.c.x.new_full((steps, n), torch.nan) if oracle else None
    pose = env.c.x.new_empty((steps + 1, n, env.n_plates, 3))
    pose[0].copy_(env.c.x[:, :env.n_plates, :3])
    lane_steps = torch.tensor([steps if smoke or speed_step else round((30.0 if len(c.phases)>1 else steady_seconds)/dt)
                               for c in suite], device=device)
    alive = torch.ones(n, device=device, dtype=torch.bool)
    valid = torch.zeros((steps, n), device=device, dtype=torch.bool)
    first_failure = torch.full((n,), -1, device=device, dtype=torch.long)
    reasons = [[] for _ in suite]
    vx_scale = max(0.05, task.vx_max_mm_s * 1e-3)
    wz_scale = max(0.10, task.wz_max_rad_s)
    with torch.no_grad():
        for k in range(steps):
            env.cmd.copy_(cmds[k])
            env.history[:, -1, -3:] = cmds[k] / cmds.new_tensor((vx_scale, wz_scale, 1.0))
            activate_oracle = oracle and k >= round(6.0/dt)
            act, pred = model.action_with_estimate(env.history)
            _, _, _, _, term, trunc, _, _, info = env.step(act)
            alive &= k < lane_steps
            failed = alive & (term | trunc)
            for lane in failed.nonzero().flatten().tolist():
                reasons[lane] = [name for name, hit in info['guard_reasons'].items() if bool(hit[lane])]
                if bool(trunc[lane]):
                    reasons[lane].append('unexpected_time_limit')
            first_failure[failed] = k
            alive &= ~failed
            valid[k] = alive
            used_cmds[k, alive] = info['cmd_applied'][alive]
            motion[k, alive] = torch.cat((info['body_vel'], torch.stack((info['power_w'], info['slip'],
                                                    info['wall_max_n'], info['clearance']), dim=-1)), dim=-1)[alive]
            pose[k + 1] = torch.where(alive[:, None, None], info['plate_xyz_m'], pose[k])
            angles[k, alive] = torch.cat((env.c.servo, env._geometry()[3]), dim=-1)[alive]
            efforts[k, alive] = env.prev_action[alive]
            if yaw_targets is not None:
                yaw_targets[k, alive] = env.yaw_targets[alive]
            if raw_actions is not None:
                raw_actions[k, alive] = act[alive].to(raw_actions.dtype)
            estimate[k, alive] = pred[alive].to(estimate.dtype)
            if yaw_feature is not None:
                yaw_feature[k, alive] = yaw_fed[alive]
    valid, motion, used, pose, angles, efforts, estimate, first_fail = (
        x.cpu().numpy() for x in (valid, motion, used_cmds, pose, angles, efforts, estimate, first_failure)
    )
    if not np.array_equal(used[valid], planned[valid]):
        raise RuntimeError('Replay consumed a command different from the scheduled command')
    rows = []
    for i, c in enumerate(suite):
        nvalid = int(valid[:, i].sum())
        dynamic = len(c.phases) > 1
        expected = min(steps, round((seconds if smoke or speed_step else 30.0 if dynamic else steady_seconds) / dt))
        guard = 0 <= first_fail[i] < expected
        end = min(expected, nvalid)
        start = min(end, 0 if smoke else round(6.0 / dt))
        xyz = pose[:end+1, i]
        forward, lateral, heading = _world_trajectory(xyz)
        data = motion[start:end, i]
        row = {
            'track': c.name, 'terrain': c.terrain, 'pressure_test': c.pressure,
            'valid_steps': end, 'failed': bool(guard), 'guard_failed': bool(guard),
            'first_failure_s': float((first_fail[i]+1)*dt) if guard else None,
            'failure_reasons': reasons[i] if guard else [], 'net_forward_mm': float(forward[-1]),
            'max_abs_heading_deg': float(np.abs(heading).max()),
        }
        if dynamic:
            row['dynamic'] = _dynamic_metrics(c, motion[:end, i], used[:end, i], xyz.mean(axis=1)[:, :2], dt)
        else:
            _, vx, wz, _ = c.phases[0]
            row.update(command_vx_mm_s=vx*1000, command_wz_rad_s=wz)
            row.update(_sample_metrics(data, used[start:end, i]))
            body_forward_mm = float(1000 * dt * motion[:end, i, 0].sum())
            row['body_forward_mm'] = body_forward_mm
            if not wz:
                row.update(_first_metre(forward, lateral, heading))
            if long_diagnostic:
                residual_deg = np.degrees(dt*np.cumsum(motion[:end,i,2]-used[:end,i,1]))
                row.update(final_heading_change_deg=float(heading[-1]),
                           final_heading_error_deg=float(residual_deg[-1]) if len(residual_deg) else None,
                           max_abs_heading_error_deg=float(np.abs(residual_deg).max()) if len(residual_deg) else None)
                if not wz:
                    two = _first_metre(forward/2.,lateral,heading)
                    row.update(reached_2m=two['reached_1m'], max_abs_drift_first_2m_mm=two['max_abs_drift_first_1m_mm'],
                               heading_at_2m_deg=two['heading_at_1m_deg'])
            enough_distance = row['reached_1m'] if not wz else body_forward_mm >= 1000.
            if not smoke and not enough_distance:
                row['failed'] = True
                row['failure_reasons'] = [*row['failure_reasons'], 'insufficient_forward_distance']
            if len(data):
                w = max(1, round(.5/dt))
                vs = _rolling_mean(data[:, 0], w)
                wzs = _rolling_mean(data[:, 2], w)
                moving = vs > 0.02
                row['median_abs_curvature_per_m'] = float(np.median(np.abs(wzs[moving]/vs[moving]))) if moving.any() else None
                row['estimated_wz_mae_rad_s'] = float(np.abs(wz_scale*estimate[start:end,i,2] - data[:, 2]).mean())
                row['normalized_action_saturation_fraction'] = float((np.abs(efforts[start:end,i]) >= 0.90).mean())
                row['servo_ranges_deg'] = np.degrees(np.ptp(angles[start:end,i,:12], axis=0)).tolist()
                row['yaw_joint_ranges_deg'] = np.degrees(np.ptp(angles[start:end,i,12:], axis=0)).tolist()
                row['segment_length_ranges_mm'] = (1000*np.ptp(np.linalg.norm(xyz[start:,1::2]-xyz[start:,0::2], axis=-1), axis=0)).tolist()
        rows.append(row)
    summary = {'checkpoint': str(path), 'cumulative_samples': ckpt['samples'], 'rollout': ckpt['rollout'],
               'stage': ckpt['stage'], 'seed': seed, 'plate_solver_actual': env.c.plate_solver,
               'reward_arm': 'B' if ckpt['reward'].get('open_yaw_tracking') else 'A', 'policy_dt_s': dt,
               'noise': False, 'long_diagnostic': long_diagnostic, 'steady_seconds': steady_seconds, 'results': rows}
    if floor_settings is not None:
        summary['heldout_hard_floor_wheel_mu'] = floor_settings
    if speed_step:
        summary['speed_step'] = True
    if oracle_yaw_pair:
        prefix = slice(None, round(6.0/dt)+1)
        before = float(np.abs(pose[prefix, :nominal_cases]-pose[prefix, nominal_cases:]).max())
        if before > 1e-7:
            raise RuntimeError(f'Oracle pair diverged before the feature replacement: {before:g} m')
        summary['oracle_yaw_pair'] = {'active_from_s': 6.0, 'before_max_plate_coordinate_difference_m': before,
                                      'replaced_feature': 'current filtered whole-body yaw estimate, actor input only'}
    if oracle_yaw_all:
        summary['oracle_yaw_all'] = {'active_from_s': 6.0, 'replaced_feature': 'current filtered whole-body yaw estimate, actor input only'}
    out.mkdir(parents=True, exist_ok=True)
    (out/'open_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    np.savez_compressed(out/'open_traces.npz', track_names=[c.name for c in suite], plate_xyz_m=pose,
                        valid=valid, motion=motion, cmd_applied=used, angle_rad=angles, applied_actions=efforts,
                        estimate=estimate, motion_channels=['vx_m_s','vy_m_s','wz_rad_s','power_w','slip_m_s','wall_n','clearance_m'],
                        time_s=np.arange(1, steps+1)*dt,
                        **({'yaw_target_rad': yaw_targets.cpu().numpy()} if yaw_targets is not None else {}),
                        **({'raw_actions': raw_actions.cpu().numpy()} if raw_actions is not None else {}),
                        **({'actor_yaw_feature_normalized': yaw_feature.cpu().numpy()} if yaw_feature is not None else {}))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--urdf', required=True, type=Path)
    p.add_argument('--seed', default=907, type=int)
    p.add_argument('--device', default='cuda')
    p.add_argument('--plate-solver', default='fused_cuda', choices=('fused_cuda', 'segment_lu'))
    p.add_argument('--require-plate-solver', action='store_true')
    p.add_argument('--archive-raw', action='store_true', help='Also save the exact policy output before action mapping')
    p.add_argument('--holdout-floor', action='store_true', help='Draw seeded hard-floor friction for final verification')
    oracle = p.add_mutually_exclusive_group()
    oracle.add_argument('--oracle-yaw-pair', action='store_true', help='Pair a closed-loop yaw-feature replacement with native inference')
    oracle.add_argument('--oracle-yaw-all', action='store_true', help='Run the replacement in the original nominal lane layout')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--long-diagnostic', action='store_true', help='40 s hard-floor checkpoint trend; skip pipe suite')
    p.add_argument('--long-dynamic', action='store_true', help='Also run both 30 s reversal and stop profiles in long replay')
    p.add_argument('--speed-step', action='store_true', help='Compare 100→130→100 mm/s to a direct 130 mm/s start')
    a = p.parse_args()
    if (a.long_dynamic or a.speed_step) and not a.long_diagnostic:
        p.error('--long-dynamic and --speed-step require --long-diagnostic')
    torch.set_num_threads(1)
    urdf = a.urdf.resolve(strict=True)
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != CAD_SHA256:
        p.error('CAD URDF hash does not match the experiment protocol')
    s = evaluate_open(a.checkpoint, a.out, urdf, seed=a.seed, device=a.device, solver=a.plate_solver,
                      require_solver=a.require_plate_solver, smoke=a.smoke, long_diagnostic=a.long_diagnostic,
                      long_dynamic=a.long_dynamic, archive_raw=a.archive_raw, holdout_floor=a.holdout_floor,
                      oracle_yaw_pair=a.oracle_yaw_pair, oracle_yaw_all=a.oracle_yaw_all, speed_step=a.speed_step)
    if not (a.smoke or a.long_diagnostic):
        for label, pipe_set, offset in (('pipe_standard', STANDARD_PIPES, None), ('pipe_offset_minus20', OFFSET_PIPES, -20),
                                       ('pipe_offset_plus20', OFFSET_PIPES, 20)):
            evaluate_autonomous_v6(a.checkpoint, a.out/label, seconds=36.0, plate_solver=a.plate_solver,
                                   save_traj=True, device=a.device, track_names=pipe_set, seed=a.seed,
                                   mechanical_urdf=urdf, require_plate_solver=a.require_plate_solver,
                                   pipe_lateral_offset_mm=offset)
    print(f'{s["reward_arm"]} at {s["cumulative_samples"]}: {len(s["results"])} open cases, '
          f'{sum(r["failed"] for r in s["results"])} failed, solver {s["plate_solver_actual"]}')


if __name__ == '__main__':
    main()
