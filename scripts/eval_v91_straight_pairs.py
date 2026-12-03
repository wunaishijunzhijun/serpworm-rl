#!/usr/bin/env python3
"""Paired straight and gait evaluation with a shared physical and observation prelude."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from eval_v91_direction_primary import DT, projected, verify_matched
from eval_six_v91_open_yaw import CAD_SHA256, _first_confirmed_entry, _rolling_mean
from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.physics.pipe_geometry import make_off_pipe
from serpworm.rl.world_model import build_autonomous_model_from_ckpt


@dataclass(frozen=True)
class Case:
    label: str
    speed_mm_s: int
    duration_s: int
    fork_s: float = 0.
    entry_yaw: float = 0.
    gait: bool = False

    def command(self, tick):
        in_prelude = tick < round(self.fork_s / DT)
        vx = .10 if in_prelude and self.entry_yaw else self.speed_mm_s / 1000
        return vx, self.entry_yaw if in_prelude else 0., 0.


def measurement_axis(poses):
    axes = poses[:, -1, :2] - poses[:, 0, :2]
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    axis = axes.mean(axis=0)
    return axis / np.linalg.norm(axis)


def straight_metrics(poses, axis, speed, failure):
    x, y, angle = projected(poses, axis)
    hit = np.flatnonzero(x >= 2.)
    horizon = round(40 / DT)
    output = dict(reached_2m=bool(len(hit)), failure=failure, valid_s=(len(x) - 1) * DT, forward_m=float(x[-1]),
                  time_to_2m_s=None, max_abs_lateral_first_2m_mm=None, max_abs_lateral_observed_mm=float(1000 * np.abs(y).max()),
                  lateral_40s_mm=float(1000 * y[horizon]) if len(y) > horizon else None,
                  projected_speed_mean_mm_s=None, projected_speed_mae_mm_s=None, net_yaw_deg_per_m_steady=None)
    if len(hit):
        k = int(hit[0])
        frac = float((2. - x[k - 1]) / (x[k] - x[k - 1]))
        edge = y[k - 1] + frac * (y[k] - y[k - 1])
        output['time_to_2m_s'] = (k - 1 + frac) * DT
        output['max_abs_lateral_first_2m_mm'] = float(1000 * max(np.abs(y[:k]).max(), abs(edge)))
    steady = round(6 / DT)
    if len(x) > steady + 1:
        vx = 1000 * np.diff(x[steady:]) / DT
        output['projected_speed_mean_mm_s'] = float(vx.mean())
        output['projected_speed_mae_mm_s'] = float(np.abs(vx - speed).mean())
        if x[-1] - x[steady] > .1:
            output['net_yaw_deg_per_m_steady'] = float(np.degrees(angle[-1] - angle[steady]) / (x[-1] - x[steady]))
    return output


def recenter(poses):
    _, _, theta = projected(poses, measurement_axis(poses[:1]))
    if len(theta) < 11:
        return dict(settled=False, settle_s=None, extra_signed_turn_deg=None), None
    window = round(.5 / DT)
    rate = _rolling_mean(np.diff(theta) / DT, window)
    end = _first_confirmed_entry(np.abs(rate) <= .010, window, window + 1)
    return (dict(settled=end is not None, settle_s=end * DT if end is not None else None,
                 extra_signed_turn_deg=float(np.degrees(theta[end if end is not None else -1] - theta[0]))), end)


def dominant_harmonic(signal):
    t = np.arange(len(signal)) * DT
    freq = np.fft.rfftfreq(2048, DT)
    band = np.flatnonzero((freq >= .25) & (freq <= 1.5))
    spectrum = np.square(np.abs(np.fft.rfft(signal * np.hanning(len(t))[:, None], n=2048, axis=0))).sum(axis=1)
    hz = float(freq[band[spectrum[band].argmax()]])
    harmonic = np.column_stack((np.cos(2 * np.pi * hz * t), np.sin(2 * np.pi * hz * t)))
    coeff = np.linalg.lstsq(harmonic, signal, rcond=None)[0]
    return hz, harmonic @ coeff, coeff


def wave_fit(yaw, length, min_cycles):
    """Fit a common frequency and test for a traveling phase across the five measured joints."""
    if len(yaw) < 40:
        return dict(gait='undetermined', reason='trace shorter than four seconds')
    t = np.arange(len(yaw)) * DT
    basis = np.column_stack((np.ones_like(t), t))
    q = yaw - basis @ np.linalg.lstsq(basis, yaw, rcond=None)[0]
    rm = length - basis @ np.linalg.lstsq(basis, length, rcond=None)[0]
    hz, fit_yaw, coeff = dominant_harmonic(q)
    length_hz, fit_length, length_coeff = dominant_harmonic(rm)
    length_r2 = 1 - np.square(rm - fit_length).sum() / max(np.square(rm).sum(), 1e-12)
    amplitude = np.degrees(np.linalg.norm(coeff, axis=0))
    active = np.flatnonzero(amplitude >= 3.)
    length_pp = 2000 * np.linalg.norm(length_coeff, axis=0)
    rhythmic_extension = t[-1] * length_hz >= min_cycles and length_r2 >= .55 and np.count_nonzero(length_pp >= 2.) >= 3
    base_gait = 'extension_dominant' if rhythmic_extension else 'undetermined'
    fit = dict(gait=base_gait, period_s=1 / hz, length_period_s=1 / length_hz,
               yaw_harmonic_amplitude_deg=amplitude.tolist(), length_harmonic_r2=float(length_r2),
               length_harmonic_peak_to_peak_mm=length_pp.tolist(), joint_phase_deg=None, phase_slope_deg_per_joint=None,
               phase_fit_r2=None, yaw_harmonic_r2=None)
    if t[-1] * hz < min_cycles:
        fit['reason'] = 'too few cycles at the measured yaw frequency'
        return fit
    if len(active) < 3:
        fit['reason'] = 'fewer than three joints with measurable oscillation'
        return fit
    phase = np.unwrap(np.arctan2(-coeff[1, active], coeff[0, active]))
    slope, intercept = np.polyfit(active, phase, 1)
    phase_r2 = 1 - np.square(phase - slope * active - intercept).sum() / max(np.square(phase - phase.mean()).sum(), 1e-12)
    yaw_r2 = 1 - np.square(q[:, active] - fit_yaw[:, active]).sum() / max(np.square(q[:, active]).sum(), 1e-12)
    fit.update(joint_phase_deg=np.degrees(phase).tolist(), phase_slope_deg_per_joint=float(np.degrees(slope)),
               phase_fit_r2=float(phase_r2), yaw_harmonic_r2=float(yaw_r2), active_yaw_joints=active.tolist())
    if 12 <= abs(np.degrees(slope)) <= 145 and phase_r2 >= .70 and yaw_r2 >= .55:
        fit['gait'] = 'mixed' if rhythmic_extension else 'snake'
    else:
        fit['reason'] = 'yaw does not meet the traveling phase and coherence criteria'
    return fit


def measured_cycles(q, fork_tick, reference_period):
    """Compare complete rising-to-rising cycles of the same physical joint after release."""
    width = max(5, 2 * round(reference_period / DT / 2) + 1)
    half = width // 2
    if len(q) < width + 2:
        return []
    # Slow changes of the joint's neutral angle should not masquerade as a lost cycle.
    neutral = np.convolve(np.pad(q, (half, half), mode='edge'), np.ones(width) / width, mode='valid')
    centered = np.convolve(np.pad(q - neutral, (1, 1), mode='edge'), [.25, .5, .25], mode='valid')
    rising = np.flatnonzero((centered[:-1] <= 0) & (centered[1:] > 0)) + 1
    rising = rising[(rising + 1 >= fork_tick) & (rising < len(q) - half)]
    cycles = []
    for begin, end in zip(rising[:-1], rising[1:]):
        period = (end - begin) * DT
        if not .5 * reference_period <= period <= 1.8 * reference_period:
            continue
        if np.degrees(np.ptp(centered[begin:end])) < 6.:
            continue
        # Joint samples follow the physics step, so their pose index is one larger.
        cycles.append((int(begin + 1), int(end + 1)))
    return cycles


def gait_metrics(poses, yaw, length, fork, axis, min_cycles):
    prelude_end = max(0, fork - 1)
    prefix = wave_fit(yaw[round(3 / DT):prelude_end], length[round(3 / DT):prelude_end], min_cycles)
    output = dict(prefix=prefix, cycles=[], sustained_cycles=0, first_detected_change_s=None,
                  measured_cycles=[], sustained_measured_cycles=0, reference_joint=None, confirmed_until_s=None)
    if prefix['gait'] not in ('snake', 'mixed') or len(poses) <= fork:
        return output
    x, y, theta = projected(poses[fork:], axis)
    period = prefix['period_s']
    joint = int(np.argmax(prefix['yaw_harmonic_amplitude_deg']))
    output['reference_joint'] = joint + 1
    for begin, end in measured_cycles(yaw[:, joint], fork, period):
        before, after = begin - fork, end - fork
        output['measured_cycles'].append(dict(start_s=before * DT, end_s=after * DT,
            period_s=(end - begin) * DT, net_yaw_deg=float(np.degrees(theta[after] - theta[before])),
            projected_speed_mm_s=float(1000 * (x[after] - x[before]) / ((end - begin) * DT)),
            lateral_mm=float(1000 * y[after]), max_abs_lateral_mm=float(1000 * np.abs(y[before:after+1]).max())))
    for cycle in range(1, int((len(x) - 1) * DT / period) + 1):
        begin, end = round((cycle - 1) * period / DT), round(cycle * period / DT)
        output['cycles'].append(dict(cycle=cycle, net_yaw_deg=float(np.degrees(theta[end] - theta[begin])),
                                     projected_speed_mm_s=float(1000 * (x[end] - x[begin]) / ((end - begin) * DT)),
                                     lateral_mm=float(1000 * y[end]), max_abs_lateral_mm=float(1000 * np.abs(y[begin:end+1]).max())))
        half = round((min_cycles + .25) * period / DT)
        if fork + end - half < round(3 / DT):
            continue
        a, b = fork + end - half, fork + end
        fit = wave_fit(yaw[a:b], length[a:b], min_cycles)
        output['cycles'][-1]['gait_window'] = fit
        if fit['gait'] != prefix['gait']:
            output['first_detected_change_s'] = end * DT
            break
        output['sustained_cycles'] += 1
        output['confirmed_until_s'] = end * DT
    confirmed = output['confirmed_until_s']
    for row in output['measured_cycles']:
        row['before_first_detected_change'] = confirmed is not None and row['end_s'] <= confirmed
    output['sustained_measured_cycles'] = sum(row['before_first_detected_change'] for row in output['measured_cycles'])
    return output


def replay(ckpts, models, args, setting, cases, directory):
    seed = setting['seed']
    torch.manual_seed(seed)
    n = len(models) * len(cases)
    forks = [round(case.fork_s / DT) for case in cases]
    end_ticks = [f + round(case.duration_s / DT) for f, case in zip(forks, cases)]
    ticks = max(end_ticks)
    hw = HardwareConfig(**ckpts[0]['hardware'])
    hw.mechanical_urdf = str(args.urdf)
    task = AutonomousTaskConfig(**dict(ckpts[0]['task'], episode_seconds=(ticks + 20) * DT, command_switch_s=1e6))
    env = AutonomousPhaseEnv(n=n, hardware=hw, task=task, dr=DomainRandConfig(enabled=False), device='cuda',
                             plate_solver='fused_cuda', noise=False, lock_commands=True, forced_regime=0,
                             seed=seed, settle_ticks=ckpts[0]['settle_ticks'])
    assert env.c.plate_solver == 'fused_cuda' and env.policy_dt == DT and env.n_plates == 12
    env.c.pipe_cfg.copy_(env.c.pipe_cfg.new_tensor(make_off_pipe()).expand_as(env.c.pipe_cfg))
    env.post_pipe_soil.zero_()
    env.dr_mu_scale.fill_(setting['friction_multiplier'])
    full = torch.ones(n, device='cuda', dtype=torch.bool)
    env._apply_terrain_ids(full, env.terrain_id)
    floor = (env.base_wheel_mu * env.dr_mu_scale).clamp(.35, 1.25).cpu().tolist()
    plan = env.cmd.new_tensor([[case.command(k) for case in cases] * len(models) for k in range(ticks)])
    scale = env.cmd.new_tensor((max(.05, task.vx_max_mm_s * .001), max(.10, task.wz_max_rad_s), 1.))
    pose = env.c.x.new_empty((ticks + 1, n, 12, 3))
    pose[0] = env.c.x[:, :12, :3]
    joints = env.c.x.new_full((ticks, n, 5), torch.nan)
    end = end_ticks * len(models)
    reasons = [None] * n
    checks = {}
    m = len(cases)
    with torch.inference_mode():
        env.cmd.copy_(plan[0])
        *_, raw = env._read_sensors(full)
        env.history.copy_(env._build_frame(raw)[:, None, :])
        # Reset cached observations to the deterministic replay command and geometry,
        # so the first fork verifies the same logical state that the policy consumes.
        x, _, rotation, _ = env._geometry()
        env.obs = env.history.clone()
        env.critic_obs = env._build_privileged(x, rotation)
        for k in range(ticks):
            env.cmd.copy_(plan[k])
            env.history[:, -1, -3:] = env.cmd / scale
            for j, f in enumerate(forks):
                if f == k and all(reasons[i * m + j] is None for i in range(len(models))):
                    checks[cases[j].label] = verify_matched(env, [i * m + j for i in range(len(models))])
            actions = []
            shared = torch.tensor([k < f for f in forks], device='cuda', dtype=torch.bool)
            for i, model in enumerate(models):
                action = model.action(env.history[i*m:(i+1)*m])
                actions.append(torch.where(shared[:, None], actions[0], action) if i else action)
            _, _, _, _, term, trunc, _, _, info = env.step(torch.cat(actions))
            torch.testing.assert_close(info['cmd_applied'], plan[k], rtol=0, atol=0)
            pose[k + 1] = info['plate_xyz_m']
            joints[k] = env._geometry()[3]
            for lane in (term | trunc).nonzero().flatten().tolist():
                if k < end[lane]:
                    end[lane] = k
                    issues = [name for name, flag in info['guard_reasons'].items() if bool(flag[lane])]
                    reasons[lane] = issues or ['unexpected_time_limit' if trunc[lane] else 'unclassified_guard']
    pose, joints = pose.cpu().numpy(), joints.cpu().numpy()
    for j, case in enumerate(cases):
        if case.label not in checks:
            assert len({end[i*m+j] for i in range(len(models))}) == 1, 'Unequal shared prelude failure time'
            assert len({tuple(reasons[i*m+j] or ()) for i in range(len(models))}) == 1, 'Unequal shared prelude guards'
            continue
        f = forks[j]
        h = hashlib.sha256(pose[:f+1, j].tobytes() + joints[:f, j].tobytes()).hexdigest()
        for i in range(1, len(models)):
            lane = i*m+j
            np.testing.assert_array_equal(pose[:f+1, lane], pose[:f+1, j])
            np.testing.assert_array_equal(joints[:f, lane], joints[:f, j])
        checks[case.label]['prelude_pose_and_yaw_sha256'] = h
    summaries, traces = [], {}
    for i, label in enumerate(args.labels):
        for j, case in enumerate(cases):
            lane, fork = i*m+j, forks[j]
            p = pose[:end[lane]+1, lane]
            actual_yaw = joints[:end[lane], lane]
            axis = measurement_axis(p[max(0, fork-7):min(len(p), fork+1)]) if len(p) > fork else None
            settle, settle_tick = None, None
            if axis is not None and case.entry_yaw:
                settle, settle_tick = recenter(p[fork:])
            begin = fork + (settle_tick or 0)
            if axis is not None and settle_tick:
                axis = measurement_axis(p[max(fork, begin-7):begin+1])
            row = dict(arm=label, case=case.label, speed_mm_s=case.speed_mm_s, seed=seed,
                       floor_mu=floor[lane], target_axis=axis.tolist() if axis is not None else None,
                       fork_s=case.fork_s, recenter=settle, fork_valid=axis is not None,
                       failure=reasons[lane], paired_state=checks.get(case.label))
            if axis is not None and (not case.entry_yaw or settle_tick is not None):
                row['straight'] = straight_metrics(p[begin:], axis, case.speed_mm_s, reasons[lane])
                if not case.gait:
                    # Also measure the rhythm at every commanded speed on the unfiltered straight suite.
                    start_rhythm = begin + round(6 / DT)
                    stop_rhythm = start_rhythm + round(12 / DT)
                    if len(actual_yaw) >= stop_rhythm:
                        q = actual_yaw[start_rhythm:stop_rhythm]
                        plates = p[start_rhythm+1:stop_rhythm+1]
                        gap = np.linalg.norm(plates[:, 1::2] - plates[:, 0::2], axis=-1)
                        rhythm = wave_fit(q, gap, args.protocol['snake']['minimum_cycles_for_estimate'])
                        kind = rhythm['gait']
                        period = (rhythm['length_period_s'] if kind == 'extension_dominant' else
                                  rhythm['period_s'] if kind in ('snake', 'mixed') else None)
                        row['observed_rhythm'] = dict(kind=kind, period_s=period,
                            estimated_cycles_in_12s=12 / period if period else None, diagnostic=rhythm)
                    else:
                        row['observed_rhythm'] = dict(kind='undetermined', period_s=None,
                            estimated_cycles_in_12s=None, diagnostic={'reason': 'less than 12 valid steady seconds'})
            if case.gait and axis is not None:
                length = np.linalg.norm(p[1:, 1::2] - p[1:, 0::2], axis=-1)
                row['gait'] = gait_metrics(p, actual_yaw, length, fork, axis, args.protocol['snake']['minimum_cycles_for_estimate'])
                traces[f'{label}_{case.label}_length'] = length
            traces[f'{label}_{case.label}_pose'] = p
            traces[f'{label}_{case.label}_yaw'] = actual_yaw
            summaries.append(row)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'summary.json').write_text(json.dumps(dict(rows=summaries, actual_solver='fused_cuda',
        checkpoint_sha256=args.digests, policy_input='native 16-frame proprioceptive history'), indent=2, allow_nan=False))
    np.savez_compressed(directory / 'traces.npz', **traces)
    print(directory, 'verified paired states:', len(checks), '/', len(cases), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', nargs='+', type=Path, required=True)
    parser.add_argument('--labels', nargs='+', required=True)
    for key in ('protocol', 'urdf', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    args.protocol = json.loads(args.protocol.read_text())
    assert len(args.labels) == len(args.weights) and args.labels[0] == 'frozen'
    assert hashlib.sha256(args.urdf.read_bytes()).hexdigest() == CAD_SHA256
    torch.set_num_threads(1)
    args.digests = [hashlib.sha256(weight.read_bytes()).hexdigest() for weight in args.weights]
    ckpts = [torch.load(w, map_location='cpu', weights_only=False) for w in args.weights]
    for key in ('hardware', 'arch', 'wm_config', 'settle_ticks'):
        assert all(c[key] == ckpts[0][key] for c in ckpts), key
    base_task = {k: v for k, v in ckpts[0]['task'].items() if k != 'open_straight_pair_fraction'}
    assert all({k: v for k, v in c['task'].items() if k != 'open_straight_pair_fraction'} == base_task for c in ckpts)
    models = [build_autonomous_model_from_ckpt(c, device='cuda').eval() for c in ckpts]
    for setting in args.protocol['hard_floor_starting_cases']:
        elapsed = setting['settle_cmd_s']
        # Allow at least six seconds for recentering before the full straight measurement block.
        cases = [Case(f'v{v}', v, max(40, math.ceil(2000/(.85*v) + 6)) + (6 if elapsed else 0),
                      elapsed, setting.get('entry_yaw_rad_s', 0.)) for v in args.protocol['straight_speed_mm_s']]
        replay(ckpts, models, args, setting, cases, args.out / 'straight' / setting['label'])
        if setting['label'] in ('nominal', 'held_low_friction', 'held_high_friction'):
            snake = args.protocol['snake']
            cases = [Case(f'v{v}_t{round(f/DT):03}', v, 40, f, gait=True)
                     for v in snake['prefix_speed_mm_s'] for f in snake['fork_times_s']]
            replay(ckpts, models, args, setting, cases, args.out / 'gait' / setting['label'])


if __name__ == '__main__':
    main()
