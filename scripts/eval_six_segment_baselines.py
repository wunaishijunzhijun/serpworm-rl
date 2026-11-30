#!/usr/bin/env python3
"""Measure fixed yaw, contraction and combined waves on the six-segment CAD model."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1] / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig, TERRAIN_NAMES
from serpworm.paths import INPUTS_DIR
from serpworm.physics.gpu_core import rotate
from serpworm.physics.mechanical_urdf import hardware_for_urdf


@dataclass(frozen=True)
class Trial:
    terrain: str
    mode: str
    phase_deg: float
    yaw_deg: float
    tendon_deg: float


def wave_action(
    trials: list[Trial],
    time_s: float,
    period_s: float,
    ramp_s: float,
    tendon_offset_deg: float,
    env: AutonomousPhaseEnv,
) -> torch.Tensor:
    # Match the sign and phase convention of serpworm.probes.fixed_waves.
    # Joints and segments are ordered from tail towards head in the physics model.
    u = min(1.0, time_s / ramp_s) if ramp_s > 0 else 1.0
    ramp = u * u * (3.0 - 2.0 * u)
    phase = 2 * math.pi * time_s / period_s
    stride = np.deg2rad([row.phase_deg for row in trials])[:, None]
    yaw_deg = np.array([row.yaw_deg for row in trials])[:, None]
    tendon_deg = np.array([row.tendon_deg for row in trials])[:, None]
    yaw_deg = yaw_deg * ramp * np.sin(phase + stride * np.arange(env.n_yaw))
    tendon_cycle = np.sin(
        phase + math.radians(tendon_offset_deg) + stride * np.arange(env.n_plates // 2)
    )
    pull_span = env.hw.servo_max_deg - env.hw.servo_neutral_deg
    normalized_tendon = tendon_deg * ramp * (1.0 + tendon_cycle) / (2.0 * pull_span)
    normalized_yaw = yaw_deg / env.hw.yaw_action_limit_deg
    action = np.concatenate((np.repeat(normalized_tendon, 2, axis=1), normalized_yaw), axis=1)
    return torch.as_tensor(action, dtype=env.dtype, device=env.device)


def snapshot(
    env: AutonomousPhaseEnv, rear_face: torch.Tensor, front_face: torch.Tensor, forward: torch.Tensor,
) -> tuple[np.ndarray, ...]:
    poses, _, _, yaw = env._geometry()
    plates = poses[:, :env.n_plates, :3]
    length = torch.linalg.vector_norm(plates[:, 1::2] - plates[:, 0::2], dim=-1)
    rear_q, front_q = poses[:, :env.n_plates:2, 3:], poses[:, 1:env.n_plates:2, 3:]
    rear = plates[:, ::2] + rotate(rear_q, rear_face)
    front = plates[:, 1::2] + rotate(front_q, front_face)
    gap = ((front - rear) * rotate(rear_q, forward)).sum(-1)
    return tuple(
        value.detach().cpu().numpy().copy()
        for value in (plates, yaw.rad2deg(), 1000.0 * length, env.c.servo.rad2deg(), 1000.0 * gap, env.c.tension)
    )


def stride_phase(values: np.ndarray, t: np.ndarray, period_s: float) -> list[float | None]:
    """Harmonic phase difference between adjacent measured channels at the commanded period."""
    if len(t) < 3 or t[-1] - t[0] < period_s:
        return [None] * (values.shape[1] - 1)
    phase = 2.0 * np.pi * t / period_s
    design = np.column_stack((np.sin(phase), np.cos(phase), np.ones(len(t))))
    fit, *_ = np.linalg.lstsq(design, values, rcond=None)
    offset = np.arctan2(fit[1], fit[0])
    amplitude = np.hypot(fit[0], fit[1])
    adjacent = (np.rad2deg(np.diff(offset)) + 180.0) % 360.0 - 180.0
    return [float(p) if min(amplitude[j:j + 2]) >= 0.1 else None for j, p in enumerate(adjacent)]


def run_trials(args: argparse.Namespace, trials: list[Trial]) -> dict:
    torch.set_num_threads(args.threads)
    source_paths = (
        Path(__file__).resolve(),
        INPUTS_DIR / 'worm_robot_20261125_interfaces.json',
        *(SRC / rel for rel in (
            'serpworm/config.py', 'serpworm/envs/autonomous_env.py', 'serpworm/envs/rewards.py',
            'serpworm/envs/unified_env.py', 'serpworm/physics/gpu_core.py',
            'serpworm/physics/mechanical_urdf.py', 'serpworm/physics/topology.py',
            'serpworm/physics/steel_self_collision.py',
            'serpworm/physics/wheel_envelope.py', 'serpworm/physics/wheel_stiction.py',
        )),
    )
    source_hashes = {path.relative_to(SRC.parent).as_posix(): sha256(path.read_bytes()).hexdigest()
                     for path in source_paths}
    hardware = hardware_for_urdf(
        args.urdf,
        base=HardwareConfig.v5_realistic(tendon_pairing='independent_10d', terrain='hard'),
    )
    if args.yaw_test_limit_deg is not None:
        limits = ET.parse(args.urdf).findall("./joint[@type='revolute']/limit")
        urdf_limit = math.degrees(min(
            min(-float(row.attrib['lower']), float(row.attrib['upper'])) for row in limits
        ))
        if not 0 < args.yaw_test_limit_deg <= urdf_limit:
            raise ValueError(f'Yaw test limit must be positive and at most {urdf_limit:.4f}°')
        hardware = replace(hardware, yaw_action_limit_deg=args.yaw_test_limit_deg, yaw_hard_limit_deg=args.yaw_test_limit_deg)
    if not 0 <= args.yaw_deg <= hardware.yaw_action_limit_deg:
        raise ValueError(f'Yaw amplitude must be in [0, {hardware.yaw_action_limit_deg}] degrees')
    if not 0 <= args.tendon_deg <= hardware.servo_max_deg - hardware.servo_neutral_deg:
        raise ValueError('Peak pull angle must fit the travel from the vertical origin')
    if args.save_teacher and args.yaw_test_limit_deg is not None:
        raise ValueError('Teacher trajectories must use the V8 training yaw limits')
    if args.save_teacher:
        hardware = replace(hardware, strip_node_contact=True, yaw_slew_rad_s=6.8)
    task = AutonomousTaskConfig(
        n_segments=6,
        include_q_err=True,
        action_mode='delta' if args.save_teacher else 'absolute',
        diverse_v8=args.save_teacher,
        vx_min_mm_s=70.0 if args.save_teacher else 35.0,
        vx_max_mm_s=115.0 if args.save_teacher else 175.0,
        physics_dt_s=args.physics_dt,
        elements_per_strip=args.elements,
        episode_seconds=args.seconds + 1.0,
        command_switch_s=args.seconds + 1.0,
    )
    env = AutonomousPhaseEnv(
        n=len(trials), hardware=hardware, task=task, dr=DomainRandConfig(enabled=False),
        device=args.device, plate_solver=args.solver, seed=args.seed, noise=False,
        forced_regime=0, settle_ticks=args.settle_ticks, lock_commands=True,
    )
    terrain_ids = torch.tensor([TERRAIN_NAMES.index(row.terrain) for row in trials], device=env.device)
    env._apply_terrain_ids(torch.ones(len(trials), dtype=torch.bool, device=env.device), terrain_ids)
    env.cmd[:, 0] = args.command_mm_s / 1000.0
    env.cmd[:, 1:] = 0.0
    if args.save_teacher:
        env.cmd[[row.mode == 'neutral' for row in trials], 0] = 0.0
        _, _, _, _, packet = env._read_sensors(env.no_reset)
        env.history.copy_(env._build_frame(packet)[:, None, :])
        env.obs.copy_(env.history)

    steps = round(args.seconds / env.policy_dt)
    t = np.arange(steps + 1) * env.policy_dt
    n = len(trials)
    plate_xyz = np.full((steps + 1, n, env.n_plates, 3), np.nan)
    yaw_deg = np.full((steps + 1, n, env.n_yaw), np.nan)
    length_mm = np.full((steps + 1, n, 6), np.nan)
    servo_deg = np.full((steps + 1, n, env.n_tendons), np.nan)
    gap_mm = np.full_like(length_mm, np.nan)
    tension_n = np.full((steps + 1, n, env.n_plates // 2, 4), np.nan)
    rigid_flex_poses = np.full((steps + 1, n, env.c.D, 7), np.nan) if args.save_poses else None
    wheel_spin = np.full((steps + 1, n, env.n_plates, env.c.wheel_slots), np.nan) if args.save_poses else None
    normalized_action = np.full((steps, n, env.action_size), np.nan)
    teacher_obs = teacher_est = None
    if args.save_teacher:
        teacher_obs = np.full((steps, n, env.history_len, env.frame_size), np.nan, dtype=np.float32)
        teacher_est = np.full((steps, n, env.est_size), np.nan, dtype=np.float32)
    body_vel = np.full((steps, n, 3), np.nan)
    clearance_m = np.full((steps, n), np.nan)
    slip_m_s = np.full((steps, n), np.nan)
    failure_time_s = np.full(n, np.nan)
    guard_reasons: list[list[str]] = [[] for _ in trials]
    active = np.ones(n, dtype=bool)
    rear_face = env.c.anchors.mean(dim=1)
    front_face = env.c.guides.mean(dim=1)
    rear_face[:, 1:] = 0.0
    front_face[:, 1:] = 0.0
    forward_axis = env.c.tensor([-1., 0., 0.]).expand(n, env.n_segments, 3)
    rear_face = rear_face.expand_as(forward_axis)
    front_face = front_face.expand_as(forward_axis)
    plate_xyz[0], yaw_deg[0], length_mm[0], servo_deg[0], gap_mm[0], tension_n[0] = snapshot(
        env, rear_face, front_face, forward_axis,
    )
    if rigid_flex_poses is not None:
        rigid_flex_poses[0] = env.c.x.cpu().numpy()
        wheel_spin[0] = env.c.spin.cpu().numpy()
    t0 = time.perf_counter()
    for k in range(steps):
        action = wave_action(trials, t[k], args.period_s, args.ramp_s, args.tendon_offset_deg, env)
        if teacher_obs is not None:
            teacher_obs[k, active] = env.obs.cpu().numpy()[active]
            teacher_est[k, active] = env.est_target.cpu().numpy()[active]
            action = ((action - env.prev_action) / task.delta_step_scale).clamp(-1.0, 1.0)
        normalized_action[k, active] = action.cpu().numpy()[active]
        _, _, _, _, terminal, truncated, _, _, info = env.step(action)
        failed = active & terminal.cpu().numpy()
        stopped = active & truncated.cpu().numpy()
        for i in np.flatnonzero(failed | stopped):
            guard_reasons[i] = [name for name, mask in env.last_guard_reasons.items() if bool(mask[i])]
            if not guard_reasons[i]:
                guard_reasons[i] = ['time_limit' if stopped[i] else 'unclassified_termination']
            failure_time_s[i] = t[k + 1]
        active &= ~(failed | stopped)
        # Exclude the failure frame because env.step can already have reset the body state.
        x, q, segments, servos, gaps, tension = snapshot(env, rear_face, front_face, forward_axis)
        plate_xyz[k + 1, active] = x[active]
        yaw_deg[k + 1, active] = q[active]
        length_mm[k + 1, active] = segments[active]
        servo_deg[k + 1, active] = servos[active]
        gap_mm[k + 1, active] = gaps[active]
        tension_n[k + 1, active] = tension[active]
        if rigid_flex_poses is not None:
            rigid_flex_poses[k + 1, active] = env.c.x.cpu().numpy()[active]
            wheel_spin[k + 1, active] = env.c.spin.cpu().numpy()[active]
        body_vel[k, active] = info['body_vel'].cpu().numpy()[active]
        clearance_m[k, active] = info['clearance'].cpu().numpy()[active]
        slip_m_s[k, active] = info['slip'].cpu().numpy()[active]
        if (k + 1) % 20 == 0 or k + 1 == steps or not active.any():
            print(f'{t[k + 1]:.1f}/{args.seconds:g} s simulated, {active.sum()}/{n} active', flush=True)
        if not active.any():
            break

    center_xy = plate_xyz[:, :, :, :2].mean(axis=2)
    direction = plate_xyz[:, :, -1, :2] - plate_xyz[:, :, 0, :2]
    fwd = direction[0] / np.linalg.norm(direction[0], axis=-1, keepdims=True)
    lat = np.column_stack((-fwd[:, 1], fwd[:, 0]))
    rel_xy = center_xy - center_xy[0]
    forward_mm = np.einsum('tbi,bi->tb', rel_xy, fwd) * 1000.0
    lateral_mm = np.einsum('tbi,bi->tb', rel_xy, lat) * 1000.0
    heading_deg = np.rad2deg(np.arctan2(
        np.einsum('tbi,bi->tb', direction, lat), np.einsum('tbi,bi->tb', direction, fwd),
    ))
    rows = []
    for i, trial in enumerate(trials):
        valid = np.isfinite(forward_mm[:, i])
        end = int(np.flatnonzero(valid)[-1])
        settled = valid & (t >= args.ramp_s)
        if settled.sum() < 2:
            settled = valid
        f = forward_mm[settled, i]
        l = lateral_mm[settled, i]
        q = yaw_deg[settled, i]
        lengths = length_mm[settled, i]
        start = int(np.flatnonzero(settled)[0])
        duration = float(t[end] - t[start])
        valid_slip = slip_m_s[np.isfinite(slip_m_s[:, i]), i]
        valid_clearance = clearance_m[np.isfinite(clearance_m[:, i]), i]
        body_v = body_vel[start:end, i, 0] * 1000.0
        row = {
            **asdict(trial),
            'terminated': bool(np.isfinite(failure_time_s[i])),
            'termination_time_s': float(failure_time_s[i]) if np.isfinite(failure_time_s[i]) else None,
            'guard_reasons': guard_reasons[i],
            'valid_duration_s': float(t[end]),
            'net_forward_mm': float(forward_mm[end, i]),
            'mean_forward_mm_s_after_ramp': float((f[-1] - f[0]) / duration) if duration > 0 else None,
            'body_speed_mae_mm_s_after_ramp': float(np.mean(np.abs(body_v - args.command_mm_s))) if len(body_v) else None,
            'lateral_rms_mm_after_ramp': float(np.sqrt(np.mean(l**2))),
            'max_lateral_mm': float(np.max(np.abs(lateral_mm[valid, i]))),
            'end_lateral_mm': float(lateral_mm[end, i]),
            'end_heading_deg': float(heading_deg[end, i]),
            'max_heading_abs_deg': float(np.max(np.abs(heading_deg[valid, i]))),
            'yaw_peak_to_peak_deg': np.ptp(q, axis=0).tolist(),
            'length_peak_to_peak_mm': np.ptp(lengths, axis=0).tolist(),
            'inner_gap_peak_to_peak_mm': np.ptp(gap_mm[settled, i], axis=0).tolist(),
            'max_sampled_branch_tension_n': float(tension_n[valid, i].max()),
            'adjacent_yaw_phase_deg': stride_phase(q, t[settled], args.period_s),
            'adjacent_length_phase_deg': stride_phase(lengths, t[settled], args.period_s),
            'min_clearance_mm': float(valid_clearance.min() * 1000.0) if len(valid_clearance) else None,
            'mean_slip_mm_s': float(valid_slip.mean() * 1000.0) if len(valid_slip) else None,
        }
        rows.append(row)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / 'fixed_wave_traces.npz', t_s=t, plate_xyz_m=plate_xyz, yaw_deg=yaw_deg,
        lengths_mm=length_mm, servo_deg=servo_deg, action=normalized_action, body_vel=body_vel,
        inner_gap_mm=gap_mm, branch_tension_n=tension_n,
        forward_mm=forward_mm, lateral_mm=lateral_mm, heading_deg=heading_deg,
        clearance_m=clearance_m, slip_m_s=slip_m_s, termination_s=failure_time_s,
    )
    summary = {
        'schema': 'six_segment_fixed_waves_v1',
        'scope': 'deterministic open-loop wave probes, physical simulation',
        'urdf': str(args.urdf.resolve()),
        'urdf_sha256': sha256(args.urdf.read_bytes()).hexdigest(),
        'source_sha256': source_hashes,
        'hardware': hardware.to_dict(),
        'segment_count': 6,
        'action_mode': task.action_mode,
        'episode_attempt_s': args.seconds,
        'command_mm_s': args.command_mm_s,
        'physics_dt_s': env.physics_dt,
        'policy_dt_s': env.policy_dt,
        'solver': env.c.plate_solver,
        'device': str(env.device),
        'wheel_radius_m': env.c.wheel_radius_m,
        'wheel_half_width_m': env.c.wheel_half_width_m,
        'active_wheels': int(env.wheel_active.sum().item()),
        'elements_per_strip': args.elements,
        'settle_ticks': args.settle_ticks,
        'wave_period_s': args.period_s,
        'wave_ramp_s': args.ramp_s,
        'tendon_phase_offset_deg': args.tendon_offset_deg,
        'phase_order': 'physics tail to head, sin(2*pi*t/period + index*phase)',
        'wall_s': time.perf_counter() - t0,
        'trials': rows,
    }
    (args.out / 'fixed_wave_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8',
    )
    if rigid_flex_poses is not None:
        np.savez_compressed(
            args.out / 'rigid_flex_poses.npz',
            poses=rigid_flex_poses, t_s=t, wheel_spin_rad_s=wheel_spin, servo_deg=servo_deg,
            nodes=env.c.nodes.cpu().numpy(), transforms=env.c.transforms.cpu().numpy(),
            mounts=env.c.mounts.cpu().numpy(), wheel_active=env.c.wheel_active.cpu().numpy(),
            plate_names=env.c.mechanical.plate_names, strip_width_m=env.c.parameters['strip_width_m'],
        )
    if teacher_obs is not None:
        accepted = [i for i, row in enumerate(rows) if not row['terminated'] and
                    (row['mode'] == 'neutral' or row['net_forward_mm'] > 0)]
        np.savez_compressed(
            args.out / 'teacher_delta.npz', observation=teacher_obs[:, accepted],
            action=normalized_action[:, accepted].astype(np.float32), est_target=teacher_est[:, accepted],
            time_s=t[:-1], cycle=np.floor(t[:-1] / args.period_s + 1e-9).astype(int),
            trial_index=accepted, mode=np.array([rows[i]['mode'] for i in accepted]),
            terrain=np.array([rows[i]['terrain'] for i in accepted]),
            net_forward_mm=np.array([rows[i]['net_forward_mm'] for i in accepted]),
            urdf_sha256=summary['urdf_sha256'], schema='six_segment_v8_delta_teacher_v1',
            action_mode=task.action_mode, delta_step_scale=task.delta_step_scale,
            yaw_limit_deg=hardware.yaw_action_limit_deg, tendon_limit_deg=hardware.servo_max_deg,
            vx_max_mm_s=task.vx_max_mm_s, wz_max_rad_s=task.wz_max_rad_s,
        )
    if args.plot:
        plot_results(args.out, summary, t, forward_mm, lateral_mm, heading_deg, yaw_deg, length_mm)
    return summary


def plot_results(
    out: Path, summary: dict, t: np.ndarray, forward: np.ndarray, lateral: np.ndarray,
    heading: np.ndarray, yaw: np.ndarray, lengths: np.ndarray,
) -> None:
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    modes = {'neutral': 'Neutral', 'yaw_only': 'Yaw wave', 'tendon_only': 'Contraction wave', 'mixed': 'Combined waves'}
    for terrain in dict.fromkeys(row['terrain'] for row in summary['trials']):
        rows = [(i, row) for i, row in enumerate(summary['trials']) if row['terrain'] == terrain]
        trial_ids = [i for i, _ in rows]
        f_min = float(np.nanmin(forward[:, trial_ids]))
        f_max = float(np.nanmax(forward[:, trial_ids]))
        f_pad = max(1.0, 0.05 * (f_max - f_min))
        lat_bound = max(1.0, float(np.nanmax(np.abs(lateral[:, trial_ids])))) * 1.05
        fig, axes = plt.subplots(len(rows), 4, figsize=(14, max(2, len(rows)) * 2.1), squeeze=False)
        fig.suptitle(f'Six segments · {terrain} · fixed-wave reference', fontsize=15)
        for plot_row, (i, record) in zip(axes, rows):
            traj_ax, hd_ax, yaw_ax, len_ax = plot_row
            traj_ax.plot(forward[:, i], lateral[:, i], color='#005f73', linewidth=1.5)
            traj_ax.axhline(0, color='#7d8591', linewidth=0.6, linestyle='--')
            traj_ax.set_xlim(f_min - f_pad, f_max + f_pad)
            traj_ax.set_ylim(-lat_bound, lat_bound)
            traj_ax.set_aspect('equal', adjustable='box')
            traj_ax.set_title(f"{modes[record['mode']]} ({record['phase_deg']:+g}°)")
            traj_ax.set_xlabel('Forward (mm)')
            traj_ax.set_ylabel('Lateral (mm)')
            hd_ax.plot(t, heading[:, i], color='#005f73', linewidth=1.4)
            hd_ax.set_ylabel('Heading (°)')
            yaw_ax.plot(t, yaw[:, i], linewidth=1.0)
            yaw_ax.set_ylabel('Five yaw joints (°)')
            len_ax.plot(t, lengths[:, i] - lengths[0, i], linewidth=1.0)
            len_ax.set_ylabel('Six length changes (mm)')
            for ax in (hd_ax, yaw_ax, len_ax):
                ax.set_xlabel('Time (s)')
                if record['terminated']:
                    ax.axvline(record['termination_time_s'], color='#aa4337', linewidth=1, linestyle='--')
            for ax in plot_row:
                ax.grid(alpha=0.18)
                ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / f'fixed_wave_{terrain}.png', dpi=140)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urdf', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--terrains', nargs='+', choices=TERRAIN_NAMES, default=['hard'])
    parser.add_argument('--modes', nargs='+', choices=['neutral', 'yaw_only', 'tendon_only', 'mixed'],
                        default=['neutral', 'yaw_only', 'tendon_only', 'mixed'])
    parser.add_argument('--phase-deg', nargs='+', type=float, default=[90.0])
    parser.add_argument('--tendon-offset-deg', type=float, default=0.0)
    parser.add_argument('--yaw-deg', type=float, default=20.0)
    parser.add_argument('--yaw-test-limit-deg', type=float, help='Symmetric limit verified for this simulation test')
    parser.add_argument('--tendon-deg', type=float, default=15.0, help='Peak pull angle from the vertical origin')
    parser.add_argument('--period-s', type=float, default=4.0)
    parser.add_argument('--ramp-s', type=float, default=2.0)
    parser.add_argument('--seconds', type=float, default=10.0)
    parser.add_argument('--command-mm-s', type=float, default=100.0)
    parser.add_argument('--physics-dt', type=float, default=0.001)
    parser.add_argument('--elements', type=int, default=8)
    parser.add_argument('--settle-ticks', type=int, default=60)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    parser.add_argument('--solver', default='segment_lu', choices=('segment_lu', 'fused_cuda'))
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--save-poses', action='store_true', help='Save complete plate and beam poses for 3D playback')
    parser.add_argument('--save-teacher', action='store_true', help='Save compatible V8 observation history and delta actions for imitation')
    args = parser.parse_args()
    float_args = (*args.phase_deg, args.period_s, args.seconds, args.ramp_s, args.tendon_offset_deg,
                  args.yaw_deg, args.tendon_deg, args.command_mm_s, args.physics_dt)
    if not all(math.isfinite(x) for x in float_args):
        parser.error('Wave and time settings must be finite')
    if min(args.period_s, args.physics_dt) <= 0 or args.ramp_s < 0 or args.seconds < 0.1:
        parser.error('Invalid wave or time settings')
    steps_per_sensor = 0.02 / args.physics_dt
    if steps_per_sensor < 1 or abs(steps_per_sensor - round(steps_per_sensor)) > 1e-9:
        parser.error('Physics dt must divide the 20 ms sensor step')
    if abs(args.seconds / 0.1 - round(args.seconds / 0.1)) > 1e-9:
        parser.error('Duration must be a multiple of the 100 ms policy step')
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Choose an empty --out directory for this run')
    trials = [
        Trial(terrain, mode, phase, args.yaw_deg if mode in ('yaw_only', 'mixed') else 0.0,
              args.tendon_deg if mode in ('tendon_only', 'mixed') else 0.0)
        for terrain in args.terrains
        for mode in args.modes
        for phase in ([0.0] if mode == 'neutral' else args.phase_deg)
    ]
    print(f'Initialising {len(trials)} trials on {args.device}', flush=True)
    summary = run_trials(args, trials)
    for row in summary['trials']:
        print(f"{row['terrain']:8s} {row['mode']:12s} {row['phase_deg']:+g}° "
              f"forward={row['net_forward_mm']:.1f} mm, max lateral={row['max_lateral_mm']:.1f} mm, "
              f"max heading={row['max_heading_abs_deg']:.1f}°, guards={row['guard_reasons']}")


if __name__ == '__main__':
    main()
