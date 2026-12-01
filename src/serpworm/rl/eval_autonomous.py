"""Deterministic autonomous-policy evaluation with world trajectories and pipe portals."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, fields as dc_fields, replace
import json
import math
from pathlib import Path

import numpy as np
import torch

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.physics.pipe_geometry import (
    PIPE_TYPE_BEND90,
    PIPE_TYPE_L_DUCT,
    PIPE_TYPE_SCURVE,
    PIPE_TYPE_STRAIGHT,
    PIPE_TYPE_TAPER,
    PIPE_TYPE_TRIPLE_WAVE,
    PIPE_TYPE_UTURN,
    PIPE_TYPE_Z_DUCT,
    make_bend90_pipe,
    make_off_pipe,
    make_right_angle_duct,
    make_scurve_pipe,
    make_straight_pipe,
    make_taper_pipe,
    make_triple_wave_pipe,
    make_uturn_pipe,
    make_z_duct,
    pipe_arc_progress_np,
)
from serpworm.rl.world_model import build_autonomous_model_from_ckpt

__all__ = ['EVAL_V6_TRACKS', 'EVAL_V7_CURVED_TRACKS', 'EVAL_V8_DIVERSE_TRACKS', 'evaluate_autonomous_v6', 'main']


@dataclass(frozen=True)
class _Track:
    name: str
    speed_mm_s: float
    turn_rad_s: float = 0.0
    regime: int = 0
    terrain: int = 0
    ground: tuple[float, ...] | None = None
    pipe: list[float] | None = None
    wall: tuple[float, ...] | None = None
    post_pipe_soil: bool = False

    @property
    def command(self) -> tuple[float, float, float]:
        return self.speed_mm_s * 1e-3, self.turn_rad_s, float(self.speed_mm_s == 0.0)


def _tracks(use_v8: bool, use_curved: bool) -> tuple[_Track, ...]:
    hard = _Track('open_hard_140', 140.0)
    if use_v8:
        return (
            hard,
            _Track('open_hard_turn_L', 95.0, turn_rad_s=0.20),
            _Track('straight_tight_218', 125.0, regime=1, pipe=make_straight_pipe(-1.0, -2.50, 0.109)),
            _Track('straight_wide_296', 145.0, regime=1, pipe=make_straight_pipe(-1.0, -2.60, 0.148)),
            _Track('bend90_long_L', 125.0, regime=2, pipe=make_bend90_pipe(-1.0, -1.35, 0.56, 0.124, L_exit=1.10)),
            _Track('scurve_long_L', 125.0, regime=3, pipe=make_scurve_pipe(-1.0, -1.30, 0.56, 65.0, 0.124, L_exit=1.05)),
            _Track('right_angle_L_duct', 115.0, regime=4, pipe=make_right_angle_duct(-1.0, -1.45, 0.256, 0.245, L_exit=1.10)),
            _Track('uturn_180_L', 125.0, regime=5, pipe=make_uturn_pipe(-1.0, -1.32, 0.54, 0.126, L_exit=1.05)),
            _Track('taper_308_to_220', 125.0, regime=6, pipe=make_taper_pipe(-1.0, -1.32, 0.68, 0.154, 0.110, 0.95)),
            _Track('double_L_Z_duct', 115.0, regime=7, pipe=make_z_duct(-1.0, -1.42, 0.70, 0.264, 0.250, L_exit=0.95)),
            _Track('triple_wave_long', 125.0, regime=8, pipe=make_triple_wave_pipe(-1.0, -1.26, 0.54, 56.0, 0.126, L_exit=0.90)),
            _Track('gravel_100', 105.0, regime=9, terrain=3, ground=(0.02, -0.02, 0.009, 24.0, 24.0)),
            _Track('grass_100', 105.0, regime=9, terrain=4, ground=(-0.03, 0.02, 0.012, 10.0, 10.0)),
            _Track('soft_soil_100', 105.0, regime=9, terrain=2, ground=(0.0, 0.0, 0.0, 10.0, 10.0)),
            _Track('carpet_100', 105.0, regime=9, terrain=1, ground=(0.0, 0.0, 0.0, 10.0, 10.0)),
        )
    turn = _Track('open_hard_turn_L', 90.0, turn_rad_s=0.20)
    if use_curved:
        straight = make_straight_pipe(-1.05, -2.00, 0.118)
        return (
            hard,
            turn,
            _Track('straight_3zone_soil', 130.0, regime=1, pipe=straight, post_pipe_soil=True),
            _Track('straight_3zone_open', 155.0, regime=1, pipe=straight),
            _Track('bend90_arc_L', 120.0, regime=2, pipe=make_bend90_pipe(-1.0, -1.38, 0.50, 0.122)),
            _Track('scurve_arc_L', 120.0, regime=3, pipe=make_scurve_pipe(-1.0, -1.32, 0.52, 65.0, 0.122)),
            _Track('right_angle_L_duct', 110.0, regime=4, pipe=make_right_angle_duct(-1.0, -1.48, 0.256, 0.245)),
            _Track('soft_soil_100', 100.0, regime=5, terrain=2),
            _Track('carpet_100', 100.0, regime=5, terrain=1),
        )
    wall = (0.0, 0.018, -1.10, -2.05, 3200.0)
    return (
        hard,
        turn,
        _Track('pipe_3zone_soil', 130.0, regime=1, wall=wall, post_pipe_soil=True),
        _Track('pipe_3zone_open', 155.0, regime=1, wall=wall),
        _Track('soft_soil_100', 100.0, regime=3, terrain=2),
        _Track('carpet_100', 100.0, regime=3, terrain=1),
    )


EVAL_V6_TRACKS = tuple(track.name for track in _tracks(False, False))
EVAL_V7_CURVED_TRACKS = tuple(track.name for track in _tracks(False, True))
EVAL_V8_DIVERSE_TRACKS = tuple(track.name for track in _tracks(True, False))


def _select_tracks(
    cases: tuple[_Track, ...],
    requested: list[str] | tuple[str, ...] | None,
    forward_speed_mm_s: float | None,
) -> tuple[_Track, ...]:
    if requested:
        available = {track.name: track for track in cases}
        for track in cases:
            if track.pipe is not None and int(track.pipe[0]) in (
                PIPE_TYPE_BEND90, PIPE_TYPE_SCURVE, PIPE_TYPE_L_DUCT,
                PIPE_TYPE_UTURN, PIPE_TYPE_Z_DUCT, PIPE_TYPE_TRIPLE_WAVE,
            ):
                mirrored = track.pipe.copy()
                mirrored[7] *= -1.0
                right_name = track.name[:-2] + '_R' if track.name.endswith('_L') else track.name + '_R'
                available[right_name] = replace(track, name=right_name, pipe=mirrored)
        available['open_hard_stop'] = _Track('open_hard_stop', 0.0)
        available['open_hard_turn_R'] = replace(available['open_hard_turn_L'], name='open_hard_turn_R', turn_rad_s=-0.20)
        unknown = set(requested) - available.keys()
        if unknown:
            raise ValueError(f'Unknown tracks {sorted(unknown)}. Available: {", ".join(available)}')
        if len(requested) != len(set(requested)):
            raise ValueError('Track names must be unique.')
        cases = tuple(available[name] for name in requested)
    if forward_speed_mm_s is not None:
        if not math.isfinite(forward_speed_mm_s) or forward_speed_mm_s <= 0:
            raise ValueError('forward_speed_mm_s must be finite and positive.')
        cases = tuple(
            replace(track, speed_mm_s=forward_speed_mm_s)
            if track.pipe is None and track.wall is None and track.turn_rad_s == 0.0 and track.speed_mm_s > 0
            else track
            for track in cases
        )
    return cases


def _shift_pipe_approach(track: _Track, actual_head_x: float) -> _Track:
    # Preserve the legacy approach length, measured from the leading plate, for longer models.
    shift = actual_head_x - (-0.83)
    if track.pipe is not None:
        pipe = track.pipe.copy()
        pipe[3] += shift
        pipe[4] += shift
        return replace(track, pipe=pipe)
    if track.wall is not None:
        y, width, entry_x, exit_x, stiffness = track.wall
        return replace(track, wall=(y, width, entry_x + shift, exit_x + shift, stiffness))
    return track


@dataclass(frozen=True)
class _Portal:
    xy: tuple[float, float]
    forward: tuple[float, float]
    width: float
    z: float | None = None
    rectangular: bool = False

    def signed_distance(self, xyz: np.ndarray) -> np.ndarray:
        return (xyz[..., :2] - self.xy) @ np.asarray(self.forward)

    def contains(self, xyz: np.ndarray, margin_m: float = 0.005) -> np.ndarray:
        normal = (-self.forward[1], self.forward[0])
        lateral = (xyz[..., :2] - self.xy) @ np.asarray(normal)
        if self.z is None:
            return np.abs(lateral) <= self.width + margin_m
        if self.rectangular:
            return (
                (np.abs(lateral) <= self.width + margin_m)
                & (xyz[..., 2] >= -margin_m)
                & (xyz[..., 2] <= self.z + margin_m)
            )
        return np.hypot(lateral, xyz[..., 2] - self.z) <= self.width + margin_m


def _pipe_portals(track: _Track) -> tuple[_Portal, _Portal] | None:
    if track.wall is not None:
        y, width, entry_x, exit_x, _ = track.wall
        return _Portal((entry_x, y), (-1.0, 0.0), width), _Portal((exit_x, y), (-1.0, 0.0), width)
    if track.pipe is None:
        return None
    kind, y, radius, entry_x, x, bend_r, angle, sign, exit_length, z, _, outlet_radius = track.pipe
    inlet_position = (entry_x, y)
    outlet_direction = (-1.0, 0.0)
    rectangular = kind in (PIPE_TYPE_L_DUCT, PIPE_TYPE_Z_DUCT)
    if kind == PIPE_TYPE_STRAIGHT:
        outlet_position = (x, y)
    elif kind == PIPE_TYPE_BEND90:
        outlet_position = (x - bend_r, y + sign * (bend_r + exit_length))
        outlet_direction = (0.0, sign)
    elif kind == PIPE_TYPE_SCURVE:
        outlet_position = (
            x - 2.0 * bend_r * math.sin(angle) - exit_length,
            y + sign * 2.0 * bend_r * (1.0 - math.cos(angle)),
        )
    elif kind == PIPE_TYPE_L_DUCT:
        outlet_position = (x, y + sign * exit_length)
        outlet_direction = (0.0, sign)
    elif kind == PIPE_TYPE_UTURN:
        outlet_position = (x + exit_length, y + sign * 2.0 * bend_r)
        outlet_direction = (1.0, 0.0)
    elif kind == PIPE_TYPE_TAPER:
        outlet_position = (x - max(bend_r, 0.10) - exit_length, y)
    elif kind == PIPE_TYPE_Z_DUCT:
        outlet_position = (x - exit_length, y + sign * max(bend_r, 0.50))
    elif kind == PIPE_TYPE_TRIPLE_WAVE:
        phi = np.clip(angle, 0.1, 1.35)
        outlet_position = (x - 4.0 * bend_r * math.sin(phi) - exit_length, y)
    else:
        raise ValueError(f'Unsupported pipe type {kind}.')
    return (
        _Portal(inlet_position, (-1.0, 0.0), radius, z, rectangular),
        _Portal(outlet_position, outlet_direction, outlet_radius if kind == PIPE_TYPE_TAPER else radius, z, rectangular),
    )


def _forward_portal_crossings(xyz: np.ndarray, portal: _Portal) -> np.ndarray:
    distance = portal.signed_distance(xyz)
    advance = np.diff(distance, axis=0)
    crossing = (distance[:-1] <= 0.0) & (distance[1:] > 0.0)
    ratio = np.divide(-distance[:-1], advance, out=np.zeros_like(advance), where=crossing)
    crossing_points = xyz[:-1] + ratio[..., None] * np.diff(xyz, axis=0)
    return crossing & portal.contains(crossing_points)


def _pipe_completion(xyz: np.ndarray, plates: int, inlet: _Portal, outlet: _Portal, dt: float) -> dict:
    """Require observed forward crossings at both mouths and all model nodes downstream."""
    rigid = xyz[:, :plates]
    entrance = np.maximum.accumulate(_forward_portal_crossings(rigid, inlet), axis=0)
    exit_crossing = _forward_portal_crossings(rigid, outlet) & entrance
    exit_seen = np.maximum.accumulate(exit_crossing, axis=0)
    downstream = outlet.signed_distance(xyz[1:]).min(axis=1) >= 0.005
    completed_at = np.flatnonzero(downstream & exit_seen.all(axis=1))
    return {
        'entered_pipe': bool(entrance.any()),
        'inlet_crossed_plate_count': int(entrance[-1].sum()) if len(entrance) else 0,
        'outlet_crossed_plate_count': int(exit_seen[-1].sum()) if len(exit_seen) else 0,
        'exit_time_s': round((int(completed_at[0]) + 1) * dt, 3) if len(completed_at) else None,
        'final_tail_outlet_distance_mm': round(float(outlet.signed_distance(rigid[-1, 0]) * 1000.0), 2),
        'final_min_node_outlet_distance_mm': round(float(outlet.signed_distance(xyz[-1]).min() * 1000.0), 2),
    }


def _world_trajectory(plate_positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center_xy = plate_positions[..., :2].mean(axis=1)
    head_to_tail = plate_positions[:, -1, :2] - plate_positions[:, 0, :2]
    initial_forward = head_to_tail[0] / np.linalg.norm(head_to_tail[0]).clip(min=1e-9)
    lateral = np.asarray((-initial_forward[1], initial_forward[0]))
    travel = center_xy - center_xy[0]
    heading = np.unwrap(np.arctan2(head_to_tail[:, 1], head_to_tail[:, 0]))
    return 1000.0 * (travel @ initial_forward), 1000.0 * (travel @ lateral), np.degrees(heading - heading[0])


def _first_metre(forward_mm: np.ndarray, lateral_mm: np.ndarray, heading_deg: np.ndarray) -> dict:
    passed = np.flatnonzero(forward_mm >= 1000.0)
    if not len(passed):
        return {'reached_1m': False, 'max_abs_drift_first_1m_mm': None, 'heading_at_1m_deg': None}
    j = int(passed[0])
    fraction = (1000.0 - forward_mm[j - 1]) / (forward_mm[j] - forward_mm[j - 1])
    lateral = lateral_mm[j - 1] + fraction * (lateral_mm[j] - lateral_mm[j - 1])
    heading = heading_deg[j - 1] + fraction * (heading_deg[j] - heading_deg[j - 1])
    return {
        'reached_1m': True,
        'max_abs_drift_first_1m_mm': round(float(max(np.abs(lateral_mm[:j]).max(), abs(lateral))), 2),
        'heading_at_1m_deg': round(float(heading), 3),
    }


def _channel_ranges(yaw_rad: np.ndarray, length_mm: np.ndarray, selected: np.ndarray) -> dict:
    count = int(selected.sum())
    if count < 2:
        return {'valid_steps': count, 'yaw_peak_to_peak_deg': None, 'length_peak_to_peak_mm': None}
    return {
        'valid_steps': count,
        'yaw_peak_to_peak_deg': np.round(np.degrees(np.ptp(yaw_rad[selected], axis=0)), 2).tolist(),
        'length_peak_to_peak_mm': np.round(np.ptp(length_mm[selected], axis=0), 2).tolist(),
    }


def evaluate_autonomous_v6(
    ckpt_path: Path,
    out_dir: Path,
    seconds: float = 28.0,
    plate_solver: str | None = None,
    save_traj: bool = False,
    curved: bool | None = None,
    *,
    device: str | None = None,
    track_names: list[str] | tuple[str, ...] | None = None,
    seed: int = 7,
    forward_speed_mm_s: float | None = None,
    settle_ticks: int | None = None,
    mechanical_urdf: Path | None = None,
    action_group: str = 'all',
    require_plate_solver: bool = False,
    pipe_lateral_offset_mm: float | None = None,
) -> dict:
    """Evaluate any morphology recorded in an autonomous checkpoint."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('seconds must be finite and positive.')
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    hw_fields = {f.name for f in dc_fields(HardwareConfig)}
    hw = HardwareConfig(**{k: v for k, v in ckpt['hardware'].items() if k in hw_fields})
    if mechanical_urdf is not None:
        if not hw.mechanical_urdf:
            raise ValueError('A replacement URDF path requires a checkpoint trained with a mechanical URDF.')
        hw.mechanical_urdf = str(mechanical_urdf.resolve(strict=True))
    if action_group not in ('all', 'yaw', 'tendon'):
        raise ValueError(f'Unknown action group: {action_group}')
    t_fields = {f.name for f in dc_fields(AutonomousTaskConfig)}
    td = {k: v for k, v in ckpt['task'].items() if k in t_fields}
    td['episode_seconds'] = seconds + 5.0
    td['command_switch_s'] = 1e6
    task = AutonomousTaskConfig(**td)
    use_v8 = bool(task.diverse_v8 and curved is None)
    use_curved = bool((task.curved_pipes if curved is None else curved) and not use_v8)
    task.diverse_v8 = use_v8
    task.curved_pipes = use_curved
    if use_v8 or use_curved:
        hw.strip_node_contact = True
    command_scale = min(1.0, float(task.vx_max_mm_s) / 175.0) if hw.wheel_clutch_drag_nm > 0.0 else 1.0
    tracks = tuple(replace(track, speed_mm_s=track.speed_mm_s * command_scale) for track in _tracks(use_v8, use_curved))
    cases = _select_tracks(tracks, track_names, forward_speed_mm_s)
    if pipe_lateral_offset_mm is not None:
        if not math.isfinite(pipe_lateral_offset_mm) or any(c.pipe is None for c in cases):
            raise ValueError('A finite pipe offset requires analytical pipe tracks only.')
        offset = pipe_lateral_offset_mm * 1e-3
        cases = tuple(replace(c, name=f'{c.name}_pipe_offset_{pipe_lateral_offset_mm:+g}mm',
                              pipe=[c.pipe[0], c.pipe[1] + offset, *c.pipe[2:]]) for c in cases)
    n = len(cases)
    steps = round(seconds / task.policy_dt_s)
    if steps < 1:
        raise ValueError(f'seconds must cover at least one {task.policy_dt_s:g} s policy step.')
    solver = plate_solver or ('fused_cuda' if device.startswith('cuda') and task.n_segments in (5, 6) else 'segment_lu')
    settling = int(ckpt.get('settle_ticks', 120)) if settle_ticks is None else settle_ticks
    if settling < 1:
        raise ValueError('settle_ticks must be at least one.')
    env = AutonomousPhaseEnv(
        n=n, hardware=hw, task=task, dr=DomainRandConfig(enabled=False),
        device=device, plate_solver=solver, noise=False, forced_regime=0, seed=seed,
        settle_ticks=settling, lock_commands=True,
    )
    if require_plate_solver and env.c.plate_solver != solver:
        raise RuntimeError(f'Required solver {solver}, got {env.c.plate_solver}')
    plates = env.c.P
    model = build_autonomous_model_from_ckpt(ckpt, device=device)
    if model.frame_size != env.frame_size or model.action_size != env.action_size:
        raise ValueError(
            f'Checkpoint expects {model.frame_size} observations and {model.action_size} actions, '
            f'but the {plates // 2}-segment environment has {env.frame_size} and {env.action_size}.'
        )

    if plates != 10:
        cases = tuple(_shift_pipe_approach(case, float(env.c.x[i, plates - 1, 0])) for i, case in enumerate(cases))
    env.c.wall_cfg.copy_(env.c.x.new_tensor([0.0, 1e6, 1e6, -1e6, 0.0]).expand_as(env.c.wall_cfg))
    env.c.pipe_cfg.copy_(env.c.x.new_tensor([case.pipe or make_off_pipe() for case in cases]))
    env.regime_id.copy_(torch.tensor([case.regime for case in cases], device=device))
    env.post_pipe_soil.copy_(torch.tensor([case.post_pipe_soil for case in cases], device=device))
    env.cmd.copy_(env.c.x.new_tensor([case.command for case in cases]))
    terrain_ids = torch.tensor([case.terrain for case in cases], device=device)
    env._apply_terrain_ids(terrain_ids != 0, terrain_ids)
    uneven = torch.tensor([case.ground is not None for case in cases], device=device)
    for i, case in enumerate(cases):
        if case.wall is not None:
            env.c.wall_cfg[i] = env.c.x.new_tensor(case.wall)
        if case.ground is not None:
            env.c.ground_geom[i] = env.c.x.new_tensor(case.ground)
    if bool(uneven.any()):
        env.c.align_pose_to_ground(uneven)
    env.prev_pipe_arc.copy_(env._pipe_arc_body(env.c.x[:, :plates]))
    _, _, _, _, packet = env._read_sensors(torch.ones(n, device=device, dtype=torch.bool))
    env.history.copy_(env._build_frame(packet)[:, None, :])
    obs = env.history.clone()

    channels = [
        'vx_mm_s', 'vy_mm_s', 'wz_rad_s', 'arc_speed_mm_s', 'yaw_rms_deg', 'ten_act',
        'wall_n', 'wall_peak_n', 'strip_wall_n', 'slip_mm_s', 'clearance_mm', 'strip_min_z_mm',
        'ratchet_lock_fraction',
    ]
    stats = torch.full((steps, n, len(channels)), torch.nan, dtype=torch.float64, device=device)
    raw_actions = torch.full((steps, n, env.action_size), torch.nan, device=device)
    applied_actions = torch.full_like(raw_actions, torch.nan)
    joint_angles = torch.full_like(raw_actions, torch.nan)
    segment_lengths = torch.full((steps, n, plates // 2), torch.nan, device=device)
    estimates = torch.full((steps, n, model.est_size), torch.nan, device=device)
    est_targets = torch.full_like(estimates, torch.nan)
    alive = torch.ones(n, device=device, dtype=torch.bool)
    valid = torch.zeros((steps, n), device=device, dtype=torch.bool)
    applied_commands = torch.full((steps, n, 3), torch.nan, dtype=torch.float64, device=device)
    entered = torch.zeros_like(valid)
    membership_left = torch.zeros_like(valid)
    first_failure = torch.full((n,), -1, device=device, dtype=torch.long)
    failure_reasons: list[list[str]] = [[] for _ in cases]
    portals = tuple(_pipe_portals(case) for case in cases)
    n_nodes = env.c.D if save_traj or any(portal is not None for portal in portals) else plates
    x_rec = torch.empty((steps + 1, n, n_nodes, 7), device=device, dtype=torch.float32)
    x_rec[0].copy_(env.c.x[:, :n_nodes])

    with torch.no_grad():
        for k in range(steps):
            act, est = model.action_with_estimate(obs)
            if action_group == 'yaw':
                act[:, :env.n_tendons] = 0.0
            elif action_group == 'tendon':
                act[:, env.n_tendons:] = 0.0
            obs, _, est_target, _, term, trunc, _, _, info = env.step(act)
            failed = alive & (term | trunc)
            for i in failed.nonzero().flatten().tolist():
                failure_reasons[i] = [
                    name for name, mask in env.last_guard_reasons.items() if bool(mask[i])
                ]
                if bool(trunc[i]):
                    failure_reasons[i].append('unexpected_episode_timeout')
            first_failure[failed] = k
            alive &= ~failed
            valid[k] = alive
            applied_commands[k, alive] = info['cmd_applied'][alive]
            entered[k] = info['in_pipe'] & alive
            membership_left[k] = info['post_pipe'] & alive
            x_rec[k + 1].copy_(torch.where(
                alive[:, None, None], env.c.x[:, :n_nodes], x_rec[k].to(env.c.x.dtype),
            ))
            if not bool(alive.any()):
                # Match the fixed trajectory shape without storing any reset episode samples.
                x_rec[k + 2:] = x_rec[k + 1]
                break
            stats[k, alive] = torch.stack((
                info['body_vel'][:, 0] * 1000.0, info['body_vel'][:, 1] * 1000.0,
                info['body_vel'][:, 2], info['arc_vel'] * 1000.0, info['yaw_rms_deg'], info['ten_act'],
                info['wall_mean_n'], info['wall_max_n'], info['strip_wall_mean_n'], info['slip'] * 1000.0,
                info['clearance'] * 1000.0, info['min_strip_z_m'] * 1000.0, info['ratchet_lock_pct'],
            ), dim=-1)[alive]
            raw_actions[k, alive] = act[alive].float()
            applied_actions[k, alive] = env.prev_action[alive].float()
            q = env._geometry()[3]
            joint_angles[k, alive] = torch.cat((env.c.servo, q), dim=-1)[alive].float()
            positions = env.c.x[:, :plates, :3]
            lengths = torch.linalg.vector_norm(positions[:, 1::2] - positions[:, 0::2], dim=-1)
            segment_lengths[k, alive] = (1000.0 * lengths[alive]).float()
            estimates[k, alive] = est[alive]
            est_targets[k, alive] = est_target[alive]

    x_all = x_rec.cpu().numpy()
    stats_h = dict(zip(channels, stats.cpu().numpy().transpose(2, 0, 1)))
    valid_h, in_pipe_h, post_membership_h = (item.cpu().numpy() for item in (valid, entered, membership_left))
    failure_h = first_failure.cpu().tolist()
    yaw = joint_angles[..., env.n_tendons:].cpu().numpy()
    length = segment_lengths.cpu().numpy()
    est_h, target_h = estimates.cpu().numpy(), est_targets.cpu().numpy()
    vx_scale_mm = max(50.0, task.vx_max_mm_s)
    results = []
    for i, case in enumerate(cases):
        count = int(valid_h[:, i].sum())
        valid_slice = slice(0, count)
        xyz = x_all[:count + 1, i, :, :3].astype(np.float64)
        forward, lateral, heading = _world_trajectory(xyz[:, :plates])
        failed_at = failure_h[i]

        def average(channel: str, selected: slice | np.ndarray = slice(steps // 4, None)) -> float | None:
            data = stats_h[channel][:, i][selected]
            data = data[np.isfinite(data)]
            return round(float(data.mean()), 4) if len(data) else None

        error = np.abs(stats_h['vx_mm_s'][valid_slice, i] - case.speed_mm_s)
        state_err = np.abs(est_h[valid_slice, i] - target_h[valid_slice, i])
        row = {
            'track': case.name,
            'command_vx_mm_s': case.speed_mm_s,
            'command_wz_rad_s': case.turn_rad_s,
            'failed': failed_at >= 0,
            'first_failure_s': round((failed_at + 1) * task.policy_dt_s, 3) if failed_at >= 0 else None,
            'failure_reasons': failure_reasons[i],
            'valid_seconds': round(count * task.policy_dt_s, 3),
            'net_fwd_mm': round(float(forward[-1]), 2),
            'heading_turn_deg': round(float(heading[-1]), 3),
            'mean_vx_mm_s': average('vx_mm_s'),
            'mean_wz_rad_s': average('wz_rad_s'),
            'vx_mae_mm_s': round(float(error.mean()), 3) if count else None,
            'mean_yaw_rms_deg': average('yaw_rms_deg'),
            'mean_ten_act': average('ten_act'),
            'mean_slip_mm_s': average('slip_mm_s'),
            'mean_ratchet_lock_fraction': average('ratchet_lock_fraction'),
            'min_clr_mm': round(float(stats_h['clearance_mm'][valid_slice, i].min()), 2) if count else None,
            'min_strip_z_mm': round(float(stats_h['strip_min_z_mm'][valid_slice, i].min()), 2) if count else None,
            'est_vx_mae_mm_s': round(float(state_err[:, 0].mean() * vx_scale_mm), 2) if count else None,
            'est_wall_mae': round(float(state_err[:, 3].mean()), 3) if count else None,
            'est_drag_mae': round(float(state_err[:, 5].mean()), 3) if count else None,
            'joint_and_length_ranges': _channel_ranges(yaw[:, i], length[:, i], valid_h[:, i]),
        }
        if portals[i] is None and case.turn_rad_s == 0.0:
            row.update(
                final_cross_track_mm=round(float(lateral[-1]), 2),
                rms_cross_track_mm=round(float(np.sqrt((lateral ** 2).mean())), 2),
                max_abs_cross_track_mm=round(float(np.abs(lateral).max()), 2),
                max_abs_heading_error_deg=round(float(np.abs(heading).max()), 3),
            )
            row.update(_first_metre(forward, lateral, heading))
        elif portals[i] is not None:
            inlet, outlet = portals[i]
            passage = _pipe_completion(xyz, plates, inlet, outlet, task.policy_dt_s)
            exit_time = passage['exit_time_s']
            inp = in_pipe_h[:, i]
            membership_left_track = post_membership_h[:, i] & ~inp
            pre = valid_h[:, i] & ~inp & ~np.maximum.accumulate(inp)
            post = valid_h[:, i] & (np.arange(1, steps + 1) * task.policy_dt_s >= exit_time - 1e-9) if exit_time is not None else np.zeros(steps, dtype=bool)
            row.update(passage)
            row.update(
                exited_pipe=exit_time is not None and failed_at < 0,
                membership_exit_seen=bool(membership_left_track.any()),
                pre_pipe_yaw_deg=average('yaw_rms_deg', pre),
                in_pipe_vx_mm_s=average('vx_mm_s', inp),
                in_pipe_arc_speed_mm_s=average('arc_speed_mm_s', inp),
                in_pipe_yaw_deg=average('yaw_rms_deg', inp),
                in_pipe_ten_act=average('ten_act', inp),
                in_pipe_wall_n=average('wall_n', inp),
                in_pipe_peak_wall_n=round(float(stats_h['wall_peak_n'][inp, i].max()), 3) if inp.any() else None,
                in_pipe_strip_wall_n=average('strip_wall_n', inp),
                in_pipe_slip_mm_s=average('slip_mm_s', inp),
                in_pipe_ratchet_lock_fraction=average('ratchet_lock_fraction', inp),
                post_pipe_vx_mm_s=average('vx_mm_s', post),
                post_pipe_yaw_deg=average('yaw_rms_deg', post),
                post_pipe_wz_rad_s=average('wz_rad_s', post),
                post_pipe_seconds=round(float(post.sum()) * task.policy_dt_s, 3),
                phases={
                    key: _channel_ranges(yaw[:, i], length[:, i], selected)
                    for key, selected in (('pre_pipe', pre), ('in_pipe', inp), ('post_exit', post))
                },
            )
            if case.pipe is not None:
                s_head, s_total = pipe_arc_progress_np(xyz[-1, plates - 1, :2], case.pipe)
                row.update(
                    head_arc_s_mm=round(1000.0 * s_head, 1),
                    pipe_total_mm=round(1000.0 * s_total, 1),
                    head_arc_pct=round(100.0 * s_head / s_total, 1),
                )
        results.append(row)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'checkpoint': str(ckpt_path),
        'include_q_err': bool(ckpt.get('include_q_err', False)),
        'frame_size': int(ckpt['frame_size']),
        'action_size': int(ckpt['action_size']),
        'segments': plates // 2,
        'rollout': int(ckpt.get('rollout', -1)),
        'seconds': seconds,
        'policy_dt_s': task.policy_dt_s,
        'physics_dt_s': task.physics_dt_s,
        'elements_per_strip': task.elements_per_strip,
        'settle_ticks': settling,
        'seed': seed,
        'device': str(device),
        'plate_solver': env.c.plate_solver,
        'pipe_lateral_offset_mm': pipe_lateral_offset_mm,
        'cumulative_samples': int(ckpt.get('samples', 0)),
        'noise': False,
        'action_group': action_group,
        'exit_definition': 'All plate centers pass both apertures forward, all model nodes reach 5 mm past the outlet, and no guard fails.',
        'results': results,
    }
    (out_dir / 'eval_v6_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    if save_traj:
        np.savez_compressed(
            out_dir / 'eval_v6_traj.npz',
            x=x_all[1:],
            initial_x=x_all[0],
            time_s=np.arange(1, steps + 1) * task.policy_dt_s,
            track_names=np.array([case.name for case in cases]),
            command=np.array([case.command for case in cases]),
            cmd_applied=applied_commands.cpu().numpy(),
            pipe_cfg=np.array([case.pipe or make_off_pipe() for case in cases]),
            wall_cfg=np.array([case.wall or (0.0, 1e6, 1e6, -1e6, 0.0) for case in cases]),
            valid=valid_h, in_pipe=in_pipe_h, post_pipe=post_membership_h,
            est_pred=est_h, est_tgt=target_h, raw_action=raw_actions.cpu().numpy(),
            applied_action=applied_actions.cpu().numpy(),
            tendon_angle_rad=joint_angles[..., :env.n_tendons].cpu().numpy(),
            yaw_joint_rad=yaw, segment_length_mm=length,
            strip_nodes=env.c.nodes.cpu().numpy(),
            transforms=env.c.transforms.cpu().numpy(),
            mounts=env.c.mounts.cpu().numpy(),
            anchors=env.c.anchors.cpu().numpy(),
            guides=env.c.guides.cpu().numpy(),
            fps=round(1.0 / task.policy_dt_s),
            **stats_h,
        )
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description='Evaluate autonomous SerpWorm policy in deterministic terrain and pipe tracks.')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=28.0)
    parser.add_argument('--save-traj', action='store_true')
    parser.add_argument('--curved', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--device')
    parser.add_argument('--plate-solver', choices=('segment_lu', 'fused_cuda'))
    parser.add_argument('--require-plate-solver', action='store_true')
    parser.add_argument('--pipe-lateral-offset-mm', type=float)
    parser.add_argument('--threads', type=int)
    parser.add_argument('--settle-ticks', type=int)
    parser.add_argument('--mechanical-urdf', type=Path, help='Path to the same URDF if it has moved since training')
    parser.add_argument('--action-group', choices=('all', 'yaw', 'tendon'), default='all')
    parser.add_argument('--tracks', nargs='+')
    parser.add_argument('--forward-speed-mm-s', type=float)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args(argv)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    res = evaluate_autonomous_v6(
        args.checkpoint, args.out, seconds=args.seconds, save_traj=args.save_traj, curved=args.curved,
        device=args.device, plate_solver=args.plate_solver, track_names=args.tracks, seed=args.seed,
        forward_speed_mm_s=args.forward_speed_mm_s, settle_ticks=args.settle_ticks,
        mechanical_urdf=args.mechanical_urdf, action_group=args.action_group,
        require_plate_solver=args.require_plate_solver, pipe_lateral_offset_mm=args.pipe_lateral_offset_mm,
    )
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
