#!/usr/bin/env python3
"""Compare the six-segment CAD dynamics in both FP64 solvers."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.physics.mechanical_urdf import hardware_for_urdf
from serpworm.physics.pipe_geometry import make_straight_pipe


CASES = ('release', 'yaw', 'tendon', 'mixed', 'gravel', 'pipe_contact')
TOLERANCES = {
    'position_m': 1e-7,
    'yaw_rad': 5e-6,
    'servo_rad': 1e-8,
    'segment_length_m': 1e-7,
    'tension_n': 1e-3,
    'wheel_support_n': 1e-3,
    'wall_contact_n': 1e-3,
    'observation': 2e-5,
    'reward': 2e-5,
}


def make_env(urdf, solver, graph, needle_clutch):
    base = (
        HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
        if needle_clutch else
        HardwareConfig.v5_realistic(tendon_pairing='independent_10d', terrain='hard', ratchet_backlash_deg=10.0)
    )
    hardware = hardware_for_urdf(urdf, base=base)
    hardware.strip_node_contact = True
    env = AutonomousPhaseEnv(
        n=len(CASES), hardware=hardware,
        task=AutonomousTaskConfig(
            n_segments=6, include_q_err=True, diverse_v8=True, action_mode='absolute', episode_seconds=5.0,
        ),
        dr=DomainRandConfig(enabled=False),
        device='cuda', plate_solver=solver, seed=41, noise=False,
        forced_regime=0, settle_ticks=60, lock_commands=True,
    )
    assert env.c.plate_solver == solver and env.action_size == 17
    assert env.c.wheel_count == 26 and env.c.S == 48 and env.c.E == 16
    assert env.steel_self_collision is not None
    if not graph:
        env.c.graph = None
        env.c.graph_steps = 0

    t = torch.zeros(env.n, device=env.device, dtype=torch.long)
    t[4] = 3
    env._apply_terrain_ids(torch.ones_like(t, dtype=torch.bool), t)
    env.c.ground_geom[4] = env.c.tensor([0.02, -0.02, 0.009, 24.0, 24.0])
    env.regime_id[-1] = 1
    # Introduce a pipe *after* graph capture and place the robot against the wall.
    env.c.pipe_cfg[-1] = env.c.tensor(make_straight_pipe(1.0, -2.0, 0.112, y0=0.04))
    env.cmd[:, 0] = 0.1
    env.cmd[:, 1:] = 0.0
    return env


def commanded_action(env, step):
    phase = step * env.policy_dt * (2.0 * math.pi / 4.0)
    tendon_wave = 0.5 + 0.5 * (env.c.tensor(range(6)) * (math.pi / 2) + phase).sin()
    yaw_wave = 0.5 * (env.c.tensor(range(5)) * (math.pi / 2) + phase).sin()
    action = torch.zeros_like(env.prev_action)
    # Pull, then let the first pair return to the exact vertical datum.
    action[0, :2] = 0.6 if step < 8 else 0.0
    action[2:, :12] = tendon_wave.repeat_interleave(2)
    action[1, 12:] = yaw_wave
    action[3:, 12:] = yaw_wave
    return action


def sample(env, output):
    position, _, _, yaw = env._geometry()
    segment = position[:, 1:env.n_plates:2, :3] - position[:, :env.n_plates:2, :3]
    return {
        'position_m': env.c.x[..., :3],
        'yaw_rad': yaw,
        'servo_rad': env.c.servo,
        'segment_length_m': segment.norm(dim=-1),
        'tension_n': env.c.tension,
        'wheel_support_n': env.c.support,
        'wall_contact_n': output[-1]['wall_max_n'],
        'observation': output[6],
        'reward': output[3],
    }


def compare(urdf, steps, needle_clutch=False):
    torch.set_num_threads(1)
    ref = make_env(urdf, 'segment_lu', graph=True, needle_clutch=needle_clutch)
    fused = make_env(urdf, 'fused_cuda', graph=True, needle_clutch=needle_clutch)
    eager = make_env(urdf, 'fused_cuda', graph=False, needle_clutch=needle_clutch)
    errors = {name: ref.c.tensor([0.0] * len(CASES)) for name in TOLERANCES}
    graph_errors = {name: err.clone() for name, err in errors.items()}
    peak_wall = 0.0
    peak_tension = 0.0
    peak_wheel = 0.0
    guard_events = []

    for step in range(steps):
        action = commanded_action(ref, step)
        reference, actual, uncaptured = (env.step(action) for env in (ref, fused, eager))
        for current in (actual, uncaptured):
            assert torch.equal(reference[4], current[4]), f'Guard termination mismatch at step {step}'
            assert torch.equal(reference[5], current[5]), f'Time limit mismatch at step {step}'
        for reason, flags in ref.last_guard_reasons.items():
            assert torch.equal(flags, fused.last_guard_reasons[reason]), f'{reason} mismatch at step {step}'
            assert torch.equal(flags, eager.last_guard_reasons[reason]), f'{reason} CUDA Graph mismatch'
            if flags.any():
                guard_events.append((step + 1, reason, [CASES[i] for i in flags.nonzero().flatten().tolist()]))
        x, y, z = sample(ref, reference), sample(fused, actual), sample(eager, uncaptured)
        for name in x:
            for lhs, rhs, accum in ((x, y, errors), (y, z, graph_errors)):
                diff = (lhs[name] - rhs[name]).reshape(len(CASES), -1).abs().amax(1)
                accum[name] = torch.maximum(accum[name], diff)
        peak_wall = max(peak_wall, x['wall_contact_n'][-1].item())
        peak_tension = max(peak_tension, x['tension_n'].amax().item())
        peak_wheel = max(peak_wheel, x['wheel_support_n'].amax().item())

    return {
        'steps': steps, 'needle_clutch': needle_clutch, 'tolerances': TOLERANCES, 'graph_atol': 1e-12,
        'max_abs_error': {k: dict(zip(CASES, v.tolist())) for k, v in errors.items()},
        'max_graph_abs_error': {k: dict(zip(CASES, v.tolist())) for k, v in graph_errors.items()},
        'reference_peak_pipe_n': peak_wall, 'reference_peak_tension_n': peak_tension,
        'reference_peak_wheel_n': peak_wheel, 'guard_events': guard_events,
        'release_servo_rad': float(fused.c.servo[0, :2].abs().amax()),
        'physics_failed': any(bool(env.c.failed) for env in (ref, fused, eager)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urdf', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--needle-clutch', action='store_true', help='Use the v9 calibrated contact preset')
    args = parser.parse_args()
    result = compare(args.urdf, args.steps, args.needle_clutch)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    assert not result['physics_failed']
    assert result['release_servo_rad'] == 0.0
    assert min(result[f'reference_peak_{field}_n'] for field in ('pipe', 'tension', 'wheel')) > 0.0
    for name, cases in result['max_abs_error'].items():
        assert max(cases.values()) <= TOLERANCES[name], (name, cases)
    for name, cases in result['max_graph_abs_error'].items():
        assert max(cases.values()) <= result['graph_atol'], (name, cases)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
