#!/usr/bin/env python3
"""Separate pipe time limits from forward commands in frozen-policy simulation."""

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from eval_six_v91_open_yaw import CAD_SHA256, OFFSET_PIPES, STANDARD_PIPES
from serpworm.physics.pipe_geometry import pipe_arc_progress_np
from serpworm.rl import eval_autonomous as evaluator


HORIZON = 50
DEADLINES = (24, 36, 40, 45, HORIZON)
PIPE_SPEED_CAP = 108.0


def plan_cases(cases, select):
    plan = []
    for offset, names in ((0, STANDARD_PIPES), (-20, OFFSET_PIPES), (20, OFFSET_PIPES)):
        for case in select(cases, names, None):
            speeds = [('nominal', case.speed_mm_s), ('108', PIPE_SPEED_CAP)]
            if offset == 0 and case.name.startswith(('scurve_', 'uturn_', 'double_L_', 'triple_wave_')):
                speeds.insert(1, ('mid', (case.speed_mm_s + PIPE_SPEED_CAP) / 2))
            for level, speed in speeds:
                label = f'{case.name}__offset_{offset:+d}__{level}'
                pipe = [case.pipe[0], case.pipe[1] + offset * 1e-3, *case.pipe[2:]]
                plan.append((replace(case, name=label, speed_mm_s=speed, pipe=pipe), case.name, offset, level))
    return plan


def crossing_time(points, gate, dt):
    hits = np.flatnonzero(evaluator._forward_portal_crossings(points, gate))
    if not len(hits):
        return None
    i = hits[0]
    a, b = gate.signed_distance(points[i:i+2])
    return float((i - a / (b - a)) * dt)


def collect(out, formal, report, plan):
    dt = report['policy_dt_s']
    prefix = round(36 / dt)
    rows, diff = [], []
    with np.load(out / 'eval_v6_traj.npz') as z:
        meta = {r['track']: r for r in report['results']}
        init, x, valid, commands, pipes = (z[k] for k in ('initial_x', 'x', 'valid', 'cmd_applied', 'pipe_cfg'))
        wall, inside, arcs = (z[k] for k in ('wall_peak_n', 'in_pipe', 'arc_speed_mm_s'))
        assert z['track_names'].tolist() == [case.name for case, *_ in plan]
        for offset, group in ((0, 'pipe_standard'), (-20, 'pipe_offset_minus20'), (20, 'pipe_offset_plus20')):
            with np.load(formal / group / 'eval_v6_traj.npz') as original:
                old_names = original['track_names'].tolist()
                old_init, old_pose, old_mask, old_cmd, old_pipe = (
                    original[k] for k in ('initial_x', 'x', 'valid', 'cmd_applied', 'pipe_cfg'))
            for i, (case, name, dx, level) in enumerate(plan):
                if dx != offset:
                    continue
                old_name = name if dx == 0 else f'{name}_pipe_offset_{dx:+g}mm'
                j = old_names.index(old_name)
                np.testing.assert_array_equal(init[i], old_init[j])
                np.testing.assert_array_equal(pipes[i], old_pipe[j])
                count = int(valid[:, i].sum())
                assert valid[:count, i].all() and not valid[count:, i].any()
                expected = np.broadcast_to(case.command, commands[:count, i].shape)
                np.testing.assert_allclose(commands[:count, i], expected, rtol=0, atol=1e-12)
                if level == 'nominal':
                    shared = valid[:prefix, i] & old_mask[:, j]
                    np.testing.assert_array_equal(commands[:prefix, i][shared], old_cmd[:, j][shared])
                    delta = float(np.max(np.abs(x[:prefix, i][shared, :, :3] - old_pose[:, j][shared, :, :3]))) if shared.any() else None
                    diff.append(dict(track=name, offset_mm=offset, prefix_exact=bool(delta == 0.0 and
                                     np.array_equal(valid[:prefix, i], old_mask[:, j])), maximum_prefix_xyz_error_m=delta))
                xyz = np.concatenate((init[None, i, :, :3], x[:count, i, :, :3]))
                inlet, outlet = evaluator._pipe_portals(replace(case, pipe=pipes[i].tolist()))
                head = xyz[:, 11]
                enter, leave = (crossing_time(head, gate, dt) for gate in (inlet, outlet))
                length = pipe_arc_progress_np(head[0, :2], pipes[i])[1]
                final = evaluator._pipe_completion(xyz, 12, inlet, outlet, dt)
                row = dict(track=name, offset_mm=offset, speed_level=level, command_mm_s=case.speed_mm_s,
                           pipe_length_m=length, head_enter_s=enter, head_out_s=leave,
                           whole_out_s=final['exit_time_s'], failure_s=meta[case.name]['first_failure_s'],
                           failure_reasons='|'.join(meta[case.name]['failure_reasons']))
                for deadline in DEADLINES:
                    ticks = round(deadline / dt)
                    t = min(ticks, count)
                    stopped = t != ticks
                    assessed = evaluator._pipe_completion(xyz[:t+1], 12, inlet, outlet, dt)
                    row[f'passed_{deadline}s'] = bool(assessed['exit_time_s'] is not None and not stopped)
                    row[f'plates_out_{deadline}s'] = assessed['outlet_crossed_plate_count']
                    sampling = inside[:t, i]
                    row[f'wall_peak_{deadline}s_n'] = float(wall[:t, i][sampling].max()) if sampling.any() else None
                    row[f'arc_speed_{deadline}s_mm_s'] = float(arcs[:t, i][sampling].mean()) if sampling.any() else None
                s36 = pipe_arc_progress_np(xyz[min(prefix, count), 0, :2], pipes[i])[0]
                row['tail_remaining_at_36s_mm'] = 1000 * (length - s36) if count >= prefix else None
                rows.append(row)
    with (out / 'pipe-budget-comparison.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / 'nominal-prefix-verification.json').write_text(json.dumps(diff, indent=2), encoding='utf-8')
    print(f'{len(rows)} pipe replays and {sum(r["prefix_exact"] for r in diff)}/{len(diff)} exact nominal prefixes', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'urdf', 'formal', 'out'):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    assert hashlib.sha256(args.urdf.read_bytes()).hexdigest() == CAD_SHA256
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    assert ckpt['rollout'] == 1000 and ckpt['samples'] == 196608000 and ckpt['action_size'] == 17
    assert np.isclose(0.8 * ckpt['task']['vx_max_mm_s'], PIPE_SPEED_CAP)
    original = evaluator._select_tracks
    plan = []

    def select(cases, requested, speed):
        plan.extend(plan_cases(cases, original))
        return tuple(row[0] for row in plan)

    with patch.object(evaluator, '_select_tracks', select):
        report = evaluator.evaluate_autonomous_v6(args.checkpoint, args.out, seconds=HORIZON,
                    device='cuda', plate_solver='fused_cuda', require_plate_solver=True, seed=907,
                    mechanical_urdf=args.urdf, save_traj=True)
    collect(args.out, args.formal, report, plan)


if __name__ == '__main__':
    main()
