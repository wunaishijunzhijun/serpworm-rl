#!/usr/bin/env python3
"""Verify matched A600 and later checkpoint replays and write comparison tables."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from measure_v91_ground_motion import whole_body_geometry
from report_v91_a_milestones import PIPE_GROUPS, formal, read, save_csv, split_hard


UPDATES = (600, 1500)
SEEDS = (907, 1707, 2707)


def paired_rows(baseline, final, keys, metrics, *, labels=('A600', 'A1500')):
    def index(rows):
        indexed = {tuple(row[key] for key in keys): row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f'Duplicate cases for {keys}')
        return indexed

    left, right = index(baseline), index(final)
    if left.keys() != right.keys():
        raise ValueError(f'Unmatched cases for {keys}')
    for case, base in left.items():
        row = dict(zip(keys, case))
        for name, source in zip(labels, (base, right[case])):
            row.update({f'{name}_{metric}': source.get(metric) for metric in metrics})
        yield row


def matched_archive(folders, *, group=None, updates=UPDATES):
    reports = []
    settings = []
    for folder, update in zip(folders, updates):
        if group is None:
            report = read(folder / 'open_summary.json')
            assert report['plate_solver_actual'] == 'fused_cuda' and report['reward_arm'] == 'A'
            assert report['stage'] == 3
            settings.append((report['seed'], report['policy_dt_s'], report.get('heldout_hard_floor_wheel_mu'),
                             report.get('steady_seconds', 20.0), report.get('speed_step', False), report['noise']))
        else:
            report = read(folder / group / 'eval_v6_summary.json')
            assert report['plate_solver'] == 'fused_cuda' and report['seconds'] == 36.0
            assert report['segments'] == 6 and report['action_size'] == 17
            assert len(report['results']) == PIPE_GROUPS[group]
            settings.append((report['seed'], report['policy_dt_s'], report['physics_dt_s'],
                             report['settle_ticks'], report['pipe_lateral_offset_mm'], report['exit_definition']))
        assert report['rollout'] == update and report['cumulative_samples'] == update * 196608
        reports.append(report)
    assert settings[0] == settings[1], folders
    data = [folder / 'open_traces.npz' if group is None else folder / group / 'eval_v6_traj.npz'
            for folder in folders]
    with np.load(data[0]) as a, np.load(data[1]) as b:
        np.testing.assert_array_equal(a['track_names'], b['track_names'])
        np.testing.assert_array_equal(a['time_s'], b['time_s'])
        if group is None:
            np.testing.assert_array_equal(a['plate_xyz_m'][0], b['plate_xyz_m'][0])
            shared = a['valid'] & b['valid']
            np.testing.assert_array_equal(a['cmd_applied'][shared], b['cmd_applied'][shared])
        else:
            for key in ('pipe_cfg', 'wall_cfg', 'initial_x', 'command'):
                np.testing.assert_array_equal(a[key], b[key])
    return reports


def speed_windows(folder):
    report = read(folder / 'open_summary.json')
    assert report['speed_step'] and report['steady_seconds'] == 40.0
    dt = report['policy_dt_s']
    rows = []
    with np.load(folder / 'open_traces.npz') as archive:
        names = archive['track_names'].tolist()
        assert names == ['hard_100_130_100', 'hard_130_direct']
        valid, motion, command, pose = (archive[key] for key in ('valid', 'motion', 'cmd_applied', 'plate_xyz_m'))
        assert valid.shape == (round(40 / dt), len(names))
        scheduled = (
            ((0, 4, 100), (4, 8, 100), (8, 12, 130), (12, 28, 130), (28, 32, 100), (32, 40, 100)),
            ((0, 4, 130), (4, 20, 130), (20, 40, 130)),
        )
        for i, track in enumerate(names):
            result = report['results'][i]
            assert result['track'] == track
            for start, end, target in scheduled[i]:
                a, b = round(start / dt), round(end / dt)
                complete = bool(valid[a:b, i].all())
                row = dict(seed=report['seed'], track=track, start_s=start, end_s=end, target_mm_s=target,
                           complete=complete, failed=result['failed'], failure_reasons=result['failure_reasons'])
                if complete:
                    np.testing.assert_allclose(command[a:b, i, 0], target * 1e-3, atol=1e-7, rtol=0)
                    np.testing.assert_array_equal(command[a:b, i, 1:], 0)
                    center, chord, axis, _ = whole_body_geometry(pose[a:b+1, i])
                    velocity = motion[a:b, i, 0] * 1000
                    left = np.array((-np.sin(chord[0]), np.cos(chord[0])))
                    row.update(mean_vx_mm_s=float(velocity.mean()), vx_mae_mm_s=float(np.abs(velocity-target).mean()),
                               net_mean_axis_deg=float(np.degrees(axis[-1]-axis[0])),
                               body_forward_m=float(velocity.sum()*dt/1000),
                               max_lateral_from_window_start_axis_mm=float(1000*np.abs((center-center[0]) @ left).max()))
                rows.append(row)
    return rows


def compare(root, dest, updates=UPDATES):
    pair = partial(paired_rows, labels=tuple(f'A{update}' for update in updates))
    verify = partial(matched_archive, updates=updates)

    def folders(suite, seed):
        paths = [root / f'A{update}-{suite}-{seed}' for update in updates]
        assert all((path / 'finished').is_file() for path in paths)
        return paths

    tables = {name: [] for name in ('hard-fixed', 'hard-dynamic', 'fast-straight', 'formal-open', 'pipe-cases',
                                    'formal-suites')}
    for seed in SEEDS:
        long = folders('long', seed)
        verify(long)
        (fixed_a, dynamic_a), (fixed_b, dynamic_b) = [split_hard(path / 'ground_motion_summary.json') for path in long]
        tables['hard-fixed'].extend(pair(fixed_a, fixed_b, ('eval_seed', 'track', 'vx_cmd_mm_s', 'wz_cmd_rad_s'),
            ('failed', 'guard', 'failure_reason', 'vx_steady_mm_s', 'projected_distance_m', 'first_1m_drift_mm',
             'first_2m_drift_mm', 'reached_2m', 'net_mean_axis_deg', 'net_mean_axis_deg_per_m',
             'steady_mean_axis_wz_rad_s', 'wz_response_s', 'wz_mae_rad_s')))
        tables['hard-dynamic'].extend(pair(dynamic_a, dynamic_b, ('eval_seed', 'track', 'start_s',
            'command_vx_mm_s', 'command_wz_rad_s', 'stop'), ('failed', 'guard', 'valid_steps', 'wz_response_s',
            'vx_response_s', 'joint_response_s', 'mean_wz_rad_s', 'wz_mae_rad_s', 'yaw_overshoot_rad_s',
            'mean_vx_mm_s', 'vx_mae_mm_s', 'mean_axis_yaw_error_deg',
            'net_mean_axis_yaw_deg', 'stop_path_mm', 'net_ground_displacement_mm', 'complete_stop_5s')))
        speed = folders('speed', seed)
        verify(speed)
        tables['fast-straight'].extend(pair(*map(speed_windows, speed), ('seed', 'track', 'start_s', 'end_s',
            'target_mm_s'), ('complete', 'failed', 'failure_reasons', 'mean_vx_mm_s', 'vx_mae_mm_s',
            'net_mean_axis_deg', 'body_forward_m', 'max_lateral_from_window_start_axis_mm')))

    nominal = folders('formal', 907)
    a, b = verify(nominal)
    assert len(a['results']) == len(b['results']) == 35
    tables['formal-open'].extend(pair(a['results'], b['results'], ('track', 'terrain'),
        ('failed', 'guard_failed', 'failure_reasons', 'first_failure_s', 'valid_steps', 'net_forward_mm',
         'mean_vx_mm_s', 'vx_mae_mm_s', 'mean_abs_vy_mm_s', 'mean_wz_rad_s', 'wz_mae_rad_s',
         'max_abs_drift_first_1m_mm', 'mean_slip_mm_s', 'mean_power_w', 'energy_per_forward_m_j',
         'normalized_action_saturation_fraction', 'yaw_joint_ranges_deg')))
    for group in PIPE_GROUPS:
        a, b = verify(nominal, group=group)
        for row in pair(a['results'], b['results'], ('track', 'command_vx_mm_s', 'command_wz_rad_s'),
                               ('exited_pipe', 'failed', 'failure_reasons', 'exit_time_s', 'inlet_crossed_plate_count',
                                'outlet_crossed_plate_count', 'final_min_node_outlet_distance_mm',
                                'final_tail_outlet_distance_mm', 'in_pipe_peak_wall_n', 'in_pipe_vx_mm_s',
                                'in_pipe_arc_speed_mm_s', 'in_pipe_slip_mm_s', 'min_strip_z_mm')):
            tables['pipe-cases'].append(dict(suite=group, **row))
    tables['formal-suites'].extend(pair(*map(formal, nominal), ('suite', 'eval_seed', 'episodes'),
                                              ('passed', 'guards', 'failures')))
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        save_csv(dest / f'{name}.csv', rows)
    print({name: len(rows) for name, rows in tables.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluation', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--candidate-update', type=int, default=UPDATES[1])
    args = parser.parse_args()
    if args.candidate_update <= UPDATES[0]:
        parser.error('candidate update must follow the baseline')
    compare(args.evaluation, args.out, (UPDATES[0], args.candidate_update))
