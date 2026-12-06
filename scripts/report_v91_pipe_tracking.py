#!/usr/bin/env python3
"""Compare pipe tracking in common valid windows and report both completion deadlines."""

import argparse
import math
from pathlib import Path

import numpy as np

from report_v91_a_milestones import PIPE_GROUPS, read, save_csv


def load_group(folder, update, deadline):
    summary = read(folder / 'eval_v6_summary.json')
    assert summary['rollout'] == update and summary['cumulative_samples'] == update * 196608
    assert summary['seconds'] == deadline and summary['plate_solver'] == 'fused_cuda'
    assert summary['segments'] == 6 and summary['action_size'] == 17 and not summary['noise']
    with np.load(folder / 'eval_v6_traj.npz') as archive:
        keys = ('track_names', 'pipe_cfg', 'initial_x', 'command', 'cmd_applied', 'valid', 'in_pipe',
                'arc_speed_mm_s', 'vx_mm_s', 'wall_peak_n', 'wall_n')
        trace = {key: archive[key] for key in keys}
    assert trace['track_names'].tolist() == [r['track'] for r in summary['results']]
    return summary, trace


def filter_speed(speed, dt):
    alpha = 1 - math.exp(-dt / .25)
    value = np.zeros(speed.shape[1])
    filtered = np.empty_like(speed)
    for i, sample in enumerate(speed):
        value = value + alpha * (sample - value)
        filtered[i] = value
    return filtered


def speed_channels(trace, dt):
    curved_in_pipe = (trace['pipe_cfg'][:, 0] > 1.5) & trace['in_pipe']
    arc, body = trace['arc_speed_mm_s'], trace['vx_mm_s']
    raw = np.where(curved_in_pipe, arc, body)
    filtered = np.where(curved_in_pipe, filter_speed(arc, dt), filter_speed(body, dt))
    return raw, filtered


def speed_stats(raw, filtered, cmd):
    error = raw - cmd
    smooth_error = filtered - cmd
    return dict(actual_mm_s=float(raw.mean()), bias_mm_s=float(error.mean()),
                mae_mm_s=float(np.abs(error).mean()), filtered_mae_mm_s=float(np.abs(smooth_error).mean()),
                overspeed_mm_s=float(np.maximum(error, 0).mean()),
                underspeed_mm_s=float(np.maximum(-error, 0).mean()))


def contact_stats(trace, lane, mask, dt):
    if not mask.any():
        return {}
    return dict(peak_wall_n=float(trace['wall_peak_n'][mask, lane].max()),
                wall_load_integral_n_s=float(trace['wall_n'][mask, lane].sum()*dt))


def verify_extension(formal_folder, extended_folder, formal, extended):
    report, trace = formal
    more, longer = extended
    for key in ('seed', 'policy_dt_s', 'physics_dt_s', 'settle_ticks', 'exit_definition', 'pipe_lateral_offset_mm'):
        assert report[key] == more[key], key
    for key in ('track_names', 'pipe_cfg', 'initial_x', 'command'):
        np.testing.assert_array_equal(trace[key], longer[key])
    ticks = len(trace['valid'])
    for key in ('valid', 'cmd_applied'):
        np.testing.assert_array_equal(trace[key], longer[key][:ticks])
    with np.load(formal_folder/'eval_v6_traj.npz') as a, np.load(extended_folder/'eval_v6_traj.npz') as b:
        np.testing.assert_array_equal(a['x'], b['x'][:ticks])


def compare(formal_root, dest, updates, extended_root=None):
    rows, aggregates = [], []
    for group, count in PIPE_GROUPS.items():
        formal_paths = [formal_root/f'A{u}-formal-907'/group for u in updates]
        (a, x), (b, y) = [load_group(path, update, 36) for path, update in zip(formal_paths, updates)]
        settings = ('seed', 'policy_dt_s', 'physics_dt_s', 'settle_ticks', 'exit_definition', 'pipe_lateral_offset_mm')
        assert all(a[k] == b[k] for k in settings) and len(a['results']) == len(b['results']) == count
        dt = a['policy_dt_s']
        for key in ('track_names', 'pipe_cfg', 'initial_x', 'command'):
            np.testing.assert_array_equal(x[key], y[key])
        common = x['valid'] & y['valid'] & x['in_pipe'] & y['in_pipe']
        np.testing.assert_array_equal(x['cmd_applied'][common], y['cmd_applied'][common])
        extended = [None, None]
        if extended_root is not None:
            for j, (update, original) in enumerate(zip(updates, ((a,x),(b,y)))):
                path = extended_root/f'A{update}'/group
                extended[j] = load_group(path, update, 45)
                verify_extension(formal_paths[j], path, original, extended[j])
        channels = [speed_channels(trace, dt) for trace in (x,y)]
        good = {update: [] for update in updates}
        for i, track in enumerate(x['track_names']):
            mask = common[:, i]
            for j, (update, trace, report, (raw, filtered)) in enumerate(zip(updates, (x,y), (a,b), channels)):
                short = report['results'][i]
                row = dict(suite=group, track=str(track), rollout=update, command_mm_s=trace['command'][i,0]*1000,
                           passed_36s=short['exited_pipe'], guard_36s=short['failed'],
                           common_in_pipe_s=float(mask.sum()*dt), exit_time_36s=short['exit_time_s'],
                           passed_45s=None, guard_45s=None, exit_time_45s=None)
                if mask.any():
                    row.update(speed_stats(raw[mask,i],filtered[mask,i],trace['cmd_applied'][mask,i,0]*1000))
                    row.update({f'{k}_common': v for k,v in contact_stats(trace,i,mask,dt).items()})
                in_pipe = trace['valid'][:,i] & trace['in_pipe'][:,i]
                row.update({f'{k}_36s': v for k,v in contact_stats(trace,i,in_pipe,dt).items()})
                if extended[j] is not None:
                    ext_report, ext_trace = extended[j]
                    long = ext_report['results'][i]
                    row.update(passed_45s=long['exited_pipe'], guard_45s=long['failed'], exit_time_45s=long['exit_time_s'])
                    in_pipe = ext_trace['valid'][:,i] & ext_trace['in_pipe'][:,i]
                    row.update({f'{k}_45s': v for k,v in contact_stats(ext_trace,i,in_pipe,dt).items()})
                rows.append(row)
                good[update].append(row)
        for update, cases in good.items():
            scored = [r for r in cases if r['common_in_pipe_s'] > 0]
            values = {f'case_mean_{key}': float(np.mean([r[key] for r in scored])) if scored else None
                      for key in ('bias_mm_s','mae_mm_s','filtered_mae_mm_s','overspeed_mm_s','underspeed_mm_s','peak_wall_n_common')}
            aggregates.append(dict(suite=group, rollout=update, cases=len(cases), speed_scored=len(scored),
                                   passed_36s=sum(r['passed_36s'] for r in cases), guards_36s=sum(r['guard_36s'] for r in cases),
                                   passed_45s=sum(r['passed_45s'] for r in cases) if extended_root else None,
                                   guards_45s=sum(r['guard_45s'] for r in cases) if extended_root else None, **values))
    dest.mkdir(parents=True, exist_ok=True)
    save_csv(dest/'pipe-tracking-cases.csv', rows)
    save_csv(dest/'pipe-tracking-suites.csv', aggregates)
    print(f'{len(rows)} checkpoint/case rows', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('formal', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--candidate-update', type=int, required=True)
    p.add_argument('--extended', type=Path)
    args = p.parse_args()
    compare(args.formal, args.out, (600,args.candidate_update), args.extended)
