#!/usr/bin/env python3
"""Publish physical trends and failure counts from verified evaluation artifacts."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


PIPE_GROUPS = {'pipe_standard': 15, 'pipe_offset_minus20': 5, 'pipe_offset_plus20': 5}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def split_hard(path, *, profiles_only=False):
    summary = read(path)
    assert summary['plate_solver_actual'] == 'fused_cuda'
    if not profiles_only:
        assert summary['long_diagnostic'] and summary['steady_seconds'] == 40.0
    identity = dict(arm=summary['reward_arm'], rollout=summary['rollout'], samples=summary['cumulative_samples'],
                    eval_seed=summary['seed'], heldout_floor='heldout_hard_floor_wheel_mu' in summary,
                    source=str(path))
    assert identity['rollout']*196608 == identity['samples']
    static, steps = [], []
    for row in summary['results']:
        common = identity | dict(track=row['track'], evaluated_seconds=row['duration_s'], failed=row['failed'],
                                 guard=row['guard_failed'], failure_reason='|'.join(row['failure_reasons']))
        if 'dynamic' in row:
            for phase in row['dynamic']:
                steps.append(common | phase)
            continue
        if profiles_only:
            continue
        full = row['full'] or {}
        steady = row['after_6s'] or {}
        static.append(common | dict(vx_cmd_mm_s=row['command_vx_mm_s'], wz_cmd_rad_s=row['command_wz_rad_s'],
                                    vx_full_mm_s=full.get('body_forward_mm_s'), vx_steady_mm_s=steady.get('body_forward_mm_s'),
                                    projected_forward_full_mm_s=full.get('start_projected_forward_mm_s'),
                                    projected_forward_steady_mm_s=steady.get('start_projected_forward_mm_s'),
                                    projected_lateral_full_mm_s=full.get('start_projected_lateral_mm_s'),
                                    projected_lateral_steady_mm_s=steady.get('start_projected_lateral_mm_s'),
                                    projected_distance_m=row['start_projection_m'], ground_path_m=row['ground_path_m'],
                                    first_1m_drift_mm=row['first_1m_max_abs_lateral_mm'],
                                    first_2m_drift_mm=row['first_2m_max_abs_lateral_mm'],
                                    reached_1m=row['first_1m_max_abs_lateral_mm'] is not None,
                                    reached_2m=row['first_2m_max_abs_lateral_mm'] is not None,
                                    net_chord_deg=row['net_chord_yaw_deg'], net_mean_axis_deg=row['net_mean_axis_yaw_deg'],
                                    net_mean_axis_deg_per_m=row['mean_axis_yaw_deg_per_body_forward_m'],
                                    steady_mean_axis_wz_rad_s=steady.get('mean_axis_yaw_rad_s'),
                                    across_shape_repeats=row['steady_shape_recurrence'],
                                    wz_response_s=row.get('wz_response_s'), wz_mae_rad_s=row.get('wz_mae_rad_s'),
                                    vx_loss_turn_mm_s=row.get('steady_speed_loss_vs_zero_yaw_mm_s')))
    assert len(static)==(0 if profiles_only else 7), path
    return static, steps


def formal(path):
    ground = read(path/'open_summary.json')
    assert ground['plate_solver_actual']=='fused_cuda' and not ground.get('long_diagnostic', False)
    nominal = dict(arm=ground['reward_arm'], rollout=ground['rollout'], samples=ground['cumulative_samples'],
                   eval_seed=ground['seed'])
    natural = [row for row in ground['results'] if row['terrain'] != 0]
    outcomes = [nominal | dict(suite='natural', episodes=len(natural), passed=sum(not row['failed'] for row in natural),
                               guards=sum(row['guard_failed'] for row in natural),
                               failures=dict(Counter(reason for row in natural for reason in row['failure_reasons'])),
                               source=str(path/'open_summary.json'))]
    for name, episodes in PIPE_GROUPS.items():
        source = path/name/'eval_v6_summary.json'
        report = read(source)
        assert report['plate_solver']=='fused_cuda' and report['segments']==6 and report['action_size']==17
        assert report['cumulative_samples']==nominal['samples'] and report['seed']==nominal['eval_seed']
        rows = report['results']
        assert len(rows)==episodes
        fails = Counter()
        for row in rows:
            if row['exited_pipe']:
                assert not row['failed']
            elif row['failed']:
                fails.update(row['failure_reasons'] or ['guard_reason_unavailable'])
            elif not row['entered_pipe']:
                fails['no_entry'] += 1
            elif row['outlet_crossed_plate_count'] < 12:
                fails['incomplete_plate_exit'] += 1
            else:
                fails['no_full_model_node_exit'] += 1
        outcomes.append(nominal | dict(suite=name, episodes=episodes, passed=sum(row['exited_pipe'] for row in rows),
                                       guards=sum(row['failed'] for row in rows), failures=dict(fails), source=str(source)))
    return outcomes


def save_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    normalized = [{k:json.dumps(v, separators=(',',':')) if isinstance(v,(dict,list)) else v for k,v in row.items()}
                  for row in rows]
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=keys)
        writer.writeheader()
        writer.writerows(normalized)
    temp.replace(path)


def run(args):
    fixed, dynamic, outcomes = [], [], []
    for path in args.long:
        f, d = split_hard(path)
        fixed.extend(f)
        dynamic.extend(d)
    for path in args.profiles:
        _, d = split_hard(path, profiles_only=True)
        dynamic.extend(d)
    for path in args.formal:
        outcomes.extend(formal(path))
    for path in args.pair:
        pair = read(path)
        assert pair['eval_seed']==907 and pair['cumulative_samples'] in (9830400,29491200,49152000)
        matching = [row for row in outcomes if row['samples']==pair['cumulative_samples'] and row['eval_seed']==907]
        for group in PIPE_GROUPS:
            expected = pair['pipes'][group]['passed']
            for row in (r for r in matching if r['suite']==group):
                assert row['passed']==expected[row['arm']] and row['episodes']==expected['episodes'], path
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('hard-fixed.csv',fixed), ('hard-dynamic.csv',dynamic), ('formal-outcomes.csv',outcomes)]:
        save_csv(args.out/name, rows)
    print(f'{len(fixed)} fixed, {len(dynamic)} dynamic phases, {len(outcomes)} formal suite summaries')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--long', type=Path, nargs='+', required=True, help='derived ground_motion_summary.json files')
    parser.add_argument('--profiles', type=Path, nargs='*', default=[], help='separate historic dynamic summaries')
    parser.add_argument('--formal', type=Path, nargs='*', default=[], help='formal evaluation directories')
    parser.add_argument('--pair', type=Path, nargs='*', default=[], help='audited paired.json files')
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
