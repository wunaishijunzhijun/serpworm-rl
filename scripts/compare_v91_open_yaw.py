#!/usr/bin/env python3
"""Compare paired V9.1 A/B evaluation directories, with all failures retained."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def pairs(left, right, key='track'):
    one = {r[key]: r for r in left}
    two = {r[key]: r for r in right}
    if len(one) != len(left) or len(two) != len(right) or one.keys() != two.keys():
        raise ValueError('Pair case IDs are missing, duplicated or different')
    return [(one[k], two[k]) for k in one]


def count(a, b, field):
    return {'episodes': len(a), 'A': sum(bool(x.get(field)) for x in a), 'B': sum(bool(x.get(field)) for x in b)}


def numeric_delta(match, fields, valid):
    out = {}
    for key, mod in fields.items():
        usable = [(mod(a[key]), mod(b[key])) for a,b in match
                  if valid(a,b) and a.get(key) is not None and b.get(key) is not None]
        out[key] = {'paired_usable': len(usable), 'A_median': median(x for x,_ in usable) if usable else None,
                    'B_median': median(y for _,y in usable) if usable else None,
                    'median_paired_B_minus_A': median(y-x for x,y in usable) if usable else None}
    return out


def mirror_errors(matched_cases):
    """Compare outputs of opposite yaw commands within each arm, then pair by case."""
    keyed = {}
    for pair in matched_cases:
        row = pair[0]
        if row.get('command_wz_rad_s') and not row['pressure_test']:
            key = (row['track'].rsplit('_wz',1)[0], abs(row['command_wz_rad_s']))
            keyed.setdefault(key, {})[row['command_wz_rad_s']>0] = pair
    rows = []
    for (base, mag), directions in sorted(keyed.items()):
        if set(directions) != {False,True}:
            continue
        arms = {}
        for i, arm in enumerate('AB'):
            left, right = directions[True][i], directions[False][i]
            usable = not (left['failed'] or right['failed'])
            yaw_gap, vx_gap = None, None
            if usable and all('wz_bias_rad_s' in s and 'mean_vx_mm_s' in s for s in (left,right)):
                # Adding the signed biases is equivalent to adding the
                # signed actual yaw rates: the commanded values sum to zero.
                yaw_gap = abs(left['wz_bias_rad_s'] + right['wz_bias_rad_s'])
                vx_gap = abs(left['mean_vx_mm_s'] - right['mean_vx_mm_s'])
            arms[arm] = {'usable':usable,'abs_yaw_asymmetry_rad_s':yaw_gap,'abs_forward_asymmetry_mm_s':vx_gap,
                         'failed_directions': [s['track'] for s in (left,right) if s['failed']]}
        rows.append({'track_base':base,'abs_command_wz_rad_s':mag,**arms})
    return {
        'mirror_cases':rows,
        'metrics':numeric_delta([(r['A'],r['B']) for r in rows], {
            'abs_yaw_asymmetry_rad_s':lambda x:x, 'abs_forward_asymmetry_mm_s':lambda x:x,
        }, lambda a,b: a['usable'] and b['usable']),
    }


def gait_amplitudes(case):
    # Summarize typical channel excursions while retaining the full
    # per-channel values in the corresponding open case.
    fields = {'yaw_joint_ranges_deg':'median_yaw_joint_range_deg',
              'servo_ranges_deg':'median_servo_range_deg',
              'segment_length_ranges_mm':'median_segment_length_range_mm'}
    return case | {dst:median(case[src]) for src,dst in fields.items() if case.get(src)}


def audit(a, b):
    open_a, open_b = [read(d/'open_summary.json') for d in (a,b)]
    if open_a['cumulative_samples'] != open_b['cumulative_samples'] or open_a['stage'] != open_b['stage']:
        raise ValueError('A/B do not have the same training samples and curriculum stage')
    if open_a['seed'] != open_b['seed'] or any(x['plate_solver_actual'] != 'fused_cuda' for x in (open_a,open_b)):
        raise ValueError('Pair requires the same evaluation seed and actual fused_cuda')
    if [x['reward_arm'] for x in (open_a,open_b)] != ['A','B']:
        raise ValueError('Expected directories respectively from arm A and arm B')
    match = pairs(open_a['results'], open_b['results'])
    identity = lambda x: x
    eligible = lambda x,y: not (x['failed'] or y['failed'])
    groups = {}
    for kind, selected in (
        ('hard_straight', lambda x: x.get('command_wz_rad_s') == 0 and x['terrain']==0),
        ('hard_left', lambda x: x.get('command_wz_rad_s',0) > 0 and x['terrain']==0 and not x['pressure_test']),
        ('hard_right', lambda x: x.get('command_wz_rad_s',0) < 0 and x['terrain']==0 and not x['pressure_test']),
        ('natural', lambda x: x['terrain']!=0), ('pressure', lambda x: x['pressure_test']),
    ):
        m = [(gait_amplitudes(x),gait_amplitudes(y)) for x,y in match if selected(x)]
        groups[kind] = {
            'failures': count([x for x,_ in m], [y for _,y in m], 'failed'),
            'guard_failures': count([x for x,_ in m], [y for _,y in m], 'guard_failed'),
            'new_B_failures': [y['track'] for x,y in m if not x['failed'] and y['failed']],
            'recovered_in_B': [y['track'] for x,y in m if x['failed'] and not y['failed']],
            'physical_metrics': numeric_delta(m, {
                'wz_bias_rad_s': abs, 'wz_mae_rad_s': identity, 'max_abs_drift_first_1m_mm': identity,
                'vx_mae_mm_s': identity, 'vx_overshoot_mm_s': identity, 'mean_vx_mm_s': identity,
                'energy_per_forward_m_j': identity, 'median_abs_curvature_per_m': identity,
                'estimated_wz_mae_rad_s': identity, 'normalized_action_saturation_fraction': identity,
                'median_yaw_joint_range_deg': identity, 'median_servo_range_deg': identity,
                'median_segment_length_range_mm': identity,
            }, eligible),
        }
    dynamics = [{
        'track': x['track'], 'A_failed': x['failed'], 'B_failed': y['failed'],
        'phase_pairs': [{'A': v, 'B': w} for v,w in pairs(x['dynamic'],y['dynamic'],key='start_s')],
    } for x,y in match if 'dynamic' in x]
    pipes = {}
    for label in ('pipe_standard', 'pipe_offset_minus20', 'pipe_offset_plus20'):
        pa,pb = [read(d/label/'eval_v6_summary.json') for d in (a,b)]
        for x in (pa,pb):
            if (x['cumulative_samples'] != open_a['cumulative_samples'] or x['plate_solver'] != 'fused_cuda'
                or x['seed'] != open_a['seed'] or x['segments'] != 6 or x['action_size'] != 17):
                raise ValueError(f'Pipe protocol mismatch: {label}')
        m = pairs(pa['results'], pb['results'])
        pipes[label] = {
            'passed': count(pa['results'], pb['results'], 'exited_pipe'),
            'guard_failures': count(pa['results'], pb['results'], 'failed'),
            'new_B_non_passages': [y['track'] for x,y in m if x['exited_pipe'] and not y['exited_pipe']],
            'conditional_metrics': numeric_delta(m, {'exit_time_s':identity, 'in_pipe_peak_wall_n':identity,
                'post_pipe_vx_mm_s':identity, 'post_pipe_wz_rad_s':abs}, lambda x,y:x['exited_pipe'] and y['exited_pipe']),
            'paired_cases': [{'A':x,'B':y} for x,y in m],
        }
    primary = [(groups['hard_straight'],key) for key in ('wz_bias_rad_s','max_abs_drift_first_1m_mm')]
    primary.extend((groups[key],'wz_mae_rad_s') for key in ('hard_left','hard_right'))
    changes = [g['physical_metrics'][key] for g,key in primary]
    signal = 'indeterminate' if any(m['paired_usable']==0 for m in changes) else (
        'favorable_on_primary_metrics' if all(m['median_paired_B_minus_A']<0 for m in changes) else 'mixed_or_no_gain')
    return {'cumulative_samples':open_a['cumulative_samples'], 'stage':open_a['stage'], 'eval_seed':open_a['seed'],
            'primary_signal':signal, 'final_acceptance':'requires matched baseline variability and independent training seeds',
            'open_groups':groups, 'mirrored_tracking':mirror_errors(match), 'dynamics':dynamics, 'pipes':pipes,
            'open_paired_cases':[{'A':x,'B':y} for x,y in match]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('A',type=Path); p.add_argument('B',type=Path); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); report=audit(a.A,a.B)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(f'{report["cumulative_samples"]}: {report["primary_signal"]}; {a.out}')


if __name__=='__main__':
    main()
