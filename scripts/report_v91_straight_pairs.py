#!/usr/bin/env python3
"""Archive all physical cases, paired differences, and uncensored gait outcomes."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

from report_v91_direction_pair import csv_out, flat_score, load


METRICS = ('max_abs_lateral_first_2m_mm', 'time_to_2m_s', 'projected_speed_mae_mm_s',
           'net_yaw_deg_per_m_steady', 'lateral_40s_mm', 'forward_m')
PIPES = ('pipe_standard', 'pipe_offset_minus20', 'pipe_offset_plus20', 'pipe_standard_45s')


def straight(root, labels):
    rows = []
    for path in sorted((root / 'straight').glob('*/summary.json')):
        data = load(path)
        assert data['actual_solver'] == 'fused_cuda'
        for row in data['rows']:
            motion = row.pop('straight', {})
            assert not row['fork_valid'] or row['paired_state'], row
            assert not row['fork_valid'] or motion or row['recenter'] and not row['recenter']['settled'], row
            rows.append(row | motion | {'scenario': path.parent.name})
    assert len(rows) == 40 * len(labels), len(rows)
    paired, outcomes = [], []
    for speed in sorted({r['speed_mm_s'] for r in rows}):
        at_speed = [r for r in rows if r['speed_mm_s'] == speed]
        for subset, source in (('all', at_speed), ('direct', [r for r in at_speed if r['fork_s'] == 0]),
                               ('after_turn', [r for r in at_speed if r['fork_s'] > 0])):
            by = {arm: {r['scenario']: r for r in source if r['arm'] == arm} for arm in labels}
            reach = {arm: dict(total=len(scenes), reached=sum(bool(r.get('reached_2m')) for r in scenes.values()),
                               guards=sum(bool(r['failure']) for r in scenes.values())) for arm, scenes in by.items()}
            outcomes.append(dict(speed_mm_s=speed, subset=subset, outcomes=reach))
            comparisons = [('paired', 'frozen')] + ([('control', 'frozen'), ('paired', 'control')] if 'control' in labels else [])
            for arm, baseline in comparisons:
                changes = []
                for scene, a in by[arm].items():
                    b = by[baseline][scene]
                    assert a['paired_state'] == b['paired_state']
                    changes.append(dict(scenario=scene, arm=arm, baseline=baseline, speed_mm_s=speed, subset=subset,
                                        both_reached=bool(a.get('reached_2m') and b.get('reached_2m')),
                                        **{k: flat_score(a, b, k) for k in METRICS}))
                metrics = {}
                for key in METRICS:
                    valid = [p[key] for p in changes if p[key] is not None]
                    metrics[key] = dict(n=len(valid), denominator=len(changes), mean=mean(valid) if valid else None,
                                        median=median(valid) if valid else None, lower=sum(v < 0 for v in valid))
                paired.append(dict(speed_mm_s=speed, subset=subset, arm=arm, baseline=baseline,
                                   metrics=metrics, cases=changes))
    return dict(comparisons=paired, outcomes=outcomes), rows


def gait(root, labels):
    rows = []
    for path in sorted((root / 'gait').glob('*/summary.json')):
        data = load(path)
        assert data['actual_solver'] == 'fused_cuda'
        for row in data['rows']:
            rows.append(row | {'scenario': path.parent.name})
    assert len(rows) == 36 * len(labels), len(rows)
    groups = {}
    for arm in labels:
        for klass in ('snake', 'mixed', 'extension_dominant', 'undetermined', 'failed_before_fork'):
            group = []
            for row in rows:
                if row['arm'] != arm:
                    continue
                state = row.get('gait')
                prefix = state['prefix']['gait'] if state else 'failed_before_fork'
                if prefix == klass:
                    group.append(row)
            status = [r['gait'] for r in group if 'gait' in r]
            groups[f'{arm}_{klass}'] = dict(cases=len(group), detected_changes=sum(s['first_detected_change_s'] is not None for s in status),
                                          postfork_guards=sum(bool(r['failure']) and r['fork_valid'] for r in group),
                                          at_least_three_retained_cycles=sum(s['sustained_cycles'] >= 3 for s in status))
    return groups, rows


def regressions(root, labels):
    rows, summary = [], {}
    for arm in labels:
        base = root / 'regression' / arm
        extension = load(base / 'extension_verification.json')
        assert extension['actual_solver'] == 'fused_cuda'
        formal, long = (Path(extension[k]) for k in ('formal', 'long'))
        evaluation = load(formal / 'open_summary.json')
        assert evaluation['plate_solver_actual'] == 'fused_cuda' and evaluation['seed'] == 907
        records = evaluation['results']
        ss = dict(open_guards=sum(r['guard_failed'] for r in records),
                  natural_pass=sum(r['terrain'] != 0 and not r['failed'] for r in records),
                  natural_total=sum(r['terrain'] != 0 for r in records))
        assert len(records) == 35 and ss['natural_total'] == 12
        rows.extend(dict(arm=arm, suite='formal_open', **r) for r in records)
        long_rows = load(long / 'open_summary.json')['results']
        rows.extend(dict(arm=arm, suite='long_open', **r) for r in long_rows)
        assert any(r['track'] == 'hard_profile_+1' for r in long_rows)
        for key in PIPES:
            directory = base / key if key.endswith('_45s') else formal / key
            data = load(directory / 'eval_v6_summary.json')
            assert data['plate_solver'] == 'fused_cuda' and data['seed'] == 907 and data['segments'] == 6
            assert len(data['results']) == (5 if 'offset' in key else 15)
            rows.extend(dict(arm=arm, suite=key, **r) for r in data['results'])
            ss[key] = dict(passed=sum(r['exited_pipe'] for r in data['results']), total=len(data['results']),
                           guards=sum(r['failed'] for r in data['results']))
        summary[arm] = ss
    return summary, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--labels', nargs='+', choices=('frozen', 'control', 'paired'), required=True)
    args = p.parse_args()
    root, labels = args.root, args.labels
    motion, straight_rows = straight(root, labels)
    modes, gait_rows = gait(root, labels)
    regression, regression_rows = regressions(root, labels)
    summary = dict(straight=motion, gait=modes, regression=regression,
                   claim_scope='matched equal-budget comparison' if 'control' in labels else 'continuation trend')
    (root / 'comparison.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    csv_out(root / 'straight-cases.csv', straight_rows)
    csv_out(root / 'straight-pairs.csv', [row for c in motion['comparisons'] for row in c['cases']])
    csv_out(root / 'gait-cases.csv', gait_rows)
    csv_out(root / 'regression-cases.csv', regression_rows)


if __name__ == '__main__':
    main()
