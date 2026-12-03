#!/usr/bin/env python3
"""Export verified milestone sample counts and command coverage from training records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from report_v91_direction_pair import csv_out, load


STEPS = 196608


def history(arm, phases, target):
    records = []
    for path in phases:
        part = load(path / 'progress.json')['history']
        for r in part:
            if r['rollout'] > target:
                break
            stage = dict(arm=arm, phase=path.name, rollout=r['rollout'], samples=r['samples'],
                         environment_samples_per_second=r['sps'], guards=r['guards'],
                         invalid_telemetry_steps=r['invalid_telemetry_steps'],
                         entropy_coefficient=r['entropy_coef_actual'], plate_solver=r['plate_solver_actual'],
                         training_return=r['mean_reward'], curriculum_samples=r['task_sample_counts'],
                         original_fast=r['fast_straight'])
            mark = r.get('straight_pairs')
            if mark:
                stage |= {key: value for key, value in mark.items() if key != 'bins'}
                stage |= {f'{band}_{metric}': value for band, bucket in mark['bins'].items() for metric, value in bucket.items()}
            else:
                stage.update(eligible=None, selected=0, second_half_valid_steps=0, completed_12s=0)
            records.append(stage)
    assert [r['rollout'] for r in records] == list(range(1201, target + 1))
    assert all(r['samples'] == r['rollout'] * STEPS and r['plate_solver'] == 'fused_cuda' for r in records)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--reused-control', type=Path, required=True)
    p.add_argument('--rollout', type=int, choices=(1300, 1450, 1700, 1950, 2200), required=True)
    args = p.parse_args()
    root, target = args.root, args.rollout
    out = root / f'evaluation-r{target}'
    out.mkdir(exist_ok=True)
    paired_phases = [root / 'paired-1200-1250', root / 'paired-1250-1300']
    if target > 1300:
        paired_phases.append(root / 'paired-1300-2200')
    paired = history('paired', paired_phases, target)
    control = history('control', [args.reused_control, root / 'control-1250-1300'], 1300)
    csv_out(out / 'training-coverage.csv', control + paired)
    fields = ('eligible', 'selected', 'second_half_valid_steps', 'completed_12s')
    summary = dict(target_rollout=target, samples_from_a1200=(target - 1200) * STEPS,
                   paired={key: sum(row[key] for row in paired) for key in fields},
                   control_samples=100 * STEPS, control_last_rollout=1300,
                   original_control_path=str(args.reused_control),
                   by_speed={band: {key: sum(row[f'{band}_{key}'] for row in paired)
                                    for key in ('straight_steps', 'second_half_steps', 'completed_12s')}
                             for band in ('low', 'mid', 'high', 'v70')})
    (out / 'training-coverage.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout='constrained')
    for label, data in (('Original', control), ('Longer commands', paired)):
        x = [r['rollout'] for r in data]
        for ax, key, title in zip(axes, ('training_return', 'completed_12s', 'environment_samples_per_second'),
                                  ('Training reward', 'Completed 12 s continuations / rollout', 'Samples / second')):
            ax.plot(x, [r[key] for r in data], label=label, lw=1)
            ax.set_ylabel(title)
            ax.grid(alpha=.25)
    axes[0].legend(loc='best')
    axes[-1].set_xlabel('Rollout')
    fig.savefig(out / 'training-coverage.png', dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    main()
