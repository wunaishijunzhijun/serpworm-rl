#!/usr/bin/env python3
"""Aggregate actual per-regime sampling and reward coverage to a matched milestone."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median


def summarize(arm_dir: Path, target: int) -> dict:
    forwards = defaultdict(list)
    totals, eligible, replaced, count, previous = defaultdict(Counter), Counter(), Counter(), Counter(), 0
    records: dict[int, dict] = {}
    snapshots = [*sorted(arm_dir.glob('progress_before_resume_*.json')), arm_dir/'train'/'progress.json']
    for p in snapshots:
        for entry in json.loads(p.read_text(encoding='utf-8'))['history']:
            s = entry['samples']
            if s > target:
                continue
            if s in records and records[s] != entry:
                raise ValueError(f'{arm_dir.name}: conflicting progress records at {s}')
            records[s] = entry
    for sample in sorted(records):
        r = records[sample]
        stage = str(r['stage'])
        batch = sum(r['task_sample_counts'].values())
        if sample-previous != batch or not batch or r['plate_solver_actual'] != 'fused_cuda':
            raise ValueError(f'{arm_dir.name}: sample gap, miscount or solver fallback ending at {sample}')
        possible = r['open_yaw_eligible_samples']
        enabled = r['open_yaw_replacement_enabled']
        replacement = possible if enabled else 0
        open_ground = sum(r['task_sample_counts'].get(s,0) for s in ('open_hard','natural_terrain'))
        if (not 0 <= possible <= open_ground or enabled != (arm_dir.name == 'B')
                or not math.isclose(replacement/batch, r['open_yaw_replacement_fraction'], abs_tol=1e-9)):
            raise ValueError(f'{arm_dir.name}: out-of-scope replacement samples ending at {sample}')
        previous = sample
        totals[stage].update(r['task_sample_counts'])
        eligible[stage] += possible
        replaced[stage] += replacement
        count[stage] += batch
        if 'sps' in r:
            forwards[stage].append(float(r['sps']))
    if previous != target:
        raise ValueError(f'{arm_dir.name}: requested {target:,} samples, logs prove {previous:,}')
    strata = {}
    for stage in sorted(count):
        open_ground = sum(totals[stage][s] for s in ('open_hard','natural_terrain'))
        strata[stage] = {'samples': count[stage], 'regimes': dict(totals[stage]),
                         'open_ground_fraction': open_ground/count[stage],
                         'eligible_samples': eligible[stage],
                         'replacement_samples': replaced[stage], 'replacement_fraction': replaced[stage]/count[stage],
                         'replacement_fraction_on_open_ground': replaced[stage]/open_ground if open_ground else None,
                         'median_samples_per_second': median(forwards[stage]) if forwards[stage] else None}
    return {'samples': previous, 'stage_coverage': strata, 'replacement_samples': replaced.total()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('target', type=int)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = {arm: summarize(args.run/arm,args.target) for arm in 'AB'}
    if {k:v['samples'] for k,v in result['A']['stage_coverage'].items()} != {
        k:v['samples'] for k,v in result['B']['stage_coverage'].items()}:
        raise ValueError('Same sample target but different curriculum stage exposure')
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')


if __name__ == '__main__':
    main()
