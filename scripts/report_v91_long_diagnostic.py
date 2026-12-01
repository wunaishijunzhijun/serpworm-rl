#!/usr/bin/env python3
"""Write a per-case long trajectory trend as immutable checkpoints arrive."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FIELDS = (
    'arm', 'rollout', 'samples', 'track', 'command_vx_mm_s', 'command_wz_rad_s',
    'mean_vx_mm_s', 'net_forward_mm', 'failed', 'guard_failed',
    'reached_1m', 'reached_2m', 'max_abs_drift_first_1m_mm', 'max_abs_drift_first_2m_mm',
    'heading_at_1m_deg', 'heading_at_2m_deg', 'wz_bias_rad_s', 'wz_mae_rad_s',
    'final_heading_error_deg', 'max_abs_heading_error_deg',
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    root = p.parse_args().root
    docs = []
    for directory in root.glob('samples_*/*'):
        if (directory/'finished').is_file():
            doc = json.loads((directory/'open_summary.json').read_text(encoding='utf-8'))
            if (doc['plate_solver_actual']!='fused_cuda' or not doc['long_diagnostic']
                    or doc['steady_seconds']!=40 or doc['seed']!=907 or len(doc['results'])!=7
                    or directory.name!=doc['reward_arm']
                    or directory.parent.name!=f'samples_{doc["cumulative_samples"]}'):
                raise ValueError(f'Incompatible trajectory in {directory}')
            docs.append(doc)
    path = root/'trend.csv'
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        w.writeheader()
        for doc in sorted(docs, key=lambda d:(d['cumulative_samples'],d['reward_arm'])):
            for row in doc['results']:
                w.writerow(row | {'rollout':doc['rollout'],'samples':doc['cumulative_samples'],'arm':doc['reward_arm']})
    tmp.replace(path)
    print(f'{len(docs)} verified 40 s diagnostic bundles: {path}')


if __name__ == '__main__':
    main()
