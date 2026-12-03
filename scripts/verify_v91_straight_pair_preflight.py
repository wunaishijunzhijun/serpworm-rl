#!/usr/bin/env python3
"""Apply the predeclared sampling gate before starting either training arm."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def evaluate(directory):
    paths = {arm: directory / f'{arm}.json' for arm in ('legacy', 'off', 'on')}
    inputs = {arm: json.loads(path.read_text()) for arm, path in paths.items()}
    legacy, off, on = inputs.values()
    count = off['samples']
    a, b = off['counts'], on['counts']
    checks = {}
    checks['same_fused_cuda_budget'] = all(
        entry['solver'] == 'fused_cuda' and entry['samples'] == count and entry['mode'] == arm
        for arm, entry in inputs.items()
    ) and count >= 4096 * 480
    checks['disabled_trajectory_identity'] = legacy['trajectory_sha256'] == off['trajectory_sha256']
    checks['all_identical_before_first_boundary'] = len({entry['prefix_before_first_switch_sha256']
                                                        for entry in inputs.values()}) == 1
    checks['eligible_mask_exact'] = all(entry['counts']['inconsistent'] == 0 and entry['counts']['leaks'] == 0
                                        for entry in (off, on)) and a['eligible'] > 0
    checks['disabled_has_no_selections'] = a['selected'] == 0
    checks['finite_rewards'] = all(entry['counts']['numeric'] == 0 for entry in inputs.values())
    fraction = b['selected'] / max(1, b['eligible'])
    checks['selection_fraction'] = b['eligible'] >= 50 and .40 <= fraction <= .60

    rates = {}
    for key in ('hard', 'turn', 'stop', 'fast', 'pipe', 'turn_changes', 'stop_changes', 'guard'):
        # Absolute tolerances account for incidental reset timing on changed trajectories.
        maximum = .001 if key in ('turn_changes', 'stop_changes', 'guard') else .005
        rates[key] = {'off': a[key] / count, 'on': b[key] / count, 'tolerance': maximum}
    for band in ('low', 'mid', 'high', 'v70'):
        key = f'straight_{band}'
        old, new = a[key] / count, b[key] / count
        maximum = max(.0005, old * .20) if band == 'v70' else max(.001, old * .15)
        rates[key] = {'off': old, 'on': new, 'tolerance': maximum}
    for key, rate in rates.items():
        checks[f'coverage_{key}'] = abs(rate['off'] - rate['on']) <= rate['tolerance']

    windows = {band: {'off': a[f'full12_{band}'], 'on': b[f'full12_{band}']}
               for band in ('low', 'mid', 'high', 'v70')}
    for band, row in windows.items():
        checks[f'full_windows_{band}'] = row['on'] - row['off'] >= 3
    checks['material_window_increase'] = sum(windows[key]['on'] - windows[key]['off']
                                              for key in ('low', 'mid', 'high')) >= 24
    return {'passed': all(checks.values()), 'checks': checks,
            'input_sha256': {arm: hashlib.sha256(path.read_bytes()).hexdigest() for arm, path in paths.items()},
            'samples_each': count, 'selection_fraction': fraction, 'counts': on['counts'],
            'coverage': rates, 'windows': windows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    result = evaluate(args.directory)
    (args.directory / 'gate.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)
    sys.exit(0 if result['passed'] else 1)
