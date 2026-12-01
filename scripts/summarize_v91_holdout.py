#!/usr/bin/env python3
"""Build an evidence table from a full V9.1 independent replay, with no pass claim."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from serpworm.rl.eval_autonomous import _Track, _pipe_completion, _pipe_portals


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def need(condition, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def open_groups(folder: Path) -> tuple[dict, dict]:
    o = load(folder / 'open_summary.json')
    need(o['plate_solver_actual']=='fused_cuda', 'Unexpected open-ground solver')
    rows = o['results']
    groups = {'hard':[], 'natural':[], 'dynamic':[], 'pressure':[]}
    need(len(rows)==35 and len({r['track'] for r in rows})==35, 'Expected the complete 35-case open-ground suite')
    with np.load(folder / 'open_traces.npz') as raw:
        need(raw['track_names'].tolist()==[r['track'] for r in rows], 'Open trace case order mismatch')
        dt = o['policy_dt_s']
        all_valid, motion, actions = raw['valid'], raw['motion'], raw['cmd_applied']
        for i,r in enumerate(rows):
            valid = all_valid[:,i]
            count = int(valid.sum())
            need(np.all(valid[:count]) and count==r['valid_steps'], 'Valid episode prefix mismatch')
            samples = motion[:count,i,:3]
            need(np.isfinite(samples).all() and np.isfinite(actions[:count,i]).all(), 'Invalid accepted samples')
            if 'dynamic' in r:
                groups['dynamic'].append(r)
                continue
            k = min(count, round(6./dt))
            if count > k:
                np.testing.assert_allclose(np.mean(samples[k:,0])*1000,r['mean_vx_mm_s'],atol=.001)
                np.testing.assert_allclose(np.mean(samples[k:,2]-actions[k:count,i,1]),r['wz_bias_rad_s'],atol=1.e-6)
            kind = 'natural' if r['terrain']!=0 else 'pressure' if r['pressure_test'] else 'hard'
            groups[kind].append(r)
    need({k:len(v) for k,v in groups.items()} == {'hard':19,'natural':12,'dynamic':2,'pressure':2}, 'Open case composition differs')
    return o, groups


def summarize(folder: Path) -> dict:
    files = ['open_summary.json','open_traces.npz']
    o, groups = open_groups(folder)
    pipes = {}
    for group, size in (('pipe_standard',15),('pipe_offset_minus20',5),('pipe_offset_plus20',5)):
        paths = [f'{group}/eval_v6_summary.json',f'{group}/eval_v6_traj.npz']
        files.extend(paths)
        p = load(folder / paths[0])
        need(p['segments']==6 and p['action_size']==17 and p['plate_solver']=='fused_cuda' and
             p['seed']==o['seed'] and p['cumulative_samples']==o['cumulative_samples'], 'Pipe provenance mismatch')
        rows = p['results']
        need(len(rows)==size and len({r['track'] for r in rows})==size, f'{group} scenario count mismatch')
        with np.load(folder / paths[1]) as raw:
            need(raw['track_names'].tolist()==[r['track'] for r in rows], f'{group} trace case order mismatch')
            valid, x, x0, geometry = raw['valid'], raw['x'], raw['initial_x'], raw['pipe_cfg']
            nplates = p['segments'] * 2
            for lane,r in enumerate(rows):
                count = int(valid[:,lane].sum())
                need(valid[:count,lane].all() and math.isclose(count*o['policy_dt_s'],r['valid_seconds'],abs_tol=.001),
                     f'{group} valid prefix mismatch')
                xyz = np.concatenate((x0[None,lane,:,:3], x[:count,lane,:,:3]), axis=0).astype(np.float64)
                portals = _pipe_portals(_Track(r['track'], r['command_vx_mm_s'], pipe=geometry[lane].tolist()))
                need(portals is not None and np.isfinite(xyz).all(), f'{group} missing geometry or invalid positions')
                check = _pipe_completion(xyz, nplates, *portals, o['policy_dt_s'])
                need(all(r[key]==check[key] for key in ('exit_time_s','inlet_crossed_plate_count','outlet_crossed_plate_count')),
                     f'{group} saved passage disagrees with valid all-node trace')
                need(r['exited_pipe']==(check['exit_time_s'] is not None and not r['failed']),
                     f'{group} exit without eligible whole-body crossing')
        pipes[group] = {'total':size, 'passed':sum(r['exited_pipe'] for r in rows),
                        'guards':sum(r['failed'] for r in rows), 'results':rows}
    def describe_group(cases):
        speeds = [r['mean_vx_mm_s'] for r in cases if 'mean_vx_mm_s' in r]
        return {'total':len(cases), 'failed':sum(r['failed'] for r in cases),
                'guard_failures':sum(r['guard_failed'] for r in cases),
                'failure_reasons':dict(Counter(reason for r in cases for reason in r['failure_reasons'])),
                'median_reportable_vx_mm_s':median(speeds) if speeds else None, 'results':cases}

    return {'scope':'one arm; no A/B or deployment conclusion',
            'arm':o['reward_arm'],'samples':o['cumulative_samples'],'stage':o['stage'],'eval_seed':o['seed'],
            'actual_solver':o['plate_solver_actual'], 'checksums':{p:digest(folder / p) for p in files},
            'open':{k:describe_group(v) for k,v in groups.items()},
            'pipes':pipes}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    s = summarize(a.results)
    a.out.write_text(json.dumps(s,indent=2,allow_nan=False),encoding='utf-8')
    for name, rows in s['open'].items():
        print(f'{name} failures {rows["failed"]}/{rows["total"]} ({rows["guard_failures"]} guards)')
    for name, rows in s['pipes'].items():
        print(f'{name} whole-body passage {rows["passed"]}/{rows["total"]} ({rows["guards"]} guards)')


if __name__ == '__main__':
    main()
