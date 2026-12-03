#!/usr/bin/env python3
"""Train the paired A1300 experiment, or the approved A1300–A2200 continuation."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from check_v91_direction_run import meta
from verify_v91_straight_pair_preflight import evaluate


STEPS = 196608
ROOT = Path(__file__).resolve().parents[1]
FIXED_INPUTS = {
    'anchor': '5d763006148c6e3266e1d8cb145fdfa5b799b603990ccf312a1544c419a45c27',
    'control1250': '4240b64363d9df455fa5916797b34dbd4f349278f642689ac988ea0d4f446052',
    'urdf': '9b4438b73013b114a323a699216fa3777e4db02a198ca73c96f1b42eeddf9d3b',
}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def physics_config(path):
    cfg = read(path)
    cfg['task'].pop('open_straight_pair_fraction', None)
    for key in ('rollouts', 'target_samples'):
        cfg['train'].pop(key)
    return cfg


def audit_progress(directory, start, stop, fraction, *, complete=False):
    doc = read(directory / 'progress.json')
    rows = doc['history']
    last = doc['latest']
    rollout = last['rollout']
    assert rows[-1] == last and [r['rollout'] for r in rows] == list(range(start + 1, rollout + 1))
    for r in rows:
        assert r['samples'] == r['rollout'] * STEPS and r['plate_solver_actual'] == 'fused_cuda', r['rollout']
        assert r['entropy_coef_actual'] == .00048 and r['sps'] > 0 and math.isfinite(r['sps']), r['rollout']
        assert r['ground_direction']['weight'] == r['ground_direction']['cost_sum'] == 0, r['rollout']
        assert r['fast_straight']['wrong_command_steps'] == 0, r['rollout']
        assert ('straight_pairs' in r) == bool(fraction), r['rollout']
    periodic = [number for number in range(start + 1, rollout + 1) if number % 25 == 0]
    checkpoints = [meta(directory / f'ckpt_r{number:04}.pt', number) for number in periodic]
    accum = {}
    if fraction:
        for key in ('eligible', 'selected', 'second_half_valid_steps', 'completed_12s'):
            accum[key] = sum(r['straight_pairs'][key] for r in rows)
        if rollout >= start + 5:
            assert accum['eligible'] and accum['selected'] and accum['completed_12s'], accum
    if complete:
        assert rollout == stop and checkpoints[-1]['rollout'] == stop, rollout
    return dict(rollout=rollout, samples=last['samples'], sps=last['sps'], guards=last['guards'],
                invalid_telemetry_steps=last['invalid_telemetry_steps'], coverage=accum,
                latest_bins=last.get('straight_pairs', {}).get('bins'), checkpoints=checkpoints)


def train(args, label, checkpoint, start, stop, fraction):
    directory = args.out / label
    if (directory / 'finished.json').is_file():
        assert sha(checkpoint) == read(directory / 'start.json')['resume_sha256']
        return audit_progress(directory, start, stop, fraction, complete=True)
    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError(f'{directory} already has a partial run. Preserve it and diagnose before retry.')
    directory.mkdir(exist_ok=True)
    write(args.out / 'active.json', dict(phase=label, pid=os.getpid(), start=start, target=stop))
    command = [sys.executable, '-u', 'scripts/train_autonomous.py',
               '--device', 'cuda', '--plate-solver', 'fused_cuda', '--require-plate-solver',
               '--mechanical-urdf', str(args.urdf), '--arch', 'flexwm', '--hardware-preset', 'v9_needle_clutch',
               '--diverse-v8', '--include-q-err', '--symmetry-aug', '--amp', '--envs', '4096', '--horizon', '48',
               '--target-samples', str(stop * STEPS), '--entropy-schedule-samples', '49152000',
               '--curriculum-samples-per-update', str(STEPS), '--stage2-rollout', '30', '--stage3-rollout', '115',
               '--dr-ramp-rollouts', '20', '--seed', '7', '--eval-every', '25', '--rollouts', str(stop - start),
               '--resume', str(checkpoint), '--out', str(directory), '--open-fast-straight-fraction', '.5',
               '--ground-direction-window-s', '2.8', '--ground-direction-axis-tau-s', '1.4',
               '--ground-direction-scale-m-s', '.006', '--ground-direction-weight', '0',
               '--verify-ground-direction-first-rollout', '--open-straight-pair-fraction', str(fraction)]
    write(directory / 'start.json', dict(resume=str(checkpoint), resume_sha256=sha(checkpoint),
                                          start=start, target=stop, source=args.source, command=shlex.join(command)))
    baseline = physics_config(args.control1250.parent / 'config.json')
    env = os.environ | dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TORCH_CUDA_ARCH_LIST='12.0',
                            PYTHONPATH=str(ROOT / 'src'))
    with (directory / 'train.log').open('w') as log, (args.out / 'watch.jsonl').open('a') as monitor:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
        validated_config = False
        next_audit = time.monotonic()
        first_progress = False
        try:
            while proc.poll() is None:
                if not validated_config and (directory / 'config.json').exists():
                    assert physics_config(directory / 'config.json') == baseline, 'Unexpected training config difference'
                    assert read(directory / 'config.json')['task']['open_straight_pair_fraction'] == fraction
                    validated_config = True
                if (directory / 'progress.json').is_file() and (not first_progress or time.monotonic() >= next_audit):
                    record = audit_progress(directory, start, stop, fraction)
                    print(json.dumps(dict(time=datetime.now().astimezone().isoformat(), phase=label,
                                          process=proc.pid, **record), allow_nan=False), file=monitor, flush=True)
                    first_progress = True
                    next_audit = time.monotonic() + 900
                time.sleep(5)
            if proc.returncode:
                raise RuntimeError(f'{label} exited {proc.returncode}; see {directory / "train.log"}')
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)
            raise
    assert validated_config
    result = audit_progress(directory, start, stop, fraction, complete=True)
    write(directory / 'finished.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('out', *FIXED_INPUTS):
        parser.add_argument('--' + option, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--extend', action='store_true')
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    with (args.out / 'train.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, digest in FIXED_INPUTS.items():
            assert sha(getattr(args, name)) == digest, name
        assert meta(args.anchor, 1200)['sha256'] == FIXED_INPUTS['anchor']
        assert meta(args.control1250, 1250)['sha256'] == FIXED_INPUTS['control1250']
        gate = evaluate(args.out / 'preflight')
        write(args.out / 'preflight' / 'gate.json', gate)
        assert gate['passed'], gate['checks']
        if args.extend:
            approval = read(args.out / 'evaluation-r1300' / 'extension.json')
            assert approval['proceed'] is True and approval['rollout'] == 1300
            anchor = args.out / 'paired-1250-1300' / 'ckpt_r1300.pt'
            assert approval['checkpoint_sha256'] == sha(anchor)
            phases = [('paired-1300-2200', anchor, 1300, 2200, .5)]
        else:
            intermediate = args.out / 'paired-1200-1250' / 'ckpt_r1250.pt'
            phases = [('paired-1200-1250', args.anchor, 1200, 1250, .5),
                      ('control-1250-1300', args.control1250, 1250, 1300, 0.),
                      ('paired-1250-1300', intermediate, 1250, 1300, .5)]
        for phase in phases:
            train(args, *phase)
        write(args.out / 'active.json', dict(phase='training_finished', target=phases[-1][3]))


if __name__ == '__main__':
    main()
