#!/usr/bin/env python3
"""Append 15-minute state and curriculum-coverage checks for A1500."""

from datetime import datetime
import json
import os
from pathlib import Path
from pickle import UnpicklingError
import shutil
import subprocess
import sys
import time

import torch


def command(*args):
    return subprocess.run(args, text=True, capture_output=True, timeout=15).stdout.strip()


def checkpoint(path):
    with path.open('rb') as stream:
        stats = os.fstat(stream.fileno())
        state = torch.load(stream, map_location='cpu', weights_only=False)
    model = state['model']
    optimizer_states = [state[name]['state'] for name in ('optimizer', 'wm_optimizer')]
    tensors = [*model.values(), *(tensor for bank in optimizer_states for slot in bank.values()
                                  for tensor in slot.values() if torch.is_tensor(tensor))]
    verified = (bool(model) and all(optimizer_states) and all(bool(torch.isfinite(tensor).all()) for tensor in tensors)
                and state['samples'] == 196608 * state['rollout'] and state['stage'] == 3
                and state['metrics']['plate_solver_actual'] == 'fused_cuda')
    return dict(bytes=stats.st_size, updated_epoch_s=stats.st_mtime, rollout=state['rollout'],
                samples=state['samples'], verified=bool(verified))


def sample(root):
    pid = (root/'launcher.pid').read_text().strip()
    status = command('ps','-p',pid,'-o','stat=,args=')
    report = dict(time=datetime.now().astimezone().isoformat(timespec='seconds'), launcher=status,
                  children=command('ps','--ppid',pid,'-o','pid=,stat=,comm='),
                  gpu=command('nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv,noheader'),
                  disk_free_bytes=shutil.disk_usage(root).free, finished=(root/'finished').is_file())
    train = root/'train'
    progress = train/'progress.json'
    if progress.is_file():
        history = json.loads(progress.read_text(encoding='utf-8'))['history']
        keys = ('rollout','samples','sps','lr','entropy_coef_actual','std_mean','guards','guard_breakdown',
                'invalid_telemetry_steps','unavailable_world_model_risk_values','fast_straight','plate_solver_actual')
        report['latest'] = {k:history[-1].get(k) for k in keys}
        coverage = {k:sum(row['fast_straight'][k] for row in history) for k in history[-1]['fast_straight'] if k!='valid_fraction'}
        coverage['valid_fraction'] = coverage['valid_high_steps']/(196608*len(history))
        report['coverage_since_process_start'] = coverage
    paths = (train/'latest.pt', *sorted(train.glob('ckpt_r*.pt'))[-1:])
    report['checkpoints'] = {}
    for path in paths:
        if path.is_file():
            try:
                report['checkpoints'][path.name] = checkpoint(path)
            except (OSError, EOFError, RuntimeError, KeyError, TypeError, ValueError, UnpicklingError) as error:
                report['checkpoints'][path.name] = dict(verified=False, error=str(error))
    return report


if __name__ == '__main__':
    root = Path(sys.argv[1])
    torch.set_num_threads(1)
    if len(sys.argv) > 2:
        time.sleep(float(sys.argv[2]))
    while True:
        try:
            report = sample(root)
            print(json.dumps(report, allow_nan=False),flush=True)
            if report['finished'] or not report['launcher'] or report['launcher'].startswith('Z'):
                break
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
            print(json.dumps(dict(time=datetime.now().astimezone().isoformat(),error=str(error))),flush=True)
        time.sleep(900)
