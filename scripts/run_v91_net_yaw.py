#!/usr/bin/env python3
"""Run the pair-matched 100-update net-yaw experiment and its official review."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import torch

from check_v91_direction_run import meta
from train_v91_straight_pairs import FIXED_INPUTS, ROOT, STEPS, audit_progress, read, sha, write

NET_KEYS = ('net_yaw_window_s', 'net_yaw_scale_rad_s')
CONTROL_HASH = '499fd5a323664b1b0850cd614a128e328291e8535990179c5ae72e49db316f2b'
ORDINARY_HASH = '37073004e82dbc7a6830d601758c7722d66803f2789a3dea4320ee3f25d60b4f'


def train_stage(args, label, initial, lower, upper, calibration):
    experiment = args.out / label
    reference = args.baseline / label
    previous = read(reference / 'start.json')
    assert (previous['start'], previous['target']) == (lower, upper)
    if (experiment / 'finished.json').exists():
        assert read(experiment / 'start.json')['resume_sha256'] == sha(initial)
        return audit_progress(experiment, lower, upper, .5, complete=True)
    assert not experiment.exists() or not any(experiment.iterdir()), experiment
    experiment.mkdir(exist_ok=True)
    command = shlex.split(previous['command'])
    command[0] = sys.executable
    for flag, value in (('--resume', initial), ('--out', experiment)):
        command[command.index(flag) + 1] = str(value)
    command += ['--net-yaw-window-s', str(calibration['window_s']), '--net-yaw-scale-rad-s',
                str(calibration['selected']['scale_rad_s'])]
    assert command[command.index('--target-samples') + 1] == str(upper * STEPS)
    starter = dict(start=lower, target=upper, resume=str(initial), resume_sha256=meta(initial, lower)['sha256'],
                   baseline_start_sha256=sha(reference / 'start.json'),
                   calibration_sha256=sha(args.out / 'calibration.json'), command=shlex.join(command), source=args.source)
    write(experiment / 'start.json', starter)
    write(args.out / 'active.json', dict(phase=label, pid=os.getpid(), start=lower, target=upper))
    baseline_config = read(reference / 'config.json')
    next_audit = time.monotonic()
    validated = False
    checked_first = lower != 1200
    verified = []
    with (experiment / 'train.log').open('w') as log, (args.out / 'watch.jsonl').open('a') as watch:
        worker = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            while worker.poll() is None:
                cfg_path = experiment / 'config.json'
                if not validated and cfg_path.is_file():
                    cfg = read(cfg_path)
                    actual_settings = [cfg['reward'].pop(key) for key in NET_KEYS]
                    assert actual_settings == [calibration['window_s'], calibration['selected']['scale_rad_s']]
                    assert cfg == baseline_config, 'The experiment changed a setting besides the yaw reward'
                    validated = True
                first_path = experiment / 'direction-first-rollout.json'
                if not checked_first and first_path.is_file():
                    digest = 'first_rollout_paired_sha256'
                    assert read(first_path)[digest] == read(reference / first_path.name)[digest]
                    checked_first = True
                if (experiment / 'progress.json').exists() and time.monotonic() >= next_audit:
                    record = audit_progress(experiment, lower, upper, .5)
                    rows = read(experiment / 'progress.json')['history']
                    verified = [r['net_yaw']['full_steps'] for r in rows]
                    if len(verified) >= 5:
                        assert sum(verified) > 0
                    print(json.dumps(dict(time=datetime.now().astimezone().isoformat(), phase=label,
                                          worker=worker.pid, full_net_yaw_steps=sum(verified), **record)),
                          file=watch, flush=True)
                    next_audit = time.monotonic() + 900
                time.sleep(5)
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait(timeout=30)
    if worker.returncode:
        raise RuntimeError(f'{label} exited {worker.returncode}; see {experiment / "train.log"}')
    assert validated and checked_first
    result = audit_progress(experiment, lower, upper, .5, complete=True)
    rows = read(experiment / 'progress.json')['history']
    result['net_yaw'] = {key: sum(r['net_yaw'][key] for r in rows) for key in ('full_steps', 'v70_full_steps')}
    assert all(result['net_yaw'].values())
    write(experiment / 'finished.json', result)
    return result


def evaluate(args, ckpt, stages):
    out = args.out / 'evaluation-r1300'
    archive = args.baseline / 'evaluation-r1300'
    assert (archive / 'evaluation.finished').is_file()
    out.mkdir(exist_ok=True)
    write(args.out / 'active.json', dict(phase='evaluation-r1300', pid=os.getpid(), target=1300))
    control = args.baseline / 'paired-1250-1300/ckpt_r1300.pt'
    ordinary = args.baseline / 'control-1250-1300/ckpt_r1300.pt'
    assert sha(control) == CONTROL_HASH and sha(ordinary) == ORDINARY_HASH
    label_args = ('--labels', 'frozen', 'control', 'paired')

    def execute(script, *flags):
        subprocess.run([sys.executable, '-u', f'scripts/{script}.py', *map(str, flags)], cwd=ROOT, check=True)

    if not (out / 'matched.finished').is_file():
        execute('eval_v91_straight_pairs', '--weights', args.anchor, control, ckpt, *label_args,
                '--protocol', args.baseline / 'protocol.json', '--urdf', args.urdf, '--out', out)
        (out / 'matched.finished').write_text('ok\n')
    regression = out / 'regression'
    regression.mkdir(exist_ok=True)
    for label, source in [('frozen', 'frozen'), ('control', 'paired')]:
        path = archive / 'regression' / source
        assert (path / 'extension_verification.json').is_file()
        link = regression / label
        if not link.is_symlink():
            link.symlink_to(path, target_is_directory=True)
        assert link.resolve() == path
    candidate = regression / 'paired'
    if not (candidate / 'extension_verification.json').is_file():
        execute('eval_v91_direction_regression', '--weight', ckpt, '--urdf', args.urdf, '--out', candidate)
    if not (candidate / 'speed-step/open_traces.npz').is_file():
        execute('eval_six_v91_open_yaw', ckpt, '--out', candidate / 'speed-step', '--urdf', args.urdf,
                '--seed', 907, '--long-diagnostic', '--speed-step', '--archive-raw', '--require-plate-solver')
    execute('report_v91_straight_pairs', out, *label_args)
    write(out / 'provenance.json', dict(steps_added=100*STEPS, checkpoint=meta(ckpt, 1300), stages=stages,
          anchor=meta(args.anchor,1200), same_budget_baseline=meta(control,1300), capability_reference=meta(ordinary,1300),
          source=args.source, reused_regression_comparison_sha256=sha(archive / 'comparison.json'),
          protocol_sha256=sha(args.baseline / 'protocol.json'), calibration_sha256=sha(args.out / 'calibration.json'),
          actual_solver='fused_cuda'))
    (out / 'metrics.finished').write_text('ok\n')
    execute('render_v91_straight_pairs', out, '--rollout', 1300, *label_args, '--ffmpeg', args.ffmpeg,
            '--control-name', '12 s commands, original reward', '--paired-name', '12 s commands, net yaw reward')
    (out / 'evaluation.finished').write_text('ok\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'baseline', 'anchor', 'urdf', 'ffmpeg'):
        p.add_argument('--' + key, type=lambda path: Path(path).resolve(strict=True), required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--evaluation-only', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    assert sha(args.anchor) == FIXED_INPUTS['anchor'] and sha(args.urdf) == FIXED_INPUTS['urdf']
    calibration = read(args.out / 'calibration.json')
    preflight = read(args.out / 'preflight.json')
    assert preflight['passed'] and preflight['solver'] == 'fused_cuda' and calibration['selected']['passed']
    assert preflight['calibration_sha256'] == sha(args.out / 'calibration.json')
    with (args.out / 'experiment.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        first_ckpt = args.out / 'paired-1200-1250/ckpt_r1250.pt'
        final_ckpt = args.out / 'paired-1250-1300/ckpt_r1300.pt'
        if args.evaluation_only:
            stages = [read(args.out / name / 'finished.json') for name in ('paired-1200-1250', 'paired-1250-1300')]
        else:
            stages = [train_stage(args, 'paired-1200-1250', args.anchor, 1200, 1250, calibration),
                      train_stage(args, 'paired-1250-1300', first_ckpt, 1250, 1300, calibration)]
        evaluate(args, final_ckpt, stages)
        write(args.out / 'active.json', dict(phase='evaluation_finished', target=1300))


if __name__ == '__main__':
    main()
