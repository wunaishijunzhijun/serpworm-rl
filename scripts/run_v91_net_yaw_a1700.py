#!/usr/bin/env python3
"""Continue the two A1300 arms with the locked A1700 schedule and evaluation."""
import argparse
from copy import deepcopy
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import json

import torch

from check_v91_direction_run import meta
from train_v91_straight_pairs import FIXED_INPUTS, ROOT, STEPS, read, sha, write
from run_v91_net_yaw import CONTROL_HASH, NET_KEYS


START = 1300
END = 1700
ARMS = ('control', 'paired')
MILESTONES = tuple(range(START+50,END+1,50))
CANDIDATE_HASH = '52400cf767d47e527a4a551e0a686d0ae497c5a9b124703b7b077dc1899f5cf2'
PROTOCOL_HASH = '9a17891a42ffcbda56a0cbafb4e531e9a8ea04f377d99ef1ad5e1614d5f33b64'
CALIBRATION_HASH = '42aeb5cb506ce7544f124f0f6295820cfbb16e4f793fceabb0dcd7ce56f47763'


def verify_resume(directory, digest, arm):
    path = directory/'ckpt_r1300.pt'
    proof = meta(path, START)
    assert proof['sha256']==digest and proof['samples']==START*STEPS, proof
    previous = read(directory/'start.json')
    assert previous['target']==START and previous['start']==1250
    parent = Path(previous['resume'])
    assert sha(parent)==previous['resume_sha256']
    first = read(parent.parent/'start.json')
    assert first['start']==1200 and first['target']==1250 and first['resume_sha256']==FIXED_INPUTS['anchor']
    finished = read(directory/'finished.json')
    assert finished['rollout']==START and finished['samples']==START*STEPS
    checkpoint = torch.load(path,map_location='cpu',weights_only=False)
    old = read(directory/'config.json')
    assert checkpoint['stage']==3 and len(checkpoint['model'])==130
    for key, count, lr in (('optimizer',36,.00006),('wm_optimizer',62,.0003)):
        state = checkpoint[key]
        assert len(state['state'])==count and [group['lr'] for group in state['param_groups']]==[lr]
        proof[key] = dict(state_count=count,lr=lr)
    assert old['task']['open_straight_pair_fraction']==.5
    assert old['train']['entropy_schedule_samples']==49152000 and old['samples_per_update']==STEPS
    assert read(directory/'progress.json')['latest']['entropy_coef_actual']==.00048
    assert dict((k,checkpoint['reward'].get(k,old['reward'].get(k))) for k in NET_KEYS)==(
        dict(zip(NET_KEYS,(6.,.045))) if arm=='paired' else dict(zip(NET_KEYS,(None,None))))
    proof['parent_sha256'] = previous['resume_sha256']
    proof['anchor_sha256'] = first['resume_sha256']
    proof['stage'] = checkpoint['stage']
    return path, proof, old, shlex.split(previous['command'])


def audit(directory, arm, old, seen, start):
    rows = read(directory/'progress.json')['history']
    assert rows and len(rows)==rows[-1]['rollout']-start
    totals, guards, invalid = {}, {}, 0
    for index, rec in enumerate(rows,start+1):
        assert rec['rollout']==index and rec['samples']==index*STEPS
        assert rec['plate_solver_actual']=='fused_cuda' and rec['entropy_coef_actual']==.00048
        assert rec['stage']==3 and rec['wm_lr_actual']==.0003
        assert all(math.isfinite(rec[k]) for k in ('mean_reward','entropy','std_mean','kl','lr','sps','est_loss'))
        assert 0 < rec['lr'] <= .0000600001 and rec['sps']>0
        assert rec['ground_direction']['cost_sum']==0 and rec['fast_straight']['wrong_command_steps']==0
        report = rec['net_yaw_friction_audit']
        assert report['actual_shadow_window_mismatch_steps']==0
        scored = sum(c['scored_full_steps'] for c in report['bins'].values())
        assert scored==(rec['net_yaw']['v70_full_steps'] if arm=='paired' else 0)
        for key, counts in report['bins'].items():
            total = totals.setdefault(key,{})
            for name, value in counts.items():
                total[name] = total.get(name,0)+value
        for reason, count in rec['guard_breakdown'].items():
            guards[reason] = guards.get(reason,0)+count
        invalid += rec['invalid_telemetry_steps']
    latest = rows[-1]
    for r in MILESTONES:
        if r <= latest['rollout'] and r not in seen:
            ckpt = directory/f'ckpt_r{r:04}.pt'
            assert ckpt.is_file(), ckpt
            proof = meta(ckpt,r)
            assert proof['samples']==r*STEPS
            seen[r] = proof
    if start==START:
        assert rows[0]['lr_before_update']==old['optimizer']['lr']
    return dict(rollout=latest['rollout'],samples=latest['samples'],sps=latest['sps'],
                lr=latest['lr'],entropy_coef=latest['entropy_coef_actual'],counts_by_mu=totals,
                guards_by_reason=guards,guards_total=sum(r['guards'] for r in rows),
                invalid_telemetry_steps=invalid,checkpoints=list(seen.values()))


def training_config(old, arm):
    expected = deepcopy(old)
    expected['train'].update(rollouts=END-START,target_samples=END*STEPS,eval_every=50)
    if arm=='control':
        expected['reward'].update(net_yaw_window_s=0.,net_yaw_scale_rad_s=.07)
    return expected


def train(args, arm, resume):
    directory = args.out/arm
    checkpoint, proof, old, command = resume
    start = START
    expected = training_config(old,arm)
    if (directory/'finished.json').is_file():
        return read(directory/'finished.json')
    directory.mkdir(exist_ok=True)
    assert not (directory/'start.json').exists(), f'Partial run at {directory}. Preserve its checkpoints before restarting.'
    command[0] = sys.executable
    for flag,value in (('--rollouts',END-start),('--target-samples',END*STEPS),
                       ('--eval-every',50),('--resume',checkpoint),('--out',directory)):
        command[command.index(flag)+1] = str(value)
    command.append('--audit-net-yaw-friction')
    write(directory/'start.json',dict(start=start,target=END,command=shlex.join(command),
                                      resume_sha256=proof['sha256'],sample_budget=(END-start)*STEPS))
    validated = False
    seen = {}
    next_check = 0.
    with (directory/'train.log').open('w') as log, (args.out/'watch.jsonl').open('a') as watch:
        worker = subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        write(args.out/'active.json',dict(phase=arm,pid=os.getpid(),worker=worker.pid,start=start,target=END))
        try:
            while worker.poll() is None:
                if not validated and (directory/'config.json').is_file():
                    assert read(directory/'config.json')==expected, 'Unexpected continuation configuration'
                    validated = True
                if validated and (directory/'progress.json').is_file() and time.monotonic()>=next_check:
                    record = audit(directory,arm,proof,seen,start)
                    print(json.dumps(dict(time=datetime.now().astimezone().isoformat(),arm=arm,
                                          worker=worker.pid,**record),allow_nan=False),file=watch,flush=True)
                    next_check = time.monotonic()+900
                time.sleep(5)
            if worker.returncode:
                raise RuntimeError(f'{arm} exited {worker.returncode}. See {directory/"train.log"}.')
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait(timeout=30)
    assert validated
    result = audit(directory,arm,proof,seen,start)
    assert result['rollout']==END and len(seen)==len(MILESTONES)
    if arm=='paired':
        assert sum(c['scored_full_steps'] for c in result['counts_by_mu'].values())>0
    write(directory/'finished.json',result)
    return result


def evaluate(args, results):
    out = args.out/'evaluation-r1700'
    out.mkdir(exist_ok=True)
    labels = ('frozen',*ARMS)
    weights = [args.anchor,*[args.out/arm/f'ckpt_r{END:04}.pt' for arm in ARMS]]

    def execute(script,*flags):
        subprocess.run([sys.executable,'-u',f'scripts/{script}.py',*map(str,flags)],cwd=ROOT,check=True)

    write(args.out/'active.json',dict(phase='evaluation',pid=os.getpid(),target=END))
    matched = out/'matched.finished'
    if not matched.is_file():
        execute('eval_v91_straight_pairs','--weights',*weights,'--labels',*labels,'--urdf',args.urdf,
                '--protocol',args.baseline/'protocol.json','--out',out)
        matched.touch()
    for arm, weight in zip(labels,weights):
        directory = out/'regression'/arm
        if not (directory/'extension_verification.json').is_file():
            execute('eval_v91_direction_regression','--weight',weight,'--urdf',args.urdf,'--out',directory)
        if not (directory/'speed-step'/'open_summary.json').is_file():
            execute('eval_six_v91_open_yaw',weight,'--out',directory/'speed-step','--urdf',args.urdf,
                    '--seed',907,'--long-diagnostic','--speed-step','--archive-raw','--require-plate-solver')
    execute('report_v91_straight_pairs',out,'--labels',*labels)
    write(out/'provenance.json',dict(steps_per_update=STEPS,new_steps=(END-START)*STEPS,
          total_steps_since_anchor=(END-1200)*STEPS,actual_solver='fused_cuda',
          protocol_sha256=PROTOCOL_HASH,model_sha256=[sha(path) for path in weights],training=results))
    checksums = sorted(path for path in out.rglob('*') if path.suffix in ('.csv','.json','.npz'))
    (out/'artifacts.sha256').write_text(''.join(f'{sha(path)}  {path.relative_to(out).as_posix()}\n' for path in checksums))
    (out/'evaluation.finished').touch()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('baseline','candidate','anchor','urdf','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--evaluation-only',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True)
    with (args.out/'experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert sha(args.anchor)==FIXED_INPUTS['anchor'] and sha(args.urdf)==FIXED_INPUTS['urdf']
        assert sha(args.baseline/'protocol.json')==PROTOCOL_HASH
        assert sha(args.candidate/'calibration.json')==CALIBRATION_HASH
        resumes = {arm:verify_resume(folder/'paired-1250-1300',digest,arm)
                   for arm,folder,digest in zip(ARMS,(args.baseline,args.candidate),(CONTROL_HASH,CANDIDATE_HASH))}
        configs = {arm:training_config(r[2],arm) for arm,r in resumes.items()}
        for cfg in configs.values():
            for key in NET_KEYS:
                cfg['reward'].pop(key)
        assert configs['control']==configs['paired']
        write(args.out/'resume-verification.json',dict(
              previous={a:r[1] for a,r in resumes.items()},first=START+1,target=END,
              entropy_schedule_samples=49152000,entropy_coef=.00048,checkpoints=MILESTONES,
              friction_ranges=dict(low='<0.6188',nominal='0.6188 to <0.7310',high='>=0.7310'),
              samples_added_per_arm=(END-START)*STEPS))
        results = {arm:(read(args.out/arm/'finished.json') if args.evaluation_only
                        else train(args,arm,resume)) for arm,resume in resumes.items()}
        write(args.out/'training.finished.json',results)
        evaluate(args,results)
        write(args.out/'active.json',dict(phase='evaluation_finished',target=END))


if __name__=='__main__':
    main()
