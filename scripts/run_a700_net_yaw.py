#!/usr/bin/env python3
"""Run the one net-yaw intervention on archived c0d8212 training settings."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

import torch


START, END, STEPS = 700, 1200, 196608
MILESTONES = range(750,1201,50)
ANCHOR_HASH = '1002aa248679df826d503dff0cc6607151d96328e6aa32e24bad4714dc5f0b2f'
HISTORICAL_HASH = '5d763006148c6e3266e1d8cb145fdfa5b799b603990ccf312a1544c419a45c27'
PROTOCOL_HASH = '9a17891a42ffcbda56a0cbafb4e531e9a8ea04f377d99ef1ad5e1614d5f33b64'
URDF_HASH = '9b4438b73013b114a323a699216fa3777e4db02a198ca73c96f1b42eeddf9d3b'
SOURCE = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path,data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def verify_checkpoint(path, rollout):
    c = torch.load(path,map_location='cpu',weights_only=False)
    assert c['rollout']==rollout and c['samples']==rollout*STEPS
    assert c['arch']=='flexwm' and c['action_size']==17 and c['stage']==3
    assert c['metrics']['plate_solver_actual']=='fused_cuda' and c['metrics']['entropy_coef_actual']==.00048
    assert len(c['model'])==130 and all(torch.isfinite(t).all() for t in c['model'].values())
    state_info = {}
    for key,n,lr in (('optimizer',36,.00006),('wm_optimizer',62,.0003)):
        state = c[key]
        assert len(state['state'])==n and [group['lr'] for group in state['param_groups']]==[lr]
        assert all(torch.isfinite(t).all() for v in state['state'].values() for t in v.values() if torch.is_tensor(t))
        state_info[key] = dict(tensors=n,lr=lr)
    return c,dict(path=str(path),sha256=sha(path),rollout=rollout,samples=c['samples'],**state_info)


def historical_inputs(args):
    hist = args.history
    anchor, old = (hist/'train'/f'ckpt_r{r:04d}.pt' for r in (START,END))
    a,audit_a = verify_checkpoint(anchor,START)
    b,audit_b = verify_checkpoint(old,END)
    assert (hist/'source_commit.txt').read_text().strip()=='c0d8212'
    assert (audit_a['sha256'],audit_b['sha256'])==(ANCHOR_HASH,HISTORICAL_HASH)
    for key in ('task','hardware','reward','wm_config','settle_ticks'):
        assert a[key]==b[key], key
    assert a['task']['open_fast_straight_fraction']==.5 and 'open_straight_pair_fraction' not in a['task']
    assert not a['reward']['open_yaw_tracking'] and 'net_yaw_window_s' not in a['reward']
    assert sha(args.protocol)==PROTOCOL_HASH and sha(args.urdf)==URDF_HASH
    history = read(hist/'train'/'progress.json')['history']
    batch = [r for r in history if START<=r['rollout']<=END]
    assert [r['rollout'] for r in batch]==list(range(START,END+1))
    assert all(r['samples']==r['rollout']*STEPS and r['entropy_coef_actual']==.00048 and r['lr']==.00006
               and r['stage']==3 and r['plate_solver_actual']=='fused_cuda' for r in batch)
    lines = (hist/'commands.log').read_text().splitlines()
    assert len(lines)==1
    command = shlex.split(lines[0])[1:]
    assert command[command.index('--entropy-schedule-samples')+1]=='49152000'
    assert command[command.index('--eval-every')+1]=='50'
    assert '--open-straight-pair-fraction' not in command
    expected = read(hist/'train'/'config.json')
    assert expected['train']['seed']==7 and expected['train']['entropy_schedule_samples']==49152000
    assert expected['train']['envs']*expected['train']['horizon']==STEPS
    expected['train'].update(target_samples=END*STEPS,rollouts=END-START)
    expected['reward'].update(net_yaw_window_s=6.,net_yaw_scale_rad_s=.045)
    write(args.out/'lineage.json',dict(
        anchor=audit_a,historical_control=audit_b,source='c0d8212',historical_command=lines[0],
        historical_actual_schedule=dict(stage=3,ppo_lr=.00006,wm_lr=.0003,entropy_coef=.00048),
        historical_progress_sha256=sha(hist/'train'/'progress.json'),
        checkpoint_fields=sorted(a),
        rng='No RNG snapshot or live episode saved. Both model and optimizers restore. Historical resume seeds fresh streams with seed 7.',
        comparison_scope='Historical A1200 continued inside its A600 process. The candidate restores at A700; this restart changes the sampled trajectory.'))
    return anchor,old,command,expected


def preflight(out):
    assert (out/'preflight.finished').is_file()
    original,disabled,enabled = (read(out/f'{k}.json') for k in ('historical','disabled','enabled'))
    assert original==disabled, 'Disabled backport differs from historical source'
    for case,row in enabled.items():
        assert row['motion_sha256']==original[case]['motion_sha256'], case
        for key in ('changes_outside_window','non_yaw_term_changes','incorrect_reward_decomposition',
                    'nonfinite_returned_rewards','window_mismatches'):
            assert row[key]==0, (case,key,row[key])
    positive = ('changed_reward_steps','full_steps','after_speed_change_full_steps','turn_steps','stop_steps')
    assert all(enabled['command_sequence'][k]>0 for k in positive)
    assert enabled['historical_sampling']['pipe_steps']>0
    proof = dict(passed=True,disabled_matches_historical=True,motion_matches_with_reward_enabled=True,
                 observed=enabled,actual_solver='fused_cuda')
    write(out/'preflight-verification.json',proof)


def audit(folder, saved):
    rows = read(folder/'progress.json')['history']
    assert [r['rollout'] for r in rows]==list(range(START+1,rows[-1]['rollout']+1))
    bins, guards = {}, {}
    for r in rows:
        assert r['samples']==r['rollout']*STEPS and r['plate_solver_actual']=='fused_cuda'
        assert abs(r['lr']-.00006)<1e-12 and r['wm_lr_actual']==.0003 and r['entropy_coef_actual']==.00048
        assert r['stage']==3 and r['fast_straight']['wrong_command_steps']==0
        assert all(math.isfinite(r[k]) for k in ('mean_reward','entropy','std_mean','kl','sps','est_loss'))
        coverage = r['net_yaw_friction_audit']
        assert coverage['actual_shadow_window_mismatch_steps']==0
        for region,counts in coverage['bins'].items():
            total = bins.setdefault(region,{})
            for k,v in counts.items():
                total[k] = total.get(k,0)+v
        for k,v in r['guard_breakdown'].items():
            guards[k] = guards.get(k,0)+v
    assert rows[0]['lr_before_update']==.00006
    latest = rows[-1]
    for rid in MILESTONES:
        if rid<=latest['rollout'] and rid not in saved:
            c,proof = verify_checkpoint(folder/f'ckpt_r{rid:04d}.pt',rid)
            assert c['reward']['net_yaw_window_s']==6. and c['reward']['net_yaw_scale_rad_s']==.045
            saved[rid] = proof
    keys = ('rollout','samples','sps','entropy_coef_actual','lr','wm_lr_actual')
    return dict(**{k:latest[k] for k in keys},added_steps=latest['samples']-START*STEPS,
                counts_by_mu=bins, guards_by_reason=guards,guards_total=sum(r['guards'] for r in rows),
                invalid_telemetry_steps=sum(r['invalid_telemetry_steps'] for r in rows),
                net_yaw_full_steps=sum(r['net_yaw_scored_steps'] for r in rows),checkpoints=list(saved.values()))


def train(args, anchor, command, expected):
    folder = args.out/'new-net-yaw'
    if (folder/'finished.json').is_file():
        return read(folder/'finished.json')
    folder.mkdir(exist_ok=True)
    assert not (folder/'start.json').exists(), 'Partial stage already exists. Preserve latest before any recovery.'
    command[0] = sys.executable
    for key,value in (('--resume',anchor),('--out',folder),('--target-samples',END*STEPS),('--rollouts',END-START)):
        command[command.index(key)+1] = str(value)
    command += ['--net-yaw-window-s','6','--net-yaw-scale-rad-s','.045','--audit-net-yaw-friction']
    write(folder/'start.json',dict(command=shlex.join(command),anchor_sha256=ANCHOR_HASH,
                                  start=START,target=END,new_steps=(END-START)*STEPS))
    next_check = 0.
    verified, two_rows = False, False
    saved = {}
    with (folder/'train.log').open('w') as log, (args.out/'watch.jsonl').open('a') as watch:
        proc = subprocess.Popen(command,cwd=SOURCE,stdout=log,stderr=subprocess.STDOUT)
        write(args.out/'active.json',dict(phase='training',launcher=sys.argv[0],worker=proc.pid,target=END))
        try:
            while proc.poll() is None:
                cfg = folder/'config.json'
                if not verified and cfg.is_file():
                    assert read(cfg)==expected, 'Training configuration changed beyond yaw reward and run length.'
                    verified = True
                progress = folder/'progress.json'
                if verified and progress.is_file():
                    if not two_rows:
                        rows = read(progress)['history'][:2]
                        if len(rows)==2:
                            assert rows[1]['samples']-rows[0]['samples']==STEPS
                            write(args.out/'startup-growth.json',dict(
                                records=[{k:r[k] for k in ('rollout','samples','sps','lr','entropy_coef_actual')} for r in rows]))
                            two_rows = True
                    if time.monotonic()>=next_check:
                        result = audit(folder,saved)
                        print(json.dumps(dict(time=datetime.now().astimezone().isoformat(),pid=proc.pid,**result)),
                              file=watch,flush=True)
                        next_check = time.monotonic()+900
                time.sleep(5)
            if proc.returncode:
                raise RuntimeError(f'Trainer failed with {proc.returncode}. See {folder/"train.log"}.')
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)
    result = audit(folder,saved)
    assert verified and two_rows and result['rollout']==END and result['added_steps']==98304000
    assert len(saved)==len(MILESTONES)
    write(folder/'finished.json',result)
    return result


def evaluate(args, anchor, old, finished):
    out = args.out/'evaluation-new-r1200'
    out.mkdir(exist_ok=True)
    candidate = args.out/'new-net-yaw'/'ckpt_r1200.pt'
    labels = ('frozen','control','paired')
    weights = (anchor,old,candidate)

    def execute(name,*flags):
        import os
        env = os.environ | {'PYTHONPATH':str(args.evaluator/'src')}
        subprocess.run([sys.executable,'-u',f'scripts/{name}.py',*map(str,flags)],cwd=args.evaluator,
                       env=env,check=True)

    write(args.out/'active.json',dict(phase='evaluation',target=END))
    if not (out/'matched.finished').is_file():
        execute('eval_v91_straight_pairs','--weights',*weights,'--labels',*labels,'--urdf',args.urdf,
                '--protocol',args.protocol,'--out',out)
        (out/'matched.finished').touch()
    for arm,weight in zip(labels,weights):
        reg = out/'regression'/arm
        if not (reg/'extension_verification.json').is_file():
            execute('eval_v91_direction_regression','--weight',weight,'--urdf',args.urdf,'--out',reg)
        if not (reg/'speed-step'/'open_summary.json').is_file():
            execute('eval_six_v91_open_yaw',weight,'--out',reg/'speed-step','--urdf',args.urdf,
                    '--seed',907,'--long-diagnostic','--speed-step','--archive-raw','--require-plate-solver')
    execute('report_v91_straight_pairs',out,'--labels',*labels)
    write(out/'provenance.json',dict(roles=dict(zip(labels,('frozen A700','historical original reward A1200',
           'new net yaw A1200'))), checkpoint_sha256=[sha(path) for path in weights],
           protocol_sha256=PROTOCOL_HASH,training=finished,actual_solver='fused_cuda'))
    subprocess.run([sys.executable,str(SOURCE/'scripts/report_a700_net_yaw.py'),str(out)],check=True)
    files = sorted(p for p in out.rglob('*') if p.suffix in ('.csv','.json','.npz','.md'))
    (out/'artifacts.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in files))
    (out/'evaluation.finished').touch()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('history','protocol','evaluator','urdf','out'):
        p.add_argument('--'+key,type=lambda s:Path(s).resolve(strict=True),required=True)
    p.add_argument('--evaluation-only',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    with (args.out/'experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        anchor,control,command,expected = historical_inputs(args)
        preflight(args.out)
        result = (read(args.out/'new-net-yaw'/'finished.json') if args.evaluation_only
                  else train(args,anchor,command,expected))
        evaluate(args,anchor,control,result)
        write(args.out/'active.json',dict(phase='evaluation_finished',target=END))


if __name__=='__main__':
    main()
