#!/usr/bin/env python3
"""Continue the verified net-yaw A1200 through A2200 with paired straight intervals."""
import argparse
from datetime import datetime
import fcntl
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

import torch

import run_a700_net_yaw as baseline
from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.envs.rewards import AutonomousRewardConfig
from serpworm.rl.world_model import build_autonomous_model_from_ckpt


START, END, STEPS = 1200, 2200, baseline.STEPS
ANCHOR_HASH = 'de94c7a5c3cdc9ea880caf44ff0583b3fa34c0f97dff6284878badee1f4733f9'
FRACTION = .5


def frozen_coverage(ckpt, cfg, fraction):
    torch.manual_seed(7)
    # Exercise enough target-band starts to test the window logic independently
    # of how often the unmodified course draws a rare 70 mm/s initial command.
    task = AutonomousTaskConfig(**(cfg['task'] | {'stage':3,'open_straight_pair_fraction':fraction,
                                                'open_fast_straight_fraction':0.}))
    env = AutonomousPhaseEnv(n=256,hardware=HardwareConfig(**cfg['hardware']), task=task,
            dr=DomainRandConfig(**cfg['dr']), reward_config=AutonomousRewardConfig(**cfg['reward']),
            device='cuda',plate_solver='fused_cuda',seed=7,noise=True,forced_regime=0,
            settle_ticks=ckpt['settle_ticks'])
    assert env.c.plate_solver=='fused_cuda'
    env.set_stage(3,dr_scale=1.)
    env.cmd.zero_()
    env.cmd[:128,0]=.07
    env.cmd[128:,0]=.10
    env.history[:,:,-3:] = (env.cmd/env.cmd.new_tensor(
        (max(.05,task.vx_max_mm_s*.001),max(.10,task.wz_max_rad_s),1.)))[:,None,:]
    model = build_autonomous_model_from_ckpt(ckpt,'cuda').eval()
    counts = torch.zeros(6,device='cuda',dtype=torch.long)
    with torch.inference_mode():
        for _ in range(135):
            _,_,_,reward,_,_,_,_,info = env.step(model.action(env.history))
            assert torch.isfinite(reward).all()
            full,_ = info['net_yaw']
            speed = info['cmd_applied'][:,0]
            counts[:2].add_(torch.stack((full.sum(),(full & (speed>=.065) & (speed<.075)).sum())))
            if 'straight_pair_applied' in info:
                if 'straight_pair_decisions' in info:
                    counts[2:5].add_(torch.stack(info['straight_pair_decisions']))
                counts[5].add_(info['straight_pair_finished'].sum())
    return dict(zip(('net_yaw_full_steps','v70_full_steps','eligible_boundaries','selected_boundaries','replaced_turn_draws',
                     'completed_12s'),counts.tolist()))


def audit(folder, begin, checkpoint_cache):
    rows = baseline.read(folder/'progress.json')['history']
    assert [r['rollout'] for r in rows]==list(range(begin+1,rows[-1]['rollout']+1))
    totals = {}
    for r in rows:
        assert r['samples']==r['rollout']*STEPS and r['plate_solver_actual']=='fused_cuda'
        assert r['entropy_coef_actual']==.00048 and r['lr']==.00006 and r['wm_lr_actual']==.0003
        assert r['stage']==3 and r['fast_straight']['wrong_command_steps']==0
        assert all(math.isfinite(r[k]) for k in ('mean_reward','kl','sps','est_loss'))
        assert r['net_yaw_friction_audit']['actual_shadow_window_mismatch_steps']==0
        for floor, values in r['net_yaw_friction_audit']['bins'].items():
            counts = totals.setdefault(floor,{})
            for k,v in values.items():
                counts[k] = counts.get(k,0)+v
    last = rows[-1]
    for milestone in range(1250,END+1,50):
        if begin < milestone <= last['rollout'] and milestone not in checkpoint_cache:
            _,proof = baseline.verify_checkpoint(folder/f'ckpt_r{milestone:04d}.pt',milestone)
            checkpoint_cache[milestone] = proof
    return dict(rollout=last['rollout'],samples=last['samples'],sps=last['sps'],
                samples_since_A1200=last['samples']-START*STEPS,
                net_yaw_full_steps=sum(r['net_yaw_scored_steps'] for r in rows),
                paired_segments=sum(r['straight_pairs']['completed_12s'] for r in rows),
                replaced_turn_draws=sum(r['straight_pairs']['replaced_turn_draws'] for r in rows),
                guard_terminations=sum(r['guards'] for r in rows),counts_by_mu=totals,
                checkpoints=list(checkpoint_cache.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('anchor','reference','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--urdf',type=Path,help='Location of the same verified CAD on this host')
    p.add_argument('--resume-checkpoint',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    source=Path(__file__).resolve().parents[1]
    assert baseline.sha(args.anchor)==ANCHOR_HASH
    anchor,_=baseline.verify_checkpoint(args.anchor,START)
    cfg=baseline.read(args.reference/'config.json')
    urdf = (args.urdf or Path(cfg['hardware']['mechanical_urdf'])).resolve(strict=True)
    assert baseline.sha(urdf)==baseline.URDF_HASH, 'The continuation requires the archived six-segment CAD'
    cfg['hardware']['mechanical_urdf']=str(urdf)
    assert cfg['reward']['net_yaw_window_s']==6. and cfg['reward']['net_yaw_scale_rad_s']==.045
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        smoke=args.out/'coverage-preflight.json'
        if not smoke.is_file():
            results={name:frozen_coverage(anchor,cfg,rate) for name,rate in (('original',0.),('paired',FRACTION))}
            assert results['paired']['selected_boundaries']>0 and results['paired']['completed_12s']>0,results
            assert results['paired']['v70_full_steps']>results['original']['v70_full_steps'],results
            baseline.write(smoke,dict(frozen_rollout=START,solver='fused_cuda',
                setup='256 forced-open lanes, half start at 70 mm/s and half at 100 mm/s; later commands are sampled normally',
                coverage=results))
        begin=START
        resume=args.anchor
        if args.resume_checkpoint is not None:
            resume=args.resume_checkpoint
            candidate=torch.load(resume,map_location='cpu',weights_only=False)
            begin=candidate['rollout']
            assert START < begin < END and candidate['task']['open_straight_pair_fraction']==FRACTION
            assert candidate['reward']==anchor['reward']
            baseline.verify_checkpoint(resume,begin)
        command=shlex.split(baseline.read(args.reference/'start.json')['command'])
        command[0]=sys.executable
        folder=args.out/f'train-from-{begin}'
        folder.mkdir()
        for key,value in (('--resume',resume),('--out',folder),('--mechanical-urdf',urdf),
                          ('--target-samples',END*STEPS),('--rollouts',END-begin)):
            command[command.index(key)+1]=str(value)
        assert command[command.index('--eval-every')+1]=='50'
        command += ['--open-straight-pair-fraction',str(FRACTION)]
        expected=cfg | {'task':cfg['task']|{'open_straight_pair_fraction':FRACTION},
                        'train':cfg['train']|{'rollouts':END-begin,'target_samples':END*STEPS}}
        baseline.write(folder/'start.json',dict(start=begin,target=END,command=shlex.join(command),
                       resume_sha256=baseline.sha(resume),added_steps_target=(END-begin)*STEPS))
        saved={}
        next_check=0.
        config_checked=False
        with (folder/'train.log').open('w') as log,(args.out/'watch.jsonl').open('a') as watch:
            proc=subprocess.Popen(command,cwd=source,stdout=log,stderr=subprocess.STDOUT)
            baseline.write(args.out/'active.json',dict(phase='training',worker=proc.pid,start=begin,target=END))
            try:
                while proc.poll() is None:
                    if not config_checked and (folder/'config.json').exists():
                        assert baseline.read(folder/'config.json')==expected,'Unexpected continuation configuration'
                        config_checked=True
                    if config_checked and (folder/'progress.json').exists() and time.monotonic()>=next_check:
                        status=audit(folder,begin,saved)
                        print(json.dumps(dict(time=datetime.now().astimezone().isoformat(),**status)),file=watch,flush=True)
                        next_check=time.monotonic()+900
                    time.sleep(5)
                if proc.returncode:
                    raise RuntimeError(f'Trainer exited {proc.returncode}. See {folder/"train.log"}.')
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=30)
        status=audit(folder,begin,saved)
        assert config_checked and status['rollout']==END and status['samples_since_A1200']==196608000
        baseline.write(args.out/'training-finished.json',status)
        baseline.write(args.out/'active.json',dict(phase='training_finished',target=END))


if __name__=='__main__':
    main()
