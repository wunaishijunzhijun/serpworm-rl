#!/usr/bin/env python3
"""Archive locked comparison checks and 15-minute rollout diagnostics."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
from datetime import datetime
import torch


def meta(path, rollout):
    c=torch.load(path,map_location='cpu',weights_only=False)
    state=c['model']
    opt=[c[k]['state'] for k in ('optimizer','wm_optimizer')]
    assert state and all(opt)
    assert all(torch.isfinite(x).all() for x in state.values())
    assert all(torch.isfinite(t).all() for s in opt for v in s.values() for t in v.values() if torch.is_tensor(t))
    assert c['rollout']==rollout and c['samples']==rollout*196608
    assert c['metrics']['plate_solver_actual']=='fused_cuda'
    return dict(path=str(path),rollout=rollout,samples=c['samples'],sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def check(root,arm,complete=False):
    p=root/arm
    progress=json.loads((p/'progress.json').read_text())
    latest=progress['latest']
    r=latest['rollout']
    assert latest['samples']==r*196608 and latest['plate_solver_actual']=='fused_cuda'
    assert 1201<=r<=1250 and latest['entropy_coef_actual']==.00048
    assert math.isfinite(latest['sps'])
    assert latest['fast_straight']['wrong_command_steps']==0
    g=latest['ground_direction']
    assert g['nonfinite_steps']==0 and g['enabled']==(arm=='direction')
    if arm=='control':
        assert g['cost_sum']==g['nonzero_cost_steps']==0
    else:
        assert g['cost_sum']>0 and g['nonzero_cost_steps']>0
    key=('rollout','samples','sps','kl','guards','invalid_telemetry_steps','ground_direction','fast_straight')
    found=dict(arm=arm,latest={k:latest.get(k) for k in key},
               checkpoints=[meta(p/f'ckpt_r{x}.pt',x) for x in (1225,1250) if x<=r])
    if arm=='direction':
        b,t=[json.loads((root/n/'direction-first-rollout.json').read_text()) for n in ('control','direction')]
        assert b['first_rollout_paired_sha256']==t['first_rollout_paired_sha256'], 'first rollout input/physics mismatch'
        configs=[json.loads((root/n/'config.json').read_text()) for n in ('control','direction')]
        for c in configs:
            c['reward'].pop('ground_direction_weight')
        assert configs[0]==configs[1], 'training config differs beyond the direction weight'
        found['identical_first_rollout']=True
    if complete:
        assert r==1250 and len(progress['history'])==50 and len(found['checkpoints'])==2
        (p/'verified.json').write_text(json.dumps(found,indent=2,allow_nan=False))
    return found


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('arm',nargs='?',choices=('control','direction'))
    p.add_argument('--complete',action='store_true')
    p.add_argument('--watch',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    if not args.watch:
        print(json.dumps(check(args.out,args.arm,args.complete),allow_nan=False),flush=True)
        return
    out=args.out
    while True:
        pid=(out/'launcher.pid').read_text().strip() if (out/'launcher.pid').exists() else ''
        stat=subprocess.run(['ps','-p',pid,'-o','stat='],capture_output=True,text=True).stdout.strip() if pid else ''
        arm=(out/'active-arm').read_text().strip() if (out/'active-arm').exists() else ''
        result=dict(time=datetime.now().astimezone().isoformat(timespec='seconds'),arm=arm,
                    process_status=stat,finished=(out/'training.finished').exists())
        if arm in ('control','direction') and (out/arm/'progress.json').is_file():
            try:
                result['verification']=check(out,arm)
            except (OSError,KeyError,ValueError,RuntimeError,AssertionError) as error:
                result['error']=str(error)
        print(json.dumps(result,allow_nan=False),flush=True)
        if result['finished'] or not stat or stat.startswith('Z'):
            return
        time.sleep(900)


if __name__=='__main__':
    main()
