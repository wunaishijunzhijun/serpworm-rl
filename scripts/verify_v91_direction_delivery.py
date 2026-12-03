#!/usr/bin/env python3
"""Verify a delivered paired direction experiment against the locked protocol."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import torch

REFERENCE = '5d763006148c6e3266e1d8cb145fdfa5b799b603990ccf312a1544c419a45c27'
STOPPED = '754aac4f175c4783b31f5d409a7af2df821dfcf2387d4991478af37c374c06d1'
ARMS = ('control', 'direction')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def check_hash_file(path, root):
    rows = 0
    for line in path.read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        f = (root / relative).resolve()
        assert f.is_relative_to(root.resolve()), relative
        assert sha(f) == expected, relative
        rows += 1
    return rows


def verify(root, anchor):
    root = root.resolve()
    a = torch.load(anchor, map_location='cpu', weights_only=False)
    assert sha(anchor) == REFERENCE and a['rollout'] == 1200 and a['samples'] == 235929600
    stopped_dir = root/'old-main-stop'
    assert sha(stopped_dir/'resume.pt') == STOPPED
    st = torch.load(stopped_dir/'resume.pt',map_location='cpu',weights_only=False)
    assert st['rollout']==1348 and st['samples']==265027584 and st['optimizer']['state'] and st['wm_optimizer']['state']
    assert read(stopped_dir/'verified.json')['sha256']==STOPPED
    program = read(root/'evaluation-protocol.json')
    cal = read(root/'calibration.json')
    for k in ('control','direction'):
        c = read(root/k/'config.json')
        expected = {f'ground_direction_{q}': cal[q] for q in ('window_s','axis_tau_s','scale_m_s','weight')}
        if k=='control':
            expected['ground_direction_weight']=0.
        assert all(c['reward'][q]==v for q,v in expected.items())
        for q,v in a['reward'].items():
            assert c['reward'][q]==(list(v) if isinstance(v,tuple) else v),q
    c,d = [read(root/arm/'config.json') for arm in ARMS]
    for arm in (c,d):
        arm['reward'].pop('ground_direction_weight')
    assert c == d

    guard_audit = {}
    for arm in ARMS:
        path = root/arm
        history = read(path/'progress.json')['history']
        assert [r['rollout'] for r in history] == list(range(1201,1251))
        assert all(r['samples']==r['rollout']*196608 for r in history)
        assert all(r['plate_solver_actual']=='fused_cuda' and r['entropy_coef_actual']==.00048
                   and r['fast_straight']['wrong_command_steps']==0
                   for r in history)
        # The original trainer counts terminal solver failures in the fixed
        # PPO transition budget and masks their unavailable telemetry.
        assert all(0<=r['invalid_telemetry_steps']<=r['guard_breakdown']['nonfinite']<=r['guards'] for r in history)
        guard_audit[arm] = dict(guard_events=sum(r['guards'] for r in history),
            terminal_nonfinite_telemetry=sum(r['invalid_telemetry_steps'] for r in history),
            unavailable_risk_values=sum(r['unavailable_world_model_risk_values'] for r in history))
        for r in history:
            g=r['ground_direction']
            assert 0<g['window_steps']<=g['eligible_steps']<=196608 and g['nonfinite_steps']==0
            assert g['enabled']==(arm=='direction')
            if arm=='control':
                assert g['nonzero_cost_steps']==g['cost_sum']==0.
            else:
                assert g['nonzero_cost_steps']>0 and g['cost_sum']>0.
        for r in (1225,1250):
            cp=path/f'ckpt_r{r}.pt'
            ck=torch.load(cp,map_location='cpu',weights_only=False)
            assert ck['rollout']==r and ck['samples']==r*196608 and ck['frame_size']==77 and ck['action_size']==17
            assert ck['optimizer']['state'] and ck['wm_optimizer']['state']
            assert all(torch.isfinite(w).all() for w in ck['model'].values())
    probes=[read(root/arm/'direction-first-rollout.json') for arm in ARMS]
    assert probes[0]['first_rollout_paired_sha256']==probes[1]['first_rollout_paired_sha256']
    assert probes[0]['nonzero_cost_steps']==0<probes[1]['nonzero_cost_steps']
    assert probes[0]['window_steps']==probes[1]['window_steps']

    for r in (1225,1250):
        for seed in program['held_out']['seeds']:
            p=root/'evaluation'/f'paired-r{r}'/str(seed)
            j=read(p/'primary_summary.json')
            assert j['seed']==seed and j['actual_solver']=='fused_cuda' and len(j['state_checks'])==3
            assert len(j['weights'])==3 and all(Path(q).name==f'ckpt_r{stop}.pt' for q,stop in zip(j['weights'],(1200,r,r)))
            with np.load(p/'primary_traces.npz') as traces:
                assert len(traces.files)==9
                for scene, s in j['state_checks'].items():
                    assert s['fields']>=80 and len(s['sha256'])==64
                    pts = [traces[f'{arm}_{scene}'] for arm in ('frozen',*ARMS)]
                    assert all(x.ndim==3 and x.shape[1:]==(12,3) and np.isfinite(x).all() for x in pts)
                    assert all(np.array_equal(pts[0][0],x[0]) for x in pts[1:])
                    for arm,x in zip(('frozen',*ARMS),pts):
                        metrics=j['results'][arm][scene]
                        assert len(x)==round(metrics['valid_s']*10)+1
                        if not metrics['reached_2m']:
                            assert metrics['max_abs_lateral_first_2m_mm'] is None
    for arm in ('frozen',*ARMS):
        rg=root/'evaluation/regression'/arm
        assert len(read(rg/'extension_verification.json')['matched_fields'])>=7
        for f,n in [('formal/pipe_standard',15),('formal/pipe_offset_minus20',5),
                    ('formal/pipe_offset_plus20',5),('pipe_standard_45s',15)]:
            p=read(rg/f/'eval_v6_summary.json')
            assert len(p['results'])==n and p['plate_solver']=='fused_cuda'
            assert 'All plate centers' in p['exit_definition']
        for f in ('formal','long'):
            p=read(rg/f/'open_summary.json')
            assert p['plate_solver_actual']=='fused_cuda'
            names={t['track'] for t in p['results']}
            assert {'hard_70_wz+0.00','hard_100_wz+0.00','hard_130_wz+0.00',
                    'hard_profile_+1','hard_profile_-1'}<=names
            if f=='formal':
                assert any('grass' in s for s in names)
    arr=sorted((root/'videos').glob('*.mp4'))
    assert len(arr)>=3
    for f in arr:
        b=f.read_bytes()
        assert len(b)>10000 and b[4:8]==b'ftyp' and b'moov' in b[:20000],f
    records=[json.loads(line) for line in (root/'watch-15m.jsonl').read_text().splitlines()]
    assert records[-1]['finished']
    assert {'control','direction'} <= {r['arm'] for r in records if r.get('verification')}
    assert not [r for r in records if 'error' in r]
    assert all((root/tag).read_text().strip()=='ok' for tag in ('training.finished','evaluation.finished','package.finished'))
    checksum_count=check_hash_file(root/'results.sha256',root)
    assert checksum_count>=10
    return dict(anchor_sha256=REFERENCE,stop_sha256=STOPPED,arms_verified=list(ARMS),
                identical_first_rollout=True,checked_checkpoints_per_arm=2,held_out_pairs_per_milestone=9,
                formal_pipe_rows_per_arm=25,pipe_extension_rows_per_arm=15,
                watch_entries=len(records), training_guard_audit=guard_audit, archive_checksums_verified=checksum_count, videos=[v.name for v in arr])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--anchor',type=Path,required=True)
    p.add_argument('--bundle',type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.bundle:
        digest_path=a.bundle.with_suffix(a.bundle.suffix+'.sha256')
        assert sha(a.bundle)==digest_path.read_text().split()[0]
        with tarfile.open(a.bundle,'r:gz') as tar:
            tar.extractall(a.root,filter='data')
    result=verify(a.root,a.anchor)
    (a.root/'delivery-verified.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
