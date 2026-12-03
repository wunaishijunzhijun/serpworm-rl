#!/usr/bin/env python3
"""Run the fixed 907 regression matrix and independently verify 45 s pipe extensions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import eval_six_v91_open_yaw as native


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weight',type=Path,required=True)
    p.add_argument('--urdf',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reuse',type=Path,default=None,
                   help='Reuse verified 36 s and open artifacts if complete')
    args=p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    kw=dict(seed=907,mechanical_urdf=args.urdf,device='cuda',plate_solver='fused_cuda',
            require_plate_solver=True,save_traj=True)
    formal=args.reuse/'formal' if args.reuse else args.out/'formal'
    long=args.reuse/'long' if args.reuse else args.out/'long'
    ext=args.out/'pipe_standard_45s'
    for path,name,extra in ((formal,'open_summary.json',{}),
       (long,'open_summary.json',dict(long_diagnostic=True,long_dynamic=True))):
        if args.reuse:
            assert (path/name).is_file()
        elif not (path/name).is_file():
            native.evaluate_open(args.weight,path,args.urdf,seed=907,device='cuda',solver='fused_cuda',
                                 require_solver=True,archive_raw=True,**extra)
    for label,tr,offset in (('pipe_standard',native.STANDARD_PIPES,None),
                            ('pipe_offset_minus20',native.OFFSET_PIPES,-20),('pipe_offset_plus20',native.OFFSET_PIPES,20)):
        if args.reuse:
            assert (formal/label/'eval_v6_summary.json').is_file()
        elif not (formal/label/'eval_v6_summary.json').is_file():
            native.evaluate_autonomous_v6(args.weight,formal/label,seconds=36.,track_names=tr,
                                           pipe_lateral_offset_mm=offset,**kw)
    if not (ext/'eval_v6_summary.json').is_file():
        native.evaluate_autonomous_v6(args.weight,ext,seconds=45.,track_names=native.STANDARD_PIPES,**kw)
    a=np.load(formal/'pipe_standard/eval_v6_traj.npz')
    b=np.load(ext/'eval_v6_traj.npz')
    n=len(a['valid'])
    for k in ('track_names','initial_x','pipe_cfg'):
        np.testing.assert_array_equal(a[k],b[k])
    for k in ('valid','cmd_applied','x','raw_action'):
        np.testing.assert_array_equal(a[k],b[k][:n],err_msg=k)
    out=dict(prefix_seconds=36.,extension_seconds=45.,matched_fields=['track_names','initial_x','pipe_cfg','valid','cmd_applied','x','raw_action'],
             actual_solver='fused_cuda',formal=str(formal),long=str(long))
    (args.out/'extension_verification.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
