#!/usr/bin/env python3
"""Replace only the current velocity feature on recorded common histories (CPU)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_six_v91_open_yaw as native


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--a1000', type=Path, required=True)
    p.add_argument('--a1200', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    weights = [torch.load(p, map_location='cpu', weights_only=False) for p in (args.a1000,args.a1200)]
    models = [native.build_autonomous_model_from_ckpt(w, 'cpu') for w in weights]
    for donor in ('A1000','A1200'):
        p = args.directory/f'{donor}-native'
        if not p.is_dir():
            continue
        d = np.load(p/'same_input.npz')
        trace = np.load(p/'open_traces.npz')
        lane = np.asarray(json.loads((p/'diagnostic_meta.json').read_text())['lanes'])[d['track_idx']]
        prev = trace['applied_actions'][d['tick']-1,lane,12:]
        truth = torch.from_numpy(d['truth'][:,:3])
        hist = torch.from_numpy(d['history'])
        valid = trace['valid'][d['tick']-1,lane]
        if not valid.all():
            raise RuntimeError('Cannot map from invalid previous actions')
        pack = {}
        with torch.inference_mode():
            guesses = [m.action_with_estimate(hist) for m in models]
            for key, entry in (('act',0), ('estimate',1)):
                val = torch.stack([z[entry] for z in guesses], dim=1).numpy()
                np.testing.assert_allclose(val,d[key],rtol=2e-4,atol=1e-5)
                pack[f'cpu_native_{key}_max_delta'] = np.max(np.abs(val-d[key]))
            for tag in ('truth','truth_wz','other_estimate'):
                actions = []
                for i,m in enumerate(models):
                    original = m._actor_input_from_parts

                    def replacement(ctx,h,z,est,future,raw_skip):
                        est = est.clone()
                        if tag == 'other_estimate':
                            est[:,:3] = guesses[1-i][1][:,:3]
                        elif tag == 'truth_wz':
                            est[:,2] = truth[:,2]
                        else:
                            est[:,:3] = truth
                        return original(ctx,h,z,est,future,raw_skip)

                    with patch.object(m, '_actor_input_from_parts', replacement):
                        acts, _ = m.action_with_estimate(hist)
                    actions.append(acts.numpy())
                a = np.stack(actions, axis=1)
                scale = weights[0]['task']['delta_step_scale']
                limit = native.HardwareConfig(**weights[0]['hardware']).yaw_action_limit_rad
                mapped = lambda a: np.degrees(np.clip(prev[:,None] + a[:,:,12:]*scale,-1.,1.)*limit)
                np.testing.assert_allclose(mapped(d['act'].astype(np.float64)), np.degrees(d['desired_rad']), atol=1e-10, rtol=1e-10)
                pack[f'{tag}_act'] = a
                pack[f'{tag}_mapped_yaw_deg'] = mapped(a.astype(np.float64))
        np.savez_compressed(p/'same_input_oracle.npz', **pack)
        print(donor, 'CPU vs GPU max:', pack['cpu_native_act_max_delta'], pack['cpu_native_estimate_max_delta'])


if __name__ == '__main__':
    main()
