#!/usr/bin/env python3
"""Verify a frozen actor's closed-loop response to a perfect yaw estimate."""

import argparse
import json
from pathlib import Path

import numpy as np

from measure_v91_ground_motion import motion_metrics


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def comparison(oracle, native, train_cfg):
    measured = read(oracle/'open_summary.json')
    paired = 'oracle_yaw_pair' in measured
    if not paired and native is None:
        raise ValueError('Supply --native with the original raw-action replay when the runs are separate')
    protocol = measured['oracle_yaw_pair' if paired else 'oracle_yaw_all']
    reference = measured if paired else read(native/'open_summary.json')
    assert all(measured[k]==reference[k] for k in ('rollout','seed','policy_dt_s','cumulative_samples','reward_arm'))
    assert measured['plate_solver_actual']==reference['plate_solver_actual']=='fused_cuda'
    dt = measured['policy_dt_s']
    active = round(protocol['active_from_s']/dt)
    scale = max(.10, read(train_cfg)['task']['wz_max_rad_s'])
    with np.load(oracle/'open_traces.npz') as data, np.load((oracle if paired else native)/'open_traces.npz') as old:
        tracks = old['track_names'].tolist()
        if paired:
            tracks = tracks[:len(tracks)//2]
        assert np.array_equal(data['time_s'], old['time_s'])
        rows = []
        worst_pose = worst_actions = worst_feed = 0.
        alpha = -np.expm1(-dt/.25)
        results = {r['track']:r for r in measured['results']}
        originals = {r['track']:r for r in reference['results']}
        for k, track in enumerate(tracks):
            oracle_track = f'oracle_{track}' if paired else track
            i = data['track_names'].tolist().index(oracle_track)
            assert np.array_equal(data['cmd_applied'][:active,i],old['cmd_applied'][:active,k])
            before = data['plate_xyz_m'][:active+1,i]-old['plate_xyz_m'][:active+1,k]
            worst_pose = max(worst_pose,float(np.abs(before).max()))
            actions = data['raw_actions'][:active,i]-old['raw_actions'][:active,k]
            worst_actions = max(worst_actions,float(np.abs(actions).max()))
            variants = []
            for label, trace, lane, case in [('native',old,k,originals[track]),('oracle',data,i,results[oracle_track])]:
                length = int(trace['valid'][:,lane].sum())
                assert length > active
                pose = trace['plate_xyz_m'][:length+1,lane]
                motion = trace['motion'][:length,lane]
                angle_rad = trace['angle_rad'][:length,lane]
                command = trace['cmd_applied'][:length,lane]
                row, _ = motion_metrics(pose,motion,angle_rad,command,dt)
                prior_filtered = []
                state = 0.
                for yaw in motion[:,2]:
                    prior_filtered.append(state)
                    state += alpha*(yaw-state)
                learned = scale*trace['estimate'][:length,lane,2]
                yaw_truth = np.asarray(prior_filtered)
                if 'actor_yaw_feature_normalized' in trace:
                    expected = learned.copy()
                    if label == 'oracle':
                        expected[active:] = yaw_truth[active:]
                    actual = scale*trace['actor_yaw_feature_normalized'][:length,lane]
                    worst_feed = max(worst_feed,float(np.abs(actual-expected).max()))
                row.update(physical_mean_yaw_rad_s=float(yaw_truth[active:].mean()),
                           learned_mean_yaw_rad_s=float(learned[active:].mean()), failed=case['failed'],
                           guard_failed=case['guard_failed'], failure_reasons=case['failure_reasons'],
                           dynamic=case.get('dynamic'))
                variants.append((label,row))
            rows.append(dict(track=track, **dict(variants)))
    if max(worst_feed,worst_pose,worst_actions)>1e-7:
        raise ValueError(f'Observation substitution or the unchanged control did not match: {worst_feed}, {worst_pose}, {worst_actions}')
    return dict(rollout=measured['rollout'], samples=measured['cumulative_samples'], seed=measured['seed'],
                original_batch_layout=not paired, protocol=protocol, pre_intervention_max_plate_error_m=worst_pose,
                pre_intervention_max_raw_action_error=worst_actions, max_feature_error_rad_s=worst_feed,
                source=str(oracle), comparison=str(oracle if paired else native), results=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('oracle', type=Path)
    parser.add_argument('--native', type=Path, help='Original raw-action trace for a separate oracle run')
    parser.add_argument('--train-config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = comparison(args.oracle,args.native,args.train_config)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
    print(f'Validated {len(out["results"])} closed-loop comparisons to {args.out}')
