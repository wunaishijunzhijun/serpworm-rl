#!/usr/bin/env python3
"""Render synchronized comparison videos from the verified per-plate trajectories."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from render_v91_direction_pair import render_poses
from render_v91_open_yaw_pair import load, render


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--ffmpeg', type=Path, required=True)
    p.add_argument('--rollout', type=int, required=True)
    p.add_argument('--labels', nargs='+', required=True)
    p.add_argument('--control-name')
    p.add_argument('--paired-name')
    args = p.parse_args()
    matplotlib.rcParams['animation.ffmpeg_path'] = str(args.ffmpeg.resolve(strict=True))
    video = args.root / 'videos'
    video.mkdir(exist_ok=True)
    names = {'frozen': 'Frozen A1200', 'control': args.control_name or f'Original A{args.rollout}',
             'paired': args.paired_name or f'Extended A{args.rollout}'}
    for setting in ('nominal', 'held_low_friction', 'held_high_friction'):
        directory = args.root / 'straight' / setting
        doc = json.loads((directory / 'summary.json').read_text())
        base = next(row for row in doc['rows'] if row['arm'] == 'frozen' and row['case'] == 'v70')
        assert base['paired_state'] and base['fork_s'] == 0
        with np.load(directory / 'traces.npz') as traces:
            bodies = [traces[f'{arm}_v70_pose'] for arm in args.labels]
        render_poses(bodies, np.array(base['target_axis']), [names[a] for a in args.labels],
                     f"70 mm/s, zero turn | {setting.replace('_', ' ')} | friction {base['floor_mu']:.3f}",
                     video / f'straight-70-{setting}.mp4')
    snippets = {}
    for setting in ('nominal', 'held_low_friction', 'held_high_friction'):
        directory = args.root / 'gait' / setting
        doc = json.loads((directory / 'summary.json').read_text())
        for row in doc['rows']:
            if row['arm'] != 'frozen' or not row['paired_state'] or 'gait' not in row:
                continue
            gait = row['gait']['prefix']['gait']
            if gait in ('snake', 'mixed'):
                # Prefer 70 mm/s and choose by the shared prefix only, before inspecting outcomes.
                priority = (abs(row['speed_mm_s'] - 70), row['fork_s'], setting != 'nominal', setting)
                if gait not in snippets or priority < snippets[gait][0]:
                    snippets[gait] = (priority, row, directory)
    for gait, (_, row, directory) in snippets.items():
        fork = round(row['fork_s'] * 10)
        case = row['case']
        with np.load(directory / 'traces.npz') as traces:
            bodies = [traces[f'{arm}_{case}_pose'][fork:fork+251] for arm in args.labels]
        render_poses(bodies, np.array(row['target_axis']), [names[a] for a in args.labels],
                     f"Shared {gait} prelude at {row['speed_mm_s']} mm/s | {directory.name.replace('_', ' ')}",
                     video / f'gait-{gait}-{case}.mp4', duration_s=25)
    if 'control' in args.labels:
        bases = {a: args.root / 'regression' / a / 'formal' for a in ('control', 'paired')}
        scenes = (('open', 'hard_profile_+1'), ('open', 'hard_profile_-1'), ('pipe_standard', 'triple_wave_long'))
        for group, scene in scenes:
            render({names[arm]: load(path, group, scene) for arm, path in bases.items()}, scene, video / f'{scene}.mp4')


if __name__ == '__main__':
    main()
