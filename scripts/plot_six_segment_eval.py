#!/usr/bin/env python3
"""Plot measured world trajectories and synchronized gait from a six-segment evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from matplotlib import pyplot as plt

SRC = Path(__file__).resolve().parents[1] / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from serpworm.physics.pipe_geometry import build_pipe_mujoco_geoms


def plot_evaluation(folder: Path, output: Path, animate: bool = False) -> None:
    summary = json.loads((folder / 'eval_v6_summary.json').read_text(encoding='utf-8'))
    with np.load(folder / 'eval_v6_traj.npz') as saved:
        names = saved['track_names'].tolist()
        if summary['segments'] != 6:
            raise ValueError('Expected a six-segment evaluation')
        poses = saved['x'][:, :, :12, :2]
        initial = saved['initial_x'][:, :12, :2]
        valid = saved['valid']
        times = saved['time_s']
        yaw = np.degrees(saved['yaw_joint_rad'])
        length = saved['segment_length_mm']
        pipes = saved['pipe_cfg']
    rows = {row['track']: row for row in summary['results']}
    heading = initial[:, -1] - initial[:, 0]
    heading = heading / np.linalg.norm(heading, axis=1, keepdims=True)
    lateral = np.column_stack((-heading[:, 1], heading[:, 0]))
    centers = poses.mean(axis=2) - initial.mean(axis=1)
    displacement = np.stack((np.einsum('tbi,bi->tb', centers, heading),
                             np.einsum('tbi,bi->tb', centers, lateral)), axis=-1) * 1000

    n_cols = min(3, len(names))
    n_rows = (len(names) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.8*n_cols, 2.65*n_rows), squeeze=False)
    motion_bound = max(5.0, float(np.nanmax(np.abs(displacement)))) * 1.12
    scene_fig, scene_axes = plt.subplots(n_rows, n_cols, figsize=(3.8*n_cols, 2.65*n_rows), squeeze=False)
    scene_artists = []
    for i, ax in enumerate(axes.flat):
        scene_ax = scene_axes.flat[i]
        if i >= len(names):
            ax.axis('off')
            scene_ax.axis('off')
            continue
        row = rows[names[i]]
        xy = np.concatenate((np.zeros((1, 2)), displacement[valid[:, i], i]), axis=0)
        ax.plot(xy[:, 0], xy[:, 1], color='#127782', linewidth=2)
        ax.scatter(xy[-1, 0], xy[-1, 1], color='#b84936' if row['failed'] else '#127782', s=22)
        ax.axhline(0, color='#929ca6', linestyle='--', linewidth=.7)
        ax.axvline(0, color='#929ca6', linestyle='--', linewidth=.7)
        ax.set(xlim=(-motion_bound, motion_bound), ylim=(-motion_bound, motion_bound),
               xlabel='Along start heading (mm)', ylabel='Cross-track (mm)')
        ax.set_aspect('equal', adjustable='box')
        verdict = 'guard stopped' if row['failed'] else f'{int(valid[:, i].sum())} valid steps'
        ax.set_title(f'{names[i]}\n{verdict}', fontsize=9)
        ax.grid(alpha=.18)

        geo = ET.fromstring(f'<pipe>{build_pipe_mujoco_geoms(pipes[i])}</pipe>')
        pipe_xy = np.array([np.fromstring(node.attrib['pos'], sep=' ')[:2] for node in geo.findall('geom')])
        if pipe_xy.size:
            scene_ax.scatter(pipe_xy[:, 0], pipe_xy[:, 1], s=1.7, color='#a2b3bf', alpha=.22)
        body_frames = np.concatenate((initial[i, None], poses[valid[:, i], i]), axis=0)
        path = body_frames.mean(axis=1)
        scene_ax.plot(path[:, 0], path[:, 1], color='#087987', linewidth=1.2)
        scene_ax.plot(initial[i, :, 0], initial[i, :, 1], '.--', color='#8b96a0', linewidth=.8)
        scene_body, = scene_ax.plot(body_frames[-1, :, 0], body_frames[-1, :, 1], '.-', color='#087987', linewidth=1.5)
        scene_head, = scene_ax.plot(*body_frames[-1, -1], 'o', color='#9b4c27', markersize=3.5)
        scene_ax.set(xlabel='World X (m)', ylabel='World Y (m)', title=names[i])
        scene_ax.set_aspect('equal', adjustable='datalim')
        scene_ax.grid(alpha=.17)
        scene_artists.append((body_frames, scene_body, scene_head))
    fig.suptitle('Six-segment PPO evaluation · fixed world axes')
    fig.tight_layout()
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'world_trajectories.png', dpi=150)
    plt.close(fig)
    scene_fig.suptitle('Six-segment body · start (grey), end (teal), head (orange)')
    scene_fig.tight_layout()
    scene_fig.savefig(output / 'body_overview.png', dpi=150)
    if animate:
        from matplotlib.animation import FuncAnimation, PillowWriter

        def update(frame: int):
            for frames, body, head in scene_artists:
                xy = frames[min(frame, len(frames) - 1)]
                body.set_data(xy[:, 0], xy[:, 1])
                head.set_data(xy[-1:, 0], xy[-1:, 1])
            scene_fig.suptitle(f'Six-segment trajectories · {frame * summary["policy_dt_s"]:.1f} s')

        clip = FuncAnimation(scene_fig, update, frames=range(0, len(times) + 1, 2))
        clip.save(output / 'body_replay.gif', writer=PillowWriter(fps=5), dpi=70)
    plt.close(scene_fig)

    preferred = [0]
    pipe_ids = [i for i, name in enumerate(names) if 'full_body_exited' in rows[name] or 'exited_pipe' in rows[name]]
    if pipe_ids and pipe_ids[0] != 0:
        preferred.append(pipe_ids[0])
    fig, axes = plt.subplots(len(preferred), 2, figsize=(10, 3.15*len(preferred)), squeeze=False)
    for row_axes, i in zip(axes, preferred):
        mask = valid[:, i]
        ts = times[mask]
        if ts.size:
            row_axes[0].plot(ts, yaw[mask, i])
            delta = length[mask, i] - length[mask, i][0]
            row_axes[1].plot(ts, delta)
            row_axes[0].legend([f'J{j}' for j in range(1, 6)], ncols=5, fontsize=8)
            row_axes[1].legend([f'S{j}' for j in range(1, 7)], ncols=6, fontsize=8)
        row_axes[0].set(ylabel='Yaw angle (deg)', title=f'{names[i]} · five hinges')
        row_axes[1].set(ylabel='Length change (mm)', title=f'{names[i]} · six segments')
        for ax in row_axes:
            ax.set_xlabel('Time (s)')
            ax.grid(alpha=.18)
    fig.suptitle('Measured gait channels, indexed tail to head')
    fig.tight_layout()
    fig.savefig(output / 'synchronized_gait.png', dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluation', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--animate', action='store_true')
    args = parser.parse_args()
    plot_evaluation(args.evaluation, args.out or args.evaluation, args.animate)


if __name__ == '__main__':
    main()
