#!/usr/bin/env python3
"""Render real-time single or matched A/B replays from independent evaluation traces."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
from matplotlib import animation, pyplot as plt
import numpy as np


@dataclass
class Replay:
    time: np.ndarray
    body: np.ndarray
    motion: np.ndarray
    cmd: np.ndarray
    row: dict
    meta: dict
    pipe: np.ndarray | None


def load(folder: Path, group: str, track: str) -> Replay:
    if group == 'open':
        data = folder / 'open_traces.npz'
        summary = folder / 'open_summary.json'
    else:
        data = folder / group / 'eval_v6_traj.npz'
        summary = folder / group / 'eval_v6_summary.json'
    meta = json.loads(summary.read_text(encoding='utf-8'))
    row = next(r for r in meta['results'] if r['track'] == track)
    with np.load(data) as f:
        i = f['track_names'].tolist().index(track)
        time = np.r_[0., f['time_s']]
        valid = f['valid'][:, i]
        n = int(valid.sum())
        if not np.all(valid[:n]):
            raise ValueError(f'Non-contiguous trace for {track}')
        if group == 'open':
            body = f['plate_xyz_m'][:n+1, i]
            motion = f['motion'][:n, i][:, (0, 2)]
            pipe = None
        else:
            body = np.concatenate((f['initial_x'][None, i, :12, :3], f['x'][:n, i, :12, :3]))
            motion = np.stack((f['vx_mm_s'][:n,i]*1e-3, f['wz_rad_s'][:n,i]), axis=1)
            pipe = f['pipe_cfg'][i]
        cmd = f['cmd_applied'][:n, i]
    if len(body.shape) != 3 or body.shape[1:] != (12, 3):
        raise ValueError('Replay requires the 12 plates of the six-segment CAD body')
    if not all(np.isfinite(x).all() for x in (body, cmd, motion)):
        raise ValueError(f'Invalid data in valid prefix for {track}')
    if group == 'open':
        seconds = 30.0 if 'dynamic' in row and not meta.get('speed_step') else meta.get('steady_seconds', 20.0)
        time = time[:round(seconds/meta['policy_dt_s'])+1]
    return Replay(time, body, motion, cmd, row, {k: meta[k] for k in ('cumulative_samples', 'seed')}, pipe)


def pipe_points(pipe: np.ndarray | None) -> np.ndarray:
    if pipe is None:
        return np.zeros((0, 2))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from serpworm.physics.pipe_geometry import build_pipe_mujoco_geoms
    xml = ET.fromstring(f'<pipe>{build_pipe_mujoco_geoms(pipe)}</pipe>')
    return np.array([np.fromstring(g.attrib['pos'], sep=' ')[:2] for g in xml.findall('geom')]).reshape(-1, 2)


def render(replays: dict[str, Replay], track: str, out: Path, *, compare_checkpoints: bool = False) -> None:
    a, *remaining = replays.values()
    for b in remaining:
        if a.meta['seed'] != b.meta['seed'] or not np.array_equal(a.time, b.time):
            raise ValueError('Replay requires a matched evaluation seed and frame timing')
        if not compare_checkpoints and a.meta['cumulative_samples'] != b.meta['cumulative_samples']:
            raise ValueError('Paired A/B replay requires a matched sample count')
        if not np.array_equal(a.body[0], b.body[0]):
            raise ValueError('Starting plate layouts differ')
        if not np.array_equal(a.pipe, b.pipe):
            raise ValueError('Pipe geometry differs')
        shared_steps = min(len(a.cmd), len(b.cmd))
        if a.pipe is None and not np.array_equal(a.cmd[:shared_steps], b.cmd[:shared_steps]):
            raise ValueError('Applied commands differ in the shared valid prefix')
    if len(a.time) < 2:
        raise ValueError('Empty replay clock')
    dt = a.time[1]
    if not np.allclose(np.diff(a.time), dt):
        raise ValueError('Nonuniform replay clock')
    guide = pipe_points(a.pipe)
    xy = np.concatenate([r.body[..., :2].reshape(-1, 2) for r in replays.values()] + [guide])
    lo, hi = xy.min(axis=0)-.08, xy.max(axis=0)+.08
    columns = len(replays)
    fig = plt.figure(figsize=(10.4 if columns==2 else 8.4, 5.8), layout='constrained')
    grid = fig.add_gridspec(3, columns, height_ratios=(3, 1, 1))
    title = fig.suptitle('')
    state = []
    colors = ('#157d86', '#ae631b')
    for col, ((label, r), color) in enumerate(zip(replays.items(), colors)):
        ax = fig.add_subplot(grid[0, col])
        ax.set(xlim=(lo[0],hi[0]), ylim=(lo[1],hi[1]), xlabel='World X (m)', ylabel='World Y (m)')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=.2)
        if len(guide):
            ax.scatter(*guide.T, color='#607790', s=2, alpha=.25, label='Pipe geometry (projection)')
            ax.legend(loc='best', fontsize=7)
        ax.plot(*r.body[0,:,:2].T, marker='.', color='0.65', lw=1)
        path, = ax.plot([], [], color=color, lw=1, alpha=.5)
        spine, = ax.plot([], [], color='#526578', lw=1, alpha=.7)
        segments = [ax.plot([], [], '.-', lw=2.4, ms=4, color=color, alpha=1 if k%2 else .64)[0] for k in range(6)]
        head, = ax.plot([], [], 'o', color='#a92a32', ms=4)
        status = ax.set_title('', loc='left', fontsize=9)
        markers = []
        for j, (channel, scale) in enumerate((('Forward (mm/s)',1000), ('Yaw (rad/s)',1))):
            chart = fig.add_subplot(grid[j+1, col])
            fixed = np.concatenate([series[:,j] for case in replays.values() for series in (case.cmd,case.motion)])*scale
            lo_v, hi_v = min(0.,fixed.min(initial=0.)), max(0.,fixed.max(initial=0.))
            pad = .06*max(hi_v-lo_v,1. if j==0 else .03)
            chart.set(xlim=(0, r.time[-1]), ylim=(lo_v-pad,hi_v+pad), ylabel=channel)
            ts = r.time[1:len(r.motion)+1]
            if len(ts):
                chart.step(np.r_[0.,ts], np.r_[r.cmd[:1,j],r.cmd[:,j]]*scale,
                           where='pre', color='0.42', lw=1, ls='--', label='Applied command')
                chart.plot(ts,r.motion[:,j]*scale,color=color,lw=1,label='Measured')
            chart.grid(alpha=.18)
            if j == 1:
                chart.set_xlabel('Simulation time (s)')
            if j == 0 and col == 0 and len(ts):
                chart.legend(loc='best', fontsize=7, ncols=2)
            markers.append(chart.axvline(0,color='0.15',lw=1))
        state.append((label, r, path, spine, segments, head, markers, status))

    def update(frame: int):
        samples = '' if compare_checkpoints else f'  |  {a.meta["cumulative_samples"]:,} samples'
        title.set_text(f'{track}{samples}  |  t = {a.time[frame]:.1f} s')
        for label, r, path, spine, segments, head, markers, status in state:
            k = min(frame, len(r.body)-1)
            pts = r.body[k,:,:2]
            path.set_data(*r.body[:k+1,:,:2].mean(axis=1).T)
            spine.set_data(*pts.T)
            for j, line in enumerate(segments):
                line.set_data(*pts[2*j:2*j+2].T)
            head.set_data(pts[-1:,0], pts[-1:,1])
            for marker in markers:
                marker.set_xdata([r.time[frame]]*2)
            note = ''
            if frame >= len(r.body)-1:
                failure_time = r.row.get('first_failure_s')
                if failure_time is not None and r.time[frame] >= failure_time-1e-6:
                    note = '  |  Guard stopped'
                elif 'exited_pipe' in r.row and frame == len(r.time)-1:
                    note = '  |  Full passage' if r.row['exited_pipe'] else '  |  No full passage'
                elif r.row['failed'] and failure_time is None and 'exited_pipe' not in r.row:
                    note = '  |  Distance failed'
                if frame > k:
                    note += f'  |  Held at {r.time[k]:.1f} s'
            count = f'  |  {r.meta["cumulative_samples"]:,} samples' if compare_checkpoints else ''
            status.set_text(label + count + note)

    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        movie = animation.FuncAnimation(fig, update, frames=len(a.time), interval=dt*1000)
        if out.suffix == '.mp4':
            writer = animation.FFMpegWriter(fps=1/dt, codec='h264', extra_args=['-threads', '1', '-pix_fmt', 'yuv420p'])
        elif out.suffix == '.gif':
            writer = animation.PillowWriter(fps=1/dt)
        else:
            raise ValueError('Output must be .mp4 or .gif')
        temp = out.with_stem(out.stem + '.partial')
        movie.save(temp, writer=writer, dpi=100)
        temp.replace(out)
    finally:
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pair', type=Path, help='Trace directory, or the parent of the A and B trace directories')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--single', metavar='LABEL', help='Render one replay')
    mode.add_argument('--peer', type=Path, help='Render A from the supplied directory and B from this directory')
    mode.add_argument('--compare-checkpoints', type=Path, metavar='LATER_REPLAY',
                      help='Compare two training milestones on the same evaluation case')
    p.add_argument('--group', default='open', choices=('open','pipe_standard','pipe_offset_minus20','pipe_offset_plus20'))
    p.add_argument('--track', required=True)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--ffmpeg', type=Path, help='Path to ffmpeg when not installed on PATH')
    args = p.parse_args()
    if args.ffmpeg:
        matplotlib.rcParams['animation.ffmpeg_path'] = str(args.ffmpeg.resolve(strict=True))
    if args.single:
        replays = {args.single: load(args.pair, args.group, args.track)}
    elif args.compare_checkpoints:
        replays = {}
        for folder in (args.pair, args.compare_checkpoints):
            replay = load(folder, args.group, args.track)
            count = replay.meta['cumulative_samples']
            steps, remainder = divmod(count, 196608)
            label = f'A{steps}' if not remainder else str(folder.name)
            if label in replays:
                p.error('--compare-checkpoints requires two distinct checkpoints')
            replays[label] = replay
    elif args.peer:
        replays = {arm: load(folder, args.group, args.track) for arm, folder in zip('AB', (args.pair, args.peer))}
    else:
        replays = {arm: load(args.pair / arm, args.group, args.track) for arm in 'AB'}
    render(replays, args.track, args.out, compare_checkpoints=args.compare_checkpoints is not None)


if __name__ == '__main__':
    main()
