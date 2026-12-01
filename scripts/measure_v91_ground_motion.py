#!/usr/bin/env python3
"""Measure ground motion, shape and yaw from archived evaluation telemetry."""

import argparse
import json
from pathlib import Path

import numpy as np


def whole_body_geometry(pose):
    xy = pose[..., :2]
    chord = xy[:, -1] - xy[:, 0]
    segment = xy[:, 1::2] - xy[:, ::2]
    segment /= np.linalg.norm(segment, axis=-1, keepdims=True).clip(1e-12)
    axis = segment.mean(axis=1)
    chord_heading = np.unwrap(np.arctan2(chord[:, 1], chord[:, 0]))
    mean_heading = np.unwrap(np.arctan2(axis[:, 1], axis[:, 0]))
    return xy.mean(axis=1), chord_heading, mean_heading, np.linalg.norm(axis, axis=1)


def shape_recurrence_width(shape, dt):
    """Return one repeat only when both halves agree on a strong shape recurrence."""
    candidates = np.arange(round(.5/dt), round(5./dt)+1)
    picks = []
    for part in np.array_split(shape, 2):
        if len(part) < candidates[-1]*2:
            return None
        # Both actuator banks are in radians. Weight channels by actual motion;
        # a virtually constant actuator contributes little to the recurrence.
        clock = np.linspace(-1., 1., len(part))
        trend = np.column_stack((np.ones(len(part)), clock))
        centered = part - trend @ np.linalg.lstsq(trend, part, rcond=None)[0]
        correlation = []
        for lag in candidates:
            a, b = centered[:-lag], centered[lag:]
            denom = np.linalg.norm(a)*np.linalg.norm(b)
            correlation.append(float((a*b).sum()/denom) if denom > 1e-9 else 0.)
        corr = np.array(correlation)
        peaks = np.flatnonzero((corr[1:-1] > corr[:-2]) & (corr[1:-1] >= corr[2:]))+1
        strong = peaks[corr[peaks] >= max(.80, corr.max()-.08)]
        if not len(strong):
            return None
        picks.append(int(candidates[strong[0]]))
    if abs(picks[0] - picks[1]) > max(1, .10*min(picks)):
        return None
    return round(np.mean(picks))


def across_repeats(heading, shape, dt):
    width = shape_recurrence_width(shape, dt)
    if width is None:
        return None
    turn = (heading[width:] - heading[:-width]) / (width*dt)
    return dict(seconds=float(width*dt), signed_yaw_rad_s=float(turn.mean()),
                yaw_rms_rad_s=float(np.sqrt(np.mean(turn**2))), windows=len(turn))


def drift_before_distance(forward, lateral, distance):
    reaches = np.flatnonzero(forward >= distance)
    if not len(reaches):
        return None
    i = reaches[0]
    at_crossing = np.interp(distance, forward[i-1:i+1], lateral[i-1:i+1])
    return float(max(abs(at_crossing), np.abs(lateral[:i]).max()))


def time_to_turn_rate(motion, target, dt):
    width = max(1, round(.5/dt))
    if len(motion) < 2*width:
        return None
    average = np.convolve(motion, np.full(width, 1./width), mode='valid')
    matches = np.abs(average-target) <= max(.010, .15*abs(target))
    confirmed = np.flatnonzero(np.convolve(matches.astype(int), np.ones(width+1,dtype=int), mode='valid') == width+1)
    return float((confirmed[0]+width)*dt) if len(confirmed) else None


def motion_metrics(pose, motion, angles, command, dt):
    center, chord, axis, coherence = whole_body_geometry(pose)
    forward = np.array((np.cos(chord[0]), np.sin(chord[0])))
    left = np.array((-forward[1], forward[0]))
    displacement = center-center[0]
    projected = displacement @ forward
    lateral = displacement @ left
    net = float(projected[-1])
    total_body_forward = float(motion[:, 0].sum()*dt)
    steady_ix = min(len(motion), round(6./dt))
    angle_change = float(np.degrees(axis[-1]-axis[0]))
    result = dict(
        duration_s=float(len(motion)*dt), start_projection_m=net,
        maximum_start_projection_m=float(projected.max()), body_forward_m=total_body_forward,
        ground_path_m=float(np.linalg.norm(np.diff(center, axis=0), axis=1).sum()),
        net_chord_yaw_deg=float(np.degrees(chord[-1]-chord[0])), net_mean_axis_yaw_deg=angle_change,
        mean_axis_yaw_deg_per_body_forward_m=angle_change/total_body_forward if total_body_forward >= 1. else None,
        minimum_mean_axis_norm=float(coherence.min()), max_abs_lateral_mm=float(1000*np.abs(lateral).max()),
        last_mean_axis_deg=float(np.degrees(axis[-1])),
    )
    for name, start in (('full', 0), ('after_6s', steady_ix)):
        if start >= len(motion):
            result[name] = None
            continue
        seconds = (len(motion)-start)*dt
        ground_step = np.diff(lateral[start:])/dt
        result[name] = dict(body_forward_mm_s=float(1000*motion[start:, 0].mean()),
                            start_projected_forward_mm_s=float(1000*(net-projected[start])/seconds),
                            start_projected_lateral_mm_s=float(1000*(lateral[-1]-lateral[start])/seconds),
                            mean_abs_start_projected_lateral_mm_s=float(1000*np.abs(ground_step).mean()),
                            mean_body_lateral_mm_s=float(1000*motion[start:, 1].mean()),
                            mean_axis_yaw_rad_s=float((axis[-1]-axis[start])/seconds),
                            max_abs_5_joint_yaw_deg=np.degrees(np.abs(angles[start:, 12:]).max(axis=0)).tolist())
    for threshold in (1, 2):
        drift = drift_before_distance(projected, lateral, threshold)
        result[f'first_{threshold}m_max_abs_lateral_mm'] = 1000*drift if drift is not None else None
    fixed = len(command) and np.all(command == command[0])
    result['steady_shape_recurrence'] = across_repeats(axis[steady_ix:], angles[steady_ix:], dt) if fixed else None
    if fixed and command[0, 1] != 0:
        result['wz_response_s'] = time_to_turn_rate(np.diff(chord)/dt, command[0, 1], dt)
    return result, (center, projected, lateral, chord, axis, coherence)


def measure(folder, dest):
    report = json.loads((folder/'open_summary.json').read_text(encoding='utf-8'))
    assert report['plate_solver_actual'] == 'fused_cuda'
    dt = report['policy_dt_s']
    with np.load(folder/'open_traces.npz') as raw:
        valid, time_s, tracks = raw['valid'], raw['time_s'], raw['track_names']
        positions = raw['plate_xyz_m']
        rows = []
        geometry = np.full((*positions.shape[:2], 7), np.nan)
        for j, name in enumerate(tracks):
            existing = next(row for row in report['results'] if row['track'] == name)
            length = int(valid[:, j].sum())
            assert valid[:length, j].all() and not valid[length:, j].any()
            pose = positions[:length+1, j]
            motion = raw['motion'][:length, j]
            angles = raw['angle_rad'][:length, j]
            telemetry = raw['cmd_applied'][:length, j]
            assert all(np.isfinite(x).all() for x in (pose, motion, angles, telemetry))
            row, (xy, fwd, lat, chord, axis, coherence) = motion_metrics(pose, motion, angles, telemetry, dt)
            geometry[:length+1, j, :] = np.column_stack((xy, fwd, lat, chord, axis, coherence))
            if 'dynamic' in existing:
                for phase in existing['dynamic']:
                    t0 = round(phase['start_s']/dt)
                    t1 = t0 + phase['valid_steps']
                    if t1 <= t0:
                        continue
                    phase['net_mean_axis_yaw_deg'] = float(np.degrees(axis[t1]-axis[t0]))
                    phase['net_chord_yaw_deg'] = float(np.degrees(chord[t1]-chord[t0]))
                    phase['mean_axis_yaw_error_deg'] = float(np.degrees(axis[t1]-axis[t0]-dt*telemetry[t0:t1, 1].sum()))
                    phase['net_ground_displacement_mm'] = float(1000*np.linalg.norm(xy[t1]-xy[t0]))
                    phase['complete_stop_5s'] = bool(phase['stop'] and phase['valid_steps'] == round(5./dt))
            rows.append(existing | row)
        full_steady_straight = {r['command_vx_mm_s']: r['after_6s']['body_forward_mm_s'] for r in rows
                                if r['track'].startswith('hard_') and r.get('command_wz_rad_s') == 0 and r['after_6s']}
        for r in rows:
            if r['track'].startswith('hard_') and r.get('command_wz_rad_s') and r['after_6s']:
                straight = full_steady_straight.get(r['command_vx_mm_s'])
                r['steady_speed_loss_vs_zero_yaw_mm_s'] = straight-r['after_6s']['body_forward_mm_s'] if straight is not None else None
        dest.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest/'ground_motion_traces.npz', channels=('center_x_m','center_y_m','start_forward_m',
                            'start_lateral_m','chord_yaw_rad','mean_axis_yaw_rad','mean_axis_norm'),
                            ground_motion=geometry, time_s=np.r_[0.,time_s], track_names=tracks,
                            command=raw['cmd_applied'], joint_yaw_rad=raw['angle_rad'][:, :, 12:], valid=valid)
    (dest/'ground_motion_summary.json').write_text(json.dumps(report | {'results': rows}, indent=2, allow_nan=False),
                                                  encoding='utf-8')
    print(f'Measured {len(rows)} trajectories from {folder}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    measure(args.source, args.out)
