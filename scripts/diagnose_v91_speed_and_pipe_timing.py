#!/usr/bin/env python3
"""Locate fast straight-line yaw and pipe tail slowdown in a frozen-policy replay."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from measure_v91_ground_motion import whole_body_geometry
from serpworm.physics.pipe_geometry import pipe_arc_progress_np
from serpworm.rl.eval_autonomous import _Track, _forward_portal_crossings, _pipe_completion, _pipe_portals


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def estimate_period(shape, dt):
    """Estimate a period from the recurrence of all 17 measured actuator angles."""
    shape = shape - shape.mean(axis=0)
    first, last = round(1.0/dt), round(4.0/dt)
    scores = {}
    for lag in range(first-1, last+2):
        left, right = shape[:-lag], shape[lag:]
        scale = np.linalg.norm(left)*np.linalg.norm(right)
        scores[lag] = float(np.sum(left*right)/scale) if scale else 0.
    peaks = [lag for lag in range(first,last+1) if scores[lag]>scores[lag-1] and scores[lag]>=scores[lag+1]]
    if not peaks:
        return None, None
    best = max(scores[lag] for lag in peaks)
    lag = next(lag for lag in peaks if scores[lag]>=best-.08)
    return (lag,scores[lag]) if scores[lag]>=.75 else (None,scores[lag])


def speed_diagnostics(folder):
    rows, samples, phases = [], [], []
    for summary_path in sorted(folder.glob('speed-*/open_summary.json')):
        report = json.loads(summary_path.read_text(encoding='utf-8'))
        assert report['speed_step'] and report['rollout']==600 and report['plate_solver_actual']=='fused_cuda'
        dt = report['policy_dt_s']
        with np.load(summary_path.with_name('open_traces.npz')) as trace:
            assert trace['valid'].all() and np.all(trace['cmd_applied'][...,1:]==0)
            assert trace['track_names'].tolist()==['hard_100_130_100','hard_130_direct']
            assert trace['valid'].shape==(round(40/dt),2)
            assert np.array_equal(trace['plate_xyz_m'][0,0],trace['plate_xyz_m'][0,1])
            if 'heldout_hard_floor_wheel_mu' in report:
                assert len(set(report['heldout_hard_floor_wheel_mu'].values()))==1
            for lane, track in enumerate(trace['track_names']):
                mu = report.get('heldout_hard_floor_wheel_mu',{}).get(str(track))
                xy, chord, axis, _ = whole_body_geometry(trace['plate_xyz_m'][:,lane])
                shape = trace['angle_rad'][:,lane]
                vx = trace['motion'][:,lane,0]*1000
                cmd = trace['cmd_applied'][:,lane,0]*1000
                target, reached = np.rad2deg(trace['yaw_target_rad'][:,lane]), np.rad2deg(shape[:,12:])
                desired = [(0,8,'start_100'),(8,28,'step_up_130'),(28,40,'step_down_100')] if lane==0 else [(0,40,'direct_130')]
                for start, end, phase in desired:
                    a,b = round(start/dt),round(end/dt)
                    np.testing.assert_allclose(cmd[a:b], 130. if phase.endswith('130') else 100., rtol=0, atol=1e-9)
                    period, match = estimate_period(shape[a+round(4/dt):b],dt)
                    # Segment-start windows show transients. Overlapping steady windows
                    # check whether the signed result depends on that choice of phase.
                    n = period or round(2/dt)
                    pace = (float(n*dt) if period else None)
                    def snapshot(x, y):
                        return dict(mean_vx_mm_s=float(vx[x:y].mean()),
                                    yaw_delta_deg=float(np.rad2deg(axis[y]-axis[x])),
                                    chord_delta_deg=float(np.rad2deg(chord[y]-chord[x])),
                                    yaw_target_mean_deg=target[x:y].mean(axis=0).tolist(),
                                    yaw_reached_mean_deg=reached[x:y].mean(axis=0).tolist())
                    for i in range(a,b-n+1,n):
                        row = snapshot(i,i+n)
                        rows.append(dict(seed=report['seed'],wheel_mu=mu,track=str(track),phase=phase,
                                         start_s=round(i*dt,6),end_s=round((i+n)*dt,6),period_s=pace,
                                         repeat_correlation=match,command_mm_s=float(cmd[i]),**row))
                    if period:
                        steady = a+round(4/dt)
                        all_starts = np.arange(steady,b-n+1)
                        turns = np.rad2deg(axis[all_starts+n]-axis[all_starts])
                        stability = dict(positive_cycle_fraction=float((turns>0).mean()),
                                         rolling_cycle_yaw_median_deg=float(np.median(turns)))
                    else:
                        stability = dict(positive_cycle_fraction=None,rolling_cycle_yaw_median_deg=None)
                    phases.append(dict(seed=report['seed'],wheel_mu=mu,track=str(track),phase=phase,period_s=pace,
                                       repeat_correlation=match,first_2s=snapshot(a,a+round(2/dt)),
                                       first_4s=snapshot(a,a+round(4/dt)),rest=snapshot(a+round(4/dt),b),
                                       whole=snapshot(a,b),**stability))
                for i in range(len(vx)):
                    samples.append(dict(seed=report['seed'],track=str(track),t_s=round(i*dt,6),vx_cmd_mm_s=cmd[i],
                                        measured_t_s=round((i+1)*dt,6),vx_mm_s=vx[i],
                                        mean_axis_yaw_deg=np.rad2deg(axis[i+1]-axis[0]),
                                        center_x_m=xy[i+1,0],center_y_m=xy[i+1,1],
                                        **{f'yaw_target_{j+1}_deg':v for j,v in enumerate(target[i])},
                                        **{f'yaw_reached_{j+1}_deg':v for j,v in enumerate(reached[i])}))
    if rows:
        write_csv(folder/'speed-cycles.csv',rows)
        write_csv(folder/'speed-samples.csv',samples)
    return phases


def pipe_diagnostics(folder, formal):
    dest = folder/'pipe-extended'
    report = json.loads((dest/'eval_v6_summary.json').read_text(encoding='utf-8'))
    original = json.loads((formal/'eval_v6_summary.json').read_text(encoding='utf-8'))
    for k in ('checkpoint','seed','plate_solver','policy_dt_s'):
        assert report[k]==original[k]
    assert report['plate_solver']=='fused_cuda' and report['rollout']==600
    dt = report['policy_dt_s']
    prefix = round(36/dt)
    timeseries, summaries = [], []
    with np.load(dest/'eval_v6_traj.npz') as extended, np.load(formal/'eval_v6_traj.npz') as short:
        for k in ('track_names','pipe_cfg','initial_x'):
            assert np.array_equal(extended[k],short[k]), k
        active, active_orig = extended['valid'],short['valid']
        x, x_orig = extended['x'],short['x']
        command, cmd_orig = extended['cmd_applied'],short['cmd_applied']
        assert len(x_orig)==prefix and np.array_equal(active[:prefix],active_orig)
        assert np.array_equal(command[:prefix][active_orig],cmd_orig[active_orig])
        assert np.array_equal(x[:prefix],x_orig), 'Extended run differs during the original protocol'
        names = extended['track_names'].tolist()
        official = {r['track']:r for r in original['results']}
        vx = extended['vx_mm_s']
        inside = extended['in_pipe']
        for track in ('triple_wave_long','triple_wave_long_R','uturn_180_L','uturn_180_R','double_L_Z_duct'):
            i = names.index(track)
            used = int(active[:,i].sum())
            cfg = extended['pipe_cfg'][i]
            xyz = np.concatenate((extended['initial_x'][None,i,:,:3],x[:used,i,:,:3]))
            inlet,outlet = _pipe_portals(_Track(track,0.,pipe=cfg.tolist()))
            crossing = _forward_portal_crossings(xyz[:,:12],outlet)
            hits = np.flatnonzero(crossing[:,11])
            assert len(hits)>0
            first = int(hits[0])+1
            hdist = outlet.signed_distance(xyz[:,11])
            at = (first - 1 - hdist[first-1]/(hdist[first]-hdist[first-1]))*dt
            tail = np.array([pipe_arc_progress_np(p,cfg) for p in xyz[:,0,:2]])*1000
            head = np.array([pipe_arc_progress_np(p,cfg)[0] for p in xyz[:,11,:2]])*1000
            tail_portal = outlet.signed_distance(xyz[:,0])*1000
            passed = _pipe_completion(xyz,12,inlet,outlet,dt)
            checkpoint = _pipe_completion(xyz[:prefix+1],12,inlet,outlet,dt)
            assert checkpoint['outlet_crossed_plate_count']==official[track]['outlet_crossed_plate_count']
            def window(start,end):
                a,b = round(start/dt),min(used,round(end/dt))
                if b<=a:
                    return None
                return dict(start_s=round(a*dt,3),end_s=round(b*dt,3),
                            tail_delta_mm=float(tail[b,0]-tail[a,0]),
                            tail_speed_mm_s=float((tail[b,0]-tail[a,0])/((b-a)*dt)),
                            body_vx_mm_s=float(vx[a:b,i].mean()),
                            applied_commands=np.unique(command[a:b,i],axis=0).tolist())
            for k in range(used):
                timeseries.append(dict(track=track,t_s=round((k+1)*dt,6),tail_arc_mm=tail[k+1,0],head_arc_mm=head[k+1],
                                       outlet_arc_mm=tail[0,1],tail_outlet_plane_mm=tail_portal[k+1],
                                       vx_cmd_mm_s=command[k,i,0]*1000,wz_cmd_rad_s=command[k,i,1],
                                       stop=bool(command[k,i,2]),in_pipe=bool(inside[k,i]),body_vx_mm_s=vx[k,i]))
            membership_exit = np.flatnonzero(~inside[first-1:used,i])
            summaries.append(dict(track=track,head_outlet_s=float(at),official_at_36s=checkpoint,
                                  measured_end_s=round(used*dt,3),extended=passed,
                                  first_no_plate_in_pipe_after_head_s=round((int(membership_exit[0])+first)*dt,3)
                                  if len(membership_exit) else None,
                                  extended_guard=next(r for r in report['results'] if r['track']==track)['failure_reasons'],
                                  tail_remaining_at_36s_mm=float(tail[0,1]-tail[prefix,0]),
                                  windows={name:window(start,end) for name,start,end in (
                                      ('before_head',at-3,at),('after_head',at,at+3),('head_to_36',at,36),('last_3s_formal',33,36),
                                      ('after_36',36,min(60.,passed['exit_time_s'] or 60.))) }))
    write_csv(folder/'pipe-timeline.csv',timeseries)
    return dict(formal_first_36s_exact=True,tracks=summaries)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--formal',type=Path)
    args=parser.parse_args()
    results=dict(speed=speed_diagnostics(args.folder))
    if args.formal:
        results['pipe']=pipe_diagnostics(args.folder,args.formal)
    (args.folder/'timing-summary.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf-8')
