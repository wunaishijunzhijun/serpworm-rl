#!/usr/bin/env python3
"""Summarize verified shared-history and paired closed-loop traces."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

TRACKS = ('hard_70_wz+0.00', 'hard_profile_+1', 'hard_profile_-1')
LABELS = ('Straight 70 mm/s', 'Return from -0.2 rad/s', 'Return from +0.2 rad/s')
START = (60, 210, 210)
END = (400, 250, 250)
DT = .1


def trajectory(poses):
    center = poses[..., :2].mean(1)
    axes = poses[:, -1, :2] - poses[:, 0, :2]
    heading = np.unwrap(np.arctan2(axes[:,1], axes[:,0]))
    head = axes[0] / np.linalg.norm(axes[0])
    offs = 1000*(center-center[0])
    return offs @ head, offs @ np.array([-head[1],head[0]]), np.degrees(heading - heading[0])


def read_loop(p, t):
    if not (p/'state_fingerprints.json').exists():
        return None
    d = np.load(p/'open_traces.npz')
    lane = list(d['track_names']).index(TRACKS[t])
    a, b = START[t], END[t]
    end = a + int(np.logical_and.accumulate(d['valid'][a:b,lane]).sum())
    x, y, yaw = trajectory(d['plate_xyz_m'][a:end+1,lane])
    e = np.load(p/'execution.npz')
    mask = (e['track_idx']==t) & (e['tick']<end)
    desired = np.degrees(e['desired_rad'][mask])
    data = d['motion'][a:end,lane]
    points = {}
    for n in (1, 5, 10, 20, 40, 80, 160, 240, b-a):
        if n <= end-a:
            duration = round(n*DT,1)
            points[str(duration)] = dict(forward_mm=x[n], lateral_mm=y[n], max_abs_lateral_mm=np.abs(y[:n+1]).max(),
                                         heading_deg=yaw[n], vx_mm_s=1000*data[:n,0].mean(), mean_wz_rad_s=data[:n,2].mean(),
                                         mean_yaw_target_deg=desired[:n].mean(0).tolist(),
                                         mean_actual_joint_yaw_deg=np.degrees(d['angle_rad'][a:a+n,lane,12:]).mean(0).tolist())
    distance_points = {}
    for distance in (1000., 2000.):
        reached = np.flatnonzero(x >= distance)
        if len(reached):
            j = reached[0]
            frac = (distance-x[j-1])/(x[j]-x[j-1])
            distance_points[str(int(distance))] = dict(lateral_mm=y[j-1]+frac*(y[j]-y[j-1]),
                heading_deg=yaw[j-1]+frac*(yaw[j]-yaw[j-1]), time_s=(j-1+frac)*DT)
    return dict(points=points, distance_points=distance_points, valid_steps=end-a, expected_steps=b-a, first_action=d['raw_actions'][a,lane].tolist(),
                curve=(x, y, yaw), local_trace=d['raw_actions'][a:end,lane])


def common(p, t, oracle=None):
    d = np.load(p/'same_input.npz')
    idx = np.flatnonzero(d['track_idx']==t)
    a = START[t]
    branch = int(np.flatnonzero(d['tick'][idx]==a)[0])
    est_scale = np.array(json.loads((p/'diagnostic_meta.json').read_text())['scales'])*[1000,1000,1]
    z = {key:d[key][idx] for key in ('tick','filtered','weight','expert','estimate','truth','act','desired_rad','command')}
    z['estimated_velocity'] = z['estimate'][...,:3]*est_scale
    z['true_velocity'] = z['truth'][...,:3]*est_scale
    z['desired_deg'] = np.degrees(z['desired_rad'])
    est, true = z['estimated_velocity'], z['true_velocity']
    angle, w, expert = z['desired_deg'], z['weight'], z['expert']
    first = {key:z[key][branch].tolist() for key in ('estimated_velocity','true_velocity','desired_deg','act','weight','expert','command')}
    rows = {}
    for t0, t1 in ((-2.,0.),(0.,.5),(0.,1.),(0.,2.),(0.,4.),(4.,8.),(8.,16.)):
        use = (z['tick']>=a+round(t0/DT)) & (z['tick']<a+round(t1/DT))
        if use.sum() != round((t1-t0)/DT):
            continue
        p0, p1 = expert[use,0,:,12:], expert[use,1,:,12:]
        w0, w1 = w[use,0], w[use,1]
        rms = lambda x: float(np.sqrt(np.mean(x*x)))
        # Slot-index counterfactual averaged over order of substitution. This is
        # arithmetic at the pre-squash mix, not a network or dynamics intervention.
        def decompose(order):
            pp, ww = p1[:,order], w1[:,order]
            weight_effect = (((ww-w0)[...,None])*(p0+pp)*.5).sum(1)
            output_effect = (((ww+w0)[...,None])*(pp-p0)*.5).sum(1)
            return rms(weight_effect), rms(output_effect)
        permutations = list(itertools.permutations(range(4)))
        best = min(permutations, key=lambda perm: rms(p1[:,perm]-p0))
        a0, a1 = angle[use,0], angle[use,1]
        delta = a1-a0
        row = dict(n=int(use.sum()), true_mean_velocity=true[use].mean(0).tolist(),
                    estimate_mean=est[use].mean(0).tolist(), estimate_mae=np.abs(est[use]-true[use,None]).mean(0).tolist(),
                    estimate_ab_abs_delta=np.abs(est[use,1]-est[use,0]).mean(0).tolist(),
                    mapped_yaw_mean_deg=angle[use].mean(0).tolist(), mapped_signed_delta_deg=delta.mean(0).tolist(),
                    mapped_yaw_rms_difference_deg=rms(delta), raw_tendon_rms_difference=rms(z['act'][use,1,:12]-z['act'][use,0,:12]),
                    raw_yaw_rms_difference=rms(z['act'][use,1,12:]-z['act'][use,0,12:]),
                    router_mean=w[use].mean(0).tolist(), router_top_share=np.stack([(w[use,k].argmax(1)[:,None]==np.arange(4)).mean(0) for k in range(2)]).tolist(),
                    expert_yaw_raw_mean=expert[use,:,:,12:].mean(0).tolist(), expert_yaw_raw_rms_delta_by_slot=np.sqrt(((p1-p0)**2).mean((0,2))).tolist(),
                    raw_mix_rms=rms((w1[...,None]*p1-w0[...,None]*p0).sum(1)),
                    raw_mix_router_and_expert_term_rms_same_index=decompose((0,1,2,3)),
                    raw_mix_router_and_expert_term_rms_min_expert_distance=decompose(best), min_expert_distance_slot_permutation=best)
        if oracle is not None:
            y = oracle['truth_mapped_yaw_deg'][idx][use]
            row['both_true_velocity_mapped_yaw_mean_deg'] = y.mean(0).tolist()
            row['both_true_velocity_mapped_yaw_rms_difference_deg'] = rms(y[:,1]-y[:,0])
            row['own_true_velocity_action_intervention_yaw_rms_deg'] = [rms(y[:,i]-angle[use,i]) for i in range(2)]
            y2 = oracle['truth_wz_mapped_yaw_deg'][idx][use]
            row['own_true_wz_action_intervention_yaw_rms_deg'] = [rms(y2[:,i]-angle[use,i]) for i in range(2)]
            y3 = oracle['other_estimate_mapped_yaw_deg'][idx][use]
            row['estimate_swap_action_intervention_yaw_rms_deg'] = [rms(y3[:,i]-angle[use,i]) for i in range(2)]
        rows[f'{t0:+g} to {t1:+g}s'] = row
    return dict(first=first, windows=rows, series=z, branch=branch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--plot', action='store_true')
    args = p.parse_args()
    base = args.directory
    report = {}
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 4, figsize=(15, 9), layout='constrained')
        fig.suptitle('Same-state policy forks | six segments | hard floor', fontsize=15)
    colors = dict(native='#214877', swap='#b84526', yaw='#2e7656', tendon='#784777', truth='#997228', swap_truth='#aa3b7e')
    for j, name in enumerate(TRACKS):
        report[name] = {}
        for i, donor in enumerate(('A1000','A1200')):
            native = base/f'{donor}-native'
            orpath = native/'same_input_oracle.npz'
            c = common(native, j, np.load(orpath) if orpath.exists() else None)
            row = dict(same_history=dict(first=c['first'], windows=c['windows']), closed_loop={})
            report[name][donor] = row
            loop_series = {}
            for mode in colors:
                candidate = native if mode == 'native' else base/f'{donor}-{mode}'/f'group{min(j,1)}'
                check = candidate/'verification.json'
                if mode != 'native' and not check.exists():
                    continue
                r = read_loop(candidate, j)
                if r is None:
                    continue
                loop_series[mode] = r
                if mode in ('native','swap'):
                    np.testing.assert_array_equal(np.array(r['first_action']), c['series']['act'][c['branch'], i if mode=='native' else 1-i])
                    # The unmodified policy preserves the common replay on its source;
                    # the counterfactual must actually execute the alternate first action.
                row['closed_loop'][mode] = {k:v for k,v in r.items() if k not in ('curve','local_trace')}
                if mode != 'native':
                    row['closed_loop'][mode]['verification'] = json.loads(check.read_text())[name]
                if args.plot:
                    x,y,theta = r['curve']
                    controller = i if mode == 'native' else 1-i
                    label = ('A1000','A1200')[controller] if mode in ('native','swap') else {'yaw':'A1200 yaw only','tendon':'A1200 tendons only','truth':'Native with velocity truth','swap_truth':'Swapped with velocity truth'}[mode]
                    color = [colors['native'],colors['swap']][controller] if mode in ('native','swap') else colors[mode]
                    ax[j,2*i].plot(np.arange(len(theta))*DT, theta, color=color, label=label, lw=1.5)
                    ax[j,2*i+1].plot(x, y, color=color, label=label, lw=1.5)
            if 'native' in loop_series:
                _, yn, hn = loop_series['native']['curve']
                row['paired_effect_vs_native'] = {}
                for mode, result in loop_series.items():
                    if mode == 'native':
                        continue
                    _, y, h = result['curve']
                    count = min(len(y),len(yn))
                    dh, dy = h[:count]-hn[:count], y[:count]-yn[:count]
                    stable = np.flatnonzero(np.convolve((np.abs(dh)>=1.).astype(int), np.ones(6,dtype=int), mode='valid')==6) if count>=6 else []
                    row['paired_effect_vs_native'][mode] = dict(heading_delta_after_first_tick_deg=dh[1] if count>1 else None,
                        first_time_abs_heading_diff_ge_1deg_for_half_s=round(int(stable[0])*DT,1) if len(stable) else None,
                        final_heading_delta_deg=dh[-1], final_lateral_delta_mm=dy[-1])
            if args.plot:
                for k, ylabel, xlabel in ((0,'Body turn (deg)','Elapsed after fork (s)'), (1,'Lateral travel (mm)','Forward travel (mm)')):
                    axis = ax[j,2*i+k]
                    axis.axhline(0, color='.7', lw=.7)
                    axis.set(xlabel=xlabel, ylabel=ylabel)
                    axis.set_title(f'{donor} start | {LABELS[j]}', fontsize=9)
                    axis.grid(alpha=.2)
                ax[j,2*i].legend(frameon=False, fontsize=8)
        if args.plot:
            for k in (0,1):
                a,b = ax[j,k], ax[j,k+2]
                yy = (min(a.get_ylim()[0], b.get_ylim()[0]), max(a.get_ylim()[1], b.get_ylim()[1]))
                a.set_ylim(*yy)
                b.set_ylim(*yy)
    paired = {}
    for j, name in enumerate(TRACKS):
        left, right = [report[name][m]['closed_loop'] for m in ('A1000','A1200')]
        duration = str(round((END[j]-START[j])*DT,1))
        if 'swap' not in left or 'swap' not in right:
            continue
        cell = [[left[k]['points'].get(duration) for k in ('native','swap')],
                [right[k]['points'].get(duration) for k in ('swap','native')]]
        if any(v is None for row in cell for v in row):
            continue
        paired[name] = {}
        for key in ('heading_deg','lateral_mm','vx_mm_s','forward_mm'):
            a = np.asarray([[v[key] for v in row] for row in cell])
            enter_effect = (a[1]-a[0]).mean()
            policy_effect = (a[:,1]-a[:,0]).mean()
            paired[name][key] = dict(matrix_rows_prefix_columns_controller=a.tolist(),
                native_policy_gap=a[1,1]-a[0,0], average_entry_state_effect=enter_effect,
                average_controller_effect=policy_effect, controller_by_entry_interaction=float(np.diff(a[:,1]-a[:,0])[0]))
    (base/'matched_state_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    (base/'matched_state_factorial.json').write_text(json.dumps(paired, indent=2, allow_nan=False))
    if args.plot:
        fig.savefig(base/'matched_state_closed_loop.png', dpi=170)


if __name__ == '__main__':
    main()
