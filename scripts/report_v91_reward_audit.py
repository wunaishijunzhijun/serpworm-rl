#!/usr/bin/env python3
"""Audit complete A scores and calibrate virtual yaw ablations without policy updates."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

MODES = ('native', 'swap', 'yaw', 'tendon')
WIDTHS = (1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.5, 5.0, 6.0)
FORK = 6
GAMMA = .994


def load_score(mode):
    settings = json.loads((mode/'reward_config.json').read_text())
    d = dict(np.load(mode/'reward_inputs.npz'))
    c, dt = settings['config'], settings['dt']
    v, cmd = d['velocity'], d['command']
    assert np.all(cmd == [0.07, 0., 0.]) and not d['failed'].any()
    vx = v[:,0]
    vy, wz = d['long_velocity'][:,1:].T
    command = cmd[:,0]
    safe = np.maximum(command,c['vx_progress_min_cmd_m_s'])
    vx_fit = c['vx_track_weight'] * np.exp(-((vx-command)/np.maximum(c['vx_sigma_ratio']*command,c['vx_sigma_min_m_s']))**2)
    vx_progress = c['vx_progress_weight'] * np.clip(np.clip(vx,*c['vx_progress_clip_m_s'])/safe,-1.,1.)
    vx_overspeed = -c['vx_overshoot_weight'] * np.clip(np.maximum(vx-command,0.)/safe,0.,1.5)
    yaw_ceiling = c['wz_track_weight']*(.20+.80*np.clip(vx/safe,0.,1.))
    def yaw_shape(e):
        return yaw_ceiling * (1.-.70*np.exp(-(e/c['wz_sigma_min_rad_s'])**2)
            -.30*np.exp(-(0.45*e/c['wz_sigma_min_rad_s'])**2))
    def yaw_quad(e):
        return c['wz_quad_weight']*np.minimum((e/.14)**2,2.5)
    def yaw_loss(e):
        return yaw_shape(e)+yaw_quad(e)
    yaw_score = yaw_ceiling-yaw_loss(wz)
    clearance_scale = max(1e-4,settings['soft_clearance_m']-settings['min_clearance_m'])
    terms = {k: dt*x for k,x in dict(
        vx_fit=vx_fit, vx_progress=vx_progress, vx_overspeed=vx_overspeed,
        yaw_ceiling=yaw_ceiling, yaw_error=-yaw_loss(wz),
        side_speed=-c['vy_penalty_weight'] * np.minimum((vy/c['vy_scale_m_s'])**2,2.),
        joints_mean_yaw=-c['straight_yaw_sym_weight'] * np.minimum(d['long_mean_yaw_sq'],1.5),
        wall=-c['wall_quad_weight'] * np.minimum(d['wall_force_max']/c['wall_force_scale_n'],4.)**2
             -c['wall_lin_weight'] * np.minimum(d['wall_force_mean']/c['wall_force_scale_n'],4.),
        slip=-c['slip_eff_weight'] * np.minimum(d['slip']/(np.hypot(vx,5e-4)-5e-4+c['slip_eff_v0_m_s']),3.),
        posture=-c['upright_weight'] * np.minimum(d['upright_err'],.5),
        contact=c['contact_weight'] * np.clip(d['contact_frac']-.5,-.5,.5),
        clearance=-c['barrier_weight'] * np.clip((settings['soft_clearance_m']-d['clearance'])/clearance_scale,0,1.5)**2,
        shock=-c['stop_shock_weight'] * np.clip((d['stop_force_max']-c['stop_shock_thresh_n'])/50.,0,2.)**2,
        edge=-c['edge_sat_weight'] * np.minimum(d['edge_sat_sq'], 2.),
        rate=-c['rate_weight_move'] * np.minimum(d['action_rate_sq'],6.),
        accel=-c['acc_weight_move'] * np.minimum(d['action_acc_sq'],6.),
        energy=-c['work_weight'] * np.minimum(d['work_rate'],c['work_clamp_w']),
        alive=np.full(len(vx),c['alive_bonus'])).items()}
    terms['total'] = sum(terms.values())
    terms['yaw_error_gaussian_memo']=-dt*yaw_shape(wz)
    terms['yaw_error_quadratic_memo']=-dt*yaw_quad(wz)
    for actual, expected in (
        (dt*yaw_score, d['r_wz']), (terms['clearance'], d['r_barrier']), (terms['wall'],d['r_wall']),
        (terms['vx_fit']+terms['vx_progress']+terms['vx_overspeed'],d['r_vx']),
        (terms['rate']+terms['accel']+terms['energy'],d['r_reg']), (terms['slip'],d['r_slip']),
        (terms['total'],d['reward_formula']),
    ):
        np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-8)
    np.testing.assert_array_equal(d['reward_formula'].astype(np.float32),d['reward_env'])
    np.testing.assert_allclose(terms['total'],d['reward_env'],rtol=0,atol=5e-8)
    run=np.load(mode/'open_traces.npz')
    lane=list(run['track_names']).index('hard_70_wz+0.00')
    motion=run['motion'][:,lane,:3]
    axes=run['plate_xyz_m'][:,lane,-1,:2]-run['plate_xyz_m'][:,lane,0,:2]
    angle=np.unwrap(np.arctan2(axes[:,1],axes[:,0]))
    np.testing.assert_allclose(np.diff(angle)/dt,motion[:,2],rtol=0,atol=1e-12)
    return dict(terms=terms, angle=angle, load=d, motion=motion, angle_rad=run['angle_rad'][:,lane],
                dt=dt, yaw_loss=yaw_loss, settings=settings)


def mean_window(x, n, dt):
    return np.r_[np.full(n-1,np.nan), (x[n:]-x[:-n])/(n*dt)]


def period(samples, dt):
    x=samples-samples.mean(axis=0)
    lags=np.arange(round(1./dt),round(5./dt)+1)
    def corr(n):
        a,b=x[n:],x[:-n]
        return float(np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b)))
    values = np.array([corr(n) for n in lags])
    candidates = np.flatnonzero((values[1:-1]>=values[:-2]) & (values[1:-1]>=values[2:]))+1
    near_best = [i for i in candidates if values[i] >= values.max()-.03]
    selected = min(near_best) if near_best else int(values.argmax())
    return dict(lag_s=round(lags[selected]*dt,1), repeat_corr=float(values[selected]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--wave', type=Path, required=True)
    p.add_argument('--plot', action='store_true')
    p.add_argument('--only-native', action='store_true', help='Verify the first captured branch before the rest finish.')
    args=p.parse_args()
    if args.only_native:
        b=load_score(args.out/'native')
        print('Native independent recomposition max abs error:',np.max(np.abs(b['terms']['total']-b['load']['reward_formula'])))
        return
    data={m: load_score(args.out/m) for m in MODES}
    dt=data['native']['dt']
    fork=round(FORK/dt)
    length=len(data['native']['motion'])
    windows=((0.,.1),(0.,.5),(0.,1.),(0.,1.7),(0.,2.),(0.,4.),(0.,8.),(0.,16.),(0.,34.),
             (2.,4.),(4.,8.),(8.,16.),(16.,34.))
    gamma=GAMMA**(np.arange(length)-fork)
    for b in data.values():
        for k in b['terms']:
            np.testing.assert_array_equal(b['terms'][k][:fork],data['native']['terms'][k][:fork])
    summary={}
    for mode,b in data.items():
        summary[mode]={}
        for a,z in windows:
            start,end=fork+round(a/dt),fork+round(z/dt)
            sl=slice(start,end)
            steps=b['terms']
            summary[mode][f'{a:g}–{z:g}']={
                'sum': {k:float(v[sl].sum()) for k,v in steps.items()},
                'discounted_from_fork':{k:float(v[sl]@gamma[sl]) for k,v in steps.items()},
                'instant_body_vx_mm_s':float(1000.*b['motion'][sl,0].mean()),
                'reward_vx_mae_mm_s':float(1000.*np.abs(b['load']['velocity'][sl,0]-.07).mean()),
                'instant_body_turn_deg':float(np.degrees(b['angle'][end]-b['angle'][start])),
                'mean_power_w':float(b['load']['work_rate'][sl].mean()),
            }
        steps=b['terms']
        gap=np.cumsum((steps['total']-data['native']['terms']['total'])[fork:])
        crossings=np.flatnonzero(np.sign(gap[1:]) != np.sign(gap[:-1]))+1
        summary[mode]['cumulative_vs_native']={'max':float(gap.max()),'time_at_max_s':(int(gap.argmax())+1)*dt,
            'min':float(gap.min()),'time_at_min_s':(int(gap.argmin())+1)*dt,
            'sign_change_time_s': ((crossings+1)*dt).round(3).tolist()}
        summary[mode]['score_check_max_abs'] = float(np.abs(steps['total']-b['load']['reward_formula']).max())
    wave=np.load(args.wave/'wave_envelope.npz')
    info=json.loads((args.wave/'wave_envelope.json').read_text())
    assert info['policy_dt_s']==dt and 28 in info['witness_grid'][0]['witness_ids']
    wave_rows=info['results'] if 'results' in info else info['candidates']
    idx=next(j for j,c in enumerate(wave_rows) if c.get('candidate_id',c.get('id',-1))==28)
    wpos=wave['plate_xyz_m'][:,idx]
    axis=wpos[:,-1,:2]-wpos[:,0,:2]
    wa=np.unwrap(np.arctan2(axis[:,1],axis[:,0]))
    def filtered(values,tau):
        result=[]
        alpha=-np.expm1(-dt/tau)
        for sample in values:
            result.append((result[-1] if result else 0.)*(1.-alpha)+alpha*sample)
        return np.asarray(result)
    w_ema=filtered(np.diff(wa)/dt,1.2)
    w_vx=filtered(wave['body_vel'][:,idx,0],.25)
    cfg=data['native']['settings']['config']
    def wave_yaw_cost(e):
        x=e/cfg['wz_sigma_min_rad_s']
        gate=cfg['wz_track_weight']*(.20+.80*np.clip(w_vx/.07,0.,1.))
        return gate*(1.-.70*np.exp(-x*x)-.30*np.exp(-(.45*x)**2))+cfg['wz_quad_weight']*np.minimum((e/.14)**2,2.5)
    validation_start=round(23/dt)
    calibration=slice(fork,validation_start)
    validation=slice(validation_start,length)
    old=np.stack([-b['terms']['yaw_error'] for b in data.values()])
    r1=2.*old  # stress test; candidate scale is not a trained hyperparameter recommendation
    scan=[]
    signals={}
    terms={}
    for width in WIDTHS:
        ticks=round(width/dt)
        err={m:mean_window(b['angle'],ticks,dt) for m,b in data.items()}
        new=np.stack([b['yaw_loss'](err[m])*dt for m,b in data.items()])
        scale=float(r1[:,calibration].sum()/new[:,calibration].sum())
        signals[width]=err
        terms[width]=scale*new
        sl=slice(round(6./dt),len(wa)-1)
        rms=lambda x:float(np.sqrt(np.mean(x*x)))
        stable=mean_window(wa,ticks,dt)[sl]
        scan.append(dict(width_s=width, calibrated_r2_loss_multiplier=scale,
                         r1_calibrated_loss=float(r1[:,calibration].mean()),
                         r2_calibrated_loss=float((scale*new)[:,calibration].mean()),
                         fixed_wave_rms_rad_s=rms(stable),
                         fixed_wave_old_ema_rms_rad_s=rms(w_ema[sl]),
                         fixed_wave_mean_yaw_loss_per_second=dict(R0=float(wave_yaw_cost(w_ema)[sl].mean()),
                             R1=float(2.*wave_yaw_cost(w_ema)[sl].mean()),
                             R2=float(scale*wave_yaw_cost(mean_window(wa,ticks,dt))[sl].mean())),
                         holdout_r2_vs_r1_mean_loss_ratio=float((scale*new)[:,validation].sum()/r1[:,validation].sum()),
                         calibration_mean_turn_signal_rms_rad_s={m:rms(err[m][calibration]) for m in MODES},
                         holdout_mean_turn_signal_rms_rad_s={m:rms(err[m][validation]) for m in MODES},
                         holdout_motion_vs_wave_signal_ratio=rms(err['swap'][validation])/rms(stable)))
    # A robust width must beat nearby widths, not just cancel a single oscillator.
    for j,row in enumerate(scan):
        row['neighbor_worst_separation']=min(x['holdout_motion_vs_wave_signal_ratio'] for x in scan[max(0,j-1):j+2])
    # Select using the calibration section plus fixed wave only; display holdout as a separate check.
    for j,row in enumerate(scan):
        row['calibration_neighbor_worst_separation']=min(
            x['calibration_mean_turn_signal_rms_rad_s']['swap']/x['fixed_wave_rms_rad_s']
            for x in scan[max(0,j-1):j+2])
    chosen=max(scan, key=lambda x:x['calibration_neighbor_worst_separation'])
    width=chosen['width_s']
    virtual={}
    arm_losses={'R0':old,'R1':r1,'R2':terms[width]}
    for i,(mode,b) in enumerate(data.items()):
        virtual[mode]={}
        for arm,loss in arm_losses.items():
            total=b['terms']['total']+old[i]-loss[i]
            virtual[mode][arm]={}
            for name,sl in (('calibration',calibration),('temporal_holdout',validation),('all',slice(fork,length))):
                virtual[mode][arm][name]=dict(score=float(total[sl].sum()),discounted_from_fork=float(total[sl]@gamma[sl]),
                     yaw_error_cost=float(loss[i,sl].sum()), weighted_yaw_error_cost=float(loss[i,sl]@gamma[sl]))
    native_total=data['native']['terms']['total']
    native_error=data['native']['terms']['yaw_error']
    limits={}
    for i, mode in enumerate(MODES):
        delta=data[mode]['terms']['total']-native_total
        loss_advantage=data[mode]['terms']['yaw_error']-native_error
        limits[mode]={}
        for a,z in ((0.,1.7),(0.,4.),(0.,34.)):
            sl=slice(fork+round(a/dt),fork+round(z/dt))
            base, slope=float(delta[sl].sum()),float(loss_advantage[sl].sum())
            limits[mode][f'{a:g}–{z:g}']=dict(R0_gap=base, gap_change_per_unit_added_original_error_multiplier=slope,
                multiplier_at_tie=1.-base/slope if slope else None)
    report=dict(fork_s=FORK,gamma=GAMMA,results=summary,linear_R1_sensitivity=limits,
                r2_window_scan=scan,selected_candidate=chosen,virtual_arms=virtual,
                periods={mode:period(b['angle_rad'][round(10./dt):],dt) for mode,b in data.items()},
                term_memos=['yaw_error_gaussian_memo','yaw_error_quadratic_memo'],
                scope='Nominal hard floor; same four frozen rollouts; held-out tail is temporal, not an independent seed.')
    (args.out/'reward_audit_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    if args.plot:
        plot(args.out,data,signals[width],width,fork,dt)
    with (args.out/'reward_terms.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); keys=list(data['native']['terms'])
        w.writerow(['mode','from_fork_s','vx_mm_s','wz_rad_s',*keys,'r1_yaw_loss','r2_yaw_loss','r2_residual_rad_s'])
        for i,(mode,b) in enumerate(data.items()):
            for j in range(fork,length):
                w.writerow([mode,round((j-fork+1)*dt,2),1000*b['motion'][j,0],b['motion'][j,2],
                            *(b['terms'][k][j] for k in keys),r1[i,j],terms[width][i,j],signals[width][mode][j]])


def plot(out, data, signals, width, fork, dt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout='constrained')
    fig.suptitle('Frozen 70 mm/s straight rollouts | same state at 6 s')
    labels = ('Keep A1000', 'Swap all to A1200', 'Swap yaw only', 'Swap tendons only')
    original = data['native']['terms']
    for (mode, b), label in zip(data.items(), labels):
        time = np.arange(1, len(b['motion'])-fork+1)*dt
        terms = b['terms']
        angle = np.degrees(b['angle'][fork+1:]-b['angle'][fork])
        axes[0,0].plot(time, np.cumsum((terms['total']-original['total'])[fork:]), label=label)
        axes[0,1].plot(time, angle)
        axes[1,0].plot(time, np.cumsum((terms['yaw_error']-original['yaw_error'])[fork:]))
        axes[1,1].plot(time, signals[mode][fork:])
    for axis, label in zip(axes.flat, ('Original reward gap vs A1000 (points)', 'Net whole-body yaw (deg)',
          'Original yaw error score gap (points)', f'{width:.1f} s net yaw residual (rad/s)')):
        axis.axhline(0, color='.65', lw=.6)
        axis.set(xlabel='Time from branch (s)', ylabel=label)
        axis.grid(alpha=.22)
    axes[0,0].legend(frameon=False, fontsize=8)
    fig.savefig(out/'reward_audit_curves.png', dpi=160)
    plt.close(fig)


if __name__=='__main__':
    main()
