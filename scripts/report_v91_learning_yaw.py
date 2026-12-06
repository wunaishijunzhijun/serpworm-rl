#!/usr/bin/env python3
"""Summarize causal and observational audits of learned straight gait yaw."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np


def gait(path):
    with np.load(path) as d:
        i=d['track_names'].tolist().index('hard_70_wz+0.00')
        t=d['angle_rad'][100:,i]
        wz=d['motion'][100:,i,2]
        mean=t.mean(0)
        z=t-mean
        repeats=[]
        for lag in range(10,51):
            s,r=z[lag:],z[:-lag]
            repeats.append(float(np.sum(s*r)/np.sqrt(np.sum(s*s)*np.sum(r*r))))
        rn=np.asarray(repeats)
        lags=np.flatnonzero((rn[1:-1]>rn[:-2])&(rn[1:-1]>=rn[2:]))+1
        period=10+int(min(k for k in lags if rn[k]>=rn.max()-.02))
        cycle_motion=np.degrees(np.convolve(wz,np.ones(period)*.1,mode='valid'))
        template=np.stack([z[j::period].mean(0) for j in range(period)])
        stats=dict(period_s=period*.1,repeat_correlation=rn[period-10],actual_mean_joint_yaw_deg=np.degrees(mean[12:]).tolist(),
             fraction_same_sign_cycles=float(max((cycle_motion>0).mean(),(cycle_motion<0).mean())),
             whole_body_net_deg_cycle_median=float(np.median(cycle_motion)),whole_body_net_deg_10_to_40=float(np.degrees(wz.sum()*.1)))
        return stats,template,wz


def corr_phase(a,b):
    rolls=(np.roll(b,j,axis=0) for j in range(len(a)))
    return float(max(np.sum(a*x)/np.sqrt(np.sum(a*a)*np.sum(x*x)) for x in rolls))


def read_neigh(out):
    summary={}
    for label in ('factor+0.00','factor-0.50','factor+0.50'):
        t=out/label
        metrics=json.loads((t/'open_summary.json').read_text())
        d=np.load(t/'open_traces.npz')
        q=np.load(t/'reward_inputs.npz')
        assert metrics['plate_solver_actual']=='fused_cuda'
        assert not q['terminated'].any() and not q['truncated'].any()
        settings=json.loads((t/'reward_config.json').read_text())
        i=d['track_names'].tolist().index('hard_70_wz+0.00')
        row=next(x for x in metrics['results'] if x['track']=='hard_70_wz+0.00')
        rr=q['reward_formula'][60:]
        summary[label]=dict(first_two_m_max_lateral_mm=row['max_abs_drift_first_2m_mm'],
             two_m_yaw_deg=row['heading_at_2m_deg'],speed_8_to_40_mm_s=float(d['motion'][80:,i,0].mean()*1000),
             net_body_yaw_6_to_40_deg=float(np.degrees(d['motion'][60:,i,2].sum()*.1)),
             total_reward_6_to_40=float(rr.sum()),discounted_reward=float(rr@(.994**np.arange(len(rr)))),
             verified_prefix_steps=settings['exact_original_prefix_steps'],max_target_error_deg=settings['max_target_error_deg'],
             target_clips=int(q.get('target_clips',np.array(0)).sum()),rate_clips=int(q.get('rate_clips',np.array(0)).sum()))
    return summary


def value_compare(out):
    rows={}
    a,b=[np.load(out/'value-check'/i/'reward_inputs.npz') for i in ('factor+0.00','factor-0.50')]
    for v,label in zip((a,b),('factor+0.00','factor-0.50')):
        np.testing.assert_array_equal(v['reward_formula'],np.load(out/label/'reward_inputs.npz')['reward_formula'])
    np.testing.assert_array_equal(a['critic_value'][:61],b['critic_value'][:61])
    delta=b['reward_env'].astype(float)-a['reward_env'].astype(float)
    td=delta+.994*(b['critic_next_value'].astype(float)-a['critic_next_value'].astype(float))-(b['critic_value'].astype(float)-a['critic_value'].astype(float))
    for n in (12,22,48,80,340):
        sl=slice(60,60+n)
        trace=(.994*.95)**np.arange(n)
        rows[str(n)]=dict(reward_only_delta_on_trace=float(delta[sl]@trace),
                       frozen_critic_TD_lambda_difference=float(td[sl]@trace))
    return dict(note='Two deterministic counterfactuals, not sampled PPO gradients or normalized historical advantages.',
                fork_value=float(a['critic_value'][60]),rows=rows)


def plot(out,series):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for ck,data in series.items():
        m,w=data
        q=np.arange(len(m))*.1
        ax[0].plot(q,np.degrees(m[:,12:]).mean(1), label=ck)
        ax[1].plot(np.arange(len(w)+1)*.1,np.r_[0,np.degrees(np.cumsum(w*.1))],label=ck)
    ax[0].set(xlabel='Phase in 2.2 s gait (s)',ylabel='Mean of five centered joint yaws (deg)')
    ax[1].set(xlabel='Time after 10 s (s)',ylabel='Whole-body net yaw (deg)')
    for axis in ax: axis.axhline(0,color='.7',lw=.7);axis.grid(alpha=.2);axis.legend(frameon=False)
    fig.savefig(out/'gait_phase_and_yaw.png',dpi=170)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed7',type=Path)
    r=p.parse_args().seed7
    out=r/'A1200-direction-ab/learning-yaw-neighborhood'
    controls={}
    plot_items={}
    for name in ('A1000','A1200'):
        g,m,w=gait(r/'A1000-A1200-matched-907'/f'{name}-native/open_traces.npz')
        controls[name]=g
        plot_items[name]=(m,w)
    m,n=[plot_items[k][0] for k in ('A1000','A1200')]
    # Align the templates for display using all 17 measured channels.
    q=max(range(len(m)),key=lambda j:(m*np.roll(n,j,axis=0)).sum())
    plot_items['A1200']=(np.roll(n,q,axis=0),plot_items['A1200'][1])
    plot(out,plot_items)
    profile={}
    with (r/'A1200-full-evaluation/straight-sustainable-bias.csv').open() as f:
        for item in csv.DictReader(f):
            key=item['rollout'],item['track']
            profile.setdefault('/'.join(key),[]).append(float(item['steady_mean_wz_rad_s']))
    result=dict(gait=controls,align_to_best_phase=dict(tendon_centered_correlation=corr_phase(m[:,:12],n[:,:12]),
        yaw_centered_correlation=corr_phase(m[:,12:],n[:,12:])),native_sign_trend_rad_s=profile,
        fixed_template_neighborhood=read_neigh(out),frozen_value_comparison=value_compare(out),
        training_exposure=json.loads((out/'training-exposure.json').read_text()))
    (out/'learning-yaw-audit.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('gait','align_to_best_phase','fixed_template_neighborhood','frozen_value_comparison')},indent=2))

if __name__=='__main__':
    main()
