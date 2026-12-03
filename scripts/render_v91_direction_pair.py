#!/usr/bin/env python3
"""Same-clock six-plate-pair overlays for the correspondence-checked primary tests."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import animation, pyplot as plt

ARMS=('frozen','control','direction')
NAMES=('Frozen A1200','A1200 + 50, original','A1200 + 50, direction')
COLORS=('#82878c','#1c628c','#ba4f2b')


def render(src, scene, out):
    m=json.loads((src/'primary_summary.json').read_text())
    ar=np.load(src/'primary_traces.npz')
    assert scene in m['scene_metadata'] and len(m['state_checks'][scene]['sha256'])==64
    axis=np.array(m['scene_metadata'][scene]['target_axis'])
    p=[ar[f'{arm}_{scene}'] for arm in ARMS]
    seed=m['seed']; mu=m['scene_metadata'][scene]['floor_mu']
    render_poses(p,axis,NAMES,f'70 mm/s, zero turn | seed {seed}, friction {mu:.3f}, {scene}',out)


def render_poses(poses, axis, labels, caption, out, duration_s=40):
    left=np.array([-axis[1],axis[0]])
    base=poses[0][0]
    origin=base[:,:2].mean(axis=0)
    xy=[]
    for p in poses:
        np.testing.assert_array_equal(p[0],base)
        z=p[:,:,:2]-origin
        xy.append(np.stack((z@axis,z@left),axis=-1))
    f,(a,b)=plt.subplots(2,1,figsize=(11,6.5),layout='constrained',gridspec_kw={'height_ratios':(2,1)})
    allv=np.concatenate(xy,axis=0)
    lo,hi=allv.reshape(-1,2).min(0)-.05,allv.reshape(-1,2).max(0)+.05
    a.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel='Forward (m)',ylabel='Lateral (m)')
    a.set_aspect('equal',adjustable='box')
    a.axhline(0,color='.55',lw=.7,ls='--')
    a.axvline(2,color='.7',lw=.7,ls=':')
    b.set(xlim=(0,duration_s),ylim=(1000*lo[1],1000*hi[1]),xlabel='Time after identical start (s)',ylabel='Lateral (mm)')
    b.axhline(0,color='.55',lw=.7,ls='--')
    for ax in (a,b): ax.grid(alpha=.2)
    artists=[]
    for color,name in zip(COLORS,labels):
        path,=a.plot([],[],'-',lw=1.25,color=color,alpha=.65,label=name)
        spine,=a.plot([],[],'o-',ms=3,lw=1.7,color=color)
        trace,=b.plot([],[],lw=1.65,color=color)
        artists.append((path,spine,trace))
    a.legend(loc='upper left',frameon=False,ncol=3,fontsize=8)
    title=f.suptitle('')
    def update(tick):
        title.set_text(f'{caption} | {tick/10:.1f} s')
        for z,(path,body,trace) in zip(xy,artists):
            j=min(tick,len(z)-1)
            q=z[:j+1].mean(axis=1)
            path.set_data(*q.T)
            trace.set_data(np.arange(len(q))*.1, q[:,1]*1000)
            body.set_data(*z[j].T)
            body.set_alpha(1. if tick<len(z) else .35)
        return [title]+[item for group in artists for item in group]
    temp=out.with_stem(out.stem+'.partial')
    try:
        anim=animation.FuncAnimation(f,update,frames=round(duration_s*10)+1,blit=False)
        anim.save(temp,writer=animation.FFMpegWriter(fps=10,codec='h264',extra_args=['-pix_fmt','yuv420p','-movflags','+faststart']),dpi=106)
        temp.replace(out)
    finally:
        plt.close(f)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--ffmpeg',type=Path,required=True)
    a=p.parse_args()
    plt.rcParams['animation.ffmpeg_path']=str(a.ffmpeg)
    video=a.root/'videos'; video.mkdir(exist_ok=True)
    base=a.root/'evaluation/paired-r1250'
    for seed,scene in ((1907,'settled'),(2907,'after_left'),(3907,'after_right')):
        render(base/str(seed),scene,video/f'{seed}-{scene}.mp4')


if __name__=='__main__':
    main()
