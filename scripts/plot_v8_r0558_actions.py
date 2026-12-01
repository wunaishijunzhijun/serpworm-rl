#!/usr/bin/env python3
"""Verify that diagnostic telemetry left R558's motion unchanged, and plot it."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(folder, *, require_archive_match=True):
    s=json.loads((folder/"summary.json").read_text())
    if (require_archive_match and not s["reproduced"]) or s["solver"]!="fused_cuda":
        raise ValueError(f"Baseline did not replicate in {folder}")
    return s,np.load(folder/"traces.npz")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    native,n=load(a.run/"native")
    data,z=load(a.run/"instrumented",require_archive_match=False)
    np.testing.assert_array_equal(n["valid"],z["valid"])
    np.testing.assert_allclose(n["applied"][n["valid"]],z["applied"][z["valid"]],atol=1e-8,rtol=0)
    errors=np.linalg.norm(n["poses"]-z["poses"],axis=-1).max(axis=(0,2))
    eligible=errors<=.001
    w=z["wheel_impulse"]
    if not w.size:
        raise ValueError("Missing native wheel contact diagnostic")
    pose=n["poses"]; t=n["time_s"]; valid=n["valid"]
    labels=["Original","Mirror","Neutral yaw","Neutral yaw + symmetric pulls"]
    colors=["#305b80","#cb722b","#087c73","#936695"]
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for i,(label,color) in enumerate(zip(labels,colors)):
        k=int(valid[:,i].sum())
        path=pose[:k+1,i,:,:2]
        center=path.mean(axis=1)-path[0].mean(axis=0)
        axis=path[:,-1]-path[:,0]
        start=axis[0]/np.linalg.norm(axis[0])
        left=np.array([-start[1],start[0]])
        fwd=center@start
        lat=center@left
        heading=np.unwrap(np.arctan2(axis[:,1],axis[:,0]))
        axes[0,0].plot(fwd,lat,color=color,label=label,lw=1.6)
        axes[0,0].scatter(fwd[-1],lat[-1],color=color,s=12)
        axes[0,1].plot(t[:k+1],np.rad2deg(heading-heading[0]),color=color,linewidth=1.4)
        if eligible[i]:
            axes[1,0].plot(t[:k+1],np.r_[0,np.cumsum(w[:k,i,...,3].sum(axis=(1,2)))],
                           color=color,label=label,linewidth=1.4)
    axes[0,0].set_aspect("equal",adjustable="datalim")
    axes[0,0].set(xlabel="Forward projection (m)",ylabel="Cross-track (m)",title="Body trajectory")
    axes[0,1].set(xlabel="Time (s)",ylabel="Heading change (deg)",title="Net direction vs. body oscillation")
    axes[1,0].set(xlabel="Time (s)",ylabel="Wheel yaw impulse (N m s)",title="Validated wheel moments, before implicit correction")
    axes[0,0].legend(loc="best",fontsize=8)
    for ax in (axes[0,0],axes[0,1],axes[1,0]):
        ax.axhline(0,color=".68",lw=.7,ls="--")
        ax.grid(alpha=.16)
    active=z["wheel_active"]
    checked=[i for i in range(4) if eligible[i]]
    if not checked:
        raise ValueError("No wheel diagnostic matched native trajectories")
    axes[1,0].legend(loc="best",fontsize=8)
    per=np.stack([w[valid[:,i],i,...,3].sum(axis=0)[active] for i in checked])
    lim=max(float(np.abs(per).max()),1e-9)
    heat=axes[1,1].imshow(per,cmap="RdBu_r",vmin=-lim,vmax=lim,aspect="auto")
    axes[1,1].set(xlabel="Active wheel (plate, slot)",title="Integrated per-wheel diagnostic moment")
    axes[1,1].set_yticks(range(len(checked)),[labels[i] for i in checked])
    axes[1,1].set_xticks(range(int(active.sum())),[f"{p+1}.{s+1}" for p,s in np.argwhere(active)],rotation=90,fontsize=6)
    fig.colorbar(heat,ax=axes[1,1],label="N m s")
    fig.suptitle("R558 fixed-action replay | six-segment V8 | hard floor 140 mm/s | same initial state")
    fig.savefig(a.run/"fixed-action-comparison.png",dpi=150)
    note={"inspection":data["contact_diagnostic"],"reference":native["reference"],"cases":native["results"],
          "wheel_matches":[{"name":r["name"],"max_plate_path_difference_m":float(err),
                            "verified":bool(ok),"wheel_data":r if ok else None}
                           for r,err,ok in zip(data["results"],errors,eligible)]}
    (a.run/"verified_comparison.json").write_text(json.dumps(note,indent=2,allow_nan=False))
    for row,err,ok in zip(native["results"],errors,eligible):
        print(row["name"],row["net_yaw_deg"],row["signed_body_forward_m"],
              row["yaw_deg_per_body_forward_m"],f"wheel trace: {'verified' if ok else 'excluded'}, max path difference {err:g} m")


if __name__=="__main__":
    main()
