#!/usr/bin/env python3
"""Reproduce the archived R558 fixed actions and intervene on target channels only."""
import argparse
from dataclasses import fields
import inspect
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig, autonomous_action_mirror
from serpworm.rl.eval_autonomous import _world_trajectory

NAMES = ("original", "mirrored", "yaw_neutral", "yaw_neutral_pull_symmetric", "raw_delta_check")


def allowed(cls, values):
    return {f.name: values[f.name] for f in fields(cls) if f.name in values}


def capture_reward_terms():
    """Expose local components of the archived reward without changing its return value."""
    from serpworm.envs import autonomous_env as env_module
    fn = env_module.autonomous_phase_reward
    source = inspect.getsource(fn)
    needle = "    return total, terms"
    assert source.count(needle)==1
    detail = """
    terms = {
        'forward': policy_dt*r_vx, 'yaw': policy_dt*r_wz, 'lateral': policy_dt*r_vy,
        'wall': policy_dt*r_wall, 'slip': policy_dt*r_slip, 'posture': policy_dt*r_posture,
        'clearance_barrier': policy_dt*r_barrier, 'shock': policy_dt*r_shock,
        'actuator_limit': policy_dt*r_edge, 'joint_mean_yaw': policy_dt*r_sym,
        'action_rate': -policy_dt*rate_w*action_rate_sq.clamp_max(6.0),
        'action_acceleration': -policy_dt*acc_w*action_acc_sq.clamp_max(6.0),
        'electrical_work': -policy_dt*cfg.work_weight*work_rate.clamp_max(cfg.work_clamp_w),
        'alive': policy_dt*r_alive,
    }
"""
    namespace = dict(fn.__globals__)
    exec(compile(source.replace(needle, detail+needle),fn.__code__.co_filename,"exec"),namespace)
    env_module.autonomous_phase_reward = namespace[fn.__name__]
    return env_module.AutonomousRewardConfig


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    assert (ck["rollout"], ck["action_size"], ck.get("wm_config")) == (558, 17, None)
    hw = HardwareConfig(**(allowed(HardwareConfig, ck["hardware"]) | {"mechanical_urdf": str(args.urdf)}))
    task = AutonomousTaskConfig(**(allowed(AutonomousTaskConfig, ck["task"]) |
                                   {"episode_seconds": 31., "command_switch_s": 1e6}))
    assert task.action_mode == "delta"
    extra = {}
    reward_gamma = None
    if args.score_full_reward:
        cls = capture_reward_terms()
        assert set(ck["reward"]) <= {f.name for f in fields(cls)}
        extra["reward_config"] = cls(**ck["reward"])
        profile = json.loads(args.score_full_reward.read_text())
        reward_gamma = float(profile["train"]["gamma"])
    with np.load(args.reference) as z:
        lane = z["track_names"].tolist().index("hard_140_native")
        old_valid = z["valid"][:,lane]
        old = np.concatenate((z["initial_x"][None,lane,:12,:3], z["x"][:,lane,:12,:3])).astype(np.float64)
        raw = z["raw_action"][:,lane].astype(np.float64)
        saved = z["applied_action"][:,lane]
        cmd = z["command"][lane]
    assert tuple(cmd) == (0.14, 0., 0.) and old_valid.all() and len(raw)==260
    # Recover the full-precision normalized target (archive stores float32 targets).
    target = np.zeros_like(raw)
    prev = np.zeros(17)
    for i, da in enumerate(raw):
        prev = np.clip(prev+np.clip(da,-1,1)*task.delta_step_scale,-1,1)
        if hw.servo_neutral_rad == hw.servo_min_rad:
            prev[:12] = np.maximum(prev[:12],0)
        target[i] = prev
    np.testing.assert_allclose(target.astype(saved.dtype),saved,rtol=0,atol=1.2e-7)
    n = len(NAMES)
    env = AutonomousPhaseEnv(n=n,hardware=hw,task=task,dr=DomainRandConfig(enabled=False),device="cuda",
                             plate_solver="fused_cuda",noise=False,forced_regime=0,seed=41,lock_commands=True,
                             settle_ticks=int(ck["settle_ticks"]),**extra)
    assert env.c.plate_solver=="fused_cuda"
    assert env.c.implicit_contact, "The wheel probe is defined for the archived implicit-contact path"
    diag = hasattr(env.c,"replay_wheel_impulse")
    env.cmd[:] = env.cmd.new_tensor(cmd)
    env.c.align_pose_to_ground(torch.zeros(n,device="cuda",dtype=torch.bool))
    _,_,_,_,packet=env._read_sensors(torch.ones(n,device="cuda",dtype=torch.bool))
    env.history.copy_(env._build_frame(packet)[:,None,:])
    dt = env.policy_dt
    poses = [env.c.x[:,:12,:3].cpu().numpy().copy()]
    np.testing.assert_allclose(poses[0],np.broadcast_to(old[0],poses[0].shape),atol=3e-7,rtol=0)
    applied, aims, body, valid, wheel = [], [], [], [], []
    perm, sign = autonomous_action_mirror(6,"cuda")
    actions = env.cmd.new_tensor(target)
    raw_t = env.cmd.new_tensor(raw)
    alive = torch.ones(n,device="cuda",dtype=torch.bool)
    failed = [None]*n
    scores = []
    components = []
    for i, base in enumerate(actions):
        aim=base.repeat(n,1)
        aim[1]=base[perm]*sign
        aim[2:4,12:]=0
        aim[3,:12]=base[:12].reshape(6,2).mean(dim=-1).repeat_interleave(2)
        delta=(aim-env.prev_action)/task.delta_step_scale
        delta[4]=raw_t[i]
        if diag:
            env.c.replay_wheel_impulse.zero_()
        _,_,_,reward,term,trunc,_,_,info=env.step(delta)
        if reward_gamma is not None:
            parts=env.last_reward_terms
            scores.append(reward.cpu().numpy())
            components.append(torch.stack(tuple(parts.values()),dim=-1).cpu().numpy())
        for j in (alive & (term | trunc)).nonzero().flatten().tolist():
            failed[j]={"time_s":(i+1)*dt,"reasons":[k for k,v in env.last_guard_reasons.items() if bool(v[j])]}
        alive &= ~(term | trunc)
        valid.append(alive.cpu().numpy().copy())
        aims.append(aim.cpu().numpy())
        applied.append(env.prev_action.cpu().numpy().copy())
        body.append(info["body_vel"].cpu().numpy())
        poses.append(env.c.x[:,:12,:3].cpu().numpy().copy())
        if diag:
            wheel.append(env.c.replay_wheel_impulse.cpu().numpy().copy())
        if (i+1)%50==0:
            print(f"{i+1}/260 fixed target steps",flush=True)
    pose, valid, body, applied, aims = map(np.asarray,(poses,valid,body,applied,aims))
    impulse=np.asarray(wheel) if diag else None
    if reward_gamma is not None:
        scores = np.asarray(scores,dtype=np.float64)
        components = np.asarray(components,dtype=np.float64)
        terms = list(env.last_reward_terms)
        np.testing.assert_allclose(components.sum(-1)[valid],scores[valid],atol=1e-7,rtol=0)
        discounts = reward_gamma ** np.arange(len(scores))
    reference_fwd, reference_lat, reference_yaw=_world_trajectory(old)
    # Result for a causal intervention is unusable unless its untouched control matches the archived event.
    max_plate_error_m=float(np.linalg.norm(pose[:,0]-old,axis=-1).max())
    max_delta_check_error_m=float(np.linalg.norm(pose[:,0]-pose[:,4],axis=-1).max())
    reproduce=(valid[:,0].all() and max_plate_error_m<=0.01 and max_delta_check_error_m<=0.001)
    rows=[]
    for j,name in enumerate(NAMES):
        k=int(valid[:,j].sum())
        fwd,lat,yaw=_world_trajectory(pose[:k+1,j])
        advance=float(body[:k,j,0].sum()*dt)
        err=np.abs(applied[:k,j]-aims[:k,j])
        row = dict(name=name,valid_seconds=k*dt,guard=failed[j],net_yaw_deg=float(yaw[-1]),
                   net_forward_m=float(fwd[-1]/1000), signed_body_forward_m=advance,
                   max_lateral_m=float(np.abs(lat).max()/1000),
                   mean_body_vx_mm_s=float(mean(body[:k,j,0])*1000) if k else None,
                   yaw_deg_per_body_forward_m=float(yaw[-1]/advance) if advance>=1.0 else None,
                   tendency_unresolved_for_low_motion=advance<1.0,
                   max_target_error=float(err.max()) if k else None)
        if diag:
            w=impulse[:k,j].sum(axis=0)
            row |= dict(total_applied_wheel_yaw_impulse_about_plate_center_nms=float(w[...,3].sum()),
                        wheel_yaw_impulse_nms=w[...,3].tolist(),
                        wheel_world_force_impulse_ns=w[...,:3].tolist())
        if reward_gamma is not None:
            # Include the actual terminal penalty (if any), never the reset episode.
            end = k + (failed[j] is not None)
            row["score"] = dict(
                actual_total=float(scores[:end,j].sum()),
                discounted_total=float(discounts[:end]@scores[:end,j]),
                valid_component_sums=dict(zip(terms,components[:k,j].sum(axis=0).tolist())),
                discounted_valid_components=dict(zip(terms,(discounts[:k]@components[:k,j]).tolist())),
                terminal_reward=float(scores[k,j]) if end>k else None,
            )
        rows.append(row)
    args.out.mkdir(parents=True,exist_ok=True)
    summary=dict(rollout=558,solver=env.c.plate_solver,seed=41,command=cmd.tolist(),reproduced=bool(reproduce),
                 maximum_plate_path_error_m=max_plate_error_m, maximum_original_vs_raw_delta_error_m=max_delta_check_error_m,
                 reference=dict(archived_net_yaw_deg=float(reference_yaw[-1]),archived_net_forward_m=float(reference_fwd[-1]/1000),
                                archived_max_lateral_m=float(np.abs(reference_lat).max()/1000)),
                 contact_diagnostic=("Explicit wheel wrench integrated at each physics substep, about instantaneous mean of plates. "
                                     "Includes wheel tangential and normal forces and applied couple; excludes implicit tangent correction "
                                     "and non-wheel contacts." if diag else None), results=rows)
    if reward_gamma is not None:
        summary["reward_discount"] = reward_gamma
        summary["maximum_valid_component_reconstruction_error"] = float(np.abs(components.sum(-1)-scores)[valid].max())
        np.savez_compressed(args.out/"reward_traces.npz",names=NAMES,terms=terms,reward=scores,components=components,valid=valid)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    np.savez_compressed(args.out/"traces.npz",names=NAMES,poses=pose,body_vel=body,valid=valid,
                        target=aims,applied=applied,archived_poses=old, wheel_impulse=impulse if diag else np.zeros(0),
                        wheel_mounts=env.c.mounts.cpu().numpy(),wheel_active=env.c.wheel_active.cpu().numpy(),
                        time_s=np.arange(len(pose))*dt)
    print(json.dumps(summary,allow_nan=False), flush=True)
    if not reproduce:
        raise SystemExit("Baseline could not reproduce archived right bias; do not interpret interventions")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","reference","urdf","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--score-full-reward",type=Path,metavar="TRAIN_CONFIG_JSON")
    run(p.parse_args())
