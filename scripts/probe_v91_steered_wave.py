#!/usr/bin/env python3
"""Measure demonstrated speed–yaw pairs without a learned policy or reward search."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from eval_six_v91_open_yaw import CAD_SHA256, _first_metre, _world_trajectory
from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig


@dataclass(frozen=True)
class Wave:
    period_s: float
    phase_deg: float
    yaw_amplitude_deg: float
    yaw_offset_deg: float
    pull_deg: float


def waves() -> list[Wave]:
    # Subtract steering from available yaw so all joint targets stay in the
    # training envelope. Include both bias signs and propagation directions.
    return [
        Wave(period, phase, 29. - abs(offset), offset, 180.)
        for period, phase, offset in product((1.6, 2., 2.8), (90., -90.), (0., -3., 3., -7., 7., -11., 11.))
    ] + [Wave(2., 90., 0., 0., 180.), Wave(2., 90., 29., 0., 0.)]


def targets(w: list[Wave], t: np.ndarray, segments: int, yaw_span: float, pull_span: float) -> np.ndarray:
    settings = np.array([[p.period_s, p.phase_deg, p.yaw_amplitude_deg, p.yaw_offset_deg, p.pull_deg] for p in w])
    period, phase, yaw, bias, pull = (a[None, :, None] for a in settings.T)
    phi = 2*np.pi*t[:, None, None]/period
    stride = np.deg2rad(phase)
    u = np.clip(t[:, None, None]/2., 0., 1.)
    ramp = u*u*(3-2*u)
    rotate = ramp*(bias+yaw*np.sin(phi+stride*np.arange(segments-1)))/yaw_span
    contraction = ramp*pull*(1+np.sin(phi+stride*np.arange(segments)))/(2*pull_span)
    u = np.concatenate((np.repeat(contraction, 2, axis=-1), rotate), axis=-1)
    if not np.isfinite(u).all() or np.abs(u).max() > 1+1e-10:
        raise ValueError('Wave targets exceed the formal action limits')
    return u


@torch.no_grad()
def run(urdf: Path, config: Path, out: Path, *, smoke: bool, device: str) -> dict:
    model_hash = hashlib.sha256(urdf.read_bytes()).hexdigest()
    if model_hash != CAD_SHA256:
        raise ValueError('Expected the validated CAD model from the A/B protocol')
    contents = config.read_bytes()
    cfg = json.loads(contents)
    if cfg['action_size'] != 17 or cfg['hardware']['name'] != 'v9_needle_clutch_hard':
        raise ValueError('Expected the six-segment V9 needle-clutch configuration')
    hw = HardwareConfig(**dict(cfg['hardware'], mechanical_urdf=str(urdf)))
    seconds = 1.2 if smoke else 20.0
    task = AutonomousTaskConfig(**dict(cfg['task'], episode_seconds=seconds+5., command_switch_s=1e6))
    solver = 'segment_lu' if smoke and device == 'cpu' else 'fused_cuda'
    trials = waves()[:3] if smoke else waves()
    env = AutonomousPhaseEnv(
        n=len(trials), hardware=hw, task=task, dr=DomainRandConfig(enabled=False),
        device=device, plate_solver=solver, noise=False, lock_commands=True, forced_regime=0,
        seed=907, settle_ticks=8 if smoke else int(cfg['train']['settle_ticks']),
    )
    if env.c.plate_solver != solver:
        raise RuntimeError(f'Required {solver}, got {env.c.plate_solver}')
    env.cmd[:, 0] = .100
    env.cmd[:, 1:] = 0
    dt = env.policy_dt
    n = round(seconds/dt)
    time = np.arange(n+1)*dt
    planned = env.cmd.new_tensor(targets(trials, time[:-1], 6, hw.yaw_action_limit_deg,
                                         hw.servo_max_deg-hw.servo_neutral_deg))
    motion = env.cmd.new_full((n, len(trials), 3), torch.nan)
    pose = env.cmd.new_full((n+1, len(trials), 12, 3), torch.nan)
    pose[0] = env.c.x[:, :12, :3]
    applied = torch.full_like(planned, torch.nan)
    alive = torch.ones(len(trials), device=device, dtype=torch.bool)
    failed_at = np.full(len(trials), -1)
    reasons = [[] for _ in trials]
    for k, target in enumerate(planned):
        a = (target-env.prev_action)/task.delta_step_scale if task.action_mode == 'delta' else target
        _, _, _, _, term, trunc, _, _, info = env.step(a.clamp(-1., 1.))
        failed = alive & (term | trunc)
        for lane in failed.nonzero().flatten().tolist():
            failed_at[lane] = k+1
            reasons[lane] = [key for key, hit in info['guard_reasons'].items() if bool(hit[lane])]
            if bool(trunc[lane]):
                reasons[lane].append('unexpected_time_limit')
        alive &= ~failed
        motion[k, alive] = info['body_vel'][alive]
        pose[k+1, alive] = info['plate_xyz_m'][alive]
        applied[k, alive] = env.prev_action[alive]
        if (k+1) % 40 == 0 or k+1 == n:
            print(f'{time[k+1]:.1f} / {seconds:.1f} simulated seconds, {int(alive.sum())}/{len(trials)} valid', flush=True)
    motion, pose, applied, planned = (x.cpu().numpy() for x in (motion, pose, applied, planned))
    rows = []
    for i, wave in enumerate(trials):
        end = n if failed_at[i] < 0 else failed_at[i]-1
        start = min(end, 0 if smoke else round(6./dt))
        body = motion[start:end, i]
        xyz = pose[:end+1, i]
        if not np.isfinite(xyz).all() or not np.isfinite(body).all():
            raise ValueError(f'Non-finite accepted sample for wave {i}')
        xyz_movement, lateral, heading = _world_trajectory(xyz)
        row = dict(id=i, wave=asdict(wave), guard_failed=bool(failed_at[i] >= 0), guard_reasons=reasons[i],
                   first_failure_s=float(failed_at[i]*dt) if failed_at[i] >= 0 else None,
                   vx_mm_s=float(1000*body[:,0].mean()) if len(body) else None,
                   wz_rad_s=float(body[:,2].mean()) if len(body) else None,
                   signed_body_forward_m=float(motion[:end,i,0].sum()*dt),
                   target_clip_fraction=float((np.abs(applied[:end,i]-planned[:end,i])>1e-6).mean()) if end else None,
                   **_first_metre(xyz_movement, lateral, heading))
        rows.append(row)
    grid = []
    for vx, wz in product((70,100,130), (0.,-.02,.02,-.10,.10,-.20,.20)):
        near = [r for r in rows if not r['guard_failed'] and r['signed_body_forward_m'] >= 1.
                and abs(r['vx_mm_s']-vx) <= max(5.,.15*vx)
                and abs(r['wz_rad_s']-wz) <= (.007 if wz==0. else max(.010,.15*abs(wz)))]
        grid.append({'vx_mm_s': vx, 'wz_rad_s': wz, 'witness_ids': [r['id'] for r in near],
                     'status': 'demonstrated_by_wave' if near else 'not_demonstrated_by_this_family'})
    report = {'scope': 'nominal hard-floor simulation, policy-independent open-loop wave family, not an upper bound',
              'smoke': smoke, 'urdf_sha256': model_hash, 'train_config_sha256': hashlib.sha256(contents).hexdigest(),
              'solver': env.c.plate_solver, 'action_mode': task.action_mode, 'policy_dt_s': dt,
              'initial_eval_seed': 907, 'steady_window_s': [0. if smoke else 6., seconds],
              'witness_grid': grid, 'results': rows}
    out.mkdir(parents=True, exist_ok=True)
    (out/'wave_envelope.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    np.savez_compressed(out/'wave_envelope.npz', time_s=time, body_vel=motion, plate_xyz_m=pose,
                        applied_actions=applied, planned_actions=planned, failed_at_step=failed_at)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--urdf', required=True, type=Path)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', default='cuda', choices=('cpu','cuda'))
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    report = run(args.urdf,args.config,args.out,smoke=args.smoke,device=args.device)
    print(f'{sum(bool(g["witness_ids"]) for g in report["witness_grid"])} / 21 grid points demonstrated', flush=True)


if __name__ == '__main__':
    main()
