"""Train a proprioceptive PPO policy and state estimator in rigid-flexible simulation."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import time
import torch
from torch import nn
from torch.nn import functional as F

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import (
    AutonomousPhaseEnv,
    AutonomousTaskConfig,
    autonomous_action_mirror,
    mirror_autonomous_batch,
)
from serpworm.envs.rewards import AutonomousRewardConfig
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic
from serpworm.rl.ppo import advantages, write_json

__all__ = ['AutonomousTrainConfig', 'save_v6_checkpoint', 'train_autonomous', 'main']


@dataclass
class AutonomousTrainConfig:
    hardware: HardwareConfig = field(default_factory=lambda: HardwareConfig.v5_realistic(tendon_pairing='independent_10d', terrain='hard'))
    task: AutonomousTaskConfig = field(default_factory=AutonomousTaskConfig)
    dr: DomainRandConfig = field(default_factory=DomainRandConfig)
    reward: AutonomousRewardConfig = field(default_factory=AutonomousRewardConfig)

    envs: int = 1024
    horizon: int = 48
    rollouts: int = 200
    target_samples: int | None = None
    curriculum_samples_per_update: int | None = None
    epochs: int = 5
    minibatches: int = 24
    lr: float = 5e-4
    min_lr: float = 6e-5
    max_lr: float = 1.0e-3
    target_kl: float = 0.015
    gamma: float = 0.994
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    est_coef: float = 1.0
    entropy_coef: float = 0.003
    max_grad_norm: float = 0.8
    initial_std: float = 0.45
    stage_std_floor: float = 0.22
    seed: int = 7
    plate_solver: str = 'fused_cuda'
    require_plate_solver: bool = False
    compile_model: bool = False
    amp_bf16: bool = True
    symmetry_aug: bool = True
    stage2_rollout: int = 30
    stage3_rollout: int = 115
    eval_every: int = 25
    device: str = 'auto'
    settle_ticks: int = 120
    forced_regime: int | None = None
    lock_commands: bool = False


def save_v6_checkpoint(
    path: Path,
    model: ProprioceptiveEstimatorActorCritic,
    optimizer: torch.optim.Optimizer,
    cfg: AutonomousTrainConfig,
    rollout: int,
    samples: int,
    stage: int,
    metrics: dict,
) -> None:
    payload = {
        'schema': 'serpworm_autonomous_v8' if cfg.task.diverse_v8 else ('serpworm_autonomous_v7' if cfg.task.curved_pipes else 'serpworm_autonomous_v6'),
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'frame_size': model.frame_size,
        'history_len': model.history_len,
        'privileged_size': model.privileged_size,
        'est_size': model.est_size,
        'action_size': model.action_size,
        'include_q_err': bool(cfg.task.include_q_err),
        'hardware': cfg.hardware.to_dict(),
        'task': asdict(cfg.task),
        'dr': asdict(cfg.dr),
        'reward': asdict(cfg.reward),
        'settle_ticks': cfg.settle_ticks,
        'rollout': int(rollout),
        'samples': int(samples),
        'stage': int(stage),
        'metrics': metrics,
    }
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def _load_warm_start(model: ProprioceptiveEstimatorActorCritic, ckpt_path: Path, device: str, initial_std: float) -> None:
    """Warm-start Actor, EstNet, obs_norm, and compatible Critic prefix from an earlier checkpoint (e.g. 102D -> 108D)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if ckpt['action_size'] != model.action_size:
        raise ValueError('Warm start requires the same action layout and segment count')
    src = ckpt['model']
    dst = model.state_dict()
    loaded, padded = 0, 0
    with torch.no_grad():
        for k, v in src.items():
            if k not in dst:
                continue
            if k == 'logstd':
                dst[k].fill_(math.log(max(float(initial_std), 0.05)))
                continue
            if dst[k].shape == v.shape:
                dst[k].copy_(v)
                loaded += 1
            elif k in ('priv_norm.mean', 'priv_norm.var') and v.ndim == 1 and dst[k].shape[0] > v.shape[0]:
                dst[k][:v.shape[0]].copy_(v)
                padded += 1
            elif k == 'critic_mlp.0.weight' and v.ndim == 2 and dst[k].shape[0] == v.shape[0] and dst[k].shape[1] > v.shape[1]:
                dst[k].zero_()
                dst[k][:, :v.shape[1]].copy_(v)
                padded += 1
    model.load_state_dict(dst)
    print(f"[warm-start] loaded {loaded} tensors (+{padded} expanded critic/norm tensors) from {ckpt_path}", flush=True)


def train_autonomous(
    cfg: AutonomousTrainConfig,
    out_dir: Path,
    resume: Path | None = None,
    init_from: Path | None = None,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    device = cfg.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    if cfg.require_plate_solver and cfg.plate_solver == 'fused_cuda' and device != 'cuda':
        raise RuntimeError('Required plate solver fused_cuda needs a CUDA device')
    samples_per_update = cfg.envs * cfg.horizon
    if cfg.target_samples is not None and cfg.target_samples < 1:
        raise ValueError('Target samples must be positive')
    if cfg.curriculum_samples_per_update is not None and cfg.curriculum_samples_per_update < 1:
        raise ValueError('Curriculum samples per update must be positive')
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    env = AutonomousPhaseEnv(
        n=cfg.envs,
        hardware=cfg.hardware,
        task=cfg.task,
        dr=cfg.dr,
        reward_config=cfg.reward,
        device=device,
        plate_solver=cfg.plate_solver,
        seed=cfg.seed,
        noise=True,
        forced_regime=cfg.forced_regime,
        settle_ticks=cfg.settle_ticks,
        lock_commands=cfg.lock_commands,
    )
    if cfg.require_plate_solver and env.c.plate_solver != cfg.plate_solver:
        raise RuntimeError(f'Required plate solver {cfg.plate_solver}, got {env.c.plate_solver}')
    model = ProprioceptiveEstimatorActorCritic(
        frame_size=env.frame_size,
        history_len=env.history_len,
        privileged_size=env.privileged_size,
        est_size=env.est_size,
        action_size=env.action_size,
        initial_std=cfg.initial_std,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    start_rollout = 0
    total_samples = 0
    if resume is not None:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        start_rollout = int(ckpt.get('rollout', 0))
        total_samples = int(ckpt.get('samples', 0))
        env.set_stage(int(ckpt.get('stage', cfg.task.stage)))
    elif init_from is not None:
        _load_warm_start(model, init_from, device, cfg.initial_std)

    end_rollout = start_rollout + cfg.rollouts
    if cfg.target_samples is not None:
        samples_left = cfg.target_samples - total_samples
        remaining_rollouts, remainder = divmod(samples_left, samples_per_update)
        if samples_left < 0 or remainder:
            raise ValueError('Remaining sample target must be a nonnegative multiple of envs × horizon')
        end_rollout = min(end_rollout, start_rollout + remaining_rollouts)

    fast_model = torch.compile(model) if (cfg.compile_model and device == 'cuda') else model
    amp_ctx = (
        (lambda: torch.amp.autocast('cuda', dtype=torch.bfloat16))
        if (cfg.amp_bf16 and device == 'cuda')
        else nullcontext
    )

    write_json(out / 'config.json', {
        'schema': 'serpworm_autonomous_v8' if cfg.task.diverse_v8 else ('serpworm_autonomous_v7' if cfg.task.curved_pipes else 'serpworm_autonomous_v6'),
        'include_q_err': bool(cfg.task.include_q_err),
        'hardware': cfg.hardware.to_dict(),
        'task': asdict(cfg.task),
        'dr': asdict(cfg.dr),
        'reward': asdict(cfg.reward),
        'train': {k: v for k, v in asdict(cfg).items() if k not in ('hardware', 'task', 'dr', 'reward')},
        'frame_size': env.frame_size,
        'privileged_size': env.privileged_size,
        'est_size': env.est_size,
        'action_size': env.action_size,
        'history_len': env.history_len,
        'samples_per_update': samples_per_update,
        'effective_plate_solver': env.c.plate_solver,
        'cuda_graph_steps': env.c.graph_steps,
        'device': device,
        'gpu': torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
    })

    H, N = cfg.horizon, cfg.envs
    obs_buf = torch.empty((H, N, env.history_len, env.frame_size), device=device, dtype=torch.float32)
    priv_buf = torch.empty((H, N, env.privileged_size), device=device, dtype=torch.float32)
    est_buf = torch.empty((H, N, env.est_size), device=device, dtype=torch.float32)
    lat_buf = torch.empty((H, N, env.action_size), device=device, dtype=torch.float32)
    rew_buf = torch.empty((H, N), device=device, dtype=torch.float32)
    val_buf = torch.empty((H, N), device=device, dtype=torch.float32)
    nval_buf = torch.empty((H, N), device=device, dtype=torch.float32)
    term_buf = torch.empty((H, N), device=device, dtype=torch.bool)
    trunc_buf = torch.empty((H, N), device=device, dtype=torch.bool)

    guard_names = ('joint_limit', 'tilt', 'height', 'wheel_clearance', 'nonfinite')
    if env.steel_self_collision is not None:
        guard_names += ('steel_self_collision',)
    sym_perm, sym_sign = autonomous_action_mirror(env.n_segments, device)
    est_sym_sign = torch.tensor([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0], device=device, dtype=torch.float32)
    logstd_ceil = max(math.log(0.48), math.log(max(cfg.initial_std, 0.05)))
    vx_scale_mm = max(50.0, cfg.task.vx_max_mm_s)

    obs, priv, est_tgt = env.obs, env.critic_obs, env.est_target
    current_lr = float(optimizer.param_groups[0]['lr'])
    best_stage = env.stage
    best_reward = -1e9
    history_log = []
    t_start = time.monotonic()

    for rollout in range(start_rollout + 1, end_rollout + 1):
        reference_batch = cfg.curriculum_samples_per_update
        if reference_batch is None:
            curriculum_rollout = float(rollout)
            ramp_increment = 1.0
        else:
            curriculum_rollout = 1.0 + total_samples / reference_batch
            ramp_increment = samples_per_update / reference_batch
        prev_stage = env.stage
        if cfg.stage3_rollout > 0 and curriculum_rollout >= cfg.stage3_rollout and env.stage < 3:
            ramp_n = int(getattr(cfg.dr, 'dr_ramp_rollouts', 20))
            env.set_stage(3, dr_scale=min(1.0, ramp_increment / ramp_n) if ramp_n > 0 else 1.0)
        elif cfg.stage2_rollout > 0 and curriculum_rollout >= cfg.stage2_rollout and env.stage < 2:
            env.set_stage(2)
        if env.stage > prev_stage and cfg.stage_std_floor > 0.0:
            model.logstd.data.clamp_min_(math.log(cfg.stage_std_floor))
        if env.stage >= 3:
            ramp_n = int(getattr(cfg.dr, 'dr_ramp_rollouts', 20))
            if ramp_n > 0:
                s3_origin = cfg.stage3_rollout if cfg.stage3_rollout > 0 else (start_rollout + 1)
                env.set_dr_scale(min(1.0, max(ramp_increment, curriculum_rollout - s3_origin + ramp_increment) / ramp_n))
            else:
                env.set_dr_scale(1.0)
        if env.stage > best_stage:
            best_stage = env.stage
            best_reward = -1e9

        if cfg.target_samples is None:
            progress = (rollout - start_rollout - 1) / max(1, cfg.rollouts - 1)
        else:
            progress = total_samples / max(1, cfg.target_samples - samples_per_update)
        progress = min(1.0, max(0.0, progress))
        ent_floor = 0.16 * cfg.entropy_coef
        ent_coef = ent_floor + 0.5 * (cfg.entropy_coef - ent_floor) * (1.0 + math.cos(math.pi * progress))

        t0 = time.monotonic()
        # Telemetry buckets:
        #   v6: 4 buckets (open, pipe, post_pipe, soil)
        #   v7 curved_pipes: 6 buckets (open, straight, bend90, scurve, L_duct, soil)
        #   v8 diverse_v8: 12 buckets (open, str, b90, scv, L90, U180, tap, Z2L, W3, grv, grs, soil)
        if cfg.task.diverse_v8:
            b_names = ('open', 'str', 'b90', 'scv', 'L90', 'U180', 'tap', 'Z2L', 'W3', 'grv', 'grs', 'soil')
        elif cfg.task.curved_pipes:
            b_names = ('open', 'straight', 'bend90', 'scurve', 'L_duct', 'soil')
        else:
            b_names = ('open', 'pipe', 'post_pipe', 'soil')
        nb = len(b_names)
        b_cnt = torch.zeros(nb, device=device, dtype=torch.float64)
        b_vx = torch.zeros(nb, device=device, dtype=torch.float64)
        b_yaw = torch.zeros(nb, device=device, dtype=torch.float64)
        b_ten = torch.zeros(nb, device=device, dtype=torch.float64)
        b_wall = torch.zeros(nb, device=device, dtype=torch.float64)
        b_slip = torch.zeros(nb, device=device, dtype=torch.float64)
        min_strip_z_roll = 1.0
        guard_totals = torch.zeros(len(guard_names), device=device, dtype=torch.long)
        invalid_telemetry = torch.zeros((), device=device, dtype=torch.long)

        with torch.no_grad():
            for t in range(H):
                model.obs_norm.update(obs[:, -1, :])
                model.priv_norm.update(priv)
                act, latent, _lp, val = fast_model.sample(obs, priv)
                nobs, npriv, nest, rew, term, trunc, tobs, tpriv, info = env.step(act)
                # Terminated physics can have numerically invalid terminal observations.
                # Only time-limit truncations need a terminal bootstrap value.
                bootstrap_obs = torch.where(term[:, None, None], nobs, tobs)
                bootstrap_priv = torch.where(term[:, None], npriv, tpriv)
                nv = fast_model.value(bootstrap_obs, bootstrap_priv).masked_fill(term, 0.0)

                obs_buf[t] = obs
                priv_buf[t] = priv
                est_buf[t] = est_tgt
                lat_buf[t] = latent
                rew_buf[t] = rew
                val_buf[t] = val
                nval_buf[t] = nv
                term_buf[t] = term
                trunc_buf[t] = trunc

                obs, priv, est_tgt = nobs, npriv, nest

                telemetry = torch.stack((
                    info['body_vel'][:, 0], info['arc_vel'], info['yaw_rms_deg'],
                    info['ten_act'], info['wall_mean_n'], info['slip'], info['min_strip_z_m'],
                ))
                finite_telemetry = torch.isfinite(telemetry).all(0)
                invalid_telemetry.add_((~finite_telemetry).sum())
                valid = ~term & finite_telemetry
                moving = (info['cmd'][:, 2] < 0.5) & valid
                in_pipe = info['in_pipe']
                on_soil = (info['terrain_id'] == 2) & (~in_pipe)
                if cfg.task.diverse_v8:
                    pt = info['pipe_type']
                    open_hard = (info['terrain_id'] == 0) & (~in_pipe)
                    on_grv = (info['terrain_id'] == 3) & (~in_pipe)
                    on_grs = (info['terrain_id'] == 4) & (~in_pipe)
                    masks = (
                        open_hard & moving,
                        in_pipe & (pt == 1) & moving,
                        in_pipe & (pt == 2) & moving,
                        in_pipe & (pt == 3) & moving,
                        in_pipe & (pt == 4) & moving,
                        in_pipe & (pt == 5) & moving,
                        in_pipe & (pt == 6) & moving,
                        in_pipe & (pt == 7) & moving,
                        in_pipe & (pt == 8) & moving,
                        on_grv & moving,
                        on_grs & moving,
                        on_soil & moving,
                    )
                    if 'min_strip_z_m' in info:
                        min_strip_z_roll = min(
                            min_strip_z_roll, info['min_strip_z_m'].masked_fill(~valid, float('inf')).min().item(),
                        )
                elif cfg.task.curved_pipes:
                    pt = info['pipe_type']
                    open_hard = (info['terrain_id'] == 0) & (~in_pipe)
                    masks = (
                        open_hard & moving,
                        in_pipe & (pt == 1) & moving,
                        in_pipe & (pt == 2) & moving,
                        in_pipe & (pt == 3) & moving,
                        in_pipe & (pt == 4) & moving,
                        on_soil & moving,
                    )
                    if 'min_strip_z_m' in info:
                        min_strip_z_roll = min(
                            min_strip_z_roll, info['min_strip_z_m'].masked_fill(~valid, float('inf')).min().item(),
                        )
                else:
                    post_pipe = info['post_pipe'] & (~in_pipe)
                    open_hard = (info['terrain_id'] == 0) & (~in_pipe) & (~post_pipe)
                    masks = (open_hard & moving, in_pipe & moving, post_pipe & moving, on_soil & moving)
                arc_buckets = (2, 3, 4, 5, 6, 7, 8) if cfg.task.diverse_v8 else (2, 3, 4)
                for bi, mk in enumerate(masks):
                    b_cnt[bi].add_(mk.sum())
                    use_arc = (cfg.task.diverse_v8 or cfg.task.curved_pipes) and (bi in arc_buckets) and ('arc_vel' in info)
                    vel_metric = info['arc_vel'] if use_arc else info['body_vel'][:, 0]
                    b_vx[bi].add_(torch.where(mk, vel_metric, 0.0).sum())
                    b_yaw[bi].add_(torch.where(mk, info['yaw_rms_deg'], 0.0).sum())
                    b_ten[bi].add_(torch.where(mk, info['ten_act'], 0.0).sum())
                    b_wall[bi].add_(torch.where(mk, info['wall_mean_n'], 0.0).sum())
                    b_slip[bi].add_(torch.where(mk, info['slip'], 0.0).sum())
                for gi, gname in enumerate(guard_names):
                    gmask = env.last_guard_reasons.get(gname)
                    if gmask is not None:
                        guard_totals[gi].add_(gmask.sum())

            adv, ret = advantages(rew_buf, val_buf, nval_buf, term_buf, trunc_buf, cfg.gamma, cfg.gae_lambda)
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)

        if device == 'cuda':
            torch.cuda.synchronize()
        t_sim = time.monotonic() - t0
        total_samples += samples_per_update
        t_opt0 = time.monotonic()

        base_b = H * N
        f_obs = obs_buf.reshape(base_b, env.history_len, env.frame_size)
        f_priv = priv_buf.reshape(base_b, env.privileged_size)
        f_est = est_buf.reshape(base_b, env.est_size)
        f_lat = lat_buf.reshape(base_b, env.action_size)
        f_adv = adv.reshape(base_b)
        f_ret = ret.reshape(base_b)

        if cfg.symmetry_aug:
            with torch.no_grad():
                m_obs, m_priv, m_est, m_lat = mirror_autonomous_batch(
                    f_obs, f_priv, f_est, f_lat, include_q_err=cfg.task.include_q_err, n_wheels=env.n_wheels,
                )
                model.obs_norm.update(m_obs[:, -1, :])
                model.priv_norm.update(m_priv)
            f_obs = torch.cat((f_obs, m_obs), dim=0)
            f_priv = torch.cat((f_priv, m_priv), dim=0)
            f_est = torch.cat((f_est, m_est), dim=0)
            f_lat = torch.cat((f_lat, m_lat), dim=0)
            f_adv = torch.cat((f_adv, f_adv), dim=0)
            f_ret = torch.cat((f_ret, f_ret), dim=0)

        total_b = f_obs.shape[0]
        mb_size = max(64, total_b // cfg.minibatches)

        with torch.no_grad():
            f_logp = torch.empty(total_b, device=device, dtype=torch.float32)
            f_val = torch.empty(total_b, device=device, dtype=torch.float32)
            f_loc = torch.empty((base_b, env.action_size), device=device, dtype=torch.float32)
            f_std = torch.empty((base_b, env.action_size), device=device, dtype=torch.float32)
            for start in range(0, total_b, mb_size):
                end = min(total_b, start + mb_size)
                with amp_ctx():
                    lp_ref, _, v_ref, loc_ref, std_ref, _ = fast_model.evaluate_full_dist(
                        f_obs[start:end], f_priv[start:end], f_lat[start:end]
                    )
                f_logp[start:end] = lp_ref.float()
                f_val[start:end] = v_ref.float()
                if start < base_b:
                    o_end = min(base_b, end)
                    f_loc[start:o_end] = loc_ref[:o_end - start]
                    f_std[start:o_end] = std_ref[:o_end - start]

        opt_stats = torch.zeros(8, device=device, dtype=torch.float64)
        opt_steps = 0
        half_mb = max(1, min(base_b, mb_size // 2))
        stop_early = False
        for ep in range(cfg.epochs):
            if cfg.symmetry_aug:
                perm = torch.randperm(base_b, device=device)
                iter_ranges = range(0, base_b, half_mb)
            else:
                perm = torch.randperm(total_b, device=device)
                iter_ranges = range(0, total_b, mb_size)

            ep_kl_sum = 0.0
            ep_kl_n = 0
            for mb_idx, start in enumerate(iter_ranges):
                if cfg.symmetry_aug:
                    sub = perm[start:start + half_mb]
                    k_sub = sub.shape[0]
                    idx = torch.cat((sub, sub + base_b), dim=0)
                else:
                    sub = perm[start:start + mb_size]
                    idx = sub
                    k_sub = sub.shape[0]

                with amp_ctx():
                    new_logp_r, ent_r, new_val_r, loc_r, std_r, est_r = fast_model.evaluate_full_dist(
                        f_obs[idx], f_priv[idx], f_lat[idx]
                    )

                new_logp = new_logp_r.float()
                ent = ent_r.float()
                new_val = new_val_r.float()
                loc = loc_r.float()
                std = std_r.float()
                est_pred = est_r.float()

                # Strictly on-policy PPO ratio & exact closed-form Gaussian KL (zero off-policy mirrored distortion!)
                log_ratio = (new_logp[:k_sub] - f_logp[sub]).clamp(-8.0, 8.0)
                ratio = log_ratio.exp()
                old_loc, old_std = f_loc[sub], f_std[sub]
                new_loc, new_std = loc[:k_sub], std[:k_sub]
                kl = (
                    torch.log((new_std / old_std).clamp_min(1e-6))
                    + (old_std.square() + (old_loc - new_loc).square()) / (2.0 * new_std.square().clamp_min(1e-8))
                    - 0.5
                ).sum(-1).mean()
                clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()

                surr1 = ratio * f_adv[sub]
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * f_adv[sub]
                pol_loss = -torch.minimum(surr1, surr2).mean()

                val_clip = f_val[idx] + (new_val - f_val[idx]).clamp(-cfg.clip_eps, cfg.clip_eps)
                v_loss = 0.5 * torch.maximum((new_val - f_ret[idx]).square(), (val_clip - f_ret[idx]).square()).mean()
                ent_mean = ent[:k_sub].mean()

                # Supervised proprioceptive EstNet loss on both orig + mirrored halves
                est_loss = F.smooth_l1_loss(est_pred, f_est[idx], beta=0.15)
                est_w = cfg.est_coef * (0.5 if env.stage >= 3 else 1.0)
                loss = pol_loss + cfg.value_coef * v_loss + est_w * est_loss - ent_coef * ent_mean

                if cfg.symmetry_aug:
                    # Enforce mirror equivariance directly on unsquashed Gaussian loc (prevents tanh saturation drift!)
                    loc_orig, loc_mirr = loc[:k_sub], loc[k_sub:]
                    loc_tgt = loc_orig[:, sym_perm] * sym_sign
                    est_orig, est_mirr = est_pred[:k_sub], est_pred[k_sub:]
                    sym_loss = (
                        (loc_mirr - loc_tgt).square().mean()
                        + 0.25 * (new_val[k_sub:] - new_val[:k_sub]).square().mean()
                        + 0.25 * (est_mirr - est_orig * est_sym_sign).square().mean()
                    )
                    loss = loss + 0.50 * sym_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                model.logstd.data.clamp_(-2.6, logstd_ceil)

                with torch.no_grad():
                    e_err = (est_pred - f_est[idx]).abs()
                    vx_mae = e_err[:, 0].mean() * vx_scale_mm
                    wall_mae = e_err[:, 3].mean()
                    drag_mae = e_err[:, 5].mean()
                opt_stats.add_(torch.stack((kl, clip_frac, ent_mean, v_loss, est_loss, vx_mae, wall_mae, drag_mae)).detach().to(torch.float64))
                opt_steps += 1
                ep_kl_sum += float(kl.item())
                ep_kl_n += 1
                if cfg.target_kl > 0 and ep > 0 and (ep_kl_sum / ep_kl_n) > 3.0 * cfg.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        if device == 'cuda':
            torch.cuda.synchronize()
        t_opt = time.monotonic() - t_opt0

        mean_kl, _clip, mean_ent, _vl, mean_el, est_vx_mae, est_wall_mae, est_drag_mae = (
            opt_stats / max(1, opt_steps)
        ).cpu().tolist()
        if cfg.target_kl > 0:
            lr_floor = max(cfg.min_lr, 0.25 * cfg.lr) if progress < 0.80 else cfg.min_lr
            lr_ceil = max(lr_floor, cfg.min_lr + 0.5 * (cfg.max_lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress)))
            if mean_kl > 2.0 * cfg.target_kl:
                current_lr = max(lr_floor, current_lr / 1.35)
            elif mean_kl < 0.6 * cfg.target_kl:
                current_lr = min(lr_ceil, current_lr * 1.15)
            current_lr = min(current_lr, lr_ceil)
            for pg in optimizer.param_groups:
                pg['lr'] = current_lr

        mean_rew = float(rew_buf.mean().item())
        sps = (H * N) / max(t_sim + t_opt, 1e-6)
        sim_sps = (H * N) / max(t_sim, 1e-6)
        total_guards = int(term_buf.sum().item())
        guard_counts = {gname: int(val) for gname, val in zip(guard_names, guard_totals.cpu().tolist())}

        bc, bvx, byw, bte, bwl, bsl = (x.cpu().tolist() for x in (b_cnt, b_vx, b_yaw, b_ten, b_wall, b_slip))
        regimes = {}
        for bi, bname in enumerate(b_names):
            if bc[bi] > 0:
                regimes[bname] = {
                    'vx_mm_s': round(bvx[bi] / bc[bi] * 1000.0, 1),
                    'yaw_rms_deg': round(byw[bi] / bc[bi], 1),
                    'ten_act': round(bte[bi] / bc[bi], 2),
                    'wall_n': round(bwl[bi] / bc[bi], 2),
                    'slip_mm_s': round(bsl[bi] / bc[bi] * 1000.0, 1),
                }

        rec = {
            'rollout': rollout,
            'samples': total_samples,
            'stage': env.stage,
            'mean_reward': round(mean_rew, 4),
            'sps': round(sps, 1),
            'sim_sps': round(sim_sps, 1),
            'sampling_s': round(t_sim, 3),
            'update_s': round(t_opt, 3),
            'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 2**30, 3) if device == 'cuda' else None,
            'peak_reserved_gib': round(torch.cuda.max_memory_reserved() / 2**30, 3) if device == 'cuda' else None,
            'kl': round(mean_kl, 5),
            'lr': current_lr,
            'entropy': round(mean_ent, 3),
            'std_mean': round(float(model.logstd.exp().mean().item()), 3),
            'est_loss': round(mean_el, 4),
            'est_vx_mae_mm_s': round(est_vx_mae, 2),
            'est_wall_mae': round(est_wall_mae, 3),
            'est_drag_mae': round(est_drag_mae, 3),
            'min_strip_z_mm': round(min_strip_z_roll * 1000.0, 1) if (cfg.task.curved_pipes or cfg.task.diverse_v8) else None,
            'guards': total_guards,
            'guard_breakdown': guard_counts,
            'invalid_telemetry_steps': int(invalid_telemetry.item()),
            'regimes': regimes,
        }
        history_log.append(rec)

        pipe_keys = {'pipe', 'straight', 'bend90', 'scurve', 'L_duct', 'str', 'b90', 'scv', 'L90', 'U180', 'tap', 'Z2L', 'W3'}
        if cfg.task.diverse_v8:
            reg_str = ' '.join(
                f"{k}:{v['vx_mm_s']:.0f}" + (f"({v['wall_n']:.1f}N)" if k in pipe_keys else "")
                for k, v in regimes.items()
            )
        else:
            reg_str = ' '.join(
                f"{k}:{v['vx_mm_s']:.0f}mm/s(y={v['yaw_rms_deg']:.1f}°,t={v['ten_act']:.2f}"
                + (f",w={v['wall_n']:.1f}N)" if k in pipe_keys else ')')
                for k, v in regimes.items()
            )
        sz_str = f" sz={min_strip_z_roll*1000.0:.0f}mm" if (cfg.task.curved_pipes or cfg.task.diverse_v8) else ""
        print(
            f"[r{rollout:04d}|S{env.stage}|{env.frame_size}D] "
            f"rew={mean_rew:+.4f} sps={sps:.0f} kl={mean_kl:.4f} std={rec['std_mean']:.2f} "
            f"est(v={est_vx_mae:.1f}mm/s,w={est_wall_mae:.2f},d={est_drag_mae:.2f}) g={total_guards}{sz_str} | {reg_str}",
            flush=True,
        )

        save_v6_checkpoint(out / 'latest.pt', model, optimizer, cfg, rollout, total_samples, env.stage, rec)
        if mean_rew > best_reward:
            best_reward = mean_rew
            save_v6_checkpoint(out / 'best.pt', model, optimizer, cfg, rollout, total_samples, env.stage, rec)
        if cfg.eval_every > 0 and rollout % cfg.eval_every == 0:
            save_v6_checkpoint(out / f'ckpt_r{rollout:04d}.pt', model, optimizer, cfg, rollout, total_samples, env.stage, rec)
        write_json(out / 'progress.json', {
            'elapsed_s': round(time.monotonic() - t_start, 1),
            'latest': rec,
            'history': history_log,
        })

    return {'out': str(out), 'elapsed_s': round(time.monotonic() - t_start, 1), 'latest': history_log[-1] if history_log else None}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description='SerpWorm-RL v6 Mode-Free Pure-Proprioceptive Autonomous Phase-Transition Trainer')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', type=Path, default=None)
    p.add_argument('--init-from', type=Path, default=None, help='Warm-start Actor+EstNet+Critic prefix from prior checkpoint')
    p.add_argument('--start-stage', type=int, default=1, help='Initial curriculum stage (e.g. 2 when warm-starting)')
    p.add_argument('--initial-std', type=float, default=0.45)
    p.add_argument('--include-q-err', action=argparse.BooleanOptionalAction, default=False, help='Include encoder target errors in observations')
    p.add_argument('--curved-pipes', action=argparse.BooleanOptionalAction, default=False, help='v7 mode: train across straight, 90-deg arc, S-curve & sharp 90-deg L-duct + 600-node strip contact')
    p.add_argument('--diverse-v8', action=argparse.BooleanOptionalAction, default=False, help='v8 mode: 10 regimes (8 long/wide-diameter pipe types + gravel & grass natural terrains, zero steps)')
    p.add_argument('--strip-node-contact', action=argparse.BooleanOptionalAction, default=None, help='Enable ground and wall contact for steel-strip nodes')
    p.add_argument('--strip-thin-shell', action=argparse.BooleanOptionalAction, default=False, help='Enable Kirchhoff-Love thin-ribbon bending + Vlasov restrained-warping correction')
    p.add_argument('--strip-prestress', type=float, default=0.0, help='Assembly prestress fraction in [0, 1]')
    p.add_argument('--strip-width-mm', type=float, default=None, help='Override spring-steel strip width (mm, e.g. 16 or 20)')
    p.add_argument('--strip-thickness-mm', type=float, default=None, help='Override spring-steel strip thickness (mm)')
    p.add_argument('--wheel-rolling', type=float, default=None, help='Override hard-floor wheel rolling resistance')
    p.add_argument('--work-weight', type=float, default=None, help='Override reward electrical/mechanical power weight')
    p.add_argument('--episode-seconds', type=float, default=24.0, help='Episode duration in seconds')
    p.add_argument('--n-segments', type=int, default=None, help='Number of segments (defaults to 5, or 6 with --mechanical-urdf)')
    p.add_argument('--mechanical-urdf', type=Path, default=None, help='Six-segment URDF specifying hardware geometry and inertias')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--elements-per-strip', type=int, default=16)
    p.add_argument('--physics-dt', type=float, default=0.001, help='Physics time step in seconds')
    p.add_argument('--settle-ticks', type=int, default=120, help='Number of 50 Hz sensor ticks to settle the neutral pose')
    p.add_argument('--forced-regime', type=int, default=None, help='Use one configured training regime (0 is open hard ground)')
    p.add_argument('--lock-commands', action='store_true', help='Keep each episode’s initial command through its full duration')
    p.add_argument('--straight-cross-track-weight', type=float, default=0.0, help='Reward cost per second for 50 mm cross-track error on straight open-terrain commands')
    p.add_argument('--straight-heading-weight', type=float, default=0.0, help='Reward cost per second for 10 degrees of heading error on straight open-terrain commands')
    p.add_argument('--curved-probs', type=str, default=None, help='Comma-separated 6 regime probabilities for --curved-pipes')
    p.add_argument('--v8-probs', type=str, default=None, help='Comma-separated 10 regime probabilities for --diverse-v8')
    p.add_argument('--envs', type=int, default=1024)
    p.add_argument('--horizon', type=int, default=48)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--minibatches', type=int, default=24)
    p.add_argument('--rollouts', type=int, default=200)
    p.add_argument('--target-samples', type=int, help='Stop at this cumulative environment-step count across resumes')
    p.add_argument('--curriculum-samples-per-update', type=int, help='Reference update batch for sample-aligned course timing')
    p.add_argument('--stage2-rollout', type=int, default=30)
    p.add_argument('--stage3-rollout', type=int, default=115)
    p.add_argument('--dr-ramp-rollouts', type=int, default=20)
    p.add_argument('--eval-every', type=int, default=25)
    p.add_argument('--vx-min-mm-s', type=float, default=35.0)
    p.add_argument('--vx-max-mm-s', type=float, default=175.0)
    p.add_argument('--wz-max-rad-s', type=float, default=0.26)
    p.add_argument('--delta-step-scale', type=float, default=0.50)
    p.add_argument('--yaw-slew-rad-s', type=float, default=6.8)
    p.add_argument('--est-coef', type=float, default=1.0)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--target-kl', type=float, default=0.015)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--plate-solver', choices=('fused_cuda', 'segment_lu'), default='fused_cuda')
    p.add_argument('--require-plate-solver', action='store_true', help='Fail if the requested solver falls back')
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--symmetry-aug', action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args(argv)
    n_segments = args.n_segments if args.n_segments is not None else (6 if args.mechanical_urdf else 5)
    if args.mechanical_urdf and n_segments != 6:
        p.error('--mechanical-urdf requires a six-segment layout')
    if n_segments < 2:
        p.error('--n-segments must be at least 2')
    if args.elements_per_strip < 2 or args.physics_dt <= 0 or args.settle_ticks < 2:
        p.error('Specify at least two beam elements, a positive physics time step and at least two settling ticks')

    hw = HardwareConfig.v5_realistic(
        tendon_pairing='independent_10d', terrain='hard', ratchet_backlash_deg=10.0,
        wheel_rolling=args.wheel_rolling,
    )
    hw.yaw_slew_rad_s = float(args.yaw_slew_rad_s)
    hw.strip_node_contact = bool((args.curved_pipes or args.diverse_v8) if args.strip_node_contact is None else args.strip_node_contact)
    hw.strip_thin_shell_compat = bool(args.strip_thin_shell)
    hw.strip_prestress_frac = float(args.strip_prestress)
    if args.strip_width_mm is not None:
        hw.strip_width_m = float(args.strip_width_mm) * 1e-3
    if args.strip_thickness_mm is not None:
        hw.strip_thickness_m = float(args.strip_thickness_mm) * 1e-3
    if args.mechanical_urdf is not None:
        from serpworm.physics.mechanical_urdf import hardware_for_urdf
        hw = hardware_for_urdf(args.mechanical_urdf, base=hw)
    task = AutonomousTaskConfig(
        include_q_err=bool(args.include_q_err),
        curved_pipes=bool(args.curved_pipes),
        diverse_v8=bool(args.diverse_v8),
        episode_seconds=float(args.episode_seconds),
        vx_min_mm_s=float(args.vx_min_mm_s),
        vx_max_mm_s=float(args.vx_max_mm_s),
        wz_max_rad_s=float(args.wz_max_rad_s),
        delta_step_scale=float(args.delta_step_scale),
        stage=int(args.start_stage),
        n_segments=n_segments,
        elements_per_strip=args.elements_per_strip,
        physics_dt_s=args.physics_dt,
        straight_cross_track_weight=args.straight_cross_track_weight,
        straight_heading_weight=args.straight_heading_weight,
    )
    if args.curved_probs is not None:
        cp = tuple(float(x) for x in args.curved_probs.split(','))
        if len(cp) != 6:
            raise ValueError('--curved-probs expects 6 comma-separated floats')
        task.curved_regime_probs = cp
    if args.v8_probs is not None:
        vp = tuple(float(x) for x in args.v8_probs.split(','))
        if len(vp) != 10:
            raise ValueError('--v8-probs expects 10 comma-separated floats')
        task.diverse_v8_probs = vp
    dr = DomainRandConfig(enabled=False, dr_ramp_rollouts=int(args.dr_ramp_rollouts))
    reward = AutonomousRewardConfig()
    if args.work_weight is not None:
        reward.work_weight = float(args.work_weight)
    cfg = AutonomousTrainConfig(
        hardware=hw, task=task, dr=dr, reward=reward,
        envs=args.envs, horizon=args.horizon, epochs=args.epochs, minibatches=args.minibatches, rollouts=args.rollouts,
        target_samples=args.target_samples, curriculum_samples_per_update=args.curriculum_samples_per_update,
        stage2_rollout=args.stage2_rollout, stage3_rollout=args.stage3_rollout,
        eval_every=args.eval_every, est_coef=args.est_coef,
        lr=args.lr, target_kl=args.target_kl, initial_std=args.initial_std, seed=args.seed,
        plate_solver=args.plate_solver, amp_bf16=args.amp, symmetry_aug=args.symmetry_aug,
        require_plate_solver=args.require_plate_solver,
        device=args.device, settle_ticks=args.settle_ticks, forced_regime=args.forced_regime, lock_commands=args.lock_commands,
    )
    train_autonomous(cfg, args.out, resume=args.resume, init_from=args.init_from)


if __name__ == '__main__':
    main()
