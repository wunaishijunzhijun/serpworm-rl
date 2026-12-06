"""Train a proprioceptive PPO policy and state estimator in rigid-flexible simulation."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import json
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
    REGIME_NAMES,
    REGIME_NAMES_V7,
    REGIME_NAMES_V8,
    autonomous_action_mirror,
    mirror_autonomous_batch,
)
from serpworm.envs.rewards import AutonomousRewardConfig
from serpworm.rl.net_yaw_friction_audit import NetYawFrictionAudit
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic
from serpworm.rl.ppo import advantages, write_json
from serpworm.rl.world_model import (
    ProprioWorldModelActorCritic,
    WorldFeatureCache,
    WorldModelConfig,
    compute_risk_targets,
    extract_valid_sequence_chunks,
    mirror_world_model_chunks,
)

__all__ = ['AutonomousTrainConfig', 'build_train_config_from_cli', 'save_v6_checkpoint', 'train_autonomous', 'main']


@dataclass
class AutonomousTrainConfig:
    hardware: HardwareConfig = field(default_factory=lambda: HardwareConfig.v5_realistic(tendon_pairing='independent_10d', terrain='hard'))
    task: AutonomousTaskConfig = field(default_factory=AutonomousTaskConfig)
    dr: DomainRandConfig = field(default_factory=DomainRandConfig)
    reward: AutonomousRewardConfig = field(default_factory=AutonomousRewardConfig)

    arch: str = 'estnet'             # 'estnet' (v6-v8) or 'flexwm' (v9.1 1.0s CDP-RSSM + 4-Expert MoE)
    wm_horizon: int = 10             # K = 10 steps @ 10 Hz = 1.0 s future prediction
    plan_horizon: int = 2            # K_plan = 2 steps (0.2 s) deployment anticipation
    moe_experts: int = 4             # MoE-Loco / WM-LOCO lightweight Soft-MoE experts
    wm_lr: float = 3e-4
    wm_epochs: int = 2
    wm_chunks: int = 4096
    wm_mb_size: int = 512
    wm_rec_coef: float = 0.0         # 0.0 = decoder-free Dreamer-CDP default
    moe_bal_coef: float = 2e-3       # Gentle Switch/CV^2 MoE load-balancing weight
    moe_z2_coef: float = 0.05        # Z2 mirror invariance weight on MoE router weights

    envs: int = 1024
    horizon: int = 48
    rollouts: int = 200
    target_samples: int | None = None
    entropy_schedule_samples: int | None = None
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


def _schema_name(cfg: AutonomousTrainConfig) -> str:
    if cfg.arch.lower() == 'flexwm':
        return 'serpworm_autonomous_v9_flexwm'
    if cfg.task.diverse_v8:
        return 'serpworm_autonomous_v8'
    if cfg.task.curved_pipes:
        return 'serpworm_autonomous_v7'
    return 'serpworm_autonomous_v6'


def save_v6_checkpoint(
    path: Path,
    model: ProprioceptiveEstimatorActorCritic | ProprioWorldModelActorCritic,
    optimizer: torch.optim.Optimizer,
    cfg: AutonomousTrainConfig,
    rollout: int,
    samples: int,
    stage: int,
    metrics: dict,
    wm_optimizer: torch.optim.Optimizer | None = None,
) -> None:
    payload = {
        'schema': _schema_name(cfg),
        'arch': cfg.arch.lower(),
        'wm_config': asdict(model.cfg) if isinstance(model, ProprioWorldModelActorCritic) else None,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'wm_optimizer': wm_optimizer.state_dict() if wm_optimizer is not None else None,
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


def _validate_checkpoint_arch(ckpt: dict, arch: str, argument: str) -> None:
    saved_arch = 'flexwm' if ckpt.get('wm_config') is not None else str(ckpt.get('arch', 'estnet')).lower()
    if saved_arch != arch:
        raise ValueError(f'{argument} requires a {arch} checkpoint, but received {saved_arch}.')


def _load_warm_start(
    model: ProprioceptiveEstimatorActorCritic | ProprioWorldModelActorCritic,
    ckpt_path: Path,
    device: str,
    initial_std: float,
) -> None:
    """Warm-start Actor, EstNet, obs_norm, and compatible Critic prefix from an earlier checkpoint (e.g. 102D -> 108D)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = 'flexwm' if isinstance(model, ProprioWorldModelActorCritic) else 'estnet'
    _validate_checkpoint_arch(ckpt, arch, '--init-from')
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
    verify_ground_direction_first_rollout: bool = False,
    init_from: Path | None = None,
    audit_net_yaw_friction: bool = False,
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
        audit_net_yaw_friction=audit_net_yaw_friction,
    )
    if cfg.require_plate_solver and env.c.plate_solver != cfg.plate_solver:
        raise RuntimeError(f'Required plate solver {cfg.plate_solver}, got {env.c.plate_solver}')
    is_flexwm = cfg.arch.lower() == 'flexwm'
    if is_flexwm:
        wm_cfg = WorldModelConfig(
            imagine_horizon=int(cfg.wm_horizon),
            plan_horizon=int(cfg.plan_horizon),
            num_experts=int(cfg.moe_experts),
            moe_bal_coef=float(cfg.moe_bal_coef),
            moe_z2_coef=float(cfg.moe_z2_coef),
            rec_coef=float(cfg.wm_rec_coef),
        )
        model: ProprioceptiveEstimatorActorCritic | ProprioWorldModelActorCritic = ProprioWorldModelActorCritic(
            frame_size=env.frame_size,
            history_len=env.history_len,
            privileged_size=env.privileged_size,
            est_size=env.est_size,
            action_size=env.action_size,
            initial_std=cfg.initial_std,
            config=wm_cfg,
        ).to(device)
        optimizer = torch.optim.Adam(model.policy_parameters(), lr=cfg.lr, eps=1e-5)
        wm_optimizer: torch.optim.Optimizer | None = torch.optim.Adam(
            model.world_model_parameters(), lr=cfg.wm_lr, eps=1e-5
        )
    else:
        model = ProprioceptiveEstimatorActorCritic(
            frame_size=env.frame_size,
            history_len=env.history_len,
            privileged_size=env.privileged_size,
            est_size=env.est_size,
            action_size=env.action_size,
            initial_std=cfg.initial_std,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
        wm_optimizer = None

    if verify_ground_direction_first_rollout and env.ground_direction is None:
        raise ValueError('Direction coverage checks require enabling neutral or weighted direction telemetry')
    start_rollout = 0
    total_samples = 0
    if resume is not None:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        _validate_checkpoint_arch(ckpt, cfg.arch.lower(), '--resume')
        saved_reward = ckpt.get('reward') or {}
        if saved_reward.get('net_yaw_window_s', 0.):
            for key in ('net_yaw_window_s', 'net_yaw_scale_rad_s'):
                if saved_reward.get(key) != getattr(cfg.reward, key):
                    raise ValueError(f'--resume cannot change {key} once net yaw training starts')
        if cfg.reward.ground_direction_window_s:
            config_reward = asdict(cfg.reward)
            standard = {k: v for k, v in saved_reward.items() if not k.startswith('ground_direction_')}
            if any(config_reward.get(k) != v for k, v in standard.items()):
                raise ValueError('Direction experiment must preserve the anchor original reward terms')
            if saved_reward.get('ground_direction_window_s', 0.):
                for k, v in saved_reward.items():
                    if k.startswith('ground_direction_') and config_reward.get(k) != v:
                        raise ValueError(f'Direction branch cannot change saved {k}')
        if bool(saved_reward.get('open_yaw_tracking', False)) != cfg.reward.open_yaw_tracking:
            raise ValueError('--resume cannot change the open-yaw reward experiment arm')
        if cfg.reward.open_yaw_tracking:
            for key in ('open_yaw_tau_s', 'open_yaw_huber_rad_s', 'open_yaw_loss_scale_rad_s'):
                if saved_reward.get(key) != getattr(cfg.reward, key):
                    raise ValueError(f'--resume cannot change {key}')
        bad = [key for key, value in ckpt['model'].items() if not bool(torch.isfinite(value).all())]
        if bad:
            raise ValueError(f'--resume checkpoint has non-finite model tensors, including {bad[:5]}')
        model.load_state_dict(ckpt['model'])
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        if wm_optimizer is not None and ckpt.get('wm_optimizer') is not None:
            wm_optimizer.load_state_dict(ckpt['wm_optimizer'])
        start_rollout = int(ckpt.get('rollout', 0))
        total_samples = int(ckpt.get('samples', 0))
        env.set_stage(int(ckpt.get('stage', cfg.task.stage)))
    elif init_from is not None:
        _load_warm_start(model, init_from, device, cfg.initial_std)
        if isinstance(model, ProprioWorldModelActorCritic):
            model.update_ema_target(momentum=0.0)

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
        'schema': _schema_name(cfg),
        'arch': cfg.arch.lower(),
        'wm_config': asdict(model.cfg) if isinstance(model, ProprioWorldModelActorCritic) else None,
        'param_summary': model.parameter_summary() if isinstance(model, ProprioWorldModelActorCritic) else None,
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
    task_names = REGIME_NAMES_V8 if cfg.task.diverse_v8 else REGIME_NAMES_V7 if cfg.task.curved_pipes else REGIME_NAMES
    sample_ones = torch.ones(N, device=device, dtype=torch.long)
    obs_buf = torch.empty((H, N, env.history_len, env.frame_size), device=device, dtype=torch.float32)
    priv_buf = torch.empty((H, N, env.privileged_size), device=device, dtype=torch.float32)
    est_buf = torch.empty((H, N, env.est_size), device=device, dtype=torch.float32)
    lat_buf = torch.empty((H, N, env.action_size), device=device, dtype=torch.float32)
    act_buf = torch.empty((H, N, env.action_size), device=device, dtype=torch.float32) if is_flexwm else None
    mu_buf = torch.empty((H, N, env.action_size), device=device, dtype=torch.float32) if is_flexwm else None
    risk_buf = torch.empty((H, N, 3), device=device, dtype=torch.float32) if is_flexwm else None
    next_risk_buf = torch.empty((H, N, 3), device=device, dtype=torch.float32) if is_flexwm else None
    cur_risk = torch.zeros((N, 3), device=device, dtype=torch.float32) if is_flexwm else None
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
    friction_audit = NetYawFrictionAudit(N, env.policy_dt, device) if audit_net_yaw_friction else None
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

        entropy_horizon = cfg.entropy_schedule_samples or cfg.target_samples
        if entropy_horizon is None:
            progress = (rollout - start_rollout - 1) / max(1, cfg.rollouts - 1)
        else:
            progress = total_samples / max(1, entropy_horizon - samples_per_update)
        progress = min(1.0, max(0.0, progress))
        ent_floor = 0.16 * cfg.entropy_coef
        ent_coef = ent_floor + 0.5 * (cfg.entropy_coef - ent_floor) * (1.0 + math.cos(math.pi * progress))

        t0 = time.monotonic()
        lr_before_update = current_lr
        if friction_audit is not None:
            friction_audit.clear_counts()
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
        b_rlock = torch.zeros(nb, device=device, dtype=torch.float64)
        has_rlock = False
        min_strip_z_roll = 1.0
        guard_totals = torch.zeros(len(guard_names), device=device, dtype=torch.long)
        invalid_telemetry = torch.zeros((), device=device, dtype=torch.long)
        invalid_risk_values = torch.zeros((), device=device, dtype=torch.long)
        regime_samples = torch.zeros(len(task_names), device=device, dtype=torch.long)
        open_yaw_samples = torch.zeros((), device=device, dtype=torch.long)
        fast_counts = torch.zeros(5, device=device, dtype=torch.long)
        pair_counts = torch.zeros(4, device=device, dtype=torch.long)
        pair_binned = torch.zeros((3,4), device=device, dtype=torch.long)
        net_yaw_counts = (torch.zeros(4, device=device, dtype=torch.float64)
                          if env.net_yaw_window is not None else None)
        ground_names = ('eligible_steps','window_steps','segment_starts','signed_m_s_sum','abs_m_s_sum',
                        'squared_m_s_sum','nonzero_cost_steps','cost_sum','nonfinite_steps')
        ground_counts = torch.zeros(len(ground_names), device=device, dtype=torch.float64)
        ground_terms = {}
        paired_probe = []

        with torch.no_grad():
            for t in range(H):
                model.obs_norm.update(obs[:, -1, :])
                model.priv_norm.update(priv)
                if is_flexwm:
                    act, latent, _lp, val, det_act = fast_model.sample_with_mean(obs, priv)
                else:
                    act, latent, _lp, val = fast_model.sample(obs, priv)
                    det_act = None
                nobs, npriv, nest, rew, term, trunc, tobs, tpriv, info = env.step(act)
                if friction_audit is not None:
                    friction_audit.observe(info, term | trunc)
                # Terminated physics can have numerically invalid terminal observations.
                # Only time-limit truncations need a terminal bootstrap value.
                bootstrap_obs = torch.where(term[:, None, None], nobs, tobs)
                bootstrap_priv = torch.where(term[:, None], npriv, tpriv)
                nv = fast_model.value(bootstrap_obs, bootstrap_priv).masked_fill(term, 0.0)

                obs_buf[t] = obs
                priv_buf[t] = priv
                est_buf[t] = est_tgt
                lat_buf[t] = latent
                if is_flexwm:
                    assert (
                        act_buf is not None
                        and mu_buf is not None
                        and risk_buf is not None
                        and next_risk_buf is not None
                        and cur_risk is not None
                        and det_act is not None
                    )
                    act_buf[t] = act
                    mu_buf[t] = det_act
                    risk_buf[t] = cur_risk
                    next_risk = compute_risk_targets(info['wall_mean_n'], info['slip'], info['clearance'])
                    invalid_risk_values.add_((~torch.isfinite(next_risk)).sum())
                    next_risk_buf[t] = next_risk
                    cur_risk = torch.where((term | trunc)[:, None], 0.0, next_risk)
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
                moving = (info['cmd_applied'][:, 2] < 0.5) & valid
                if net_yaw_counts is not None:
                    window_full, avg_residual = info['net_yaw']
                    speed = info['cmd_applied'][:, 0]
                    net_yaw_counts.add_(torch.stack((window_full.sum(),
                        (window_full & (speed >= .065) & (speed < .075)).sum(),
                        avg_residual.abs().sum(), avg_residual.sum())))
                regime_samples.scatter_add_(0, info['regime_id'], sample_ones)
                open_yaw_samples.add_((info['open_yaw_eligible'] & ~term).sum())
                if 'straight_pair_applied' in info:
                    vx, wz, stop = info['cmd_applied'].unbind(1)
                    straight = valid & (info['regime_id']==0) & (info['terrain_id']==0) & (vx>0) & (wz==0) & (stop==0)
                    applied = info['straight_pair_applied'] & straight
                    finished = info['straight_pair_finished'] & straight
                    if 'straight_pair_decisions' in info:
                        decision = info['straight_pair_decisions']
                        pair_counts[:2].add_(torch.stack(decision))
                    pair_counts[2:].add_(torch.stack((applied.sum(),finished.sum())))
                    bins = ((vx<.065), (vx>=.065)&(vx<.105),vx>=.105,(vx>=.065)&(vx<.075))
                    for j,mask in enumerate(bins):
                        pair_binned[:,j].add_(torch.stack(((mask&straight).sum(),(mask&applied).sum(),(mask&finished).sum())))
                if 'fast_straight_age' in info:
                    age = info['fast_straight_age']
                    high = age > 0
                    vx_cmd, wz_cmd, stop_cmd = info['cmd_applied'].unbind(dim=1)
                    wrong = high & ((info['regime_id'] != 0) | (info['terrain_id'] != 0)
                                    | (vx_cmd < .120-1e-9) | (vx_cmd > .135+1e-9) | (wz_cmd != 0) | (stop_cmd != 0))
                    fast_counts.add_(torch.stack(((high & valid).sum(), ((age > env.fast_straight_warmup_steps) & valid).sum(),
                                                  (age == 1).sum(), ((age == env.fast_straight_end_steps-env.fast_straight_warmup_steps) & valid).sum(),
                                                  wrong.sum())))
                if 'ground_direction' in info:
                    perp, window, eligible, starts, cost = info['ground_direction']
                    ground_counts.add_(torch.stack((eligible.sum(), window.sum(), starts.sum(), perp.sum(),
                        perp.abs().sum(), perp.square().sum(), (cost > 0).sum(), cost.sum(),
                        (~(torch.isfinite(perp) & torch.isfinite(cost))).sum())))
                    for k, term_value in env.last_reward_terms.items():
                        if k not in ground_terms:
                            ground_terms[k] = torch.zeros((), device=device, dtype=torch.float64)
                        ground_terms[k].add_(term_value.masked_fill(term,0.).sum())
                    if verify_ground_direction_first_rollout and rollout == start_rollout + 1:
                        paired_probe.append(torch.cat((info['cmd_applied'], info['body_vel'], act.to(env.dtype),
                            info['regime_id'][:,None], info['terrain_id'][:,None], window[:,None], perp[:,None]),1))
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
                rlock_t = info.get('ratchet_lock_pct')
                if rlock_t is not None:
                    has_rlock = True
                for bi, mk in enumerate(masks):
                    b_cnt[bi].add_(mk.sum())
                    use_arc = (cfg.task.diverse_v8 or cfg.task.curved_pipes) and (bi in arc_buckets) and ('arc_vel' in info)
                    vel_metric = info['arc_vel'] if use_arc else info['body_vel'][:, 0]
                    b_vx[bi].add_(torch.where(mk, vel_metric, 0.0).sum())
                    b_yaw[bi].add_(torch.where(mk, info['yaw_rms_deg'], 0.0).sum())
                    b_ten[bi].add_(torch.where(mk, info['ten_act'], 0.0).sum())
                    b_wall[bi].add_(torch.where(mk, info['wall_mean_n'], 0.0).sum())
                    b_slip[bi].add_(torch.where(mk, info['slip'], 0.0).sum())
                    if rlock_t is not None:
                        b_rlock[bi].add_(torch.where(mk, rlock_t * 100.0, 0.0).sum())
                for gi, gname in enumerate(guard_names):
                    gmask = env.last_guard_reasons.get(gname)
                    if gmask is not None:
                        guard_totals[gi].add_(gmask.sum())

            if env.ground_direction is not None:
                ground_rec = dict(zip(ground_names,ground_counts.tolist()))
                if ground_rec['nonfinite_steps']:
                    raise RuntimeError(f'Nonfinite direction input in rollout {rollout}: {ground_rec}')
                if not cfg.reward.ground_direction_weight and ground_rec['nonzero_cost_steps']:
                    raise RuntimeError('Control branch received a direction cost')
                if verify_ground_direction_first_rollout and rollout == start_rollout + 1:
                    from hashlib import sha256
                    ground_rec['first_rollout_paired_sha256'] = sha256(torch.stack(paired_probe).cpu().numpy().tobytes()).hexdigest()
                    write_json(out/'direction-first-rollout.json',ground_rec)
                    if (ground_rec['window_steps'] < max(100, .001*samples_per_update)
                            or ground_rec['window_steps'] < .1*ground_rec['eligible_steps']):
                        raise RuntimeError(f'Too few direction windows before the first PPO update: {ground_rec}')
                    if cfg.reward.ground_direction_weight and not ground_rec['nonzero_cost_steps']:
                        raise RuntimeError('Weighted branch had no nonzero direction cost')
                    print(f'Direction pre-update verification: {ground_rec}', flush=True)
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

        # Precompute reference policy stats (+ once-per-rollout detached WM feature cache for FlexWM!)
        wm_cache: WorldFeatureCache | None = None
        if is_flexwm:
            assert isinstance(model, ProprioWorldModelActorCritic)
            c_ctx = torch.empty((total_b, model.ctx_in), device=device, dtype=torch.float32)
            c_h = torch.empty((total_b, model.deter_dim), device=device, dtype=torch.float32)
            c_z = torch.empty((total_b, model.latent_dim), device=device, dtype=torch.float32)
            c_est = torch.empty((total_b, model.est_size), device=device, dtype=torch.float32)
            c_fwm = torch.empty((total_b, model.f_wm_dim), device=device, dtype=torch.float32)
            c_skip_empty = torch.empty((total_b, 0), device=device, dtype=torch.float32)

        with torch.no_grad():
            f_logp = torch.empty(total_b, device=device, dtype=torch.float32)
            f_val = torch.empty(total_b, device=device, dtype=torch.float32)
            f_loc = torch.empty((base_b, env.action_size), device=device, dtype=torch.float32)
            f_std = torch.empty((base_b, env.action_size), device=device, dtype=torch.float32)
            for start in range(0, total_b, mb_size):
                end = min(total_b, start + mb_size)
                with amp_ctx():
                    if is_flexwm:
                        assert isinstance(model, ProprioWorldModelActorCritic)
                        wc_mb = model.cache_world_features(f_obs[start:end], include_raw_skip=False)
                        c_ctx[start:end] = wc_mb.ctx_enc.float()
                        c_h[start:end] = wc_mb.h.float()
                        c_z[start:end] = wc_mb.z.float()
                        c_est[start:end] = wc_mb.est_pred.float()
                        c_fwm[start:end] = wc_mb.f_wm.float()
                        lp_ref, _, v_ref, loc_ref, std_ref, _, _ = fast_model.evaluate_from_world_cache(
                            f_obs[start:end], f_priv[start:end], f_lat[start:end], wc_mb
                        )
                    else:
                        lp_ref, _, v_ref, loc_ref, std_ref, _ = fast_model.evaluate_full_dist(
                            f_obs[start:end], f_priv[start:end], f_lat[start:end]
                        )
                f_logp[start:end] = lp_ref.float()
                f_val[start:end] = v_ref.float()
                if start < base_b:
                    o_end = min(base_b, end)
                    f_loc[start:o_end] = loc_ref[:o_end - start]
                    f_std[start:o_end] = std_ref[:o_end - start]
        if is_flexwm:
            wm_cache = WorldFeatureCache(
                ctx_enc=c_ctx,
                h=c_h,
                z=c_z,
                est_pred=c_est,
                f_wm=c_fwm,
                raw_skip=c_skip_empty,
            )

        opt_stats = torch.zeros(8, device=device, dtype=torch.float64)
        opt_steps = 0
        moe_usage_acc = (
            torch.zeros(model.cfg.num_experts, device=device, dtype=torch.float64)
            if isinstance(model, ProprioWorldModelActorCritic)
            else None
        )
        moe_ent_acc = torch.zeros((), device=device, dtype=torch.float64)
        moe_z2_acc = torch.zeros((), device=device, dtype=torch.float64)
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
                    if is_flexwm:
                        assert wm_cache is not None
                        new_logp_r, ent_r, new_val_r, loc_r, std_r, est_r, router_w_r = fast_model.evaluate_from_world_cache(
                            f_obs[idx], f_priv[idx], f_lat[idx], wm_cache.index_select(idx)
                        )
                    else:
                        new_logp_r, ent_r, new_val_r, loc_r, std_r, est_r = fast_model.evaluate_full_dist(
                            f_obs[idx], f_priv[idx], f_lat[idx]
                        )
                        router_w_r = None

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

                # Supervised proprioceptive EstNet loss (for legacy estnet; FlexWM updates world model separately!)
                est_loss = F.smooth_l1_loss(est_pred, f_est[idx], beta=0.15)
                est_w = cfg.est_coef * (0.5 if env.stage >= 3 else 1.0)
                if is_flexwm:
                    loss = pol_loss + cfg.value_coef * v_loss - ent_coef * ent_mean
                else:
                    loss = pol_loss + cfg.value_coef * v_loss + est_w * est_loss - ent_coef * ent_mean

                if cfg.symmetry_aug:
                    # Enforce mirror equivariance directly on unsquashed Gaussian loc (prevents tanh saturation drift!)
                    loc_orig, loc_mirr = loc[:k_sub], loc[k_sub:]
                    loc_tgt = loc_orig[:, sym_perm] * sym_sign
                    sym_loss = (
                        (loc_mirr - loc_tgt).square().mean()
                        + 0.25 * (new_val[k_sub:] - new_val[:k_sub]).square().mean()
                    )
                    if not is_flexwm:
                        est_orig, est_mirr = est_pred[:k_sub], est_pred[k_sub:]
                        sym_loss = sym_loss + 0.25 * (est_mirr - est_orig * est_sym_sign).square().mean()
                    loss = loss + 0.50 * sym_loss

                if is_flexwm and router_w_r is not None:
                    assert isinstance(model, ProprioWorldModelActorCritic) and moe_usage_acc is not None
                    router_orig = router_w_r[:k_sub].float()
                    p_bar = router_orig.mean(dim=0)
                    moe_bal_loss = float(model.cfg.num_experts) * p_bar.square().sum() - 1.0
                    loss = loss + float(model.cfg.moe_bal_coef) * moe_bal_loss
                    if cfg.symmetry_aug:
                        router_mirr = router_w_r[k_sub:].float()
                        moe_z2_loss = (router_mirr - router_orig.detach()).square().mean()
                        loss = loss + float(model.cfg.moe_z2_coef) * moe_z2_loss
                        moe_z2_mb = (router_mirr - router_orig).abs().mean().detach()
                    else:
                        moe_z2_mb = torch.zeros((), device=device, dtype=torch.float32)
                    with torch.no_grad():
                        moe_usage_acc.add_(p_bar.detach().to(torch.float64))
                        r_ent = -(router_orig * router_orig.clamp_min(1e-8).log()).sum(dim=-1).mean()
                        r_ent_norm = r_ent / max(math.log(max(model.cfg.num_experts, 2)), 1e-6)
                        moe_ent_acc.add_(r_ent_norm.detach().to(torch.float64))
                        moe_z2_acc.add_(moe_z2_mb.to(torch.float64))

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_params = model.policy_parameters() if is_flexwm else model.parameters()
                nn.utils.clip_grad_norm_(grad_params, cfg.max_grad_norm)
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

        # Dedicated multi-step K-horizon (default 1.0 s) FlexWM world-model optimization (strict WMR separation)
        wm_summary: dict[str, float] | None = None
        if is_flexwm and wm_optimizer is not None and H > cfg.wm_horizon:
            assert isinstance(model, ProprioWorldModelActorCritic)
            assert act_buf is not None and mu_buf is not None and risk_buf is not None and next_risk_buf is not None
            done_buf = term_buf | trunc_buf
            wm_acc = torch.zeros(12, device=device, dtype=torch.float64)
            wm_steps = 0
            # Smooth EMA momentum & closed-loop rollout warmup over rollouts 1..20 (resume-safe!)
            warmup_ramp = min(1.0, max(0.0, (rollout - 1) / 20.0))
            ema_m = 0.95 + (model.cfg.ema_momentum - 0.95) * warmup_ramp
            cl_scale = warmup_ramp
            wm_params = model.world_model_parameters()
            per_ep_chunks = max(16, cfg.wm_chunks // 2) if cfg.symmetry_aug else max(16, cfg.wm_chunks)
            for _wm_ep in range(max(1, cfg.wm_epochs)):
                chunks = extract_valid_sequence_chunks(
                    obs_buf, act_buf, est_buf, risk_buf, rew_buf, done_buf,
                    horizon=cfg.wm_horizon, max_chunks=per_ep_chunks,
                    next_risk_buf=next_risk_buf, det_act_buf=mu_buf,
                )
                if chunks is None:
                    break
                if cfg.symmetry_aug:
                    m_chunks = mirror_world_model_chunks(chunks, include_q_err=cfg.task.include_q_err)
                    chunks = {k: torch.cat((chunks[k], m_chunks[k]), dim=0) for k in chunks}
                m_tot = chunks['obs_seq_chunks'].shape[0]
                wm_perm = torch.randperm(m_tot, device=device)
                wm_mb = max(16, min(m_tot, int(cfg.wm_mb_size)))
                for ws0 in range(0, m_tot, wm_mb):
                    widx = wm_perm[ws0 : ws0 + wm_mb]
                    with amp_ctx():
                        wm_loss, wm_m = model.compute_world_model_losses(
                            chunks['obs_seq_chunks'][widx],
                            chunks['actions'][widx],
                            chunks['est_targets'][widx],
                            risk_targets=chunks['risk_targets'][widx],
                            rew_targets=chunks['rew_targets'][widx],
                            valid_mask=chunks['valid_mask'][widx],
                            det_actions=chunks['det_actions'][widx] if 'det_actions' in chunks else None,
                            next_risk_targets=chunks['next_risk_targets'][widx] if 'next_risk_targets' in chunks else None,
                            valid_incl_term=chunks['valid_incl_term'][widx] if 'valid_incl_term' in chunks else None,
                            cl_coef_scale=cl_scale,
                        )
                    wm_optimizer.zero_grad(set_to_none=True)
                    wm_loss.backward()
                    nn.utils.clip_grad_norm_(wm_params, cfg.max_grad_norm, error_if_nonfinite=True)
                    wm_optimizer.step()
                    model.update_ema_target(momentum=ema_m)
                    wm_acc.add_(torch.stack((
                        wm_m['wm_total_loss'],
                        wm_m['cdp_loss'],
                        wm_m['fut_est_loss'],
                        wm_m['fut_risk_loss'],
                        wm_m['fut_rew_loss'],
                        wm_m['latent_act_loss'],
                        wm_m['vx_mae_k1'] * vx_scale_mm,
                        wm_m['vx_mae_kmid'] * vx_scale_mm,
                        wm_m['vx_mae_kend'] * vx_scale_mm,
                        wm_m['cl_vx_mae_kend'] * vx_scale_mm,
                        wm_m['risk_spike_mae'],
                        wm_m['clearance_risk_mae'],
                    )).to(torch.float64))
                    wm_steps += 1
            if wm_steps > 0:
                wvals = (wm_acc / float(wm_steps)).cpu().tolist()
                wm_summary = {
                    'wm_loss': round(wvals[0], 4),
                    'cdp_loss': round(wvals[1], 4),
                    'fut_est_loss': round(wvals[2], 4),
                    'fut_risk_loss': round(wvals[3], 4),
                    'fut_rew_loss': round(wvals[4], 4),
                    'latent_act_loss': round(wvals[5], 4),
                    'vx_mae_0.1s_mm_s': round(wvals[6], 2),
                    'vx_mae_0.5s_mm_s': round(wvals[7], 2),
                    'vx_mae_1.0s_mm_s': round(wvals[8], 2),
                    'cl_vx_mae_1.0s_mm_s': round(wvals[9], 2),
                    'risk_spike_mae': round(wvals[10], 4),
                    'clearance_risk_mae': round(wvals[11], 4),
                    'cl_coef': round(float(model.cfg.cl_rollout_coef) * cl_scale, 4),
                }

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

        bc, bvx, byw, bte, bwl, bsl, brl = (
            x.cpu().tolist() for x in (b_cnt, b_vx, b_yaw, b_ten, b_wall, b_slip, b_rlock)
        )
        regimes = {}
        for bi, bname in enumerate(b_names):
            if bc[bi] > 0:
                regimes[bname] = {
                    'vx_mm_s': round(bvx[bi] / bc[bi] * 1000.0, 1),
                    'yaw_rms_deg': round(byw[bi] / bc[bi], 1),
                    'ten_act': round(bte[bi] / bc[bi], 2),
                    'wall_n': round(bwl[bi] / bc[bi], 2),
                    'slip_mm_s': round(bsl[bi] / bc[bi] * 1000.0, 1),
                    'ratchet_lock_pct': round(brl[bi] / bc[bi], 1) if has_rlock else None,
                }

        if cfg.require_plate_solver and env.c.plate_solver != cfg.plate_solver:
            raise RuntimeError(f'Required plate solver {cfg.plate_solver}, got {env.c.plate_solver}')
        rec: dict = {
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
            'entropy_coef_actual': ent_coef,
            'entropy': round(mean_ent, 3),
            'std_mean': round(float(model.logstd.exp().mean().item()), 3),
            'est_loss': round(mean_el, 4),
            'est_vx_mae_mm_s': round(est_vx_mae, 2),
            'est_wall_mae': round(est_wall_mae, 3),
            'est_drag_mae': round(est_drag_mae, 3),
            'world_model': wm_summary,
            'min_strip_z_mm': round(min_strip_z_roll * 1000.0, 1) if (cfg.task.curved_pipes or cfg.task.diverse_v8) else None,
            'guards': total_guards,
            'guard_breakdown': guard_counts,
            'invalid_telemetry_steps': int(invalid_telemetry.item()),
            'unavailable_world_model_risk_values': int(invalid_risk_values.item()),
            'task_sample_counts': dict(zip(task_names, regime_samples.tolist())),
            'open_yaw_eligible_samples': int(open_yaw_samples.item()),
            'open_yaw_replacement_enabled': cfg.reward.open_yaw_tracking,
            'open_yaw_replacement_fraction': float(open_yaw_samples.item() / samples_per_update) if cfg.reward.open_yaw_tracking else 0.0,
            'plate_solver_actual': env.c.plate_solver,
            'regimes': regimes,
        }
        if is_flexwm and isinstance(model, ProprioWorldModelActorCritic) and moe_usage_acc is not None:
            denom = float(max(1, opt_steps))
            rec['moe_usage'] = [round(float(v), 4) for v in (moe_usage_acc / denom).cpu().tolist()]
            rec['moe_entropy'] = round(float((moe_ent_acc / denom).item()), 4)
            rec['moe_z2_diff'] = round(float((moe_z2_acc / denom).item()), 5)
            if model.wm_gate is not None:
                g_abs = torch.tanh(model.wm_gate.detach()).abs()
                rec['wm_gate_abs_mean'] = round(float(g_abs.mean().item()), 4)
                rec['wm_gate_max'] = round(float(g_abs.max().item()), 4)
            else:
                rec['wm_gate_abs_mean'] = None
                rec['wm_gate_max'] = None
        if cfg.task.open_fast_straight_fraction:
            counts = dict(zip(('valid_high_steps','valid_beyond_4s_steps','starts','full_20s_finishes','wrong_command_steps'),
                              fast_counts.cpu().tolist()))
            if counts['wrong_command_steps']:
                raise RuntimeError(f'Fast straight profile command mismatch at rollout {rollout}: {counts}')
            rec['fast_straight'] = counts | {'valid_fraction': counts['valid_high_steps']/samples_per_update}
        if env.straight_pair_rng is not None:
            rec['straight_pairs'] = dict(zip(('eligible','selected','second_half_valid_steps','completed_12s'),pair_counts.tolist()))
            rec['straight_pairs']['bins'] = {k:dict(zip(('straight_steps','second_half_steps','completed_12s'),row))
                for k,row in zip(('low','mid','high','v70'),pair_binned.T.tolist())}
        if net_yaw_counts is not None:
            full, target, absolute, signed = net_yaw_counts.tolist()
            rec['net_yaw'] = dict(full_steps=int(full), v70_full_steps=int(target),
                                  mean_abs_rad_s=absolute / max(full, 1), signed_mean_rad_s=signed / max(full, 1))
        if friction_audit is not None:
            rec['net_yaw_friction_audit'] = friction_audit.read()
            rec['lr_before_update'] = lr_before_update
            rec['wm_lr_actual'] = None if wm_optimizer is None else float(wm_optimizer.param_groups[0]['lr'])
        if env.ground_direction is not None:
            count=max(ground_rec['window_steps'],1)
            rec['ground_direction'] = ground_rec | dict(
                weight=cfg.reward.ground_direction_weight,
                enabled=bool(cfg.reward.ground_direction_weight),
                mean_mm_s=1000.*ground_rec['signed_m_s_sum']/count,
                mean_abs_mm_s=1000.*ground_rec['abs_m_s_sum']/count,
                window_fraction=ground_rec['window_steps']/samples_per_update,
                reward_terms_mean={k: float(v.item()/samples_per_update) for k,v in ground_terms.items()},
                failure_override_count=total_guards)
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
        wm_str = (
            f" wm(cdp={wm_summary['cdp_loss']:.3f},v0.1={wm_summary['vx_mae_0.1s_mm_s']:.1f},"
            f"v0.5={wm_summary['vx_mae_0.5s_mm_s']:.1f},v1.0={wm_summary['vx_mae_1.0s_mm_s']:.1f})"
            if wm_summary is not None
            else ""
        )
        moe_str = (
            f" moe(H={rec['moe_entropy']:.2f},g={rec['wm_gate_abs_mean']:.2f})"
            if is_flexwm and rec.get('wm_gate_abs_mean') is not None
            else ""
        )
        arch_tag = 'FlexWM' if is_flexwm else f'{env.frame_size}D'
        print(
            f"[r{rollout:04d}|S{env.stage}|{arch_tag}] "
            f"rew={mean_rew:+.4f} sps={sps:.0f} kl={mean_kl:.4f} std={rec['std_mean']:.2f} "
            f"est(v={est_vx_mae:.1f}mm/s,w={est_wall_mae:.2f},d={est_drag_mae:.2f}){wm_str}{moe_str} g={total_guards}{sz_str} | {reg_str}",
            flush=True,
        )

        # Do not replace the last usable checkpoint with an update whose metrics failed validation.
        json.dumps(rec, allow_nan=False)
        save_v6_checkpoint(out / 'latest.pt', model, optimizer, cfg, rollout, total_samples, env.stage, rec, wm_optimizer=wm_optimizer)
        if mean_rew > best_reward:
            best_reward = mean_rew
            save_v6_checkpoint(out / 'best.pt', model, optimizer, cfg, rollout, total_samples, env.stage, rec, wm_optimizer=wm_optimizer)
        if cfg.eval_every > 0 and rollout % cfg.eval_every == 0:
            save_v6_checkpoint(out / f'ckpt_r{rollout:04d}.pt', model, optimizer, cfg, rollout, total_samples, env.stage, rec, wm_optimizer=wm_optimizer)
        write_json(out / 'progress.json', {
            'elapsed_s': round(time.monotonic() - t_start, 1),
            'latest': rec,
            'history': history_log,
        })

    return {'out': str(out), 'elapsed_s': round(time.monotonic() - t_start, 1), 'latest': history_log[-1] if history_log else None}


def build_train_config_from_cli(argv=None) -> tuple[AutonomousTrainConfig, argparse.Namespace]:
    p = argparse.ArgumentParser(description='SerpWorm-RL Mode-Free Pure-Proprioceptive Autonomous Phase-Transition Trainer (v6-v9.1)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', type=Path, default=None)
    p.add_argument('--ground-direction-window-s', type=float, default=0.)
    p.add_argument('--ground-direction-axis-tau-s', type=float, default=.60)
    p.add_argument('--ground-direction-scale-m-s', type=float, default=.010)
    p.add_argument('--ground-direction-weight', type=float, default=0.)
    p.add_argument('--net-yaw-window-s', type=float, default=0.)
    p.add_argument('--net-yaw-scale-rad-s', type=float, default=.07)
    p.add_argument('--audit-net-yaw-friction', action='store_true',
                   help='Record read-only 65–75 mm/s yaw-window coverage by hard-ground friction')
    p.add_argument('--verify-ground-direction-first-rollout', action='store_true',
                   help='Before the first PPO update, require enough complete windows and record a paired fingerprint')
    p.add_argument('--entropy-schedule-samples', type=int, default=None,
                   help='Keep the original entropy decay horizon when extending an existing run')
    p.add_argument('--init-from', type=Path, default=None, help='Warm-start Actor+EstNet+Critic prefix from prior checkpoint')
    p.add_argument('--hardware-preset', choices=('v5_realistic', 'v9_needle_clutch'), default='v5_realistic',
                   help='Hardware physics profile (v5_realistic legacy vs v9_needle_clutch Option-1 calibrated)')
    p.add_argument('--arch', choices=('estnet', 'flexwm'), default='estnet', help='Policy architecture: legacy estnet (v6-v8) or flexwm (v9.1 1.0s CDP-RSSM + 4-Expert MoE)')
    p.add_argument('--wm-horizon', type=int, default=10, help='FlexWM imagination horizon K (10 @ 10Hz = 1.0 s)')
    p.add_argument('--plan-horizon', type=int, default=2, help='FlexWM closed-loop deploy anticipation steps (default 2 = 0.2 s)')
    p.add_argument('--moe-experts', type=int, default=4, help='FlexWM Soft-MoE actor expert count')
    p.add_argument('--moe-bal-coef', type=float, default=2e-3, help='FlexWM gentle MoE load-balancing penalty weight')
    p.add_argument('--moe-z2-coef', type=float, default=0.05, help='FlexWM Z2 router mirror invariance penalty weight')
    p.add_argument('--wm-lr', type=float, default=3e-4, help='FlexWM dedicated world-model optimizer learning rate')
    p.add_argument('--wm-epochs', type=int, default=2, help='FlexWM world-model chunk passes per rollout')
    p.add_argument('--wm-chunks', type=int, default=4096, help='FlexWM sequence chunks sampled per world-model epoch')
    p.add_argument('--wm-mb-size', type=int, default=512, help='FlexWM world-model minibatch size')
    p.add_argument('--wm-rec-coef', type=float, default=0.0, help='Optional step-1 sensor decoder weight (0.0 = decoder-free Dreamer-CDP)')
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
    p.add_argument('--open-yaw-tracking', action='store_true', help='Use symmetric open-terrain yaw tracking (A/B arm B)')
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
    p.add_argument('--vx-max-mm-s', type=float, default=None,
                   help='Max forward speed command (mm/s); defaults to preset value (175.0 for v5_realistic, 135.0 for v9_needle_clutch)')
    p.add_argument('--wz-max-rad-s', type=float, default=0.26)
    p.add_argument('--open-mid-turn-fraction', type=float, default=0.0,
                   help='Share of hard-ground nonzero yaw commands sampled at |wz| in [0.085, 0.115] rad/s')
    p.add_argument('--open-straight-pair-fraction', type=float, default=0.0)
    p.add_argument('--open-fast-straight-fraction', type=float, default=0.0,
                   help='Share of open-hard straight starts with 4 s at 100 then 20 s at 120–135 mm/s and zero yaw')
    p.add_argument('--delta-step-scale', type=float, default=None,
                   help='Per-step delta action scale; defaults to preset value (0.50 for v5_realistic, 0.35 for v9_needle_clutch)')
    p.add_argument('--yaw-slew-rad-s', type=float, default=None,
                   help='Override yaw slew rate limit (rad/s); defaults to preset value (6.8 for v5_realistic, 4.5 for v9_needle_clutch)')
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

    if args.hardware_preset == 'v9_needle_clutch':
        hw = HardwareConfig.v9_needle_clutch(
            tendon_pairing='independent_10d',
            terrain='hard',
            wheel_rolling=args.wheel_rolling,
        )
        if args.yaw_slew_rad_s is not None:
            hw.yaw_slew_rad_s = float(args.yaw_slew_rad_s)
        vx_max_default = 135.0
        delta_step_default = 0.35
        dr = DomainRandConfig.v9_needle_clutch(enabled=False, dr_ramp_rollouts=int(args.dr_ramp_rollouts))
    else:
        hw = HardwareConfig.v5_realistic(
            tendon_pairing='independent_10d', terrain='hard', ratchet_backlash_deg=10.0,
            wheel_rolling=args.wheel_rolling,
        )
        hw.yaw_slew_rad_s = float(6.8 if args.yaw_slew_rad_s is None else args.yaw_slew_rad_s)
        vx_max_default = 175.0
        delta_step_default = 0.50
        dr = DomainRandConfig(enabled=False, dr_ramp_rollouts=int(args.dr_ramp_rollouts))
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
        vx_max_mm_s=float(vx_max_default if args.vx_max_mm_s is None else args.vx_max_mm_s),
        wz_max_rad_s=float(args.wz_max_rad_s),
        open_mid_turn_fraction=args.open_mid_turn_fraction,
        open_fast_straight_fraction=args.open_fast_straight_fraction,
        open_straight_pair_fraction=args.open_straight_pair_fraction,
        delta_step_scale=float(delta_step_default if args.delta_step_scale is None else args.delta_step_scale),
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
    reward = AutonomousRewardConfig(
        open_yaw_tracking=args.open_yaw_tracking, ground_direction_window_s=args.ground_direction_window_s,
        ground_direction_axis_tau_s=args.ground_direction_axis_tau_s,
        ground_direction_scale_m_s=args.ground_direction_scale_m_s,
        ground_direction_weight=args.ground_direction_weight,
        net_yaw_window_s=args.net_yaw_window_s, net_yaw_scale_rad_s=args.net_yaw_scale_rad_s)
    if args.work_weight is not None:
        reward.work_weight = float(args.work_weight)
    if args.entropy_schedule_samples is not None and args.entropy_schedule_samples < 1:
        p.error('--entropy-schedule-samples must be positive')
    cfg = AutonomousTrainConfig(
        hardware=hw, task=task, dr=dr, reward=reward,
        arch=args.arch, wm_horizon=args.wm_horizon, plan_horizon=args.plan_horizon,
        moe_experts=args.moe_experts, moe_bal_coef=args.moe_bal_coef, moe_z2_coef=args.moe_z2_coef,
        wm_lr=args.wm_lr, wm_epochs=args.wm_epochs,
        wm_chunks=args.wm_chunks, wm_mb_size=args.wm_mb_size, wm_rec_coef=args.wm_rec_coef,
        envs=args.envs, horizon=args.horizon, epochs=args.epochs, minibatches=args.minibatches, rollouts=args.rollouts,
        target_samples=args.target_samples, curriculum_samples_per_update=args.curriculum_samples_per_update,
        entropy_schedule_samples=args.entropy_schedule_samples,
        stage2_rollout=args.stage2_rollout, stage3_rollout=args.stage3_rollout,
        eval_every=args.eval_every, est_coef=args.est_coef,
        lr=args.lr, target_kl=args.target_kl, initial_std=args.initial_std, seed=args.seed,
        plate_solver=args.plate_solver, amp_bf16=args.amp, symmetry_aug=args.symmetry_aug,
        require_plate_solver=args.require_plate_solver,
        device=args.device, settle_ticks=args.settle_ticks, forced_regime=args.forced_regime, lock_commands=args.lock_commands,
    )
    return cfg, args


def main(argv=None) -> None:
    cfg, args = build_train_config_from_cli(argv)
    train_autonomous(cfg, args.out, resume=args.resume, init_from=args.init_from,
                     verify_ground_direction_first_rollout=args.verify_ground_direction_first_rollout,
                     audit_net_yaw_friction=args.audit_net_yaw_friction)


if __name__ == '__main__':
    main()
