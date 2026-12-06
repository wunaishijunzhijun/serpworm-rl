"""Mode-free proprioceptive locomotion in batched rigid-flexible simulation.

Each segment has two independent tendon actions, with one yaw action per inter-segment joint.
The actor reads joint angles, rates, optional target errors, IMU, previous actions and commands.
Simulator state is available to the critic, environment reward and seven estimator targets.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from serpworm.config import DomainRandConfig, HardwareConfig, TaskConfig
from serpworm.envs.ground_direction import GroundDirectionWindow, migration_cost_rate
from serpworm.envs.net_yaw import NetYawWindow
from serpworm.envs.rewards import AutonomousRewardConfig, autonomous_phase_reward
from serpworm.envs.unified_env import STATE_KEYS, UnifiedSerpWormEnv
from serpworm.physics.gpu_core import GPUCore, matrix
from serpworm.physics.pipe_geometry import eval_pipe_arc_progress_torch, eval_pipe_membership_torch
from serpworm.physics.steel_self_collision import SteelSelfCollision
from serpworm.physics.wheel_envelope import active_pair_indices, certified_clearance

__all__ = [
    'REGIME_NAMES',
    'REGIME_NAMES_V7',
    'REGIME_NAMES_V8',
    'TERRAIN_NAMES',
    'TERRAIN_PROFILES',
    'TERRAIN_PROFILES_V9_NEEDLE',
    'AutonomousTaskConfig',
    'AutonomousPhaseEnv',
    'autonomous_action_mirror',
    'mirror_autonomous_batch',
]

REGIME_NAMES = ('open_hard', 'pipe_entry_exit', 'pipe_direct_exit', 'soft_terrain')
REGIME_NAMES_V7 = ('open_hard', 'straight_pipe', 'bend90_pipe', 'scurve_pipe', 'right_angle_L', 'soft_terrain')
REGIME_NAMES_V8 = (
    'open_hard', 'straight_pipe', 'bend90_pipe', 'scurve_pipe', 'right_angle_L',
    'u_turn_180', 'taper_reducer', 'double_L_Z', 'triple_wave', 'natural_terrain',
)
TERRAIN_NAMES = ('hard', 'carpet', 'soft_soil', 'gravel', 'grass')

# [wheel_rolling, ground_hc_k, ground_soil_unload_ratio, ground_rut_lat_k, wheel_mu_lat_ratio, wheel_mu]
TERRAIN_PROFILES = {
    'hard':      (0.025, 1.6e5, 1.00,   0.0, 1.05, 0.80),
    'carpet':    (0.140, 1.8e4, 1.00,   0.0, 1.20, 0.90),
    'soft_soil': (0.220, 1.2e4, 3.50, 650.0, 1.35, 0.70),
    'gravel':    (0.175, 3.2e4, 2.00, 280.0, 0.92, 0.62),  # loose crushed pebbles + micro-bumps
    'grass':     (0.195, 1.5e4, 1.35, 140.0, 1.25, 0.68),  # compliant turf + blade rolling drag
}

# Option-1 metal needle-clutch tire-only terrain profiles (constant bearing drag T_0 lives in env_dynamics[:, 7])
TERRAIN_PROFILES_V9_NEEDLE = {
    'hard':      (0.030, 1.6e5, 1.00,   0.0, 1.00, 0.68),
    'carpet':    (0.110, 1.8e4, 1.00,   0.0, 1.15, 0.85),
    'soft_soil': (0.190, 1.2e4, 3.50, 650.0, 1.30, 0.65),
    'gravel':    (0.150, 3.2e4, 2.00, 280.0, 0.92, 0.60),
    'grass':     (0.170, 1.5e4, 1.35, 140.0, 1.20, 0.65),
}

_LEGACY_DR_DEFAULTS = DomainRandConfig()

_PAIR_SWAP_10 = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8)
_TENSION_SWAP_20 = tuple(4 * s + k for s in range(5) for k in (2, 3, 0, 1))
_SUPPORT_SWAP_20 = tuple(2 * p + k for p in range(10) for k in (1, 0))


@dataclass
class AutonomousTaskConfig:
    """Task & multi-regime configuration for mode-free v6 autonomous phase-transition RL."""

    policy_dt_s: float = 0.10
    sensor_dt_s: float = 0.02
    physics_dt_s: float = 0.001     # 1 kHz FP64 implicit ARPC + implicit wall contact
    elements_per_strip: int = 16
    episode_seconds: float = 24.0   # long enough for approach -> pipe traversal -> exit recovery
    history_len: int = 16           # 1.6 s causal history (covers >1 full gait + probing cycle)

    include_q_err: bool = False     # Ablation switch: False=51D pure obs, True=65D (+software q_target-q)

    vx_min_mm_s: float = 35.0
    vx_max_mm_s: float = 175.0
    wz_max_rad_s: float = 0.26
    stop_fraction: float = 0.08
    straight_fraction: float = 0.45
    open_mid_turn_fraction: float = 0.0  # Share of nonzero hard-ground commands drawn near |wz|=0.10.
    open_fast_straight_fraction: float = 0.0  # Share of open-hard straight starts assigned the 4+20 s profile.
    command_switch_s: float = 6.0
    open_straight_pair_fraction: float = 0.0  # In eligible pairs, keep the first draw throughout 12 s.

    # Regime mixture: (open_hard, pipe_entry_exit, pipe_direct_exit, soft_terrain)
    regime_probs: tuple[float, float, float, float] = (0.25, 0.35, 0.15, 0.25)

    # v7 curved & right-angle transparent pipe mode (uses unified pipe_cfg[B, 12] + 600-node strip contact)
    curved_pipes: bool = False
    curved_regime_probs: tuple[float, float, float, float, float, float] = (0.15, 0.15, 0.20, 0.20, 0.15, 0.15)

    # v8 expanded 10-regime diverse mode: 8 long/wide-diameter pipe types + gravel & grass natural terrains (no steps)
    diverse_v8: bool = False
    diverse_v8_probs: tuple[float, ...] = (0.07, 0.09, 0.10, 0.10, 0.11, 0.12, 0.11, 0.11, 0.09, 0.10)

    # Pipe geometry ranges (allowable plate-center |y| around 200 mm outer steel arch -> ID 230-250 mm)
    pipe_y_allow_range_m: tuple[float, float] = (0.015, 0.025)
    pipe_entry_ahead_range_m: tuple[float, float] = (0.28, 0.60)
    pipe_length_range_m: tuple[float, float] = (0.70, 1.15)
    pipe_direct_exit_range_m: tuple[float, float] = (0.50, 0.95)
    pipe_k_wall_range: tuple[float, float] = (2800.0, 3800.0)

    action_mode: str = 'delta'
    delta_step_scale: float = 0.50
    stage: int = 1
    n_segments: int = 5
    straight_cross_track_weight: float = 0.0
    straight_heading_weight: float = 0.0


def autonomous_action_mirror(n_segments: int, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """Swap left/right tendon channels and reverse inter-segment yaw signs."""
    n_tendons = 2 * n_segments
    n_yaw = n_segments - 1
    tendons = torch.arange(n_tendons, device=device) ^ 1
    yaw = torch.arange(n_tendons, n_tendons + n_yaw, device=device)
    return torch.cat((tendons, yaw)), torch.tensor([1.0] * n_tendons + [-1.0] * n_yaw, device=device)


def mirror_autonomous_batch(
    obs: torch.Tensor,
    priv: torch.Tensor,
    est_tgt: torch.Tensor,
    latent: torch.Tensor,
    include_q_err: bool = False,
    *,
    n_wheels: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reflect observations, critic features, estimator targets and actions about y=0."""
    dev = obs.device
    n_actions = latent.shape[-1]
    n_segments, remainder = divmod(n_actions + 1, 3)
    if remainder or n_segments < 2:
        raise ValueError('Autonomous action layout must contain two tendons per segment and one yaw per joint')
    n_plates = 2 * n_segments
    n_wheels = n_plates * 2 if n_wheels is None else n_wheels
    if n_wheels % 2:
        raise ValueError('Wheel reflection requires pairs ordered left/right within each plate')
    act_perm, act_sign = autonomous_action_mirror(n_segments, dev)
    t_perm = torch.arange(4 * n_segments, device=dev) ^ 2
    w_perm = torch.arange(n_wheels, device=dev) ^ 1

    m_obs = obs.clone()
    off = 0
    for _ in range(3 if include_q_err else 2):  # q, dq, optional q_err
        m_obs[..., off:off + n_actions] = obs[..., off + act_perm] * act_sign
        off += n_actions
    # Gyro (wx, wy, wz) -> (-wx, +wy, -wz)
    m_obs[..., off + 0] = -obs[..., off + 0]
    m_obs[..., off + 2] = -obs[..., off + 2]
    # Projected gravity (gx, gy, gz) -> (+gx, -gy, +gz)
    m_obs[..., off + 4] = -obs[..., off + 4]
    off += 6
    m_obs[..., off:off + n_actions] = obs[..., off + act_perm] * act_sign
    off += n_actions
    # Command [vx, wz, stop] -> [+vx, -wz, +stop]
    m_obs[..., off + 1] = -obs[..., off + 1]

    m_lat = latent[..., act_perm] * act_sign

    m_est = est_tgt.clone()
    m_est[..., 1] = -est_tgt[..., 1]   # vy
    m_est[..., 2] = -est_tgt[..., 2]   # wz
    m_est[..., 4] = -est_tgt[..., 4]   # wall_side

    m_priv = priv.clone()
    tension_start = 9 + 2 * n_plates + n_segments
    support_start = tension_start + 4 * n_segments
    slip_start = support_start + n_wheels
    long_vel_start = slip_start + n_plates + 6  # clearance, yaw torque, 4 randomization features
    for base in (0, 3, 6, long_vel_start):
        m_priv[..., base + 1] = -priv[..., base + 1]
        m_priv[..., base + 2] = -priv[..., base + 2]
    m_priv[..., tension_start:support_start] = priv[..., tension_start + t_perm]
    m_priv[..., support_start:slip_start] = priv[..., support_start + w_perm]
    for idx in (long_vel_start + 5, long_vel_start + 11, long_vel_start + 17):
        if idx < priv.shape[-1]:  # Older checkpoints omit the extended randomization features.
            m_priv[..., idx] = -priv[..., idx]
    return m_obs, m_priv, m_est, m_lat


class AutonomousPhaseEnv:
    """Batch-parallel GPU environment for v6 mode-free pure-proprioceptive phase transitions."""

    def __init__(
        self,
        n: int = 1024,
        hardware: HardwareConfig | None = None,
        task: AutonomousTaskConfig | None = None,
        dr: DomainRandConfig | None = None,
        reward_config: AutonomousRewardConfig | None = None,
        device: str = 'cuda',
        plate_solver: str = 'fused_cuda',
        seed: int = 7,
        noise: bool = True,
        forced_regime: int | None = None,
        settle_ticks: int = 120,
        lock_commands: bool = False,
        audit_straight_pairs: bool = False,
        audit_net_yaw_friction: bool = False,
    ):
        self.n = int(n)
        if hardware is None:
            hardware = HardwareConfig.v5_realistic(tendon_pairing='independent_10d', terrain='hard')
        if hardware.tendon_pairing != 'independent_10d':
            raise ValueError('AutonomousPhaseEnv requires independent left/right tendon control')
        self.hw = hardware
        self.task = task or AutonomousTaskConfig()
        if not 0.0 <= self.task.open_mid_turn_fraction < 1.0:
            raise ValueError('open_mid_turn_fraction must be in [0, 1)')
        if self.task.open_mid_turn_fraction and self.task.wz_max_rad_s < 0.115:
            raise ValueError('Mid-turn sampling requires a yaw command range of at least ±0.115 rad/s')
        self.dr = dr or DomainRandConfig()
        self.reward_config = reward_config or AutonomousRewardConfig()
        self.noise = bool(noise)
        self.forced_regime = forced_regime
        self.lock_commands = bool(lock_commands)
        self.audit_straight_pairs = audit_straight_pairs
        self.audit_net_yaw_friction = audit_net_yaw_friction
        self.stage = int(self.task.stage)
        self.include_q_err = bool(self.task.include_q_err)
        self.n_segments = int(self.task.n_segments)
        if self.n_segments < 2:
            raise ValueError('AutonomousPhaseEnv requires at least two segments')
        self.n_plates = 2 * self.n_segments
        self.n_tendons = self.n_plates
        self.n_yaw = self.n_segments - 1
        self.action_size = self.n_tendons + self.n_yaw
        self.imu_plate = 2 * ((self.n_segments - 1) // 2)
        self.straight_reference_pos = None
        if min(self.task.straight_cross_track_weight, self.task.straight_heading_weight) < 0.0:
            raise ValueError('Straight-line reward weights must be nonnegative')

        self.sensor_dt = float(self.task.sensor_dt_s)
        self.policy_dt = float(self.task.policy_dt_s)
        self.physics_dt = float(self.task.physics_dt_s)
        self.elements_per_strip = int(self.task.elements_per_strip)
        self.steps_per_action = round(self.policy_dt / self.sensor_dt)
        self.substeps_per_sensor = round(self.sensor_dt / self.physics_dt)
        self.episode_policy_steps = round(self.task.episode_seconds / self.policy_dt)
        self.command_switch_steps = max(1, round(self.task.command_switch_s / self.policy_dt))
        self.fast_straight_warmup_steps = round(4.0 / self.policy_dt)
        self.fast_straight_end_steps = self.fast_straight_warmup_steps + math.ceil(20.0 / self.policy_dt)
        pair_fraction = self.task.open_straight_pair_fraction
        if not 0. <= pair_fraction <= 1.:
            raise ValueError('open_straight_pair_fraction must be in [0,1]')
        if (pair_fraction or audit_straight_pairs) and not lock_commands and (
                self.episode_policy_steps != 4 * self.command_switch_steps or self.task.command_switch_s != 6.0):
            raise ValueError('Straight pairs require a 24 s episode with 6 s command switches')
        focus = self.task.open_fast_straight_fraction
        if not 0.0 <= focus <= 1.0:
            raise ValueError('open_fast_straight_fraction must be in [0,1]')
        if focus and (self.task.vx_min_mm_s > 100 or self.task.vx_max_mm_s < 135
                      or self.episode_policy_steps < self.fast_straight_end_steps):
            raise ValueError('Fast straight profile needs 100–135 mm/s and at least 24 s per episode')
        self.history_len = int(self.task.history_len)
        self.est_size = 7

        self.yaw_gain = 1.0 - math.exp(-self.sensor_dt / max(self.hw.yaw_filter_tau_s, 1e-4))
        self.yaw_slew = self.hw.yaw_slew_rad_s * self.sensor_dt
        self.servo_gain = 1.0 - math.exp(-self.sensor_dt / max(self.hw.servo_filter_tau_s, 1e-4))
        self.servo_slew = self.hw.servo_slew_rad_s * self.sensor_dt

        is_cuda = torch.device(device).type == 'cuda'
        if not is_cuda:
            solver = 'segment_lu'
        elif plate_solver == 'fused_cuda':
            from serpworm.physics.fused_cuda import is_available as fused_ok
            available = fused_ok()
            if not available and getattr(self.hw, 'mechanical_urdf', None):
                raise RuntimeError('Six-segment fused_cuda requires CUDA and nvcc')
            solver = 'fused_cuda' if available else 'segment_lu'
        else:
            solver = plate_solver

        graph_steps = self.substeps_per_sensor if solver == 'fused_cuda' else 1
        if solver != 'fused_cuda':
            for cand in (8, 5, 4, 2):
                if self.substeps_per_sensor % cand == 0 and cand <= 8:
                    graph_steps = cand
                    break

        # 1. Single-instance neutral settling on open hard floor
        settler = GPUCore(
            self.n_segments, 1, dt=self.physics_dt, device=device, plate_solver=solver,
            hardware=self.hw, elements_per_strip=self.elements_per_strip, tangent_interval=1,
        )
        if is_cuda:
            settler.capture(graph_steps)
        pre_ticks = min(20, max(1, int(settle_ticks) // 6))
        post_ticks = max(1, int(settle_ticks) - pre_ticks)
        for _ in range(pre_ticks):
            settler.advance_steps(self.substeps_per_sensor)
        settler.target.fill_(self.hw.servo_neutral_rad)
        for _ in range(post_ticks):
            settler.advance_steps(self.substeps_per_sensor)
        if bool(settler.failed) or not bool(torch.isfinite(settler.x).all()):
            raise RuntimeError('Neutral settling failed for AutonomousPhaseEnv')
        settled_single = {k: getattr(settler, k).clone() for k in STATE_KEYS}
        del settler

        self.c = GPUCore(
            self.n_segments, self.n, dt=self.physics_dt, device=device, plate_solver=solver,
            hardware=self.hw, elements_per_strip=self.elements_per_strip, tangent_interval=1,
        )
        for k, val in settled_single.items():
            getattr(self.c, k).copy_(val.expand(self.n, *val.shape[1:]))
        if self.c.P != self.n_plates:
            raise ValueError(f'Expected {self.n_plates} plates, got {self.c.P} in the physics model')
        if is_cuda:
            self.c.capture(graph_steps, dynamic_pipe=self.task.curved_pipes or self.task.diverse_v8)
        self.initial = {k: getattr(self.c, k).clone() for k in STATE_KEYS}
        self.steel_self_collision = SteelSelfCollision(self.c) if self.c.mechanical is not None else None

        self.device, self.dtype = self.c.device, self.c.dtype
        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.fast_straight_rng = (torch.Generator(device=self.device).manual_seed(int(seed) + 104729)
                                  if focus and not self.lock_commands else None)
        self.straight_pair_rng = (torch.Generator(device=self.device).manual_seed(int(seed)+132721)
                                  if pair_fraction and not self.lock_commands else None)
        self.straight_pair_active = (torch.zeros(self.n, device=self.device, dtype=torch.bool)
                                     if self.straight_pair_rng is not None else None)
        self.fast_straight_episode = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.fast_straight_speed = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.wheel_active = getattr(self.c, 'wheel_active', None)
        self.wheel_slots = self.c.mounts.shape[1]
        if self.wheel_active is None:
            self.wheel_active = torch.ones((self.n_plates, self.wheel_slots), device=self.device, dtype=torch.bool)
        self.wheel_indices = self.wheel_active.flatten().nonzero(as_tuple=True)[0]
        self.n_wheels = self.wheel_indices.numel()

        # Control & state buffers
        self.servo_neutral = torch.full((self.n, self.n_tendons), self.hw.servo_neutral_rad, device=self.device, dtype=self.dtype)
        self.servo_targets = self.servo_neutral.clone()
        self.yaw_targets = torch.zeros((self.n, self.n_yaw), device=self.device, dtype=self.dtype)
        self.prev_action = torch.zeros((self.n, self.action_size), device=self.device, dtype=self.dtype)
        self.prev_action_delta = torch.zeros_like(self.prev_action)
        self.cmd = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.step_count = torch.zeros(self.n, device=self.device, dtype=torch.long)
        if self.task.straight_cross_track_weight > 0.0 or self.task.straight_heading_weight > 0.0:
            self.straight_reference_pos = torch.zeros((self.n, 2), device=self.device, dtype=self.dtype)
            self.straight_reference_axis = torch.zeros_like(self.straight_reference_pos)
            self.straight_reference_cmd = torch.full_like(self.cmd, float('nan'))

        # Regime & dynamic terrain tracking (ONLY for environment simulation, Critic, & logging)
        self.regime_id = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.terrain_id = torch.zeros(self.n, device=self.device, dtype=torch.long)  # 0=hard, 1=carpet, 2=soft_soil
        self.post_pipe_soil = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.has_entered_pipe = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.has_exited_pipe = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.last_in_pipe = torch.zeros(self.n, device=self.device, dtype=torch.bool)

        # Sensing & kinematics buffers
        self.prev_angles = torch.zeros((self.n, self.action_size), device=self.device, dtype=self.dtype)
        self.dq = torch.zeros_like(self.prev_angles)
        self.delayed_raw = torch.zeros((self.n, self.action_size + 6), device=self.device, dtype=self.dtype)
        self.filtered_vel = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.long_filtered_vel = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.long_mean_yaw = torch.zeros_like(self.yaw_targets)
        self.last_body_vel = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.open_yaw_error = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        if self.reward_config.open_yaw_tracking:
            scales = (self.reward_config.open_yaw_tau_s, self.reward_config.open_yaw_huber_rad_s,
                      self.reward_config.open_yaw_loss_scale_rad_s)
            if any(not math.isfinite(v) or v <= 0 for v in scales):
                raise ValueError('Open yaw tracking requires positive finite time and error scales')
            self.open_yaw_alpha = -math.expm1(-self.policy_dt / self.reward_config.open_yaw_tau_s)
        self.last_clearance = torch.full((self.n,), 0.03, device=self.device, dtype=self.dtype)
        self.wall_ema = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.wall_signed_ema = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_wall_max = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_wall_mean = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_strip_wall_mean = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_min_strip_z = torch.full((self.n,), 0.05, device=self.device, dtype=self.dtype)
        self.prev_pipe_arc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.filtered_v_arc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_v_arc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_slip_scalar = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_guard_reasons: dict[str, torch.Tensor] = {}
        self.last_reward_terms: dict[str, torch.Tensor] = {}
        ground = self.reward_config
        if (not all(math.isfinite(v) for v in (ground.ground_direction_window_s, ground.ground_direction_scale_m_s,
                                              ground.ground_direction_weight))
                or ground.ground_direction_window_s < 0 or ground.ground_direction_scale_m_s <= 0
                or ground.ground_direction_weight < 0 or
                (ground.ground_direction_weight > 0 and not ground.ground_direction_window_s)):
            raise ValueError('Invalid ground direction reward parameters')
        self.ground_direction = (GroundDirectionWindow(
            self.n, self.policy_dt, ground.ground_direction_window_s, ground.ground_direction_axis_tau_s,
            device=self.device, dtype=self.dtype) if ground.ground_direction_window_s else None)
        if (not math.isfinite(ground.net_yaw_window_s) or ground.net_yaw_window_s < 0.
                or not math.isfinite(ground.net_yaw_scale_rad_s) or ground.net_yaw_scale_rad_s <= 0.
                or (ground.net_yaw_window_s and ground.open_yaw_tracking)):
            raise ValueError('Invalid or overlapping net yaw reward configuration')
        self.net_yaw_window = (NetYawWindow(self.n, self.policy_dt, ground.net_yaw_window_s,
                                           device=self.device, dtype=self.dtype)
                               if ground.net_yaw_window_s else None)

        # DR & sensor bias state
        self.dr_params = torch.zeros((self.n, 4), device=self.device, dtype=self.dtype)
        self.dr_scale = 1.0 if self.dr.enabled else 0.0
        self.joint_bias = torch.zeros_like(self.prev_angles)
        self.gyro_bias = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.gravity_rot = torch.eye(3, device=self.device, dtype=self.dtype)[None].repeat(self.n, 1, 1)
        self.servo_gain_env = torch.full((self.n, 1), self.servo_gain, device=self.device, dtype=self.dtype)
        self.yaw_gain_env = torch.full((self.n, 1), self.yaw_gain, device=self.device, dtype=self.dtype)
        self.servo_slew_env = torch.full((self.n, 1), self.servo_slew, device=self.device, dtype=self.dtype)
        self.yaw_slew_env = torch.full((self.n, 1), self.yaw_slew, device=self.device, dtype=self.dtype)
        self.base_wheel_mu = torch.full((self.n,), self.hw.wheel_mu, device=self.device, dtype=self.dtype)
        self.dr_mu_scale = torch.ones((self.n,), device=self.device, dtype=self.dtype)
        self.dr_terr_scale = torch.ones((self.n, 5), device=self.device, dtype=self.dtype)
        self._push_interval_steps = (
            max(1, round(float(getattr(self.dr, 'push_interval_s', 0.0)) / self.policy_dt))
            if float(getattr(self.dr, 'push_interval_s', 0.0)) > 0.0 else 0
        )

        self.frame_size = (4 if self.include_q_err else 3) * self.action_size + 9
        # 33 scalars, 3 per-plate vectors, 1 gap and 4 tension channels per segment, plus wheel support.
        self.privileged_size = 33 + 3 * self.n_plates + 5 * self.n_segments + self.n_wheels
        self._has_clutch_drag = self.hw.wheel_clutch_drag_nm > 0.0
        self.privileged_size += int(self._has_clutch_drag)
        self._nominal_wheel_load_torque = (
            self.c.mechanical.total_mass_kg * 9.81 * self.c.wheel_radius_m / self.n_wheels
            if self.c.mechanical is not None else 0.0243
        )
        self.history = torch.zeros((self.n, self.history_len, self.frame_size), device=self.device, dtype=torch.float32)

        self.angle_scale = torch.tensor(
            [max(self.hw.servo_max_rad, 1e-3)] * self.n_tendons + [max(self.hw.yaw_action_limit_rad, 1e-3)] * self.n_yaw,
            device=self.device, dtype=self.dtype,
        )
        self.noise_scale = torch.tensor(
            [0.002] * self.action_size + [0.01] * 3 + [0.005] * 3, device=self.device, dtype=self.dtype,
        )
        self.frame_flip = torch.tensor([-1.0, -1.0, 1.0], device=self.device, dtype=self.dtype)
        self.no_reset = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        owners = self.wheel_indices // self.wheel_slots
        self.wheel_pair = owners[:, None] != owners[None, :]
        self.wheel_pair_indices = active_pair_indices(self.wheel_pair)
        if self.task.diverse_v8:
            probs = self.task.diverse_v8_probs
        elif self.task.curved_pipes:
            probs = self.task.curved_regime_probs
        else:
            probs = self.task.regime_probs
        self.regime_cdf = torch.tensor(probs, device=self.device, dtype=self.dtype).cumsum(0)
        self.regime_cdf = self.regime_cdf / self.regime_cdf[-1]

        # Prebuild terrain table [5, 6] on device (hard, carpet, soft_soil, gravel, grass)
        self._use_gpipe_mode = bool(self.task.curved_pipes or self.task.diverse_v8)
        terr_src = TERRAIN_PROFILES_V9_NEEDLE if self._has_clutch_drag else TERRAIN_PROFILES
        self._hard_rolling_nom = (
            float(self.hw.wheel_rolling)
            if (self._use_gpipe_mode or self._has_clutch_drag)
            else float(terr_src['hard'][0])
        )
        hard_prof = (
            self._hard_rolling_nom,
            terr_src['hard'][1],
            terr_src['hard'][2],
            terr_src['hard'][3],
            float(self.hw.wheel_mu_lat_ratio) if self._has_clutch_drag else terr_src['hard'][4],
            float(self.hw.wheel_mu) if self._has_clutch_drag else terr_src['hard'][5],
        )
        self._terrain_table = torch.tensor(
            [
                hard_prof,
                terr_src['carpet'],
                terr_src['soft_soil'],
                terr_src['gravel'],
                terr_src['grass'],
            ],
            device=self.device, dtype=self.dtype,
        )

        self.obs, self.critic_obs, self.est_target = self.reset(torch.ones(self.n, device=self.device, dtype=torch.bool))

    def set_stage(self, stage: int, dr_scale: float | None = None) -> None:
        self.stage = int(stage)
        if self.stage >= 3:
            self.dr.enabled = True
            if dr_scale is not None:
                self.dr_scale = float(max(0.0, min(1.0, dr_scale)))
            elif self.dr_scale <= 0.0:
                self.dr_scale = 1.0

    def set_dr_scale(self, scale: float) -> None:
        self.dr_scale = float(max(0.0, min(1.0, scale)))

    def _rand(self, *shape):
        return torch.rand(shape, generator=self.rng, device=self.device, dtype=self.dtype)

    def _randn(self, *shape):
        return torch.randn(shape, generator=self.rng, device=self.device, dtype=self.dtype)

    def _is_pipe_regime(self) -> torch.Tensor:
        if self.task.diverse_v8:
            return (self.regime_id >= 1) & (self.regime_id <= 8)
        if self.task.curved_pipes:
            return (self.regime_id >= 1) & (self.regime_id <= 4)
        return (self.regime_id == 1) | (self.regime_id == 2)

    def _is_soil_regime(self) -> torch.Tensor:
        if self.task.diverse_v8:
            return self.regime_id == 9
        return (self.regime_id == 5) if self.task.curved_pipes else (self.regime_id == 3)

    def _apply_terrain_ids(self, mask: torch.Tensor, terr_ids: torch.Tensor) -> None:
        """Write per-env ARPC terrain tensors in-place (zero CUDA graph recapture)."""
        prof = self._terrain_table[terr_ids]  # [B, 6]
        self.terrain_id.copy_(torch.where(mask, terr_ids, self.terrain_id))
        terr_eff = prof[:, :5] * self.dr_terr_scale
        if self._has_clutch_drag:
            terr_eff[:, 0] = terr_eff[:, 0].clamp(0.012, 0.280)
        elif self._use_gpipe_mode:
            terr_eff[:, 0] = terr_eff[:, 0].clamp(0.020, 0.280)
        terr_eff[:, 2] = torch.where(prof[:, 2] <= 1.0 + 1e-6, prof[:, 2], terr_eff[:, 2].clamp_min(1.05))
        self.c.env_terrain.copy_(torch.where(mask[:, None], terr_eff, self.c.env_terrain))
        self.base_wheel_mu.copy_(torch.where(mask, prof[:, 5], self.base_wheel_mu))
        eff_mu = (self.base_wheel_mu * self.dr_mu_scale).clamp(0.35, 1.25)
        self.c.wheel_mu.copy_(torch.where(mask[:, None, None], eff_mu[:, None, None], self.c.wheel_mu))

    def _sample_regimes_and_geometry(self, mask: torch.Tensor) -> None:
        if self.task.diverse_v8:
            if self.forced_regime is not None:
                reg = torch.full((self.n,), int(self.forced_regime), device=self.device, dtype=torch.long)
            else:
                u = self._rand(self.n)
                reg = torch.zeros(self.n, device=self.device, dtype=torch.long)
                for rid in range(1, len(self.regime_cdf)):
                    reg = torch.where(u >= self.regime_cdf[rid - 1], torch.full_like(reg, rid), reg)
            self.regime_id.copy_(torch.where(mask, reg, self.regime_id))

            # Natural outdoor terrain regime (reg=9): 35% gravel, 35% grass, 20% soft_soil, 10% carpet (ZERO steps!)
            u_nat = self._rand(self.n)
            nat_pick = torch.where(
                u_nat < 0.35, torch.full_like(reg, 3),
                torch.where(u_nat < 0.70, torch.full_like(reg, 4),
                            torch.where(u_nat < 0.90, torch.full_like(reg, 2), torch.ones_like(reg))),
            )
            terr = torch.where(reg == 9, nat_pick, torch.zeros_like(reg))
            self._apply_terrain_ids(mask, terr)
            p_soil = torch.where((reg == 1) | (reg == 6), 0.55, 0.35)
            self.post_pipe_soil.copy_(torch.where(mask, self._rand(self.n) < p_soil, self.post_pipe_soil))

            # Disable legacy straight wall_cfg; populate unified pipe_cfg[B, 12] across all 8 analytical pipe types
            wcfg = torch.zeros((self.n, 5), device=self.device, dtype=self.dtype)
            wcfg[:, 1:4] = torch.tensor([1e6, 1e6, -1e6], device=self.device, dtype=self.dtype)
            self.c.wall_cfg.copy_(torch.where(mask[:, None], wcfg, self.c.wall_cfg))

            head_x = self.c.x[:, self.n_plates - 1, 0]
            y0 = self.c.x[:, :self.n_plates, 1].mean(-1)
            sgn = torch.where(self._rand(self.n) < 0.5, 1.0, -1.0)
            ahead = 0.04 + 0.22 * self._rand(self.n)
            lo_k, hi_k = self.task.pipe_k_wall_range
            kw = lo_k + (hi_k - lo_k) * self._rand(self.n)

            pcfg = torch.zeros((self.n, 12), device=self.device, dtype=self.dtype)
            pcfg[:, 2] = 1e6
            pcfg[:, 3] = 1e6
            pcfg[:, 4] = -1e6
            pcfg[:, 5] = 0.52
            pcfg[:, 7] = sgn
            pcfg[:, 8] = 0.90
            pcfg[:, 9] = 0.118
            pcfg[:, 11] = 0.008

            # Regime 1: Wide-diameter-span long straight cylinder (ID 216-310 mm, length 1.10-2.10 m)
            m1 = reg == 1
            x_en1 = head_x - ahead
            x_ex1 = x_en1 - (1.10 + 1.00 * self._rand(self.n))
            r1 = 0.108 + 0.047 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m1, 1.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m1, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m1, r1, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m1, x_en1, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m1, x_ex1, pcfg[:, 4])
            pcfg[:, 10] = torch.where(m1, kw, pcfg[:, 10])

            # Regime 2: Long 90-deg circular arc (ID 238-285 mm, R=0.46-0.68 m, L_exit=0.90-1.40 m -> 2.0-2.8 m total)
            m2 = reg == 2
            x_en2 = head_x - ahead
            x_b2 = x_en2 - (0.22 + 0.20 * self._rand(self.n))
            R2 = 0.46 + 0.22 * self._rand(self.n)
            r2 = 0.119 + 0.0235 * self._rand(self.n)
            lex2 = 0.90 + 0.50 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m2, 2.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m2, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m2, r2, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m2, x_en2, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m2, x_b2, pcfg[:, 4])
            pcfg[:, 5] = torch.where(m2, R2, pcfg[:, 5])
            pcfg[:, 6] = torch.where(m2, 0.5 * math.pi, pcfg[:, 6])
            pcfg[:, 8] = torch.where(m2, lex2, pcfg[:, 8])
            pcfg[:, 10] = torch.where(m2, kw, pcfg[:, 10])

            # Regime 3: Long S-curve double-arc (ID 238-285 mm, R=0.48-0.68 m, +/-50..75 deg -> 2.4-3.4 m total)
            m3 = reg == 3
            x_en3 = head_x - ahead
            x_b3 = x_en3 - (0.20 + 0.18 * self._rand(self.n))
            R3 = 0.48 + 0.20 * self._rand(self.n)
            ang3 = math.radians(50.0) + math.radians(25.0) * self._rand(self.n)
            r3 = 0.119 + 0.0235 * self._rand(self.n)
            lex3 = 0.85 + 0.50 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m3, 3.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m3, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m3, r3, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m3, x_en3, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m3, x_b3, pcfg[:, 4])
            pcfg[:, 5] = torch.where(m3, R3, pcfg[:, 5])
            pcfg[:, 6] = torch.where(m3, ang3, pcfg[:, 6])
            pcfg[:, 8] = torch.where(m3, lex3, pcfg[:, 8])
            pcfg[:, 10] = torch.where(m3, kw, pcfg[:, 10])

            # Regime 4: Long sharp 90-deg L-duct (W=256-300 mm, H=235-275 mm, r_fil=6-18 mm -> 1.5-2.2 m total)
            m4 = reg == 4
            x_en4 = head_x - ahead
            x_b4 = x_en4 - (0.32 + 0.26 * self._rand(self.n))
            hw4 = 0.128 + 0.022 * self._rand(self.n)
            h4 = 0.235 + 0.040 * self._rand(self.n)
            rf4 = 0.006 + 0.012 * self._rand(self.n)
            lex4 = 0.95 + 0.50 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m4, 4.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m4, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m4, hw4, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m4, x_en4, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m4, x_b4, pcfg[:, 4])
            pcfg[:, 5] = torch.where(m4, 0.0, pcfg[:, 5])
            pcfg[:, 6] = torch.where(m4, 0.5 * math.pi, pcfg[:, 6])
            pcfg[:, 8] = torch.where(m4, lex4, pcfg[:, 8])
            pcfg[:, 9] = torch.where(m4, h4, pcfg[:, 9])
            pcfg[:, 10] = torch.where(m4, kw, pcfg[:, 10])
            pcfg[:, 11] = torch.where(m4, rf4, pcfg[:, 11])

            # Regime 5: 180-deg Hairpin U-Turn pipe (ID 242-285 mm, R=0.48-0.65 m, L_exit=0.90-1.40 m -> 2.8-3.8 m!)
            m5 = reg == 5
            x_en5 = head_x - ahead
            x_b5 = x_en5 - (0.22 + 0.18 * self._rand(self.n))
            R5 = 0.48 + 0.17 * self._rand(self.n)
            r5 = 0.121 + 0.0215 * self._rand(self.n)
            lex5 = 0.90 + 0.50 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m5, 5.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m5, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m5, r5, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m5, x_en5, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m5, x_b5, pcfg[:, 4])
            pcfg[:, 5] = torch.where(m5, R5, pcfg[:, 5])
            pcfg[:, 6] = torch.where(m5, math.pi, pcfg[:, 6])
            pcfg[:, 8] = torch.where(m5, lex5, pcfg[:, 8])
            pcfg[:, 10] = torch.where(m5, kw, pcfg[:, 10])

            # Regime 6: Smooth conical taper / reducer (ID 285-325 mm -> 216-234 mm, 1.6-2.4 m total)
            m6 = reg == 6
            x_en6 = head_x - ahead
            x_b6 = x_en6 - (0.22 + 0.18 * self._rand(self.n))
            L_tap6 = 0.50 + 0.35 * self._rand(self.n)
            r_in6 = 0.1425 + 0.020 * self._rand(self.n)
            r_out6 = 0.108 + 0.009 * self._rand(self.n)
            lex6 = 0.80 + 0.45 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m6, 6.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m6, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m6, r_in6, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m6, x_en6, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m6, x_b6, pcfg[:, 4])
            pcfg[:, 5] = torch.where(m6, L_tap6, pcfg[:, 5])
            pcfg[:, 6] = torch.where(m6, 0.0, pcfg[:, 6])
            pcfg[:, 8] = torch.where(m6, lex6, pcfg[:, 8])
            pcfg[:, 10] = torch.where(m6, kw, pcfg[:, 10])
            pcfg[:, 11] = torch.where(m6, r_out6, pcfg[:, 11])

            # Regime 7: Z-shaped double 90-deg sharp square chicane (W=258-296 mm, L_mid=0.58-0.82 m -> 2.1-2.8 m!)
            m7 = reg == 7
            x_en7 = head_x - ahead
            x_b7 = x_en7 - (0.30 + 0.20 * self._rand(self.n))
            L_mid7 = 0.58 + 0.24 * self._rand(self.n)
            hw7 = 0.129 + 0.019 * self._rand(self.n)
            h7 = 0.240 + 0.035 * self._rand(self.n)
            rf7 = 0.006 + 0.010 * self._rand(self.n)
            lex7 = 0.85 + 0.40 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m7, 7.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m7, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m7, hw7, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m7, x_en7, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m7, x_b7, pcfg[:, 4])
            pcfg[:, 5] = torch.where(m7, L_mid7, pcfg[:, 5])
            pcfg[:, 6] = torch.where(m7, 0.5 * math.pi, pcfg[:, 6])
            pcfg[:, 8] = torch.where(m7, lex7, pcfg[:, 8])
            pcfg[:, 9] = torch.where(m7, h7, pcfg[:, 9])
            pcfg[:, 10] = torch.where(m7, kw, pcfg[:, 10])
            pcfg[:, 11] = torch.where(m7, rf7, pcfg[:, 11])

            # Regime 8: Long triple-wave serpentine pipe (+phi -> -2*phi -> +phi, 3.2-4.0 m total!)
            m8 = reg == 8
            x_en8 = head_x - ahead
            x_b8 = x_en8 - (0.20 + 0.16 * self._rand(self.n))
            R8 = 0.50 + 0.16 * self._rand(self.n)
            ang8 = math.radians(50.0) + math.radians(12.0) * self._rand(self.n)
            r8 = 0.121 + 0.0215 * self._rand(self.n)
            lex8 = 0.80 + 0.45 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m8, 8.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m8, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m8, r8, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m8, x_en8, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m8, x_b8, pcfg[:, 4])
            pcfg[:, 5] = torch.where(m8, R8, pcfg[:, 5])
            pcfg[:, 6] = torch.where(m8, ang8, pcfg[:, 6])
            pcfg[:, 8] = torch.where(m8, lex8, pcfg[:, 8])
            pcfg[:, 10] = torch.where(m8, kw, pcfg[:, 10])

            self.c.pipe_cfg.copy_(torch.where(mask[:, None], pcfg, self.c.pipe_cfg))
            self.has_entered_pipe.copy_(torch.where(mask, torch.zeros_like(mask), self.has_entered_pipe))
            self.has_exited_pipe.copy_(torch.where(mask, torch.zeros_like(mask), self.has_exited_pipe))
            return

        if self.task.curved_pipes:
            if self.forced_regime is not None:
                reg = torch.full((self.n,), int(self.forced_regime), device=self.device, dtype=torch.long)
            else:
                u = self._rand(self.n)
                reg = torch.zeros(self.n, device=self.device, dtype=torch.long)
                for rid in range(1, len(self.regime_cdf)):
                    reg = torch.where(u >= self.regime_cdf[rid - 1], torch.full_like(reg, rid), reg)
            self.regime_id.copy_(torch.where(mask, reg, self.regime_id))

            soil_pick = torch.where(self._rand(self.n) < 0.40, torch.ones_like(reg), torch.full_like(reg, 2))
            terr = torch.where(reg == 5, soil_pick, torch.zeros_like(reg))
            self._apply_terrain_ids(mask, terr)
            p_soil = torch.where(reg == 1, 0.50, 0.35)
            self.post_pipe_soil.copy_(torch.where(mask, self._rand(self.n) < p_soil, self.post_pipe_soil))

            # Disable legacy straight wall_cfg; populate unified pipe_cfg[B, 12]
            wcfg = torch.zeros((self.n, 5), device=self.device, dtype=self.dtype)
            wcfg[:, 1] = 1e6
            wcfg[:, 2] = 1e6
            wcfg[:, 3] = -1e6
            self.c.wall_cfg.copy_(torch.where(mask[:, None], wcfg, self.c.wall_cfg))

            head_x = self.c.x[:, self.n_plates - 1, 0]
            y0 = self.c.x[:, :self.n_plates, 1].mean(-1)
            sgn = torch.where(self._rand(self.n) < 0.5, 1.0, -1.0)
            ahead = 0.04 + 0.22 * self._rand(self.n)
            lo_k, hi_k = self.task.pipe_k_wall_range
            kw = lo_k + (hi_k - lo_k) * self._rand(self.n)

            pcfg = torch.zeros((self.n, 12), device=self.device, dtype=self.dtype)
            pcfg[:, 2] = 1e6
            pcfg[:, 3] = 1e6
            pcfg[:, 4] = -1e6
            pcfg[:, 5] = 0.50
            pcfg[:, 7] = sgn
            pcfg[:, 8] = 0.75
            pcfg[:, 9] = 0.118
            pcfg[:, 11] = 0.008

            # Regime 1: straight transparent cylinder (ID 232-248 mm)
            m1 = reg == 1
            x_en1 = head_x - ahead
            x_ex1 = x_en1 - (0.75 + 0.35 * self._rand(self.n))
            r1 = 0.116 + 0.008 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m1, 1.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m1, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m1, r1, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m1, x_en1, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m1, x_ex1, pcfg[:, 4])
            pcfg[:, 10] = torch.where(m1, kw, pcfg[:, 10])

            # Regime 2: 90-deg smooth circular arc pipe (ID 244-256 mm, R=0.48-0.56 m)
            m2 = reg == 2
            x_en2 = head_x - ahead
            x_b2 = x_en2 - (0.18 + 0.14 * self._rand(self.n))
            R2 = 0.48 + 0.08 * self._rand(self.n)
            r2 = 0.122 + 0.006 * self._rand(self.n)
            lex2 = 0.60 + 0.20 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m2, 2.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m2, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m2, r2, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m2, x_en2, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m2, x_b2, pcfg[:, 4])
            pcfg[:, 5] = torch.where(m2, R2, pcfg[:, 5])
            pcfg[:, 6] = torch.where(m2, 0.5 * math.pi, pcfg[:, 6])
            pcfg[:, 8] = torch.where(m2, lex2, pcfg[:, 8])
            pcfg[:, 10] = torch.where(m2, kw, pcfg[:, 10])

            # Regime 3: S-curve double-arc pipe (ID 244-256 mm, R=0.50-0.58 m, +/-55..65 deg)
            m3 = reg == 3
            x_en3 = head_x - ahead
            x_b3 = x_en3 - (0.16 + 0.14 * self._rand(self.n))
            R3 = 0.50 + 0.08 * self._rand(self.n)
            ang3 = math.radians(55.0) + math.radians(10.0) * self._rand(self.n)
            r3 = 0.122 + 0.006 * self._rand(self.n)
            lex3 = 0.55 + 0.20 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m3, 3.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m3, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m3, r3, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m3, x_en3, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m3, x_b3, pcfg[:, 4])
            pcfg[:, 5] = torch.where(m3, R3, pcfg[:, 5])
            pcfg[:, 6] = torch.where(m3, ang3, pcfg[:, 6])
            pcfg[:, 8] = torch.where(m3, lex3, pcfg[:, 8])
            pcfg[:, 10] = torch.where(m3, kw, pcfg[:, 10])

            # Regime 4: Sharp 90-deg right-angle transparent square L-duct (W=256-268 mm, H=245 mm, r_fillet=8 mm)
            m4 = reg == 4
            x_en4 = head_x - ahead
            x_b4 = x_en4 - (0.28 + 0.14 * self._rand(self.n))
            hw4 = 0.128 + 0.006 * self._rand(self.n)
            lex4 = 0.65 + 0.20 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m4, 4.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m4, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m4, hw4, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m4, x_en4, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m4, x_b4, pcfg[:, 4])
            pcfg[:, 5] = torch.where(m4, 0.0, pcfg[:, 5])
            pcfg[:, 6] = torch.where(m4, 0.5 * math.pi, pcfg[:, 6])
            pcfg[:, 8] = torch.where(m4, lex4, pcfg[:, 8])
            pcfg[:, 9] = torch.where(m4, 0.245, pcfg[:, 9])
            pcfg[:, 10] = torch.where(m4, kw, pcfg[:, 10])
            pcfg[:, 11] = torch.where(m4, 0.008, pcfg[:, 11])

            self.c.pipe_cfg.copy_(torch.where(mask[:, None], pcfg, self.c.pipe_cfg))
            self.has_entered_pipe.copy_(torch.where(mask, torch.zeros_like(mask), self.has_entered_pipe))
            self.has_exited_pipe.copy_(torch.where(mask, torch.zeros_like(mask), self.has_exited_pipe))
            return

        if self.forced_regime is not None:
            reg = torch.full((self.n,), int(self.forced_regime), device=self.device, dtype=torch.long)
        else:
            u = self._rand(self.n)
            reg = torch.zeros(self.n, device=self.device, dtype=torch.long)
            reg = torch.where(u >= self.regime_cdf[0], torch.ones_like(reg), reg)
            reg = torch.where(u >= self.regime_cdf[1], torch.full_like(reg, 2), reg)
            reg = torch.where(u >= self.regime_cdf[2], torch.full_like(reg, 3), reg)
        self.regime_id.copy_(torch.where(mask, reg, self.regime_id))

        # Initial terrain per regime: 0,1,2 start on hard; 3 starts on carpet (40%) or soft_soil (60%)
        soil_pick = torch.where(self._rand(self.n) < 0.40, torch.ones_like(reg), torch.full_like(reg, 2))
        terr = torch.where(reg == 3, soil_pick, torch.zeros_like(reg))
        self._apply_terrain_ids(mask, terr)
        self.post_pipe_soil.copy_(torch.where(mask, self._rand(self.n) < 0.50, self.post_pipe_soil))

        # Pipe wall geometry: [y_center, y_allow, x_entry, x_exit, k_wall]
        head_x = self.c.x[:, self.n_plates - 1, 0]
        lo_y, hi_y = self.task.pipe_y_allow_range_m
        y_allow = lo_y + (hi_y - lo_y) * self._rand(self.n)
        lo_a, hi_a = self.task.pipe_entry_ahead_range_m
        ahead = lo_a + (hi_a - lo_a) * self._rand(self.n)
        lo_l, hi_l = self.task.pipe_length_range_m
        plen = lo_l + (hi_l - lo_l) * self._rand(self.n)
        lo_d, hi_d = self.task.pipe_direct_exit_range_m
        dlen = lo_d + (hi_d - lo_d) * self._rand(self.n)
        lo_k, hi_k = self.task.pipe_k_wall_range
        kw = lo_k + (hi_k - lo_k) * self._rand(self.n)

        wcfg = torch.zeros((self.n, 5), device=self.device, dtype=self.dtype)
        wcfg[:, 1] = 1e6
        wcfg[:, 2] = 1e6
        wcfg[:, 3] = -1e6
        wcfg[:, 4] = 0.0

        # Regime 1: approach -> pipe entry -> pipe exit
        is_r1 = reg == 1
        wcfg[:, 0] = torch.where(is_r1, self.c.x[:, :self.n_plates, 1].mean(-1), wcfg[:, 0])
        wcfg[:, 1] = torch.where(is_r1, y_allow, wcfg[:, 1])
        wcfg[:, 2] = torch.where(is_r1, head_x - ahead, wcfg[:, 2])
        wcfg[:, 3] = torch.where(is_r1, head_x - ahead - plen, wcfg[:, 3])
        wcfg[:, 4] = torch.where(is_r1, kw, wcfg[:, 4])

        # Regime 2: starts directly inside narrow pipe -> finite exit
        is_r2 = reg == 2
        wcfg[:, 0] = torch.where(is_r2, self.c.x[:, :self.n_plates, 1].mean(-1), wcfg[:, 0])
        wcfg[:, 1] = torch.where(is_r2, y_allow, wcfg[:, 1])
        wcfg[:, 2] = torch.where(is_r2, torch.full_like(head_x, 10.0), wcfg[:, 2])
        wcfg[:, 3] = torch.where(is_r2, head_x - dlen, wcfg[:, 3])
        wcfg[:, 4] = torch.where(is_r2, kw, wcfg[:, 4])

        self.c.wall_cfg.copy_(torch.where(mask[:, None], wcfg, self.c.wall_cfg))
        self.has_entered_pipe.copy_(torch.where(mask, is_r2, self.has_entered_pipe))
        self.has_exited_pipe.copy_(torch.where(mask, torch.zeros_like(mask), self.has_exited_pipe))

    def _sample_commands(self, in_or_before_pipe: torch.Tensor) -> torch.Tensor:
        vx_lo = self.task.vx_min_mm_s * 1e-3
        vx_hi = self.task.vx_max_mm_s * 1e-3
        vx = vx_lo + (vx_hi - vx_lo) * self._rand(self.n)
        if self._has_clutch_drag:
            # Physically attainable pipe speed envelope under needle-clutch drag (e.g. 55..108 mm/s at vx_hi=135)
            pipe_lo = min(0.055, 0.50 * vx_hi)
            pipe_hi = max(pipe_lo + 1e-3, 0.80 * vx_hi)
            vx_pipe = pipe_lo + (pipe_hi - pipe_lo) * self._rand(self.n)
        else:
            # Legacy v5-v8: brisk pipe episodes (70..vx_hi) that reward post-exit speed recovery
            pipe_lo = min(0.070, vx_hi)
            vx_pipe = pipe_lo + (vx_hi - pipe_lo) * self._rand(self.n)
        vx = torch.where(in_or_before_pipe, vx_pipe, vx)

        is_stop = (self._rand(self.n) < self.task.stop_fraction) & (~in_or_before_pipe)
        vx = torch.where(is_stop, torch.zeros_like(vx), vx)

        wz = torch.zeros_like(vx)
        if self.stage >= 2:
            signed_draw = 2.0 * self._rand(self.n) - 1.0
            raw_wz = signed_draw * self.task.wz_max_rad_s
            focus = self.task.open_mid_turn_fraction
            if focus:
                # Remap the magnitude quantile without consuming extra random draws or changing the sign.
                quantile = signed_draw.abs()
                focused_wz = 0.085 + 0.030 * (quantile / focus)
                uniform_wz = self.task.wz_max_rad_s * (quantile - focus) / (1.0 - focus)
                hard_wz = signed_draw.sign() * torch.where(quantile < focus, focused_wz, uniform_wz)
                raw_wz = torch.where(self.regime_id == 0, hard_wz, raw_wz)
            straight = self._rand(self.n) < self.task.straight_fraction
            can_steer = (~is_stop) & (~straight) & (~in_or_before_pipe)
            wz = torch.where(can_steer, raw_wz, wz)

        return torch.stack((vx, wz, is_stop.to(self.dtype)), dim=-1)

    def _assign_fast_straight(self, reset: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        if self.fast_straight_rng is None or self.stage < 2:
            return command
        select, speed = torch.rand((2,self.n), generator=self.fast_straight_rng, device=self.device, dtype=self.dtype)
        focused = (reset & (self.regime_id == 0) & (self.terrain_id == 0) & (command[:, 1] == 0)
                   & (command[:, 2] == 0) & (select < self.task.open_fast_straight_fraction))
        self.fast_straight_episode.copy_(torch.where(reset, focused, self.fast_straight_episode))
        self.fast_straight_speed.copy_(torch.where(focused, (120.0 + 15.0 * speed)*1e-3, self.fast_straight_speed))
        command[:, 0] = torch.where(focused, 0.100, command[:, 0])
        return command

    def _apply_domain_rand(self, mask: torch.Tensor) -> None:
        scale = float(self.dr_scale) if self.dr.enabled else 0.0
        eye3 = torch.eye(3, device=self.device, dtype=self.dtype)[None]
        nom_dyn = torch.tensor(
            [
                self.hw.ratchet_backlash_rad,
                self.hw.wheel_static_mu_ratio,
                self.hw.wheel_patch_radius_m,
                self.hw.tendon_capstan_mu_theta,
                self.hw.tendon_slack_m,
                self.hw.yaw_static_friction_nm,
                self.hw.servo_deadband_rad,
                self.hw.wheel_clutch_drag_nm,
            ],
            device=self.device, dtype=self.dtype,
        )[None]
        if (not self.dr.enabled) or scale <= 1e-6:
            self.dr_mu_scale.copy_(torch.where(mask, 1.0, self.dr_mu_scale))
            self.dr_terr_scale.copy_(torch.where(mask[:, None], 1.0, self.dr_terr_scale))
            self.c.env_dynamics.copy_(torch.where(mask[:, None], nom_dyn, self.c.env_dynamics))
            self.c.rayleigh_beta_env.copy_(torch.where(mask, self.hw.rayleigh_beta, self.c.rayleigh_beta_env))
            self.c.ground_geom.copy_(torch.where(mask[:, None], 0.0, self.c.ground_geom))
            self.c.mass_scale.copy_(torch.where(mask, 1.0, self.c.mass_scale))
            self.c.plate_masses.copy_(torch.where(mask[:, None], self.c.plate_masses_base[None, :], self.c.plate_masses))
            self.c.yaw_kp.copy_(torch.where(mask, self.hw.yaw_kp_nm_rad, self.c.yaw_kp))
            self.c.yaw_kd.copy_(torch.where(mask, self.hw.yaw_kd_nms_rad, self.c.yaw_kd))
            self.c.yaw_torque_limit.copy_(torch.where(mask, self.hw.yaw_torque_limit_nm, self.c.yaw_torque_limit))
            self.c.servo_torque_limit.copy_(torch.where(mask, self.hw.servo_torque_limit_nm, self.c.servo_torque_limit))
            self.c.yaw_speed_limit.copy_(torch.where(mask, self.hw.yaw_speed_limit_rad_s, self.c.yaw_speed_limit))
            self.c.servo_speed_limit.copy_(torch.where(mask, self.hw.servo_speed_limit_rad_s, self.c.servo_speed_limit))
            self.servo_gain_env.copy_(torch.where(mask[:, None], self.servo_gain, self.servo_gain_env))
            self.yaw_gain_env.copy_(torch.where(mask[:, None], self.yaw_gain, self.yaw_gain_env))
            self.servo_slew_env.copy_(torch.where(mask[:, None], self.servo_slew, self.servo_slew_env))
            self.yaw_slew_env.copy_(torch.where(mask[:, None], self.yaw_slew, self.yaw_slew_env))
            self.joint_bias.copy_(torch.where(mask[:, None], 0.0, self.joint_bias))
            self.gyro_bias.copy_(torch.where(mask[:, None], 0.0, self.gyro_bias))
            self.gravity_rot.copy_(torch.where(mask[:, None, None], eye3, self.gravity_rot))
            self.dr_params.copy_(torch.where(mask[:, None], 0.0, self.dr_params))
            return

        def _interp(lo: float, hi: float, nom: float) -> tuple[float, float]:
            return nom + scale * (lo - nom), nom + scale * (hi - nom)

        def _sample(lo: float, hi: float) -> torch.Tensor:
            return lo + (hi - lo) * self._rand(self.n)

        def _dr_range(name: str, v9_default: tuple[float, float], fallback: tuple[float, float]) -> tuple[float, float]:
            val = getattr(self.dr, name, fallback)
            if self._has_clutch_drag and val == getattr(_LEGACY_DR_DEFAULTS, name):
                return v9_default
            return val

        if self._has_clutch_drag:
            mu_lo, mu_hi = _dr_range('wheel_mu_range', (0.45, 0.95), (0.45, 0.95))
            r_lo_abs, r_hi_abs = _dr_range('wheel_rolling_range', (0.015, 0.050), (0.015, 0.050))
            lat_lo_abs, lat_hi_abs = _dr_range('wheel_mu_lat_ratio_range', (0.90, 1.15), (0.90, 1.15))
            hard_mu_nom = max(float(self._terrain_table[0, 5]), 1e-6)
            hard_roll_nom = max(float(self._terrain_table[0, 0]), 1e-6)
            hard_lat_nom = max(float(self._terrain_table[0, 4]), 1e-6)
            mus = _sample(*_interp(mu_lo / hard_mu_nom, mu_hi / hard_mu_nom, 1.0))
            roll_lo, roll_hi = r_lo_abs / hard_roll_nom, r_hi_abs / hard_roll_nom
            lat_lo, lat_hi = lat_lo_abs / hard_lat_nom, lat_hi_abs / hard_lat_nom
        else:
            mus = _sample(*_interp(0.70, 1.25, 1.0))
            roll_lo, roll_hi = (0.42, 1.65) if self._use_gpipe_mode else (0.75, 1.35)
            lat_lo, lat_hi = 0.85, 1.20
        terr_s = torch.stack(
            (
                _sample(*_interp(roll_lo, roll_hi, 1.0)),
                _sample(*_interp(0.65, 1.45, 1.0)),
                _sample(*_interp(0.75, 1.30, 1.0)),
                _sample(*_interp(0.60, 1.40, 1.0)),
                _sample(*_interp(lat_lo, lat_hi, 1.0)),
            ),
            dim=-1,
        )

        bl_lo, bl_hi = _dr_range('ratchet_backlash_deg_range', (0.5, 3.0), (4.0, 18.0))
        backlash = _sample(*_interp(math.radians(bl_lo), math.radians(bl_hi), self.hw.ratchet_backlash_rad)).clamp_min(0.0)
        smr_lo, smr_hi = _dr_range('wheel_static_mu_ratio_range', (1.00, 1.30), (1.00, 1.35))
        static_mu_r = _sample(*_interp(smr_lo, smr_hi, self.hw.wheel_static_mu_ratio)).clamp_min(1.0)
        if self.hw.wheel_patch_radius_m > 0.0:
            pr_lo, pr_hi = _dr_range('wheel_patch_radius_range', (0.0025, 0.0065), (0.004, 0.013))
            patch_r = _sample(*_interp(pr_lo, pr_hi, self.hw.wheel_patch_radius_m)).clamp_min(0.0)
        else:
            patch_r = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        cap_mt = _sample(*_interp(*getattr(self.dr, 'capstan_mu_theta_range', (0.04, 0.36)), self.hw.tendon_capstan_mu_theta)).clamp(0.0, 0.6)
        slack_jit = float(getattr(self.dr, 'tendon_slack_jitter_m', 0.0)) * scale
        slack_new = (self.hw.tendon_slack_m + (2.0 * self._rand(self.n) - 1.0) * slack_jit).clamp_min(0.0)
        yaw_sf = _sample(*_interp(*getattr(self.dr, 'yaw_static_friction_range', (0.0, 0.18)), self.hw.yaw_static_friction_nm)).clamp_min(0.0)
        db_lo, db_hi = getattr(self.dr, 'servo_deadband_deg_range', (0.0, 1.8))
        sv_db = _sample(*_interp(math.radians(db_lo), math.radians(db_hi), self.hw.servo_deadband_rad)).clamp_min(0.0)
        if self._has_clutch_drag:
            cd_lo, cd_hi = getattr(self.dr, 'clutch_drag_nm_range', (0.0006, 0.0040))
            clutch_drag = _sample(*_interp(cd_lo, cd_hi, self.hw.wheel_clutch_drag_nm)).clamp_min(0.0)
        else:
            clutch_drag = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        dyn_new = torch.stack((backlash, static_mu_r, patch_r, cap_mt, slack_new, yaw_sf, sv_db, clutch_drag), dim=-1)

        ms = _sample(*_interp(*self.dr.mass_scale_range, 1.0))
        pm_jit = float(getattr(self.dr, 'plate_mass_jitter', 0.0)) * scale
        if pm_jit > 0.0:
            pm_mult = 1.0 + (2.0 * self._rand(self.n, self.c.P) - 1.0) * pm_jit
            pm_new = (self.c.plate_masses_base[None, :] * pm_mult).clamp_min(0.08)
        else:
            pm_new = self.c.plate_masses_base[None, :].expand(self.n, -1)
        rb_lo, rb_hi = getattr(self.dr, 'rayleigh_beta_range', (0.0002, 0.0018))
        rb_new = _sample(*_interp(rb_lo, rb_hi, self.hw.rayleigh_beta)).clamp(1e-5, 0.005)

        slope_max = math.tan(math.radians(float(getattr(self.dr, 'ground_slope_deg_max', 0.0)) * scale))
        wave_max = float(getattr(self.dr, 'ground_wave_amp_max_m', 0.0)) * scale
        wk_lo, wk_hi = getattr(self.dr, 'ground_wave_k_range', (6.0, 14.0))
        gg_new = torch.stack(
            (
                (2.0 * self._rand(self.n) - 1.0) * slope_max,
                (2.0 * self._rand(self.n) - 1.0) * slope_max,
                self._rand(self.n) * wave_max,
                _sample(wk_lo, wk_hi),
                _sample(wk_lo, wk_hi),
            ),
            dim=-1,
        )

        kps = _sample(*_interp(*self.dr.yaw_kp_scale_range, 1.0))
        kds = _sample(*_interp(*getattr(self.dr, 'yaw_kd_scale_range', (0.70, 1.30)), 1.0))
        ts = _sample(*_interp(*self.dr.torque_scale_range, 1.0))
        ss = _sample(*_interp(*self.dr.speed_scale_range, 1.0))
        tau_s = _sample(*_interp(*getattr(self.dr, 'filter_tau_scale_range', (0.70, 1.45)), 1.0)).clamp_min(0.25)
        sg_new = (1.0 - torch.exp(-self.sensor_dt / (max(self.hw.servo_filter_tau_s, 1e-4) * tau_s)))[:, None]
        yg_new = (1.0 - torch.exp(-self.sensor_dt / (max(self.hw.yaw_filter_tau_s, 1e-4) * tau_s)))[:, None]

        self.dr_mu_scale.copy_(torch.where(mask, mus, self.dr_mu_scale))
        self.dr_terr_scale.copy_(torch.where(mask[:, None], terr_s, self.dr_terr_scale))
        self.c.env_dynamics.copy_(torch.where(mask[:, None], dyn_new, self.c.env_dynamics))
        self.c.rayleigh_beta_env.copy_(torch.where(mask, rb_new, self.c.rayleigh_beta_env))
        self.c.ground_geom.copy_(torch.where(mask[:, None], gg_new, self.c.ground_geom))
        self.c.mass_scale.copy_(torch.where(mask, ms, self.c.mass_scale))
        self.c.plate_masses.copy_(torch.where(mask[:, None], pm_new, self.c.plate_masses))
        self.c.yaw_kp.copy_(torch.where(mask, self.hw.yaw_kp_nm_rad * kps, self.c.yaw_kp))
        self.c.yaw_kd.copy_(torch.where(mask, self.hw.yaw_kd_nms_rad * kds, self.c.yaw_kd))
        self.c.yaw_torque_limit.copy_(torch.where(mask, self.hw.yaw_torque_limit_nm * ts, self.c.yaw_torque_limit))
        self.c.servo_torque_limit.copy_(torch.where(mask, self.hw.servo_torque_limit_nm * ts, self.c.servo_torque_limit))
        if self.hw.yaw_speed_limit_rad_s > 0:
            self.c.yaw_speed_limit.copy_(torch.where(mask, self.hw.yaw_speed_limit_rad_s * ss, self.c.yaw_speed_limit))
        self.c.servo_speed_limit.copy_(torch.where(mask, self.hw.servo_speed_limit_rad_s * ss, self.c.servo_speed_limit))
        self.servo_gain_env.copy_(torch.where(mask[:, None], sg_new, self.servo_gain_env))
        self.yaw_gain_env.copy_(torch.where(mask[:, None], yg_new, self.yaw_gain_env))
        ss_col = ss[:, None]
        self.servo_slew_env.copy_(torch.where(mask[:, None], self.servo_slew * ss_col, self.servo_slew_env))
        self.yaw_slew_env.copy_(torch.where(mask[:, None], self.yaw_slew * ss_col, self.yaw_slew_env))

        jb_rad = scale * math.radians(float(getattr(self.dr, 'joint_bias_deg', 0.0)))
        gb_rad_s = scale * float(getattr(self.dr, 'gyro_bias_rad_s', 0.0))
        gt_rad = scale * math.radians(float(getattr(self.dr, 'gravity_tilt_bias_deg', 0.0)))
        if jb_rad > 0.0:
            jb = (2.0 * self._rand(self.n, self.action_size) - 1.0) * jb_rad
            self.joint_bias.copy_(torch.where(mask[:, None], jb, self.joint_bias))
        else:
            self.joint_bias.copy_(torch.where(mask[:, None], 0.0, self.joint_bias))
        if gb_rad_s > 0.0:
            gb = (2.0 * self._rand(self.n, 3) - 1.0) * gb_rad_s
            self.gyro_bias.copy_(torch.where(mask[:, None], gb, self.gyro_bias))
        else:
            self.gyro_bias.copy_(torch.where(mask[:, None], 0.0, self.gyro_bias))
        if gt_rad > 0.0:
            rx = (2.0 * self._rand(self.n) - 1.0) * gt_rad
            ry = (2.0 * self._rand(self.n) - 1.0) * gt_rad
            cx, sx = torch.cos(rx), torch.sin(rx)
            cy, sy = torch.cos(ry), torch.sin(ry)
            R_tilt = torch.zeros((self.n, 3, 3), device=self.device, dtype=self.dtype)
            R_tilt[:, 0, 0] = cy; R_tilt[:, 0, 1] = sx * sy; R_tilt[:, 0, 2] = cx * sy
            R_tilt[:, 1, 1] = cx; R_tilt[:, 1, 2] = -sx
            R_tilt[:, 2, 0] = -sy; R_tilt[:, 2, 1] = sx * cy; R_tilt[:, 2, 2] = cx * cy
            self.gravity_rot.copy_(torch.where(mask[:, None, None], R_tilt, self.gravity_rot))
        else:
            self.gravity_rot.copy_(torch.where(mask[:, None, None], eye3, self.gravity_rot))

        dr_vec = torch.stack(((mus - 1.0) / 0.25, (ms - 1.0) / 0.1, (ts - 1.0) / 0.15, (kps - 1.0) / 0.15), -1)
        self.dr_params.copy_(torch.where(mask[:, None], dr_vec, self.dr_params))

    def _apply_velocity_push(self) -> None:
        if (not self.dr.enabled) or self.dr_scale <= 1e-6 or self._push_interval_steps <= 0:
            return
        push_p = float(getattr(self.dr, 'push_prob', 0.0)) * float(self.dr_scale)
        xy_max = float(getattr(self.dr, 'push_xy_vel_max', 0.0)) * float(self.dr_scale)
        wz_max = float(getattr(self.dr, 'push_yaw_vel_max', 0.0)) * float(self.dr_scale)
        if push_p <= 0.0 or (xy_max <= 0.0 and wz_max <= 0.0):
            return
        due = (self.step_count > 0) & (self.step_count.remainder(self._push_interval_steps) == 0)
        if not bool(due.any()):
            return
        fire = due & (self._rand(self.n) < push_p)
        if not bool(fire.any()):
            return
        dvx = (2.0 * self._rand(self.n) - 1.0) * xy_max
        dvy = (2.0 * self._rand(self.n) - 1.0) * xy_max
        dwz = (2.0 * self._rand(self.n) - 1.0) * wz_max
        com = self.c.x[:, :self.n_plates, :2].mean(dim=1, keepdim=True)
        rx = self.c.x[:, :, 0] - com[:, :, 0]
        ry = self.c.x[:, :, 1] - com[:, :, 1]
        fm = fire[:, None].to(self.dtype)
        self.c.v[:, :, 0].add_(fm * (dvx[:, None] - dwz[:, None] * ry))
        self.c.v[:, :, 1].add_(fm * (dvy[:, None] + dwz[:, None] * rx))
        self.c.v[:, :, 5].add_(fm * dwz[:, None])

    def _geometry(self):
        x, v = self.c.x[:, :self.n_plates], self.c.v[:, :self.n_plates]
        R = matrix(x[..., 3:])
        rel = R[:, 1:-1:2].transpose(-1, -2) @ R[:, 2::2]
        q = torch.atan2(rel[..., 1, 0], rel[..., 0, 0])
        return x, v, R, q

    def _read_sensors(self, reset_mask: torch.Tensor):
        x, v, R, q = self._geometry()
        angles = torch.cat((self.c.servo, q), -1) + self.joint_bias
        gyro = torch.einsum('bij,bj->bi', R[:, self.imu_plate].transpose(-1, -2), v[:, self.imu_plate, 3:]) * self.frame_flip + self.gyro_bias
        proj_g = torch.einsum('bij,bj->bi', self.gravity_rot, -R[:, self.imu_plate, 2, :] * self.frame_flip)
        raw = torch.cat((angles, gyro, proj_g), -1)
        if self.noise:
            raw = raw + self._randn(*raw.shape) * (self.noise_scale * self.dr.obs_noise_scale)
        packet = torch.where(reset_mask[:, None], raw, self.delayed_raw)
        self.delayed_raw.copy_(raw)
        prev = torch.where(reset_mask[:, None], raw[:, :self.action_size], self.prev_angles)
        old_dq = torch.where(reset_mask[:, None], 0.0, self.dq)
        self.dq.copy_(old_dq + 0.35 * ((packet[:, :self.action_size] - prev) / self.sensor_dt - old_dq))
        self.prev_angles.copy_(packet[:, :self.action_size])
        return x, v, R, q, packet

    def _build_frame(self, packet: torch.Tensor) -> torch.Tensor:
        vx_scale = max(0.05, self.task.vx_max_mm_s * 1e-3)
        wz_scale = max(0.10, self.task.wz_max_rad_s)
        cmd_norm = torch.stack((self.cmd[:, 0] / vx_scale, self.cmd[:, 1] / wz_scale, self.cmd[:, 2]), -1)
        angles = packet[:, :self.action_size]
        ang_norm = angles / self.angle_scale
        dq_norm = (self.dq / 3.0).clamp(-3.0, 3.0)
        parts = [ang_norm, dq_norm]
        if self.include_q_err:
            tgt_all = torch.cat((self.servo_targets, self.yaw_targets), -1)
            q_err = ((tgt_all - angles) / self.angle_scale).clamp(-2.0, 2.0)
            parts.append(q_err)
        parts.extend((packet[:, self.action_size:], self.prev_action, cmd_norm))
        return torch.cat(parts, -1).float()

    def _pipe_membership(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pipe membership and signed lateral offset for each plate."""
        w = self.c.wall_cfg
        px = x[:, :, 0]
        active_w = (w[:, 4:5] > 0.0) & (w[:, 1:2] < 10.0)
        in_w = active_w & (px <= w[:, 2:3] + 0.08) & (px >= w[:, 3:4])
        lat_w = x[:, :, 1] - w[:, 0:1]

        use_pc = (self.c.pipe_cfg[:, 0] > 0.5) & (self.c.pipe_cfg[:, 10] > 0.0)
        if not bool(use_pc.any()):
            return in_w, lat_w
        in_p, lat_p = eval_pipe_membership_torch(x[:, :, :2], self.c.pipe_cfg)
        return torch.where(use_pc[:, None], in_p, in_w), torch.where(use_pc[:, None], lat_p, lat_w)

    def _in_pipe_mask(self, x: torch.Tensor) -> torch.Tensor:
        return self._pipe_membership(x)[0].any(dim=-1)

    def _pipe_arc_body(self, x: torch.Tensor) -> torch.Tensor:
        s_plates = eval_pipe_arc_progress_torch(x[:, :self.n_plates, :2], self.c.pipe_cfg)
        return 0.65 * s_plates.mean(-1) + 0.35 * s_plates[:, -3:].mean(-1)

    def _build_est_target(self) -> torch.Tensor:
        vx_scale = max(0.05, self.task.vx_max_mm_s * 1e-3)
        wz_scale = max(0.10, self.task.wz_max_rad_s)
        free_heading = (self.c.pipe_cfg[:, 0] > 1.5) & (self.c.pipe_cfg[:, 10] > 0.0) & self.last_in_pipe
        vx_est = torch.where(free_heading, self.filtered_v_arc, self.filtered_vel[:, 0])
        vel_n = torch.stack((
            vx_est / vx_scale,
            self.filtered_vel[:, 1] / 0.04,
            self.filtered_vel[:, 2] / wz_scale,
        ), -1).clamp(-3.0, 3.0)
        wall_conf = (self.wall_ema / 4.0).clamp(0.0, 1.0)
        wall_side = (self.wall_signed_ema / 4.0).clamp(-1.0, 1.0)
        if self._has_clutch_drag:
            # Effective dimensionless rolling drag: tire C_rr + needle-clutch drag T_0 / (N_nom * r_wheel)
            c_eff = self.c.env_terrain[:, 0] + self.c.env_dynamics[:, 7] / self._nominal_wheel_load_torque
            terr_drag = ((c_eff - 0.055) / 0.25).clamp(0.0, 1.0)
        else:
            drag_denom = max(0.22 - self._hard_rolling_nom, 0.05) if self._use_gpipe_mode else 0.20
            terr_drag = ((self.c.env_terrain[:, 0] - self._hard_rolling_nom) / drag_denom).clamp(0.0, 1.0)
        slip_n = (self.last_slip_scalar / 0.08).clamp(0.0, 1.0)
        return torch.cat((vel_n, wall_conf[:, None], wall_side[:, None], terr_drag[:, None], slip_n[:, None]), -1).float()

    def _build_privileged(self, x: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        vx_scale = max(0.05, self.task.vx_max_mm_s * 1e-3)
        wz_scale = max(0.10, self.task.wz_max_rad_s)
        vscale = torch.tensor([vx_scale, 0.02, wz_scale], device=self.device, dtype=self.dtype)
        cmd_vel = torch.stack((self.cmd[:, 0], torch.zeros_like(self.cmd[:, 0]), self.cmd[:, 1]), -1)
        vel_err = (self.filtered_vel - cmd_vel) / vscale
        gap = ((x[:, 1::2, :3] - x[:, 0::2, :3]) * (-R[:, 0::2, :, 0])).sum(-1)
        slip_mag = (self.c.last_slip.norm(dim=-1) * self.wheel_active).sum(-1) / self.wheel_active.sum(-1).clamp_min(1)
        wheel_support = self.c.support.reshape(self.n, -1).index_select(1, self.wheel_indices)
        yaw_trq_rms = self.c.last_yaw_torque.square().mean(-1, keepdim=True).sqrt() / max(self.hw.yaw_torque_limit_nm, 0.1)

        in_p_mat, lat_off = self._pipe_membership(x)
        in_pipe = in_p_mat.any(dim=-1)
        w = self.c.wall_cfg
        wall_active_frac = in_p_mat.to(self.dtype).mean(-1)
        use_pc = (self.c.pipe_cfg[:, 0] > 0.5) & (self.c.pipe_cfg[:, 10] > 0.0)
        y_allow_w = torch.where(w[:, 4] > 0.0, (w[:, 1] / 0.05).clamp(0.0, 2.0), torch.full_like(w[:, 1], 2.0))
        y_allow_p = ((self.c.pipe_cfg[:, 2] - 0.095) / 0.05).clamp(0.0, 2.0)
        y_allow_n = torch.where(use_pc, y_allow_p, y_allow_w)
        dy_center = torch.where(in_pipe, (lat_off.mean(-1) / 0.05).clamp(-2.0, 2.0), torch.zeros_like(w[:, 0]))

        z_g_plates, _ = self.c.ground_height_and_normal(x[:, :, :2])
        parts = (
            self.last_body_vel / vscale,
            self.filtered_vel / vscale,
            vel_err,
            (x[:, :, 2] - z_g_plates - 0.133) / 0.05,
            R[:, :, 2, 2],
            (gap - 0.100) / 0.03,
            self.c.tension.reshape(self.n, 4 * self.n_segments) / 15.0,
            wheel_support / 5.0,
            slip_mag / 0.05,
            (self.last_clearance[:, None] - 0.01) / 0.01,
            yaw_trq_rms,
            self.dr_params,
            self.long_filtered_vel / vscale,
            (self.last_wall_max[:, None] / 10.0).clamp(0.0, 3.0),
            (self.wall_ema[:, None] / 10.0).clamp(0.0, 3.0),
            (self.wall_signed_ema[:, None] / 10.0).clamp(-3.0, 3.0),
            wall_active_frac[:, None],
            y_allow_n[:, None],
            self.c.env_terrain[:, 0:1] / 0.25,                          # rolling resistance
            self.c.env_terrain[:, 3:4] / 800.0,                         # rut lateral stiffness
            in_pipe.to(self.dtype)[:, None],
            dy_center[:, None],
            self.c.env_dynamics[:, 0:1] / 0.30,                         # ratchet backlash
            self.c.env_dynamics[:, 3:4] / 0.35,                         # Capstan friction
            self.c.env_dynamics[:, 5:6] / 0.20,                         # yaw static friction
            (self.c.rayleigh_beta_env[:, None] - 0.0005) / 0.001,
            self.c.ground_geom[:, 0:1] / 0.10,
            self.c.ground_geom[:, 1:2] / 0.10,
        )
        if self._has_clutch_drag:
            parts += (self.c.env_dynamics[:, 7:8] / 0.004,)
        return torch.cat(parts, -1).float()

    def map_action(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map independent left/right tendon and inter-segment yaw commands."""
        a = action.to(dtype=self.dtype).clamp(-1.0, 1.0)
        if self.task.action_mode == 'delta':
            u = (self.prev_action + a * float(self.task.delta_step_scale)).clamp(-1.0, 1.0)
        else:
            u = a
        pos_span = self.hw.servo_max_rad - self.hw.servo_neutral_rad
        neg_span = self.hw.servo_neutral_rad - self.hw.servo_min_rad
        t_act = u[:, :self.n_tendons]
        y_act = u[:, self.n_tendons:]
        if neg_span == 0.0:
            t_act = t_act.clamp_min(0.0)
            u = torch.cat((t_act, y_act), dim=1)
        servo_des = (self.servo_neutral + t_act.clamp_min(0.0) * pos_span + t_act.clamp_max(0.0) * neg_span).clamp(
            self.hw.servo_min_rad, self.hw.servo_max_rad
        )
        yaw_des = y_act * self.hw.yaw_action_limit_rad
        return servo_des, yaw_des, u

    def reset(self, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        for name in STATE_KEYS:
            val = getattr(self.c, name)
            val.copy_(torch.where(mask.reshape(self.n, *([1] * (val.ndim - 1))), self.initial[name], val))
        self.c.last_wall_force.copy_(torch.where(mask[:, None], 0.0, self.c.last_wall_force))
        self.c.last_strip_wall_force.copy_(torch.where(mask[:, None], 0.0, self.c.last_strip_wall_force))
        self.c.last_strip_min_z.copy_(torch.where(mask[:, None], 1.0, self.c.last_strip_min_z))
        self.c.last_slip.copy_(torch.where(mask[:, None, None, None], 0.0, self.c.last_slip))
        self.c.last_yaw_torque.copy_(torch.where(mask[:, None], 0.0, self.c.last_yaw_torque))
        self._apply_domain_rand(mask)
        self._sample_regimes_and_geometry(mask)
        # Keep pipe regimes strictly flat so walls stay aligned; apply gravel pebble bumps / grass turf undulations / slope DR on open terrains
        pipe_flat = mask & self._is_pipe_regime()
        self.c.ground_geom.copy_(torch.where(pipe_flat[:, None], 0.0, self.c.ground_geom))
        if self.task.diverse_v8:
            is_grv = mask & (~self._is_pipe_regime()) & (self.terrain_id == 3)
            if bool(is_grv.any()):
                sl_g = math.tan(math.radians(3.5))
                gg_grv = torch.stack((
                    (2.0 * self._rand(self.n) - 1.0) * sl_g,
                    (2.0 * self._rand(self.n) - 1.0) * sl_g,
                    0.006 + 0.007 * self._rand(self.n),
                    18.0 + 14.0 * self._rand(self.n),
                    18.0 + 14.0 * self._rand(self.n),
                ), dim=-1)
                self.c.ground_geom.copy_(torch.where(is_grv[:, None], gg_grv, self.c.ground_geom))
            is_grs = mask & (~self._is_pipe_regime()) & (self.terrain_id == 4)
            if bool(is_grs.any()):
                sl_r = math.tan(math.radians(4.5))
                gg_grs = torch.stack((
                    (2.0 * self._rand(self.n) - 1.0) * sl_r,
                    (2.0 * self._rand(self.n) - 1.0) * sl_r,
                    0.008 + 0.009 * self._rand(self.n),
                    7.0 + 7.0 * self._rand(self.n),
                    7.0 + 7.0 * self._rand(self.n),
                ), dim=-1)
                self.c.ground_geom.copy_(torch.where(is_grs[:, None], gg_grs, self.c.ground_geom))
        self.c.align_pose_to_ground(mask)

        self.servo_targets.copy_(torch.where(mask[:, None], self.servo_neutral, self.servo_targets))
        self.c.target.copy_(torch.where(mask[:, None], self.servo_neutral, self.c.target))
        self.c.yaw.copy_(torch.where(mask[:, None], 0.0, self.c.yaw))
        for buf in (self.yaw_targets, self.prev_action, self.prev_action_delta,
                    self.filtered_vel, self.long_filtered_vel, self.long_mean_yaw, self.last_body_vel):
            buf.copy_(torch.where(mask[:, None], 0.0, buf))
        for buf1 in (self.wall_ema, self.wall_signed_ema, self.last_wall_max, self.last_wall_mean,
                     self.last_strip_wall_mean, self.last_slip_scalar, self.filtered_v_arc, self.last_v_arc):
            buf1.copy_(torch.where(mask, 0.0, buf1))
        arc0 = self._pipe_arc_body(self.c.x[:, :self.n_plates])
        self.prev_pipe_arc.copy_(torch.where(mask, arc0, self.prev_pipe_arc))
        in_pipe0 = self._in_pipe_mask(self.c.x[:, :self.n_plates])
        self.last_in_pipe.copy_(torch.where(mask, in_pipe0, self.last_in_pipe))
        self.last_min_strip_z.copy_(torch.where(mask, 0.05, self.last_min_strip_z))
        self.open_yaw_error.masked_fill_(mask, 0.0)
        if self.ground_direction is not None:
            self.ground_direction.reset(mask)
        if self.net_yaw_window is not None:
            self.net_yaw_window.reset(mask)
        self.step_count.copy_(torch.where(mask, 0, self.step_count))
        if self.straight_pair_active is not None:
            self.straight_pair_active.masked_fill_(mask, False)
        if self.straight_reference_pos is not None:
            self.straight_reference_cmd.masked_fill_(mask[:, None], float('nan'))
        self.last_clearance.copy_(torch.where(mask, 0.03, self.last_clearance))

        in_or_pre_pipe = self._is_pipe_regime()
        new_cmds = self._assign_fast_straight(mask, self._sample_commands(in_or_pre_pipe))
        self.cmd.copy_(torch.where(mask[:, None], new_cmds, self.cmd))

        saved = (self.delayed_raw.clone(), self.prev_angles.clone(), self.dq.clone())
        x, _, R, _, packet = self._read_sensors(mask)
        for cur, old in zip((self.delayed_raw, self.prev_angles, self.dq), saved):
            cur.copy_(torch.where(mask[:, None], cur, old))

        frame = self._build_frame(packet)
        self.history.copy_(torch.where(mask[:, None, None], frame[:, None, :], self.history))
        return self.history.clone(), self._build_privileged(x, R), self._build_est_target()

    def _straight_line_penalty(self, before: torch.Tensor, after: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        """Track the start pose of each straight command on open terrain in the reward only."""
        changed = (command != self.straight_reference_cmd).any(-1)
        start_axis = before[:, -1, :2] - before[:, 0, :2]
        start_axis = start_axis / start_axis.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        self.straight_reference_pos.copy_(torch.where(changed[:, None], before[..., :2].mean(1), self.straight_reference_pos))
        self.straight_reference_axis.copy_(torch.where(changed[:, None], start_axis, self.straight_reference_axis))
        self.straight_reference_cmd.copy_(command)

        axis = self.straight_reference_axis
        offset = after[..., :2].mean(1) - self.straight_reference_pos
        cross_track = axis[:, 0] * offset[:, 1] - axis[:, 1] * offset[:, 0]
        heading = after[:, -1, :2] - after[:, 0, :2]
        heading_error = torch.atan2(axis[:, 0] * heading[:, 1] - axis[:, 1] * heading[:, 0], (axis * heading).sum(-1))
        cost = (
            self.task.straight_cross_track_weight * (cross_track / 0.05).square().clamp_max(4.0)
            + self.task.straight_heading_weight * (heading_error / math.radians(10.0)).square().clamp_max(4.0)
        )
        straight = (command[:, 0] > 0.0) & (command[:, 1].abs() < 1e-3) & (command[:, 2] < 0.5)
        return torch.where(straight & ~self._is_pipe_regime(), cost * self.policy_dt, 0.0)

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        c = self.c
        # Exit and periodic transitions may change the instruction for the next action.
        cmd_applied = self.cmd.clone()
        pair_applied = self.straight_pair_active.clone() if self.straight_pair_active is not None else None
        terrain_applied = self.terrain_id.clone()
        pipe_task = self._is_pipe_regime()
        open_yaw_eligible = ~pipe_task & (cmd_applied[:, 2] <= 0.5)
        x0 = c.x[:, :self.n_plates, :3].clone()
        ground_before = None
        if self.ground_direction is not None or self.net_yaw_window is not None or self.audit_net_yaw_friction:
            vx_cmd, wz_cmd, stop_cmd = cmd_applied.unbind(-1)
            ground_before = ((terrain_applied == 0) & ~pipe_task & ~self.last_in_pipe
                             & (vx_cmd > 0.) & (wz_cmd == 0.) & (stop_cmd <= 0.5))
        old_servo_tgt = self.servo_targets.clone()
        old_yaw_tgt = self.yaw_targets.clone()
        old_servo_act = c.servo.clone()
        _, _, _, old_q = self._geometry()

        servo_des, yaw_des, phys_act = self.map_action(action)
        act_delta = phys_act - self.prev_action
        act_acc = act_delta - self.prev_action_delta
        acc_sq = act_acc.square().mean(-1)

        delay_prob = self.dr.action_delay_prob * float(self.dr_scale) if self.dr.enabled else 0.0
        max_delay = max(1, min(self.steps_per_action - 1, int(getattr(self.dr, 'max_action_delay_ticks', 2))))
        if delay_prob > 0.0:
            has_delay = self._rand(self.n) < delay_prob
            delay_ticks = torch.where(
                has_delay,
                1 + torch.floor(self._rand(self.n) * max_delay).to(torch.long).clamp_max(max_delay - 1),
                torch.zeros(self.n, device=self.device, dtype=torch.long),
            )[:, None]
        else:
            delay_ticks = None

        self._apply_velocity_push()

        work = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        wall_max = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        wall_sum = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        strip_wall_sum = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        wall_signed_sum = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        min_strip_z = torch.full((self.n,), 1.0, device=self.device, dtype=self.dtype)
        steel_collision = self.no_reset.clone()
        lock_engaged_sum = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        lock_active_sum = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        packet = None
        for sub in range(self.steps_per_action):
            prev_sv = c.servo.clone()
            if delay_ticks is not None:
                d_mask = sub < delay_ticks
                s_cmd = torch.where(d_mask, self.servo_targets, servo_des)
                y_cmd = torch.where(d_mask, self.yaw_targets, yaw_des)
            else:
                s_cmd, y_cmd = servo_des, yaw_des
            self.servo_targets.add_((self.servo_gain_env * (s_cmd - self.servo_targets)).clamp(-self.servo_slew_env, self.servo_slew_env))
            if self.hw.mechanical_urdf is not None:
                # A filtered release command must eventually reach the exact vertical datum.
                at_origin = (s_cmd == 0.0) & (self.servo_targets.abs() < 1.0e-4)
                self.servo_targets.masked_fill_(at_origin, 0.0)
            self.yaw_targets.add_((self.yaw_gain_env * (y_cmd - self.yaw_targets)).clamp(-self.yaw_slew_env, self.yaw_slew_env))
            c.target.copy_(self.servo_targets)
            c.yaw.copy_(self.yaw_targets)
            c.advance_steps(self.substeps_per_sensor)
            x, v, R, q, packet = self._read_sensors(self.no_reset)
            if self.steel_self_collision is not None:
                steel_collision |= self.steel_self_collision(c.x, R)

            act_w = c.support > 1e-6
            locked_w = act_w & (c.spin <= 1e-3) & ((c.env_dynamics[:, 0:1, None] <= 0.0) | (c.ratchet_play <= 1e-4))
            lock_engaged_sum.add_(locked_w.to(self.dtype).sum((1, 2)))
            lock_active_sum.add_(act_w.to(self.dtype).sum((1, 2)))

            wf_plates = c.last_wall_force
            wf_strips_seg = c.last_strip_wall_force.reshape(self.n, self.n_segments, -1).sum(-1)
            wf_strip_tot = wf_strips_seg.sum(-1)
            wf_tot = wf_plates.sum(-1) + wf_strip_tot
            wall_max = torch.maximum(wall_max, wf_tot)
            wall_sum.add_(wf_tot)
            strip_wall_sum.add_(wf_strip_tot)
            min_strip_z = torch.minimum(min_strip_z, c.last_strip_min_z.amin(-1))
            _, lat_p = self._pipe_membership(x)
            sgn_p = torch.where(lat_p >= 0.0, 1.0, -1.0)
            sgn_seg = torch.where(0.5 * (lat_p[:, 0::2] + lat_p[:, 1::2]) >= 0.0, 1.0, -1.0)
            wall_signed_sum.add_((wf_plates * sgn_p).sum(-1) + (wf_strips_seg * sgn_seg).sum(-1))

            rate = ((v[:, 2::2, 3:] - v[:, 1:-1:2, 3:]) * R[:, 1:-1:2, :, 2]).sum(-1)
            yaw_work = (c.last_yaw_torque * rate).abs().sum(-1) * self.sensor_dt
            sv_torque = c.tendon_servo_load()
            tendon_work = (sv_torque * (c.servo - prev_sv).abs()).sum(-1)
            # DC-servo static copper Joule heating P_J = (R / K_t^2) * tau^2 (~2.5 W/Nm^2 for 25 kg*cm 6V servos)
            joule_work = 2.5 * (c.last_yaw_torque.square().sum(-1) + sv_torque.square().sum(-1)) * self.sensor_dt
            work += yaw_work + tendon_work + joule_work

        wall_mean = wall_sum / float(self.steps_per_action)
        strip_wall_mean = strip_wall_sum / float(self.steps_per_action)
        wall_signed_mean = wall_signed_sum / float(self.steps_per_action)
        self.last_wall_max.copy_(wall_max)
        self.last_wall_mean.copy_(wall_mean)
        self.last_strip_wall_mean.copy_(strip_wall_mean)
        self.last_min_strip_z.copy_(min_strip_z)
        self.wall_ema.add_(0.45 * (wall_mean - self.wall_ema))
        self.wall_signed_ema.add_(0.45 * (wall_signed_mean - self.wall_signed_ema))

        self.step_count.add_(1)
        self.last_body_vel.copy_(UnifiedSerpWormEnv.body_velocity(x0, x, self.policy_dt))
        vel_alpha = 1.0 - math.exp(-self.policy_dt / 0.25)
        self.filtered_vel.add_(vel_alpha * (self.last_body_vel - self.filtered_vel))
        arc_now = self._pipe_arc_body(x)
        v_arc_inst = ((arc_now - self.prev_pipe_arc) / self.policy_dt).clamp(-0.30, 0.40)
        self.prev_pipe_arc.copy_(arc_now)
        self.last_v_arc.copy_(v_arc_inst)
        self.filtered_v_arc.add_(vel_alpha * (v_arc_inst - self.filtered_v_arc))
        long_alpha = 1.0 - math.exp(-self.policy_dt / 1.20)
        self.long_filtered_vel.add_(long_alpha * (self.last_body_vel - self.long_filtered_vel))
        yaw_avg_alpha = 1.0 - math.exp(-self.policy_dt / 1.50)
        self.long_mean_yaw.add_(yaw_avg_alpha * (q - self.long_mean_yaw))

        # Track dynamic pipe entry & pipe exit -> trigger post-pipe terrain / high-speed incentive!
        in_pipe_now = self._in_pipe_mask(x)
        self.last_in_pipe.copy_(in_pipe_now)
        self.has_entered_pipe.logical_or_(in_pipe_now)
        just_exited = self.has_entered_pipe & (~in_pipe_now) & (~self.has_exited_pipe) & pipe_task
        if bool(just_exited.any()):
            self.has_exited_pipe.logical_or_(just_exited)
            # Pipe exits enter soft soil / gravel / grass or fast open hard floor!
            to_soil = just_exited & self.post_pipe_soil
            if bool(to_soil.any()):
                if self.task.diverse_v8 and not self.lock_commands:
                    u_ps = self._rand(self.n)
                    ps_t = torch.where(u_ps < 0.34, torch.full_like(self.terrain_id, 2),
                                       torch.where(u_ps < 0.67, torch.full_like(self.terrain_id, 3),
                                                   torch.full_like(self.terrain_id, 4)))
                    self._apply_terrain_ids(to_soil, ps_t)
                else:
                    self._apply_terrain_ids(to_soil, torch.full_like(self.terrain_id, 2))
            fast_open = just_exited & (~self.post_pipe_soil)
            if not self.lock_commands and bool(fast_open.any()):
                vx_hi = self.task.vx_max_mm_s * 1e-3
                vx_boost = (0.77 + 0.23 * self._rand(self.n)) * vx_hi
                self.cmd[:, 0] = torch.where(fast_open, vx_boost, self.cmd[:, 0])
                if self.stage >= 2:
                    wz_post = (2.0 * self._rand(self.n) - 1.0) * (0.75 * self.task.wz_max_rad_s)
                    want_turn = fast_open & (self._rand(self.n) < 0.40)
                    self.cmd[:, 1] = torch.where(want_turn, wz_post, self.cmd[:, 1])

        active_wheels = (c.support > 1e-6) & self.wheel_active
        contact_frac = active_wheels.sum((1, 2)).to(self.dtype) / self.n_wheels
        slip = (c.last_slip.norm(dim=-1) * active_wheels).sum((1, 2)) / active_wheels.sum((1, 2)).clamp_min(1)
        self.last_slip_scalar.copy_(slip)

        s_span = max(self.hw.servo_max_rad - self.hw.servo_min_rad, 1e-3)
        y_span = max(self.hw.yaw_action_limit_rad, 1e-3)
        s_delta_n = (self.servo_targets - old_servo_tgt) / (0.5 * s_span)
        y_delta_n = (self.yaw_targets - old_yaw_tgt) / y_span
        rate_sq = (s_delta_n.square().sum(-1) + y_delta_n.square().sum(-1)) / self.action_size

        yaw_act = (q - old_q).abs().mean(-1) / max(0.20 * self.hw.yaw_action_limit_rad, 1e-3)
        ten_act = (c.servo - old_servo_act).abs().mean(-1) / max(0.15 * s_span, 1e-3)
        upright_err = (1.0 - R[:, :, 2, 2]).clamp_min(0.0).mean(-1)
        gap = ((x[:, 1::2, :3] - x[:, 0::2, :3]) * (-R[:, 0::2, :, 0])).sum(-1)
        stop_force_max = (50000.0 * (self.hw.plate_stop_gap_m - gap).clamp_min(0.0)).amax(-1)
        edge_sat_sq = ((phys_act.abs() - 0.90).clamp_min(0.0) / 0.10).square().mean(-1)
        long_mean_yaw_sq = (self.long_mean_yaw / y_span).square().mean(-1)
        yaw_angle_sq = (q / y_span).square().mean(-1)
        stop_tendon_sq = ((c.servo - self.servo_neutral) / (0.5 * s_span)).square().mean(-1)
        ratchet_lock_pct = lock_engaged_sum / lock_active_sum.clamp_min(1.0)

        centers = x[:, :, None, :3] + torch.einsum('bpij,psj->bpsi', R, c.mounts)
        centers_f32 = centers.reshape(self.n, -1, 3).index_select(1, self.wheel_indices).float()
        wheel_axes_f32 = R[..., :, 1].index_select(1, self.wheel_indices // self.wheel_slots).float()
        clearance_f32, _ = certified_clearance(
            centers_f32, wheel_axes_f32, self.wheel_pair, pair_indices=self.wheel_pair_indices,
            radius=c.wheel_radius_m, half_width=c.wheel_half_width_m,
        )
        clearance = clearance_f32.to(self.dtype)
        self.last_clearance.copy_(clearance)

        z_g_plates, _ = c.ground_height_and_normal(x[:, :, :2])
        finite_ok = torch.isfinite(c.x).all((1, 2)) & torch.isfinite(c.v).all((1, 2))
        guards = {
            'joint_limit': q.abs().amax(-1) > self.hw.yaw_hard_limit_rad,
            'tilt': R[:, :, 2, 2].amin(-1) < self.hw.min_upright_cos,
            'height': (x[:, :, 2] - z_g_plates).amin(-1) < self.hw.min_plate_height_m,
            'wheel_clearance': clearance < self.hw.wheel_clearance_min_m,
            'nonfinite': ~finite_ok,
        }
        if self.steel_self_collision is not None:
            guards['steel_self_collision'] = steel_collision
        failed = torch.stack(tuple(guards.values()), 0).any(0)
        self.last_guard_reasons = {k: v.clone() for k, v in guards.items()}

        free_heading = (c.pipe_cfg[:, 0] > 1.5) & (c.pipe_cfg[:, 10] > 0.0) & in_pipe_now
        vel_for_rew = self.filtered_vel
        if bool(free_heading.any()):
            vel_for_rew = self.filtered_vel.clone()
            vel_for_rew[:, 0] = torch.where(free_heading, self.filtered_v_arc, self.filtered_vel[:, 0])
        open_yaw = None
        if self.reward_config.open_yaw_tracking:
            signed_error = self.last_body_vel[:, 2] - cmd_applied[:, 1]
            active = open_yaw_eligible & ~failed & torch.isfinite(signed_error)
            self.open_yaw_error.copy_(torch.where(
                active, self.open_yaw_error + self.open_yaw_alpha * (signed_error - self.open_yaw_error), 0.0,
            ))
            open_yaw = (open_yaw_eligible, self.open_yaw_error)
        net_yaw = None
        friction_audit = None
        if self.net_yaw_window is not None or self.audit_net_yaw_friction:
            ordinary_hard = (self.regime_id == 0) & ~self.fast_straight_episode
            eligible = ground_before & ordinary_hard & ~in_pipe_now & ~failed
            yaw_residual = self.last_body_vel[:, 2] - cmd_applied[:, 1]
            if self.net_yaw_window is not None:
                net_yaw = self.net_yaw_window.update(yaw_residual, eligible)
            if self.audit_net_yaw_friction:
                mu = (self.base_wheel_mu * self.dr_mu_scale).clamp(0.35, 1.25)
                friction_audit = (eligible & torch.isfinite(yaw_residual), mu)
        reward, terms = autonomous_phase_reward(
            vel_for_rew, cmd_applied, wall_max, wall_mean,
            rate_sq, acc_sq, slip, work / self.policy_dt,
            clearance, yaw_act, ten_act, failed,
            long_velocity=self.long_filtered_vel,
            upright_err=upright_err,
            contact_frac=contact_frac,
            stop_force_max=stop_force_max,
            edge_sat_sq=edge_sat_sq,
            long_mean_yaw_sq=long_mean_yaw_sq,
            free_heading=free_heading,
            open_yaw=open_yaw,
            net_yaw=net_yaw,
            yaw_angle_sq=yaw_angle_sq,
            stop_tendon_sq=stop_tendon_sq,
            policy_dt=self.policy_dt,
            clearance_min_m=self.hw.wheel_clearance_min_m,
            clearance_soft_m=self.hw.wheel_clearance_soft_m,
            config=self.reward_config,
            all_terms=self.ground_direction is not None,
        )
        if self.straight_reference_pos is not None:
            penalty = self._straight_line_penalty(x0, x, cmd_applied)
            reward = reward - penalty
            terms['r_straight_line'] = -penalty
        ground_info = None
        if self.ground_direction is not None:
            vel_perp, window_valid, eligible, starts = self.ground_direction.update(
                x0, x, ground_before & ~in_pipe_now & ~failed)
            weight = self.reward_config.ground_direction_weight
            cost = (self.policy_dt * migration_cost_rate(vel_perp, self.reward_config.ground_direction_scale_m_s,
                                                        weight) if weight else torch.zeros_like(vel_perp))
            # Do not even subtract a floating-point zero on the control arm.
            if weight:
                reward = reward - cost
            terms['r_ground_direction'] = -cost
            ground_info = (vel_perp, window_valid, eligible, starts, cost)
        self.last_reward_terms = terms

        self.prev_action.copy_(phys_act)
        self.prev_action_delta.copy_(act_delta)

        terminated = failed
        truncated = (self.step_count >= self.episode_policy_steps) & ~terminated
        done = terminated | truncated

        # Mid-episode command & terrain switching (for open/soil regimes; pipe regimes stay straight while inside pipe)
        switch = (self.step_count.remainder(self.command_switch_steps) == 0) & (~done)
        fast_straight_age = None
        pair_boundary = None
        pair_counts = None
        pair_finished = (pair_applied & ~terminated & self.step_count.remainder(2*self.command_switch_steps).eq(0)
                         if pair_applied is not None else None)
        if self.fast_straight_rng is not None:
            age = self.step_count - self.fast_straight_warmup_steps
            fast_straight_age = torch.where(self.fast_straight_episode & (age > 0)
                                            & (self.step_count <= self.fast_straight_end_steps), age, 0)
            enter_fast = self.fast_straight_episode & (age == 0) & (~done)
            self.cmd[:, 0] = torch.where(enter_fast, self.fast_straight_speed, self.cmd[:, 0])
            switch &= ~(self.fast_straight_episode & (self.step_count < self.fast_straight_end_steps))
        if not self.lock_commands and bool(switch.any()):
            in_or_pre = in_pipe_now | (self._is_pipe_regime() & (~self.has_entered_pipe))
            new_c = self._sample_commands(in_or_pre)
            if self.straight_pair_rng is not None or self.audit_straight_pairs:
                first, second = self.cmd, new_c
                eligible = (switch & self.step_count.remainder(2*self.command_switch_steps).eq(self.command_switch_steps)
                            & (self.regime_id == 0) & (terrain_applied == 0) & ~in_or_pre
                            & ~self.fast_straight_episode
                            & (first[:,0] > 0.) & (first[:,1] == 0.) & (first[:,2] == 0.)
                            & (second[:,0] > 0.) & (second[:,1] == 0.) & (second[:,2] == 0.))
                if self.straight_pair_rng is not None:
                    mark = torch.rand(self.n,device=self.device,dtype=self.dtype,generator=self.straight_pair_rng)
                    take = eligible & (mark < self.task.open_straight_pair_fraction)
                    self.straight_pair_active.copy_(torch.where(switch,take,self.straight_pair_active))
                    new_c = torch.stack((torch.where(take,first[:,0],second[:,0]),second[:,1],second[:,2]),dim=-1)
                    pair_counts = (eligible.sum(),take.sum())
                else:
                    take = torch.zeros_like(eligible)
                if self.audit_straight_pairs:
                    pair_boundary = (switch.clone(),eligible,take,second.clone(),new_c.clone(),self.step_count.clone())
            self.cmd.copy_(torch.where(switch[:, None], new_c, self.cmd))
            # Natural-terrain regime randomly transitions among hard / carpet / soft_soil / gravel / grass mid-episode!
            sw_terr = switch & self._is_soil_regime()
            if bool(sw_terr.any()):
                u_t = self._rand(self.n)
                if self.task.diverse_v8:
                    next_t = torch.where(
                        u_t < 0.12, torch.zeros_like(self.terrain_id),
                        torch.where(u_t < 0.24, torch.ones_like(self.terrain_id),
                                    torch.where(u_t < 0.44, torch.full_like(self.terrain_id, 2),
                                                torch.where(u_t < 0.72, torch.full_like(self.terrain_id, 3),
                                                            torch.full_like(self.terrain_id, 4)))),
                    )
                else:
                    next_t = torch.where(u_t < 0.25, torch.zeros_like(self.terrain_id),
                                         torch.where(u_t < 0.60, torch.ones_like(self.terrain_id),
                                                     torch.full_like(self.terrain_id, 2)))
                self._apply_terrain_ids(sw_terr, next_t)

        frame = torch.nan_to_num(self._build_frame(packet), nan=0.0, posinf=0.0, neginf=0.0)
        shifted = torch.cat((self.history[:, 1:, :], frame[:, None, :]), dim=1)
        self.history.copy_(shifted)
        terminal_obs = self.history.clone()
        terminal_priv = torch.nan_to_num(self._build_privileged(x, R), nan=0.0, posinf=0.0, neginf=0.0)
        terminal_est = torch.nan_to_num(self._build_est_target(), nan=0.0, posinf=0.0, neginf=0.0)
        reward = torch.where(
            failed,
            torch.full_like(reward, -self.reward_config.failure_penalty),
            torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0),
        )

        # Snapshot the transition before reset() overwrites per-lane state.
        info = {
            'body_vel': self.last_body_vel.detach().clone(),
            'arc_vel': self.last_v_arc.detach().clone(),
            'filtered_vel': self.filtered_vel.detach().clone(),
            'cmd_applied': cmd_applied,
            'plate_xyz_m': x[:, :, :3].detach().clone(),
            'guard_reasons': self.last_guard_reasons,
            'regime_id': self.regime_id.detach().clone(),
            'terrain_id': terrain_applied,
            'pipe_task': pipe_task,
            'open_yaw_eligible': open_yaw_eligible,
            'open_yaw_error_rad_s': self.open_yaw_error.clone(),
            'pipe_type': c.pipe_cfg[:, 0].round().to(torch.long).detach().clone(),
            'in_pipe': in_pipe_now.detach().clone(),
            'post_pipe': self.has_exited_pipe.detach().clone(),
            'wall_max_n': wall_max.detach().clone(),
            'wall_mean_n': wall_mean.detach().clone(),
            'strip_wall_mean_n': strip_wall_mean.detach().clone(),
            'min_strip_z_m': min_strip_z.detach().clone(),
            'clearance': clearance.detach().clone(),
            'yaw_rms_deg': (q.square().mean(-1).sqrt() * (180.0 / math.pi)).detach().clone(),
            'max_yaw_deg': (q.abs().amax(-1) * (180.0 / math.pi)).detach().clone(),
            'ten_act': ten_act.detach().clone(),
            'slip': slip.detach().clone(),
            'ratchet_lock_pct': ratchet_lock_pct.detach().clone(),
            'power_w': (work / self.policy_dt).detach().clone(),
        }
        if fast_straight_age is not None:
            info['fast_straight_age'] = fast_straight_age
        if pair_applied is not None:
            info['straight_pair_applied'] = pair_applied
            info['straight_pair_finished'] = pair_finished
            if pair_counts is not None:
                info['straight_pair_decisions'] = pair_counts
        if pair_boundary is not None:
            info['straight_pair_boundary'] = pair_boundary
        if ground_info is not None:
            info['ground_direction'] = ground_info
        if net_yaw is not None:
            info['net_yaw'] = net_yaw
        if friction_audit is not None:
            info['net_yaw_friction_audit'] = friction_audit
        reset_obs, reset_priv, reset_est = self.reset(done)
        self.obs = torch.where(done[:, None, None], reset_obs, terminal_obs)
        self.critic_obs = torch.where(done[:, None], reset_priv, terminal_priv)
        self.est_target = torch.where(done[:, None], reset_est, terminal_est)

        info['cmd_next'] = self.cmd.detach().clone()
        info['cmd'] = info['cmd_next']  # legacy alias: consumers of transitions use cmd_applied
        return self.obs, self.critic_obs, self.est_target, reward.float(), terminated, truncated, terminal_obs, terminal_priv, info
