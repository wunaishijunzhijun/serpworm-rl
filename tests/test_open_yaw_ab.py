"""Pre-training checks for the six-segment open-yaw A/B experiment."""
from __future__ import annotations

import os
from unittest.mock import patch

import torch

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs import autonomous_env as autonomous
from serpworm.envs.rewards import AutonomousRewardConfig, autonomous_phase_reward
from serpworm.physics.mechanical_urdf import hardware_for_urdf


def test_reward_argmax_and_mask():
    actual = torch.arange(-70, 71, dtype=torch.float64) / 1000
    ones = torch.ones_like(actual)
    zeros = torch.zeros_like(actual)
    cfg = AutonomousRewardConfig()

    def evaluate(target, *, stop=False, use_candidate=False, free_heading=False, replace=True, vx_actual=0.1):
        command = torch.stack((0.1 * ones, target * ones, int(stop) * ones), -1)
        vel = torch.stack((vx_actual * ones, zeros, actual), -1)
        mask = torch.full_like(actual, replace, dtype=torch.bool)
        return autonomous_phase_reward(
            vel, command, zeros, zeros, zeros, zeros, zeros, zeros, 0.02 * ones, zeros, zeros, zeros.bool(),
            free_heading=torch.full_like(mask, free_heading), long_mean_yaw_sq=0.01 * ones,
            open_yaw=(mask, actual - target) if use_candidate else None, config=cfg,
        )

    old, _ = evaluate(0.02)
    new, pos = evaluate(0.02, use_candidate=True)
    neg, _ = evaluate(-0.02, use_candidate=True)
    straight, _ = evaluate(0.0, use_candidate=True)
    assert torch.isclose(actual[old.argmax()], torch.tensor(0.05, dtype=actual.dtype))
    assert abs(float(actual[new.argmax()]) - 0.02) < 1e-10
    assert abs(float(actual[straight.argmax()])) < 1e-10
    torch.testing.assert_close(new, neg.flip(0), rtol=0, atol=1e-12)
    # B's r_vx is independent of actual yaw and r_wz is independent of vx.
    torch.testing.assert_close(pos['r_vx'], pos['r_vx'].mean().expand_as(ones))
    torch.testing.assert_close(pos['r_wz'], evaluate(0.02, use_candidate=True, vx_actual=0.03)[1]['r_wz'])
    for kwargs in ({'replace': False}, {'replace': False, 'free_heading': True}, {'stop': True}):
        a, aa = evaluate(0.02, **kwargs)
        b, bb = evaluate(0.02, use_candidate=True, **kwargs)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        for key in aa:
            torch.testing.assert_close(aa[key], bb[key], rtol=0, atol=0)


def test_command_timing_and_terminal_snapshot():
    # CPU reference exercises the real six-segment step/reset path. Trigger the
    # exit event explicitly so this tests timing rather than locomotion ability.
    hw = HardwareConfig.v9_needle_clutch(terrain='hard')
    if urdf := os.environ.get('SERPWORM_SIX_CAD_URDF'):
        hw = hardware_for_urdf(urdf, base=hw)
    task = autonomous.AutonomousTaskConfig(
        n_segments=6, command_switch_s=0.3, episode_seconds=1, diverse_v8=True,
    )
    env = autonomous.AutonomousPhaseEnv(
        n=4, hardware=hw, task=task, dr=DomainRandConfig(enabled=False),
        device='cpu', plate_solver='segment_lu', forced_regime=0, settle_ticks=0, noise=False,
        reward_config=AutonomousRewardConfig(open_yaw_tracking=True),
    )
    env.cmd[:, 0] = torch.tensor([0.05, 0.055, 0.06, 0.065], dtype=env.cmd.dtype)
    env.cmd[:, 1] = 0.03
    env.step_count[0] = env.command_switch_steps - 1
    env.regime_id[1] = 1  # straight pipe, currently beyond the exit
    env.has_entered_pipe[1] = True
    env.step_count[2] = env.episode_policy_steps - 1
    env.regime_id[3] = 2  # mimic terminal curved pipe lane, replaced by forced open reset
    # Trigger the tilt guard in one lane. Capture terminal sensors in
    # reset's caller to compare the returned telemetry against the actual step.
    sample_cmd = torch.tensor([[0.1, -0.02, 0.0]], dtype=env.cmd.dtype).expand(env.n, -1)
    old_cmd = env.cmd.clone()
    pre_reset = {}
    reset = env.reset
    read_sensors = env._read_sensors

    def mark_bad_tilt(mask):
        x, v, rotation, q, packet = read_sensors(mask)
        rotation = rotation.clone()
        rotation[3, :, 2, 2] = 0.0
        return x, v, rotation, q, packet

    def capture_reset(mask):
        pre_reset['plate_xyz_m'] = env.c.x[:, :env.n_plates, :3].clone()
        pre_reset['body_vel'] = env.last_body_vel.clone()
        pre_reset['residual'] = env.open_yaw_error.clone()
        return reset(mask)

    with (
        patch.object(env, '_read_sensors', side_effect=mark_bad_tilt),
        patch.object(env, '_sample_commands', return_value=sample_cmd),
        patch.object(env, 'reset', side_effect=capture_reset),
        patch.object(autonomous, 'autonomous_phase_reward', wraps=autonomous_phase_reward) as reward_spy,
    ):
        obs, priv, _, reward, stopped, timed_out, terminal_obs, terminal_priv, info = env.step(torch.zeros(4, 17))

    assert stopped.tolist() == [False, False, False, True]
    assert timed_out.tolist() == [False, False, True, False]
    torch.testing.assert_close(reward_spy.call_args.args[1], old_cmd)
    torch.testing.assert_close(info['cmd_applied'], old_cmd)
    torch.testing.assert_close(info['cmd_next'], env.cmd)
    torch.testing.assert_close(info['cmd_next'][[0, 2, 3]], sample_cmd[[0, 2, 3]])
    assert info['cmd_next'][1, 0] > old_cmd[1, 0]
    assert info['regime_id'].tolist() == [0, 1, 0, 2]
    assert info['pipe_task'].tolist() == [False, True, False, True]
    assert info['open_yaw_eligible'].tolist() == [True, False, True, False]
    assert info['post_pipe'].tolist() == [False, True, False, False]
    assert info['guard_reasons']['tilt'].tolist() == [False, False, False, True]
    assert reward[3] == -env.reward_config.failure_penalty
    assert env.regime_id.tolist() == [0, 1, 0, 0]
    torch.testing.assert_close(info['body_vel'], pre_reset['body_vel'])
    torch.testing.assert_close(info['plate_xyz_m'], pre_reset['plate_xyz_m'])
    torch.testing.assert_close(info['open_yaw_error_rad_s'], pre_reset['residual'])
    expected = env.open_yaw_alpha * (info['body_vel'][:, 2] - old_cmd[:, 1])
    torch.testing.assert_close(info['open_yaw_error_rad_s'][[0, 2]], expected[[0, 2]])
    assert torch.count_nonzero(env.open_yaw_error[2:]) == 0
    # PPO must get the pre-reset state for time-limit value bootstrapping.
    assert not torch.equal(terminal_obs[2], obs[2])
    assert not torch.equal(terminal_priv[2], priv[2])
