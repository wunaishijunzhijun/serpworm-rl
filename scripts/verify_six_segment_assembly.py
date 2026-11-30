"""Audit six-segment CAD attachment points and fixed-command tendon response."""
from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from serpworm.physics.gpu_core import GPUCore, mul, rotate
from serpworm.physics.mechanical_urdf import hardware_for_urdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urdf', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--elements', type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(1)
    hardware = hardware_for_urdf(args.urdf)
    # Lane zero pulls all loops. The other lanes exercise one servo each.
    core = GPUCore(6, 13, dt=0.001, hardware=hardware, device=args.device,
                   plate_solver='segment_lu', elements_per_strip=args.elements)
    cad = core.mechanical

    def array(x: torch.Tensor) -> np.ndarray:
        return x.detach().cpu().numpy().copy()

    pairs = np.asarray([row['clamp_pairs_m'] for row in cad.interfaces['tail_to_head']]).reshape(48, 2, 2, 3)
    endpoints = np.stack((array(core.transforms[:, 0, 0, :3]), array(core.transforms[:, -1, 1, :3])), axis=1)
    residual = np.linalg.norm(endpoints - pairs.mean(axis=2), axis=-1)
    assert residual.max() < 1e-10
    np.testing.assert_allclose(np.linalg.norm(pairs[:, :, 0] - pairs[:, :, 1], axis=-1), 0.01, atol=2e-8)
    assert core.wheel_count == 26 and core.S == 48
    fold_nodes = core.nodes[:, [1, -2]]
    arch_q = core.rest[0, fold_nodes, 3:]
    tab_q = mul(arch_q, torch.stack((core.transforms[:, 0, 1, 3:], core.transforms[:, -1, 0, 3:]), dim=1))
    along = core.tensor([1., 0., 0.]).expand_as(arch_q[..., :3])
    fold_deg = (rotate(arch_q, along) * rotate(tab_q, along)).sum(-1).clamp(-1, 1).acos().rad2deg()
    np.testing.assert_allclose(array(fold_deg), cad.interfaces['steel_reference']['unloaded_fold_deg'], atol=1e-8)
    rear_face = core.anchors.mean(dim=1)
    front_face = core.guides.mean(dim=1)
    rear_face[:, 1:] = 0
    front_face[:, 1:] = 0
    forward = core.tensor([-1., 0., 0.]).expand_as(core.x[:, :12:2, :3])
    if args.device == 'cuda':
        core.capture(5)

    def record():
        rear, front = core.x[:, :12:2], core.x[:, 1:12:2]
        a = rear[..., :3] + rotate(rear[..., 3:], rear_face.expand_as(forward))
        b = front[..., :3] + rotate(front[..., 3:], front_face.expand_as(forward))
        gap = ((b-a) * rotate(rear[..., 3:], forward)).sum(dim=-1)
        return array(core.x), array(gap), array(core.servo), array(core.tension)

    assert hardware.servo_neutral_rad == 0.0 == hardware.servo_min_rad
    _, gap_reference, _, _ = record()
    target_gap = cad.interfaces['origin_inner_gap_m']
    np.testing.assert_allclose(gap_reference, target_gap, atol=1e-9, rtol=0)
    core.advance_steps(1000)
    initial, gap_before, angle_before, tension_before = record()
    np.testing.assert_allclose(gap_before[0], target_gap, atol=0.0002, rtol=0)
    np.testing.assert_array_equal(angle_before, 0.0)
    np.testing.assert_array_equal(tension_before, 0.0)
    pull_angle = np.deg2rad(45)
    core.target[0].fill_(pull_angle)
    core.target[1:].copy_(torch.eye(12, device=core.device, dtype=core.dtype)*pull_angle)
    path = [record()]
    for _ in range(30):
        core.advance_steps(20)
        path.append(record())
    pulled, gap_pull, _, _ = path[-1]
    core.target.zero_()
    for _ in range(60):
        core.advance_steps(20)
        path.append(record())
    released, gap_release, angle_release, tension_release = path[-1]
    _, gap_log, angle_log, tension_log = [np.stack(items) for items in zip(*path)]
    peak = tension_log[:31].max(axis=0).reshape(13, 12, 2)
    assert all(np.isfinite(x).all() for x in (gap_log, angle_log, tension_log, initial, pulled, released))
    assert not bool(core.failed)
    assert np.max(np.abs(tension_log[..., ::2] - tension_log[..., 1::2])) < 1e-10
    preload = tension_log[0].reshape(13, 12, 2)
    increase = peak - preload
    assert increase[np.arange(1, 13), np.arange(12)].min() > 0.0
    assert np.all(gap_pull[0] < gap_before[0]) and np.all(gap_release[0] > gap_pull[0])
    np.testing.assert_array_equal(angle_release, 0.0)
    np.testing.assert_array_equal(tension_release, 0.0)
    np.testing.assert_allclose(gap_release[0], target_gap, atol=0.0002, rtol=0)
    report = {
        'urdf_sha256': sha256(args.urdf.read_bytes()).hexdigest(),
        'device': str(core.device), 'solver': core.plate_solver,
        'plate_names_tail_to_head': cad.plate_names,
        'strip_count': core.S, 'wheel_count': core.wheel_count,
        'clamp_ends': int(residual.size), 'bolt_holes': int(pairs.shape[0] * pairs.shape[1] * pairs.shape[2]),
        'max_clamp_center_residual_m': float(residual.max()),
        'unloaded_fold_angle_deg_min_max': [float(fold_deg.min()), float(fold_deg.max())],
        'origin_gap_target_mm': target_gap * 1000,
        'origin_servo_angle_deg': float(angle_before.max()*180/np.pi),
        'origin_rope_tension_n': float(tension_before.max()),
        'released_servo_angle_deg': float(angle_release.max()*180/np.pi),
        'released_rope_tension_n': float(tension_release.max()),
        'assumed_origin_rope_slack_mm': 1000 * hardware.tendon_slack_m,
        'single_channel_peak_tension_n': peak[np.arange(1, 13), np.arange(12), 0].tolist(),
        'gap_initial_mm': (gap_before[0]*1000).tolist(),
        'gap_pulled_mm': (gap_pull[0]*1000).tolist(),
        'gap_released_mm': (gap_release[0]*1000).tolist(),
        'single_channel_peak_tension_increase_n': increase[np.arange(1, 13), np.arange(12), 0].tolist(),
        'rope_assumptions': cad.interfaces['rope_assumptions'],
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'assembly_audit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    np.savez_compressed(
        args.out / 'gpu_frames.npz', poses=[initial[0], pulled[0], released[0]], time=[0.0, 0.6, 1.8],
        nodes=array(core.nodes), transforms=array(core.transforms), mounts=array(core.mounts),
        wheel_active=array(core.wheel_active), plate_names=cad.plate_names,
        clamp_pairs=pairs, anchors=array(core.anchors), guides=array(core.guides),
        unloaded_poses=array(core.rest[0]), unloaded_fold_deg=array(fold_deg),
        gap_m=gap_log, servo_rad=angle_log, tension_n=tension_log,
    )
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
