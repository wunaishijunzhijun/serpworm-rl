"""Sampled collision guard for the six-segment CAD model's flexible strips."""

from __future__ import annotations

import torch

from serpworm.physics.gpu_core import matrix, mul, rotate


def _overlap(lo_a, hi_a, lo_b, hi_b):
    return (torch.maximum(lo_a, lo_b) <= torch.minimum(hi_a, hi_b)).all(-1)


def _edge_hits_triangle(edges, face):
    """Test the three edges of one triangle against the other triangle."""
    a, b, c = face.unbind(-2)
    ab, ac = b - a, c - a
    normal = torch.linalg.cross(ab, ac)
    edge_ends = edges.roll(-1, dims=-2)
    start = ((edges - a[:, None]) * normal[:, None]).sum(-1)
    end = ((edge_ends - a[:, None]) * normal[:, None]).sum(-1)
    denom = start - end
    crosses = (start * end <= 0.0) & (denom.abs() > 1e-15)
    u = start / torch.where(crosses, denom, 1.0)
    points = edges + u[..., None] * (edge_ends - edges)
    sides = face.roll(-1, dims=-2) - face
    signs = torch.linalg.cross(sides[:, None], points[:, :, None] - face[:, None])
    inside = ((signs * normal[:, None, None]).sum(-1) >= -1e-15).all(-1)
    return (crosses & inside).any(-1)


class SteelSelfCollision:
    """Check cross-segment ribbons and plate disks at the sensor cadence.

    Ribbons use the beam nodes, material width and clamped endpoint frames.
    Plate guards use the CAD outer disk without cutouts. Local fasteners,
    wheel forks, rope contact and unsampled poses are outside this guard.
    """

    def __init__(self, core):
        cad = core.mechanical.interfaces['tail_to_head']
        self.nodes = core.nodes
        self.transforms = core.transforms[:, (0, -1), (0, 1)]
        self.ends = self.nodes[:, (0, -1)]
        self.width = 0.5 * core.parameters['strip_width_m']
        self.triangle_indices = torch.tensor([[0, 1, 2], [1, 2, 3]], device=core.device)
        self.plate_span = core.tensor([
            [row['rear_entry_m'][0][0], row['rear_exit_m'][0][0],
             row['front_return_m'][0][0] - .003, row['front_return_m'][0][0]]
            for row in cad
        ]).reshape(-1, 2)
        segment = torch.arange(len(cad), device=core.device)
        strip_owner = segment.repeat_interleave(core.S // len(cad))
        plate_owner = segment.repeat_interleave(2)
        strip_pair = torch.triu(strip_owner[:, None] != strip_owner[None, :], diagonal=1)
        self.strip_a, self.strip_b = torch.where(strip_pair)
        self.plate, self.strip = torch.where(plate_owner[:, None] != strip_owner[None, :])

    def _ribbons(self, poses):
        node = poses[:, self.nodes]
        end = poses[:, self.ends]
        frame = self.transforms.expand_as(end)
        p = end[..., :3] + rotate(end[..., 3:], frame[..., :3])
        q = mul(end[..., 3:], frame[..., 3:])
        center = torch.cat((p[:, :, :1], node[:, :, 1:-1, :3], p[:, :, 1:]), dim=2)
        quat = torch.cat((q[:, :, :1], node[:, :, 1:-1, 3:], q[:, :, 1:]), dim=2)
        basis = matrix(quat)
        tabs = .004 * basis[:, :, (0, -1), :, 0]
        center = torch.cat((center[:, :, :1] - tabs[:, :, :1], center, center[:, :, -1:] + tabs[:, :, 1:]), dim=2)
        across = self.width * basis[..., 1]
        across = torch.cat((across[:, :, :1], across, across[:, :, -1:]), dim=2)
        return torch.stack((center - across, center + across), dim=-2)

    def __call__(self, poses, plate_rot):
        rails = self._ribbons(poses)
        lo, hi = rails.amin(dim=(2, 3)), rails.amax(dim=(2, 3))
        hit_by_lane = torch.zeros(poses.shape[0], dtype=torch.int32, device=poses.device)

        batch, pair = torch.where(_overlap(lo[:, self.strip_a], hi[:, self.strip_a],
                                          lo[:, self.strip_b], hi[:, self.strip_b]))
        for batch_chunk, pair_chunk in zip(batch.split(512), pair.split(512)):
            if not batch_chunk.numel():
                break
            left = rails[batch_chunk, self.strip_a[pair_chunk]]
            right = rails[batch_chunk, self.strip_b[pair_chunk]]
            p = torch.stack((left[:, :-1, 0], left[:, :-1, 1], left[:, 1:, 0], left[:, 1:, 1]), dim=-2)
            q = torch.stack((right[:, :-1, 0], right[:, :-1, 1], right[:, 1:, 0], right[:, 1:, 1]), dim=-2)
            pair_index, pi, qi = torch.where(_overlap(
                p.amin(-2)[:, :, None], p.amax(-2)[:, :, None],
                q.amin(-2)[:, None], q.amax(-2)[:, None],
            ))
            ta = p[pair_index, pi][:, self.triangle_indices]
            tb = q[pair_index, qi][:, self.triangle_indices]
            a = ta[:, :, None].expand(-1, 2, 2, -1, -1).reshape(-1, 3, 3)
            b = tb[:, None].expand(-1, 2, 2, -1, -1).reshape(-1, 3, 3)
            hit = (_edge_hits_triangle(a, b) | _edge_hits_triangle(b, a)).reshape(-1, 4).any(-1)
            hit_by_lane.scatter_reduce_(0, batch_chunk[pair_index], hit.to(torch.int32), reduce='amax')

        # Broad-phase disk boxes in world coordinates, then intersect the
        # two ribbon edges and cross-section/diagonal edges with the disk.
        span = self.plate_span
        radius = .055
        axis = plate_rot[..., 0]
        center = poses[:, :len(span), :3] + axis * span.mean(-1)[None, :, None]
        half = axis.abs() * ((span[:, 1] - span[:, 0]) * .5)[None, :, None]
        half = half + radius * (1.0 - axis.square()).clamp_min(0.0).sqrt()
        batch, pair = torch.where(_overlap(lo[:, self.strip], hi[:, self.strip],
                                          (center - half)[:, self.plate], (center + half)[:, self.plate]))
        if batch.numel():
            plate = self.plate[pair]
            rot = plate_rot[batch, plate]
            relative = rails[batch, self.strip[pair]] - poses[batch, plate, None, None, :3]
            points = torch.einsum('brki,bij->brkj', relative, rot)
            lower, upper = span[plate].unbind(-1)
            a = torch.cat((points[:, :-1, 0], points[:, :-1, 1], points[:, :, 0], points[:, :-1, 1]), dim=1)
            b = torch.cat((points[:, 1:, 0], points[:, 1:, 1], points[:, :, 1], points[:, 1:, 0]), dim=1)
            ax, bx = a[..., 0], b[..., 0]
            axial = bx - ax
            moving = axial.abs() > 1e-12
            x_inv = torch.where(moving, axial, 1.0).reciprocal()
            u0 = (lower[:, None] - ax) * x_inv
            u1 = (upper[:, None] - ax) * x_inv
            inside_slab = (ax >= lower[:, None]) & (ax <= upper[:, None])
            low = torch.where(moving, torch.minimum(u0, u1).clamp_min(0.0), 0.0)
            high = torch.where(moving, torch.maximum(u0, u1).clamp_max(1.0), 1.0)
            valid = (low <= high) & (moving | inside_slab)
            radial = b[..., 1:] - a[..., 1:]
            nearest = -(a[..., 1:] * radial).sum(-1) / radial.square().sum(-1).clamp_min(1e-15)
            u = torch.maximum(low, torch.minimum(high, nearest))
            distance2 = (a[..., 1:] + u[..., None] * radial).square().sum(-1)
            hit = (valid & (distance2 <= radius**2)).any(-1)
            hit_by_lane.scatter_reduce_(0, batch, hit.to(torch.int32), reduce='amax')
        return hit_by_lane != 0
