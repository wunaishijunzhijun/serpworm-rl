"""Causal ground-frame lateral migration for reward and telemetry only."""
from __future__ import annotations

import math
import torch


class GroundDirectionWindow:
    def __init__(self, n, dt, window_s, axis_tau_s, *, device, dtype):
        self.dt = float(dt)
        self.steps = round(window_s / dt)
        if self.steps < 1 or not math.isclose(self.steps * dt, window_s, abs_tol=1e-9):
            raise ValueError('Direction window must be a positive multiple of policy dt')
        if not math.isfinite(axis_tau_s) or axis_tau_s <= 0:
            raise ValueError('Axis averaging time must be positive and finite')
        self.alpha = -math.expm1(-dt / axis_tau_s)
        self.prev_axis = torch.zeros((n, 2), device=device, dtype=dtype)
        self.axis_seen = torch.zeros(n, device=device, dtype=torch.bool)
        self.normal = torch.zeros_like(self.prev_axis)
        self.age = torch.zeros(n, device=device, dtype=torch.long)
        self.ring = torch.zeros((self.steps,n,2), device=device, dtype=dtype)
        self.slot = 0

    def reset(self, mask):
        self.age.masked_fill_(mask, 0)
        self.axis_seen.masked_fill_(mask, False)

    def update(self, before, after, eligible):
        # The current interval uses only the axis available at its start.
        p0, p1 = before[..., :2].mean(1), after[..., :2].mean(1)
        a = before[:, -1, :2] - before[:, 0, :2]
        a_norm = a.norm(dim=1,keepdim=True)
        axis_ok = torch.isfinite(a_norm[:,0]) & (a_norm[:,0] > 1e-8)
        a = torch.where(axis_ok[:,None], a / a_norm.clamp_min(1e-8), 0.)
        blended = torch.where(self.axis_seen[:,None], self.prev_axis + self.alpha*(a-self.prev_axis), a)
        self.prev_axis.copy_(torch.where(axis_ok[:,None],blended,self.prev_axis))
        self.axis_seen.logical_or_(axis_ok)
        eligible = eligible & axis_ok & torch.isfinite(p0).all(1) & torch.isfinite(p1).all(1)
        start = eligible & (self.age == 0)
        ln = self.prev_axis.norm(dim=1,keepdim=True)
        axis = torch.where(ln > 1e-8, self.prev_axis/ln.clamp_min(1e-8), a)
        left = torch.stack((-axis[:,1],axis[:,0]),-1)
        self.normal.copy_(torch.where(start[:,None], left, self.normal))
        self.age.copy_(torch.where(eligible, (self.age+1).clamp_max(self.steps), 0))
        valid = self.age >= self.steps

        # For a window of N physical ticks, write the pre-transition position;
        # the oldest start for this endpoint is (current slot + 1) modulo N.
        self.ring[self.slot].copy_(p0)
        self.slot = (self.slot + 1) % self.steps
        v = ((p1 - self.ring[self.slot]) * self.normal).sum(1) / (self.steps*self.dt)
        return torch.where(valid, v, 0.), valid, eligible, start


def migration_cost_rate(v_perp, scale_m_s, weight):
    """Even unit-transition Huber on a dimensionless residual; units points/s."""
    u = v_perp.abs() / scale_m_s
    return weight * torch.where(u <= 1., .5*u.square(), u-.5)
