"""Causal signed yaw residual over uninterrupted qualifying physics steps."""
import math

import torch


class NetYawWindow:
    def __init__(self, n, dt, window_s, *, device, dtype):
        self.steps = round(window_s / dt)
        if self.steps < 1 or not math.isclose(self.steps * dt, window_s, abs_tol=1e-9):
            raise ValueError('Net yaw window must be a positive multiple of policy dt')
        self.ring = torch.zeros((self.steps, n), device=device, dtype=dtype)
        self.total = torch.zeros_like(self.ring[0])
        self.age = torch.zeros(n, device=device, dtype=torch.long)
        self.slot = 0

    def reset(self, mask):
        self.age.masked_fill_(mask, 0)
        self.total.masked_fill_(mask, 0.)

    def update(self, signed_rate, eligible):
        active = eligible & torch.isfinite(signed_rate)
        oldest = torch.where(self.age >= self.steps, self.ring[self.slot], 0.)
        self.total.copy_(torch.where(active, self.total + signed_rate - oldest, 0.))
        self.ring[self.slot].copy_(torch.where(active, signed_rate, 0.))
        self.slot = (self.slot + 1) % self.steps
        self.age.copy_(torch.where(active, (self.age + 1).clamp_max(self.steps), 0))
        valid = self.age >= self.steps
        return valid, torch.where(valid, self.total / self.steps, 0.)
