"""Rollout-only friction coverage. No values are fed back to the environment or PPO."""
import torch


MU_BINS = ('low', 'nominal', 'high')
MU_EDGES = (.6188, .731)
COUNTS = ('eligible_steps', 'segment_starts', 'segments_reaching_6s',
          'shadow_full_steps', 'scored_full_steps')


class NetYawFrictionAudit:
    def __init__(self, lanes, dt, device):
        self.steps = round(6.0/dt)
        self.age = torch.zeros(lanes, device=device, dtype=torch.long)
        self.band_age = torch.zeros_like(self.age)
        self.last_vx = torch.zeros(lanes, device=device, dtype=torch.float64)
        self.counts = torch.zeros(len(COUNTS), len(MU_BINS), device=device, dtype=torch.long)
        self.mismatch = torch.zeros((), device=device, dtype=torch.long)

    def clear_counts(self):
        self.counts.zero_()
        self.mismatch.zero_()

    def observe(self, info, done):
        eligible, mu = info['net_yaw_friction_audit']
        self.age.copy_(torch.where(eligible, (self.age+1).clamp_max(self.steps), 0))
        shadow = self.age >= self.steps
        net_yaw = info.get('net_yaw')
        scored = torch.zeros_like(eligible) if net_yaw is None else net_yaw[0]
        if net_yaw is not None:
            self.mismatch.add_((shadow != scored).sum())
        vx = info['cmd_applied'][:, 0]
        band = eligible & (vx >= .065) & (vx < .075)
        same_segment = band & (self.band_age > 0) & (self.last_vx == vx)
        starts = band & ~same_segment
        self.band_age.copy_(torch.where(same_segment, (self.band_age+1).clamp_max(self.steps+1),
                                       starts.to(torch.long)))
        self.last_vx.copy_(vx)
        lo, hi = MU_EDGES
        regions = torch.stack((mu < lo, (mu >= lo) & (mu < hi), mu >= hi))
        events = torch.stack((band, starts, self.band_age == self.steps, band & shadow, band & scored))
        self.counts.add_((events[:, None, :] & regions[None, :, :]).sum(dim=-1))
        self.age.masked_fill_(done, 0)
        self.band_age.masked_fill_(done, 0)

    def read(self):
        return dict(
            bins={key: dict(zip(COUNTS, row)) for key,row in zip(MU_BINS,self.counts.T.tolist())},
            actual_shadow_window_mismatch_steps=int(self.mismatch.item()),
        )
