"""
extensions/rank_annealing.py
Extension 3: Rank Annealing Schedule
Reference: Zhao et al., GaLore, ICML 2024

r_eff(t) = r_min + (r_max - r_min) * (1 - t/T)
"""
import torch
import torch.nn as nn
import math


class RankAnnealedLoRA(nn.Module):
    def __init__(self, d1, d2, r_max=8, r_min=4, total_steps=5000):
        super().__init__()
        self.d1, self.d2   = d1, d2
        self.r_max, self.r_min = r_max, r_min
        self.total_steps   = total_steps
        self._step         = 0

        self.A = nn.Parameter(torch.randn(r_max, d2) * 0.01)
        self.B = nn.Parameter(torch.randn(d1, r_max) * 1e-4)
        self.register_buffer("rank_mask", torch.ones(r_max))
        self._update_mask()

    def _update_mask(self):
        t = min(self._step, self.total_steps)
        r = math.ceil(self.r_min + (self.r_max - self.r_min) *
                      (1.0 - t / self.total_steps))
        r = max(self.r_min, min(self.r_max, r))
        mask = torch.zeros(self.r_max, device=self.A.device)
        mask[:r] = 1.0
        self.rank_mask.copy_(mask)
        return r

    def step(self):
        self._step += 1
        return self._update_mask()

    @property
    def effective_rank(self):
        return int(self.rank_mask.sum().item())

    @property
    def effective_params(self):
        return self.effective_rank * (self.d1 + self.d2)

    def forward(self):
        return (self.B * self.rank_mask.unsqueeze(0)) @ \
               (self.A * self.rank_mask.unsqueeze(1))

    def flatten(self):
        return self.forward().flatten().detach()

    def delta(self):
        return self.forward()


class RankAnnealingScheduler:
    def __init__(self, adapters):
        self.adapters = adapters

    def step(self):
        for a in self.adapters:
            a.step()

    def effective_rank(self):
        if not self.adapters:
            return 0
        return sum(a.effective_rank for a in self.adapters) / len(self.adapters)

    def effective_params(self):
        return sum(a.effective_params for a in self.adapters)
