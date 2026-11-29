"""
bella_config.py — BellaConfig + LowRankAdapter
Paper: Doan et al., AAAI 2025
"""
import torch
import torch.nn as nn
from dataclasses import dataclass
import dataclasses


@dataclass
class BellaConfig:
    rank:               int   = 4
    lora_alpha:         float = 4.0
    n_particles:        int   = 5
    gamma:              float = 0.01
    lr:                 float = 1e-4
    weight_decay:       float = 1e-2
    epochs:             int   = 7
    target_layers:      str   = "all"
    adaptive_bandwidth: bool  = True
    rank_annealing:     bool  = False

    @property
    def scale(self) -> float:
        return self.lora_alpha / self.rank

    @classmethod
    def from_dict(cls, d: dict) -> "BellaConfig":
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid})

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class LowRankAdapter(nn.Module):
    """
    LoRA adapter: delta = scale * B @ A
    FIX: B has tiny noise so particles start different
         → bandwidth works from step 1
    """
    def __init__(self, d1: int, d2: int, rank: int, scale: float = 1.0):
        super().__init__()
        self.rank  = rank
        self.scale = scale
        # Tiny noise on B — particles start slightly different
        self.B = nn.Parameter(torch.randn(d1, rank) * 1e-4)
        self.A = nn.Parameter(torch.randn(rank, d2) * 0.01)

    def delta(self) -> torch.Tensor:
        return self.scale * (self.B @ self.A)

    def flatten(self) -> torch.Tensor:
        return self.delta().flatten().detach()

    def n_params(self) -> int:
        return self.rank * (self.B.shape[0] + self.A.shape[1])

    def forward(self) -> torch.Tensor:
        return self.delta()
