"""
bella_ensemble.py — BellaEnsemble
Frozen backbone + n BellaParticles.
Implements paper Eq.(1): Bayesian predictive distribution.
"""
import torch
import torch.nn as nn
from typing import Dict, List, Optional
from bella_particle import BellaParticle
from bella_config import BellaConfig
from extensions.uncertainty_decomp import UncertaintyDecomposer


class BellaEnsemble(nn.Module):
    def __init__(self, backbone: nn.Module,
                 particles: List[BellaParticle],
                 layer_map: Dict[str, nn.Module],
                 config: BellaConfig):
        super().__init__()
        self.config    = config
        self.layer_map = layer_map
        self.backbone  = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.particles = nn.ModuleList(particles)

    def forward_particle(self, x: torch.Tensor, i: int) -> torch.Tensor:
        return self.particles[i].apply_to_backbone(
            self.backbone, x, self.layer_map
        )

    def predict(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits_list = [self.forward_particle(x, i)
                       for i in range(self.config.n_particles)]
        logits_stack = torch.stack(logits_list, dim=0)   # [n, B, C]
        probs_mean   = logits_stack.softmax(-1).mean(0)  # [B, C]
        return {
            "logits_stack": logits_stack,
            "probs_mean":   probs_mean,
            "pred":         probs_mean.argmax(-1),
        }

    def trainable_params_per_particle(self):
        return [list(p.parameters()) for p in self.particles]

    def count_trainable(self) -> int:
        return sum(p.numel() for part in self.particles
                   for p in part.parameters())

    def count_backbone(self) -> int:
        return sum(p.numel() for p in self.backbone.parameters())

    def param_cost_ratio(self) -> float:
        return self.count_trainable() / max(self.count_backbone(), 1)

    def summary(self) -> str:
        return "\n".join([
            "BellaEnsemble",
            f"  Particles:        {self.config.n_particles}",
            f"  Rank:             {self.config.rank}",
            f"  Trainable params: {self.count_trainable():,}",
            f"  Backbone params:  {self.count_backbone():,}",
            f"  Cost ratio:       {self.param_cost_ratio()*100:.3f}%",
            f"  Adaptive kernel:  {self.config.adaptive_bandwidth}",
            f"  Rank annealing:   {self.config.rank_annealing}",
        ])
