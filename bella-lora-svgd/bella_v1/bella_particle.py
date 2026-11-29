"""
bella_particle.py — BellaParticle
One posterior particle = one set of LoRA adapters across all layers.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List
from bella_config import BellaConfig, LowRankAdapter


class BellaParticle(nn.Module):
    def __init__(self, layer_shapes: Dict[str, tuple],
                 config: BellaConfig, particle_id: int = 0):
        super().__init__()
        self.particle_id = particle_id
        self.config = config
        self.adapters = nn.ModuleDict({
            name: LowRankAdapter(d1, d2, config.rank, config.scale)
            for name, (d1, d2) in layer_shapes.items()
        })

    def get_delta(self, name: str) -> torch.Tensor:
        return self.adapters[name].delta()

    def trainable_params(self) -> List[nn.Parameter]:
        return list(self.parameters())

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def flatten_all(self) -> torch.Tensor:
        return torch.cat([a.flatten() for a in self.adapters.values()])

    def apply_to_backbone(self, backbone: nn.Module,
                          x: torch.Tensor,
                          layer_map: Dict[str, nn.Module]) -> torch.Tensor:
        hooks = []
        try:
            for name, module in layer_map.items():
                if name in self.adapters:
                    delta = self.adapters[name].delta()
                    eff_w = module.weight + delta

                    def _make_hook(w):
                        def _hook(mod, inp, out):
                            return F.linear(inp[0], w, mod.bias)
                        return _hook

                    h = module.register_forward_hook(_make_hook(eff_w))
                    hooks.append(h)
            logits = backbone(x)
        finally:
            for h in hooks:
                h.remove()
        return logits
