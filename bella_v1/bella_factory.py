"""
bella_factory.py — BellaFactory
Single entry point. Builds everything from config.
"""
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional
from bella_config import BellaConfig
from bella_particle import BellaParticle
from bella_ensemble import BellaEnsemble
from bella_trainer import BellaTrainer
from bella_evaluator import BellaEvaluator
from extensions.rank_annealing import RankAnnealedLoRA, RankAnnealingScheduler


class BellaFactory:
    @staticmethod
    def build(backbone: nn.Module, config: BellaConfig,
              device: torch.device, mode: str = "svgd",
              total_steps: int = 5000):

        for p in backbone.parameters():
            p.requires_grad_(False)
        backbone.to(device)

        layer_shapes, layer_map = BellaFactory._find_layers(
            backbone, config.target_layers
        )
        if not layer_shapes:
            raise ValueError("No linear layers found. Try --layers all")

        print(f"[BellaFactory] Target layers: {len(layer_shapes)}")

        rank_sched = None
        if config.rank_annealing:
            particles, rank_sched = BellaFactory._annealed_particles(
                layer_shapes, config, total_steps)
        else:
            particles = [
                BellaParticle(layer_shapes, config, i)
                for i in range(config.n_particles)
            ]

        ensemble = BellaEnsemble(backbone, particles, layer_map, config)
        ensemble.to(device)
        print(ensemble.summary())

        trainer   = BellaTrainer(ensemble, config, device, mode,
                                 rank_sched, total_steps)
        evaluator = BellaEvaluator(ensemble, device)
        return ensemble, trainer, evaluator

    @staticmethod
    def _find_layers(backbone, target):
        keywords = {
            "all":  None,
            "attn": ["attn","attention","qkv","q_proj","k_proj","v_proj"],
            "proj": ["proj","out_proj","c_proj"],
            "fc":   ["fc","mlp","ffn","c_fc","linear"],
        }.get(target, None)

        shapes, layer_map = {}, {}
        for name, module in backbone.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if module.weight.dim() != 2:
                continue
            if keywords and not any(k in name.lower() for k in keywords):
                continue
            safe = name.replace(".", "_")
            d1, d2 = module.weight.shape
            shapes[safe]    = (d1, d2)
            layer_map[safe] = module
        return shapes, layer_map

    @staticmethod
    def _annealed_particles(layer_shapes, config, total_steps):
        particles = [
            BellaParticle(layer_shapes, config, i)
            for i in range(config.n_particles)
        ]
        all_annealed = []
        for particle in particles:
            for name, (d1, d2) in layer_shapes.items():
                annealed = RankAnnealedLoRA(
                    d1=d1, d2=d2,
                    r_max=config.rank * 2,
                    r_min=config.rank,
                    total_steps=total_steps,
                )
                particle.adapters[name] = annealed
                all_annealed.append(annealed)
        return particles, RankAnnealingScheduler(all_annealed)
