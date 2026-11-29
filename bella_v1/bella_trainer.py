"""
bella_trainer.py — BellaTrainer
All 4 fixes applied:
  Fix1: scheduler after optimizers (no deprecation warning)
  Fix2: B noise in bella_config.py (bandwidth works)
  Fix3: permissive bandwidth clamp in adaptive_kernel.py
  Fix4: warmup inside trainer (no SequentialLR conflict)
"""
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.amp import GradScaler, autocast
from typing import Dict, List, Optional
import os

from bella_ensemble import BellaEnsemble
from bella_svgd import BellaSVGD
from bella_config import BellaConfig
from extensions.rank_annealing import RankAnnealingScheduler

CLIP_NORM    = 1.0
WARMUP_STEPS = 500


class BellaTrainer:
    def __init__(self, ensemble: BellaEnsemble, config: BellaConfig,
                 device: torch.device, mode: str = "svgd",
                 rank_sched: Optional[RankAnnealingScheduler] = None,
                 total_steps: int = 5000):
        self.ensemble   = ensemble
        self.config     = config
        self.device     = device
        self.mode       = mode
        self.rank_sched = rank_sched
        self.use_amp    = (device.type == "cuda")
        self._step      = 0

        # One AdamW per particle
        self.optimizers: List[AdamW] = [
            AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
            for params in ensemble.trainable_params_per_particle()
        ]

        # Fix4: warmup inside trainer, created once correctly
        warmup       = min(WARMUP_STEPS, total_steps // 10)
        cosine_steps = max(total_steps - warmup, 1)
        self.schedulers = []
        for opt in self.optimizers:
            ws = LinearLR(opt, start_factor=0.1,
                          end_factor=1.0, total_iters=warmup)
            cs = CosineAnnealingLR(opt, T_max=cosine_steps,
                                   eta_min=config.lr * 0.01)
            self.schedulers.append(
                SequentialLR(opt, schedulers=[ws, cs], milestones=[warmup])
            )

        self.svgd   = BellaSVGD(config) if mode == "svgd" else None
        self.scaler = GradScaler("cuda") if self.use_amp else None

    def step(self, x, y):
        x, y = x.to(self.device), y.to(self.device)
        metrics = (self._svgd_step(x, y) if self.mode == "svgd"
                   else self._ensemble_step(x, y))
        if self.rank_sched is not None:
            self.rank_sched.step()
            metrics["r_eff"] = self.rank_sched.effective_rank()
        self._step += 1
        return metrics

    def _svgd_step(self, x, y):
        n      = self.config.n_particles
        losses = []
        ll_grads = []

        for i in range(n):
            self.optimizers[i].zero_grad()
            with autocast("cuda", enabled=self.use_amp):
                logits_i = self.ensemble.forward_particle(x, i)
                loss_i   = F.cross_entropy(logits_i, y)

            if not torch.isfinite(loss_i):
                if self.use_amp:
                    self.scaler.update()
                return {"loss": float("nan"),
                        "bandwidth": self.svgd.last_bandwidth,
                        "lr": self.optimizers[0].param_groups[0]["lr"]}

            if self.use_amp:
                self.scaler.scale(loss_i).backward()
                self.scaler.unscale_(self.optimizers[i])
            else:
                loss_i.backward()

            torch.nn.utils.clip_grad_norm_(
                self.ensemble.particles[i].parameters(), CLIP_NORM
            )
            losses.append(loss_i.item())

            grads_i = {}
            for name, param in self.ensemble.particles[i].named_parameters():
                g = (-param.grad.clone() if param.grad is not None
                     else torch.zeros_like(param))
                grads_i[name] = torch.nan_to_num(g, nan=0.0,
                                                  posinf=0.0, neginf=0.0)
            ll_grads.append(grads_i)

        svgd_dirs = self.svgd.compute_directions(
            list(self.ensemble.particles), ll_grads
        )

        for i in range(n):
            for name, param in self.ensemble.particles[i].named_parameters():
                if name in svgd_dirs[i]:
                    param.grad = svgd_dirs[i][name].neg()

        # Fix1: optimizers first
        for i in range(n):
            if self.use_amp:
                self.scaler.step(self.optimizers[i])
            else:
                self.optimizers[i].step()

        # Fix1: schedulers after all optimizers
        for i in range(n):
            self.schedulers[i].step()

        if self.use_amp:
            self.scaler.update()

        avg = sum(losses) / len(losses) if losses else float("nan")
        return {"loss": avg,
                "bandwidth": self.svgd.last_bandwidth,
                "lr": self.optimizers[0].param_groups[0]["lr"]}

    def _ensemble_step(self, x, y):
        losses = []
        for i in range(self.config.n_particles):
            self.optimizers[i].zero_grad()
            with autocast("cuda", enabled=self.use_amp):
                loss_i = F.cross_entropy(
                    self.ensemble.forward_particle(x, i), y)
            if not torch.isfinite(loss_i):
                if self.use_amp: self.scaler.update()
                return {"loss": float("nan"),
                        "lr": self.optimizers[0].param_groups[0]["lr"]}
            if self.use_amp:
                self.scaler.scale(loss_i).backward()
                self.scaler.unscale_(self.optimizers[i])
                torch.nn.utils.clip_grad_norm_(
                    self.ensemble.particles[i].parameters(), CLIP_NORM)
                self.scaler.step(self.optimizers[i])
            else:
                loss_i.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.ensemble.particles[i].parameters(), CLIP_NORM)
                self.optimizers[i].step()
            losses.append(loss_i.item())

        for i in range(self.config.n_particles):
            self.schedulers[i].step()
        if self.use_amp:
            self.scaler.update()

        return {"loss": sum(losses)/len(losses),
                "lr": self.optimizers[0].param_groups[0]["lr"]}

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "ensemble_state": self.ensemble.state_dict(),
            "config":         self.config.to_dict(),
            "step":           self._step,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.ensemble.load_state_dict(ckpt["ensemble_state"])
        self._step = ckpt.get("step", 0)
