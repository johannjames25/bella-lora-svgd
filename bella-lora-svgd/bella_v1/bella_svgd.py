"""
bella_svgd.py — BellaSVGD
Paper Section 4.

T4 FIX: repulsion uses adaptive_avg_pool1d to safely resize
        truncated kernel gradient to full param space.
        No division by near-zero (original NaN bug fixed).
        Gradient clipped to MAX_GRAD_NORM before return.
"""
import torch
import torch.nn.functional as F
from typing import List, Dict
from bella_particle import BellaParticle
from bella_config import BellaConfig
from extensions.adaptive_kernel import AdaptiveRBFKernel

MAX_GRAD_NORM = 1.0


class BellaSVGD:
    def __init__(self, config: BellaConfig):
        self.config = config
        self.kernel = AdaptiveRBFKernel()

    def compute_directions(
        self,
        particles: List[BellaParticle],
        ll_grads:  List[Dict[str, torch.Tensor]],
    ) -> List[Dict[str, torch.Tensor]]:

        n     = len(particles)
        gamma = self.config.gamma

        # Kernel on truncated flat particles
        flat_p = [p.flatten_all() for p in particles]
        K, grad_K = self.kernel(flat_p)   # [n,n], [n,n,d_trunc]

        # Stack param gradients
        param_names  = list(ll_grads[0].keys())
        param_shapes = {k: ll_grads[0][k].shape for k in param_names}
        sizes        = [ll_grads[0][k].numel()  for k in param_names]
        d_grad       = sum(sizes)

        flat_grads = torch.stack([
            torch.cat([ll_grads[i][k].flatten() for k in param_names])
            for i in range(n)
        ], dim=0)   # [n, d_grad]

        flat_grads = torch.nan_to_num(flat_grads,
                                      nan=0.0, posinf=0.0, neginf=0.0)

        svgd_dirs = []
        for i in range(n):
            # Attraction: Sum_j k(j,i) * grad_log_p(j)
            attraction = (K[:, i].unsqueeze(1) * flat_grads).sum(0)  # [d_grad]

            # Repulsion: safely resize truncated grad_K to d_grad
            rep_flat  = grad_K[:, i, :].sum(0)                        # [d_trunc]
            rep_flat  = torch.nan_to_num(rep_flat,
                                         nan=0.0, posinf=0.0, neginf=0.0)
            repulsion = F.adaptive_avg_pool1d(
                rep_flat.unsqueeze(0).unsqueeze(0),
                output_size=d_grad
            ).squeeze()                                                # [d_grad]
            repulsion = (gamma / n) * repulsion

            phi_i = (attraction + repulsion) / n
            phi_i = torch.nan_to_num(phi_i, nan=0.0, posinf=0.0, neginf=0.0)

            # Clip
            norm = phi_i.norm()
            if norm > MAX_GRAD_NORM:
                phi_i = phi_i * (MAX_GRAD_NORM / norm)

            # Reshape to per-param dicts
            dirs_i, offset = {}, 0
            for name, sz in zip(param_names, sizes):
                dirs_i[name] = phi_i[offset: offset + sz].view(
                    param_shapes[name]
                )
                offset += sz
            svgd_dirs.append(dirs_i)

        return svgd_dirs

    @property
    def last_bandwidth(self) -> float:
        return self.kernel.bandwidth
