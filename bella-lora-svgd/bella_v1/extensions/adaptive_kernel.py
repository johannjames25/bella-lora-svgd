"""
extensions/adaptive_kernel.py
Extension 1: Adaptive Median-Heuristic Bandwidth
Reference: Liu & Wang, NeurIPS 2016, Section 3.2

T4 MEMORY FIX:
  Truncates flat particle vectors to MAX_DIM=8192 for kernel computation.
  This prevents the 5.93 GB grad_K OOM on T4 GPU.
  Full gradients still flow through the attraction term in bella_svgd.py.
  Kernel only needs a representative sample to measure particle similarity.
"""
import torch
import math

MAX_DIM = 8192   # max dimensions used for kernel — prevents T4 OOM


class AdaptiveRBFKernel:
    def __init__(self):
        self._last_bandwidth = 1.0

    def __call__(self, particles: list):
        n = len(particles)

        # T4 FIX: truncate to MAX_DIM to avoid 5.93 GB grad_K allocation
        X = torch.stack([
            p[:MAX_DIM] if p.shape[0] > MAX_DIM else p
            for p in particles
        ], dim=0)  # [n, min(d, MAX_DIM)]

        # Pairwise squared distances
        sq_norms = (X ** 2).sum(dim=1, keepdim=True)
        sq_dists = (sq_norms + sq_norms.T
                    - 2.0 * (X @ X.T)).clamp(min=0.0)

        # Median heuristic bandwidth
        mask = torch.triu(
            torch.ones(n, n, dtype=torch.bool, device=X.device),
            diagonal=1
        )
        upper = sq_dists[mask]

        if upper.numel() > 0 and upper.max().item() > 1e-10:
            h = upper.median() / (2.0 * math.log(n + 1) + 1e-8)
            h = h.clamp(min=1e-3, max=1e6)
        else:
            h = torch.tensor(1.0, device=X.device)

        self._last_bandwidth = h.item()

        # Kernel matrix and gradient
        K      = torch.exp(-sq_dists / (2.0 * h))
        diff   = X.unsqueeze(1) - X.unsqueeze(0)   # [n, n, d_trunc]
        grad_K = -(K.unsqueeze(-1) / h) * diff      # [n, n, d_trunc]

        # Safety
        K      = torch.nan_to_num(K,      nan=0.0, posinf=1.0, neginf=0.0)
        grad_K = torch.nan_to_num(grad_K, nan=0.0, posinf=0.0, neginf=0.0)

        return K, grad_K

    @property
    def bandwidth(self) -> float:
        return self._last_bandwidth
