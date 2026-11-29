"""
extensions/uncertainty_decomp.py
Extension 2: Epistemic-Aleatoric Uncertainty Decomposition
Reference: Depeweg et al., ICML 2018, Eq.(3)-(5)

Total H[p_bar] = Epistemic MI + Aleatoric (1/n) Sum H[p_i]
"""
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict


@dataclass
class UncertaintyResult:
    total_entropy: torch.Tensor
    epistemic_mi:  torch.Tensor
    aleatoric:     torch.Tensor
    probs_mean:    torch.Tensor
    correct_mask:  torch.Tensor

    def mi_gap(self) -> float:
        mi_c = self.epistemic_mi[self.correct_mask].mean().item() \
               if self.correct_mask.any() else 0.0
        mi_w = self.epistemic_mi[~self.correct_mask].mean().item() \
               if (~self.correct_mask).any() else 0.0
        return mi_w - mi_c

    def aleatoric_gap(self) -> float:
        ac = self.aleatoric[self.correct_mask].mean().item() \
             if self.correct_mask.any() else 0.0
        aw = self.aleatoric[~self.correct_mask].mean().item() \
             if (~self.correct_mask).any() else 0.0
        return aw - ac

    def summary(self) -> Dict[str, float]:
        return {
            "total_entropy_mean":  self.total_entropy.mean().item(),
            "epistemic_MI_mean":   self.epistemic_mi.mean().item(),
            "aleatoric_mean":      self.aleatoric.mean().item(),
            "MI_correct_mean":     self.epistemic_mi[self.correct_mask].mean().item()
                                   if self.correct_mask.any() else 0.0,
            "MI_incorrect_mean":   self.epistemic_mi[~self.correct_mask].mean().item()
                                   if (~self.correct_mask).any() else 0.0,
            "MI_gap":              self.mi_gap(),
            "aleatoric_gap_NEW":   self.aleatoric_gap(),
            "epistemic_fraction":  (self.epistemic_mi /
                                   (self.total_entropy + 1e-8)).mean().item(),
        }


class UncertaintyDecomposer:
    EPS = 1e-8

    @classmethod
    def from_logits_stack(cls, logits_stack: torch.Tensor,
                          labels: torch.Tensor) -> UncertaintyResult:
        probs = torch.softmax(logits_stack, dim=-1)  # [n, B, C]
        p_bar = probs.mean(0)                         # [B, C]

        H_total   = cls._entropy(p_bar)               # [B]
        H_per     = cls._entropy(probs)               # [n, B]
        aleatoric = H_per.mean(0)                     # [B]
        epistemic = (H_total - aleatoric).clamp(0)    # [B]

        preds   = p_bar.argmax(-1)
        correct = (preds == labels.to(preds.device))

        return UncertaintyResult(
            total_entropy=H_total,
            epistemic_mi=epistemic,
            aleatoric=aleatoric,
            probs_mean=p_bar,
            correct_mask=correct,
        )

    @classmethod
    def _entropy(cls, probs: torch.Tensor) -> torch.Tensor:
        return -(probs * (probs + cls.EPS).log()).sum(dim=-1)


def compute_calibration(probs: torch.Tensor, labels: torch.Tensor,
                        n_bins: int = 15) -> Dict[str, float]:
    probs  = probs.cpu().float()
    labels = labels.cpu().long()
    confs, preds = probs.max(dim=-1)
    correct = (preds == labels).float()

    bins = torch.linspace(0, 1, n_bins + 1)
    ece, mce = 0.0, 0.0
    N = len(confs)

    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i+1])
        if mask.sum() == 0:
            continue
        acc_b  = correct[mask].mean().item()
        conf_b = confs[mask].mean().item()
        frac   = mask.sum().item() / N
        ece   += frac * abs(acc_b - conf_b)
        mce    = max(mce, abs(acc_b - conf_b))

    one_hot = torch.zeros_like(probs)
    one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
    brier = ((probs - one_hot) ** 2).sum(-1).mean().item()

    try:
        from sklearn.metrics import roc_auc_score
        auroc = roc_auc_score(correct.numpy(), confs.numpy()) * 100
    except Exception:
        auroc = 0.0

    return {"ECE_%": ece*100, "MCE_%": mce*100,
            "Brier": brier,   "AUROC_%": auroc}
