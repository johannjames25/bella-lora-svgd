"""
bella_evaluator.py — BellaEvaluator
All metrics from paper Tables 2, 3, 4 +
Extension 2 uncertainty decomposition.
"""
import torch
from torch.utils.data import DataLoader
from typing import Dict
from bella_ensemble import BellaEnsemble
from extensions.uncertainty_decomp import UncertaintyDecomposer, compute_calibration


class BellaEvaluator:
    def __init__(self, ensemble: BellaEnsemble, device: torch.device):
        self.ensemble = ensemble
        self.device   = device

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.ensemble.eval()
        all_logits, all_labels = [], []

        for x, y in loader:
            out = self.ensemble.predict(x.to(self.device))
            all_logits.append(out["logits_stack"].cpu())
            all_labels.append(y)

        logits_stack = torch.cat(all_logits, dim=1)   # [n, N, C]
        labels       = torch.cat(all_labels, dim=0)   # [N]
        probs_mean   = logits_stack.softmax(-1).mean(0)

        preds    = probs_mean.argmax(-1)
        accuracy = (preds == labels).float().mean().item() * 100

        cal   = compute_calibration(probs_mean, labels)
        unc   = UncertaintyDecomposer.from_logits_stack(logits_stack, labels)
        unc_s = unc.summary()
        div   = self._diversity(logits_stack.softmax(-1))

        return {
            "accuracy":       accuracy,
            **cal,
            "MI_correct":     unc_s["MI_correct_mean"],
            "MI_incorrect":   unc_s["MI_incorrect_mean"],
            "MI_gap":         unc_s["MI_gap"],
            "aleatoric_mean": unc_s["aleatoric_mean"],
            "epistemic_mean": unc_s["epistemic_MI_mean"],
            "aleatoric_gap":  unc_s["aleatoric_gap_NEW"],
            "epist_fraction": unc_s["epistemic_fraction"],
            "diversity":      div,
        }

    def _diversity(self, probs_stack: torch.Tensor) -> float:
        eps    = 1e-8
        p_mean = probs_stack.mean(0, keepdim=True)
        kl     = (p_mean * (p_mean / (probs_stack + eps) + eps).log()).sum(-1)
        return kl.mean().item()

    def print_table(self, results: Dict[str, float]):
        print(f"\n{'─'*55}")
        print(f"  {'Metric':<30} {'Value':>10}")
        print(f"{'─'*55}")
        order = [
            ("accuracy",       "Accuracy (%)          "),
            ("ECE_%",          "ECE (%)               "),
            ("MCE_%",          "MCE (%)               "),
            ("Brier",          "Brier Score           "),
            ("AUROC_%",        "AUROC (%)             "),
            ("MI_gap",         "MI Gap [must be > 0]  "),
            ("epistemic_mean", "Epistemic MI  [Ext 2] "),
            ("aleatoric_mean", "Aleatoric     [Ext 2] "),
            ("aleatoric_gap",  "Aleatoric Gap [Ext 2] "),
            ("epist_fraction", "Epist Fraction[Ext 2] "),
            ("diversity",      "Particle Diversity    "),
        ]
        for key, label in order:
            if key in results:
                print(f"  {label:<30} {results[key]:>10.4f}")
        print(f"{'─'*55}\n")
