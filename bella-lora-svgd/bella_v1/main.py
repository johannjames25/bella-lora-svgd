"""
main.py — BELLA for Google Colab T4 GPU + CPU
===============================================
Paper: Doan et al., AAAI 2025

NEW FEATURES:
  - Checkpointing: saves best model every epoch automatically
  - Early stopping: stops if val_acc does not improve for N epochs
  - Resume: continues from last checkpoint if interrupted
  - Auto checkpoint every epoch (safe against Colab disconnects)

RUN COMMANDS:
  # GPU (Colab T4) — paper results
  !python main.py --mode ensemble --particles 5 --epochs 7 --use-clip

  # CPU — overnight run
  python main.py --mode ensemble --particles 5 --epochs 7 --use-clip --batch-size 8

  # Resume if interrupted
  python main.py --mode ensemble --particles 5 --epochs 7 --use-clip --resume

  # Early stopping patience (default 3 epochs)
  python main.py --mode ensemble --particles 5 --epochs 20 --use-clip --patience 3
"""

import argparse
import os
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, random_split

from bella_config  import BellaConfig
from bella_factory import BellaFactory


# ─────────────────────────────────────────────────────────────────────────────
# Early Stopping
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Stops training if val_acc does not improve for `patience` epochs.
    Also saves the best model automatically.

    Usage:
        es = EarlyStopping(patience=3, save_path="results/best.pt")
        for epoch in range(epochs):
            trainer.train_epoch(...)
            val_acc = evaluate(...)
            if es(val_acc, trainer):
                print("Early stopping triggered")
                break
    """

    def __init__(self, patience: int = 3, save_path: str = "results/best.pt",
                 min_delta: float = 0.01):
        self.patience   = patience
        self.save_path  = save_path
        self.min_delta  = min_delta  # minimum improvement to count
        self.best_acc   = 0.0
        self.counter    = 0
        self.best_epoch = 0

    def __call__(self, val_acc: float, trainer, epoch: int) -> bool:
        """
        Returns True if training should stop.
        Saves checkpoint if val_acc improved.
        """
        if val_acc > self.best_acc + self.min_delta:
            # Improved — save checkpoint
            self.best_acc   = val_acc
            self.best_epoch = epoch
            self.counter    = 0
            trainer.save(self.save_path)
            print(f"  ✓ Checkpoint saved (val_acc={val_acc:.2f}%)")
        else:
            self.counter += 1
            remaining = self.patience - self.counter
            print(f"  ✗ No improvement. "
                  f"Best={self.best_acc:.2f}% "
                  f"({self.counter}/{self.patience} patience used, "
                  f"{remaining} remaining)")

        if self.counter >= self.patience:
            print(f"\n[EarlyStopping] Triggered after epoch {epoch}")
            print(f"[EarlyStopping] Best val_acc={self.best_acc:.2f}% "
                  f"at epoch {self.best_epoch}")
            return True

        return False

    def status(self) -> str:
        return (f"best_acc={self.best_acc:.2f}% "
                f"at epoch {self.best_epoch} "
                f"patience={self.counter}/{self.patience}")


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint Manager
# ─────────────────────────────────────────────────────────────────────────────

class CheckpointManager:
    """
    Saves checkpoints every epoch so training can resume if interrupted.
    Especially useful for long CPU runs or Colab disconnects.

    Saves:
        results/checkpoint_latest.pt   — latest epoch (for resume)
        results/checkpoint_epoch_N.pt  — every epoch (for history)
        results/best.pt                — best val_acc (for evaluation)
    """

    def __init__(self, save_dir: str = "results"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.history = []

    def save_epoch(self, trainer, epoch: int, val_acc: float,
                   loss: float, bandwidth: float = 0.0):
        """Save checkpoint after each epoch."""
        state = {
            "epoch":     epoch,
            "val_acc":   val_acc,
            "loss":      loss,
            "bandwidth": bandwidth,
            "step":      trainer._step,
        }

        # Always save latest (for resume)
        latest_path = f"{self.save_dir}/checkpoint_latest.pt"
        torch.save({
            "ensemble_state": trainer.ensemble.state_dict(),
            "config":         trainer.config.to_dict(),
            "step":           trainer._step,
            "epoch":          epoch,
            "val_acc":        val_acc,
        }, latest_path)

        # Save per-epoch checkpoint
        epoch_path = f"{self.save_dir}/checkpoint_epoch_{epoch:02d}.pt"
        torch.save({
            "ensemble_state": trainer.ensemble.state_dict(),
            "config":         trainer.config.to_dict(),
            "step":           trainer._step,
            "epoch":          epoch,
            "val_acc":        val_acc,
        }, epoch_path)

        self.history.append(state)
        self._save_history()

        print(f"  📁 Checkpoint saved: epoch {epoch} "
              f"(val_acc={val_acc:.2f}%)")

    def _save_history(self):
        path = f"{self.save_dir}/checkpoint_history.json"
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)

    def resume_epoch(self) -> int:
        """Returns the last saved epoch number, or 0 if no checkpoint."""
        latest = f"{self.save_dir}/checkpoint_latest.pt"
        if os.path.exists(latest):
            ckpt = torch.load(latest, map_location="cpu", weights_only=False)
            epoch = ckpt.get("epoch", 0)
            val_acc = ckpt.get("val_acc", 0.0)
            print(f"[Resume] Found checkpoint at epoch {epoch}, "
                  f"val_acc={val_acc:.2f}%")
            return epoch, ckpt
        return 0, None

    def best_checkpoint_exists(self) -> bool:
        return os.path.exists(f"{self.save_dir}/best.pt")


# ─────────────────────────────────────────────────────────────────────────────
# Backbones
# ─────────────────────────────────────────────────────────────────────────────

def load_clip_backbone(device):
    try:
        import open_clip
        print("[Backbone] Loading CLIP ViT-B/32 (paper backbone)...")
        mdl, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
        )
        backbone = mdl.visual
        n = sum(p.numel() for p in backbone.parameters())
        print(f"[Backbone] CLIP loaded — {n/1e6:.1f}M params")
        print(f"[Backbone] Expected accuracy: ~97% (paper Table 2)")
        return backbone, preprocess, 224
    except ImportError:
        print("[Backbone] open_clip not found.")
        print("[Backbone] Run: pip install open_clip_torch")
        return None, None, 32


class SimpleBackbone(nn.Module):
    """CPU fallback. Use --use-clip for paper accuracy."""
    def __init__(self, num_classes=10, d=512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(3*32*32, d), nn.BatchNorm1d(d),
            nn.ReLU(), nn.Dropout(0.1))
        self.l1   = nn.Sequential(nn.Linear(d,d), nn.BatchNorm1d(d), nn.ReLU())
        self.l2   = nn.Sequential(nn.Linear(d,d), nn.BatchNorm1d(d), nn.ReLU())
        self.l3   = nn.Sequential(nn.Linear(d,d//2), nn.BatchNorm1d(d//2), nn.ReLU())
        self.head = nn.Linear(d//2, num_classes)

    def forward(self, x):
        x = self.stem(x.flatten(1))
        x = self.l1(x) + x
        x = self.l2(x) + x
        return self.head(self.l3(x))


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def get_loaders(batch_size=32, clip_preprocess=None):
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    if clip_preprocess is not None:
        train_tf = clip_preprocess
        test_tf  = clip_preprocess
    else:
        train_tf = T.Compose([
            T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
            T.ToTensor(), T.Normalize(mean, std)])
        test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    print("[Data] Loading CIFAR-10...")
    full = torchvision.datasets.CIFAR10(
        "./data", train=True,  download=True, transform=train_tf)
    test = torchvision.datasets.CIFAR10(
        "./data", train=False, download=True, transform=test_tf)

    n_val = int(0.1 * len(full))
    train_set, val_set = random_split(
        full, [len(full)-n_val, n_val],
        generator=torch.Generator().manual_seed(42))

    # 2 workers for Colab, 0 for Windows CPU
    nw  = 2 if torch.cuda.is_available() else 0
    pin = torch.cuda.is_available()

    print(f"[Data] Train={len(train_set):,} "
          f"Val={len(val_set):,} Test={len(test):,}")

    return (
        DataLoader(train_set, batch_size, shuffle=True,
                   num_workers=nw, pin_memory=pin),
        DataLoader(val_set,   batch_size, shuffle=False, num_workers=nw),
        DataLoader(test,      batch_size, shuffle=False, num_workers=nw),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*55}")
    print(f"  BELLA — Bayesian Low-Rank Learning")
    print(f"  Paper: Doan et al., AAAI 2025")
    print(f"{'='*55}")
    print(f"  Device:        {device}")
    if device.type == "cuda":
        print(f"  GPU:           {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory/1e9
        print(f"  VRAM:          {vram:.1f} GB")
    print(f"  Early stop:    patience={args.patience} epochs")
    print(f"  Checkpointing: every epoch → {args.save_dir}/")
    print(f"{'='*55}\n")

    # Backbone
    clip_preprocess = None
    image_size      = 32
    if args.use_clip:
        backbone, clip_preprocess, image_size = load_clip_backbone(device)
        if backbone is None:
            args.use_clip = False

    if not args.use_clip:
        print("[Backbone] Using SimpleBackbone (no CLIP)")
        backbone = SimpleBackbone(num_classes=10, d=512)

    # Data
    train_loader, val_loader, test_loader = get_loaders(
        args.batch_size, clip_preprocess)
    total_steps = args.epochs * len(train_loader)

    # Config
    config = BellaConfig(
        rank               = args.rank,
        n_particles        = args.particles,
        gamma              = args.gamma,
        lr                 = args.lr,
        epochs             = args.epochs,
        target_layers      = args.layers,
        adaptive_bandwidth = True,
        rank_annealing     = args.rank_anneal,
    )

    print(f"  Mode:       {args.mode.upper()}")
    print(f"  Rank:       {args.rank}  [paper: 4]")
    print(f"  Particles:  {args.particles}  [paper: 5]")
    print(f"  Epochs:     {args.epochs}  [paper: 7]")
    print(f"  Batch:      {args.batch_size}")
    print(f"  Backbone:   {'CLIP ViT-B/32' if args.use_clip else 'SimpleBackbone'}\n")

    # Build system
    ensemble, trainer, evaluator = BellaFactory.build(
        backbone, config, device,
        mode=args.mode, total_steps=total_steps)

    # Checkpoint manager and early stopping
    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_manager = CheckpointManager(args.save_dir)
    early_stop   = EarlyStopping(
        patience  = args.patience,
        save_path = f"{args.save_dir}/best.pt",
        min_delta = 0.01,
    )

    # Resume from checkpoint if requested
    start_epoch = 0
    if args.resume:
        epoch_num, ckpt = ckpt_manager.resume_epoch()
        if ckpt is not None:
            trainer.ensemble.load_state_dict(ckpt["ensemble_state"])
            trainer._step = ckpt.get("step", 0)
            start_epoch   = epoch_num
            early_stop.best_acc = ckpt.get("val_acc", 0.0)
            print(f"[Resume] Continuing from epoch {start_epoch}\n")

    # Training
    history     = []
    nan_total   = 0
    batch_total = 0
    stopped_early = False

    print(f"[Train] Starting from epoch {start_epoch+1}/{args.epochs}\n")

    for epoch in range(start_epoch, args.epochs):
        ensemble.train()
        ep_losses = []
        ep_nan    = 0

        for batch_idx, (x, y) in enumerate(train_loader):
            m = trainer.step(x, y)
            batch_total += 1
            lv = m.get("loss", float("nan"))

            if math.isnan(lv) or math.isinf(lv):
                ep_nan    += 1
                nan_total += 1
            else:
                ep_losses.append(lv)

            if batch_idx % 50 == 0:
                bw = m.get("bandwidth", 0.0)
                lr = m.get("lr", args.lr)
                ls = f"{lv:.4f}" if not math.isnan(lv) else "NaN"
                print(f"  Ep {epoch+1}/{args.epochs} | "
                      f"Batch {batch_idx:>4}/{len(train_loader)} | "
                      f"Loss: {ls:<8} | "
                      f"lr: {lr:.2e} | "
                      f"bw: {bw:.4f}",
                      end="\r")

        # Validation
        ensemble.eval()
        correct = total = 0
        with torch.no_grad():
            for xv, yv in val_loader:
                out   = ensemble.predict(xv.to(device))
                preds = out["pred"].cpu()
                correct += (preds == yv).sum().item()
                total   += yv.size(0)

        val_acc  = 100.0 * correct / total
        avg_loss = (sum(ep_losses)/len(ep_losses)
                    if ep_losses else float("nan"))
        bw_now   = m.get("bandwidth", 0.0)

        nan_str = f" | NaN={ep_nan}" if ep_nan > 0 else ""
        ra_str  = (f" | r_eff={trainer.rank_sched.effective_rank():.1f}"
                   if args.rank_anneal and trainer.rank_sched else "")

        print(f"\nEpoch {epoch+1}/{args.epochs} | "
              f"loss={avg_loss:.4f} | "
              f"val_acc={val_acc:.2f}% | "
              f"bw={bw_now:.4f}"
              f"{ra_str}{nan_str}")

        history.append({
            "epoch":       epoch+1,
            "loss":        avg_loss if not math.isnan(avg_loss) else None,
            "val_acc":     val_acc,
            "nan_batches": ep_nan,
            "bandwidth":   bw_now,
        })

        # Save epoch checkpoint (safe against interruptions)
        ckpt_manager.save_epoch(
            trainer, epoch+1, val_acc, avg_loss, bw_now)

        # Early stopping check
        should_stop = early_stop(val_acc, trainer, epoch+1)
        if should_stop:
            stopped_early = True
            break

    # Final evaluation
    print(f"\n[Eval] Running final test evaluation...")
    best_path = f"{args.save_dir}/best.pt"
    if os.path.exists(best_path):
        trainer.load(best_path)
        print(f"[Eval] Loaded best model (val_acc={early_stop.best_acc:.2f}%)")
    results = evaluator.evaluate(test_loader)
    evaluator.print_table(results)

    # Paper comparison
    if args.use_clip:
        diff = results.get("accuracy", 0) - 97.57
        sign = "+" if diff >= 0 else ""
        print(f"  Paper (SVGD, n=5, r=4): 97.57%")
        print(f"  Our result:              {results.get('accuracy',0):.2f}%")
        print(f"  Difference:              {sign}{diff:.2f}%\n")

    # NaN report
    nan_pct = 100 * nan_total / max(batch_total, 1)
    if nan_total == 0:
        print(f"[NaN] ZERO NaN batches in {batch_total} steps ✓")
    else:
        print(f"[NaN] {nan_total}/{batch_total} ({nan_pct:.1f}%) NaN")

    if stopped_early:
        print(f"[EarlyStopping] Stopped at epoch {early_stop.best_epoch} "
              f"with best val_acc={early_stop.best_acc:.2f}%")

    # Save results
    output = {
        "fixes_applied": [
            "Fix1: scheduler after optimizers",
            "Fix2: B noise 1e-4",
            "Fix3: permissive bandwidth clamp",
            "Fix4: warmup inside BellaTrainer",
            "T4-Fix: kernel truncated to 8192 dims",
        ],
        "features": {
            "early_stopping":  f"patience={args.patience}",
            "checkpointing":   "every epoch",
            "resume":          str(args.resume),
        },
        "settings": {
            **vars(args),
            "backbone": "CLIP ViT-B/32" if args.use_clip else "SimpleBackbone",
        },
        "device":   str(device),
        "nan_summary": {
            "total_nan_batches": nan_total,
            "total_batches":     batch_total,
            "nan_pct":           round(nan_pct, 2),
        },
        "early_stopping": {
            "triggered":   stopped_early,
            "best_epoch":  early_stop.best_epoch,
            "best_val_acc":early_stop.best_acc,
            "patience":    args.patience,
        },
        "training_history":  history,
        "test_results":      {k: v for k, v in results.items()
                              if isinstance(v, (int, float))},
        "best_val_acc":      early_stop.best_acc,
        "trainable_params":  ensemble.count_trainable(),
        "backbone_params":   ensemble.count_backbone(),
        "cost_ratio_pct":    round(ensemble.param_cost_ratio()*100, 4),
    }

    path = f"{args.save_dir}/results.json"
    with open(path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n[Done] Results       → {path}")
    print(f"[Done] Best val_acc  → {early_stop.best_acc:.2f}%")
    print(f"[Done] Best epoch    → {early_stop.best_epoch}")
    print(f"[Done] Checkpoints   → {args.save_dir}/checkpoint_epoch_XX.pt")
    print(f"[Done] NaN batches   → {nan_total}")
    print(f"[Done] Cost ratio    → {output['cost_ratio_pct']:.3f}%")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="BELLA — T4 GPU + CPU (Doan et al., AAAI 2025)")
    p.add_argument("--mode",       default="ensemble",
                   choices=["svgd","ensemble"])
    p.add_argument("--rank",       type=int,   default=4)
    p.add_argument("--particles",  type=int,   default=5)
    p.add_argument("--gamma",      type=float, default=0.01)
    p.add_argument("--epochs",     type=int,   default=7)
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--batch-size", type=int,   default=32)
    p.add_argument("--layers",     default="all",
                   choices=["all","attn","proj","fc"])
    p.add_argument("--rank-anneal", action="store_true")
    p.add_argument("--use-clip",   action="store_true")
    p.add_argument("--save-dir",   default="./results")
    # New features
    p.add_argument("--patience",   type=int,   default=3,
                   help="Early stopping patience (epochs). Default=3")
    p.add_argument("--resume",     action="store_true",
                   help="Resume from last checkpoint")
    main(p.parse_args())
