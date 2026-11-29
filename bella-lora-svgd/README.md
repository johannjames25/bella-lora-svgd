# Bella reimplementation (Bayesian LoRA on CIFAR-10)

Term paper project for my Deep Learning course, M.Tech CSE (AI).

## About

Bayesian deep learning means training a distribution over network weights instead of a single set, so the
model can say how unsure it is. Two common ways to do it are deep ensembles and SVGD (Stein Variational
Gradient Descent). Both keep several copies of the network, called particles, and average their predictions.
That gets expensive fast with big pre-trained models like CLIP, because every particle is a full copy.

Bella gets around this by keeping one frozen pre-trained model and making each particle a small LoRA adapter
(a low-rank weight update, ΔW = BA) on top of it. In this project I reimplemented it for CIFAR-10 with a
CLIP ViT-B/32 backbone, using the paper's settings: 5 particles, LoRA rank 4, repulsion strength γ = 0.01.
I then compared the methods on accuracy, calibration, corrupted images (CIFAR-10-C), and out-of-distribution
detection.

Paper: Doan et al., *Bayesian Low-Rank LeArning (Bella): A Practical Approach to Bayesian Neural Networks*,
arXiv:2407.20891, 2024.

## The method

Bella starts from a pre-trained model with weights $\theta_0$ and gives each particle its own low-rank update:

$$\theta_i = \theta_0 + \Delta W_i = \theta_0 + B_i A_i, \qquad B_i \in \mathbb{R}^{d_1 \times r},\; A_i \in \mathbb{R}^{r \times d_2},\; r \ll d_1, d_2$$

so a layer costs $r(d_1 + d_2)$ trainable numbers per particle instead of $d_1 d_2$.
Predictions are averaged over the $n$ particles (Bayesian model averaging):

$$p(y \mid x, \mathcal{D}) \approx \frac{1}{n} \sum_{i=1}^{n} p(y \mid x, \theta_0 + B_i A_i)$$

The particles are either trained independently (Bella ensemble) or with SVGD, which adds a repulsion term
so they don't all end up at the same solution:

$$\theta_i \leftarrow \theta_i + \epsilon\, \hat{\phi}(\theta_i), \qquad \hat{\phi}(\theta_i) = \frac{1}{n} \sum_{j=1}^{n} \Big[ k(\theta_j, \theta_i)\, \nabla_{\theta_j} \log p(\theta_j \mid \mathcal{D}) + \gamma\, \nabla_{\theta_j} k(\theta_j, \theta_i) \Big]$$

In Bella the kernel is an RBF kernel on the low-rank updates, with the bandwidth $h$ set by the median heuristic:

$$k_{ij} = \exp\left( - \frac{\lVert B_i A_i - B_j A_j \rVert_F^2}{h} \right)$$

For uncertainty I use the standard split of predictive entropy (Depeweg et al., 2018) into an epistemic part,
the mutual information between the prediction and the particles, and an aleatoric part:

$$\mathcal{H}\big[\bar{p}(y \mid x)\big] = \mathcal{I}(y; \theta \mid x) + \frac{1}{n} \sum_{i=1}^{n} \mathcal{H}\big[p(y \mid x, \theta_i)\big]$$

## First version (May 2026)

I first reimplemented the paper on 9 May 2026, on a Colab T4 and then a DGX A100. The official code is a few
scripts, so I rewrote it as classes (config, particle, SVGD, ensemble, trainer, evaluator) and reproduced the
CIFAR-10 SVGD experiment. I also added two extensions:

1. Adaptive kernel bandwidth: the SVGD kernel width is recomputed every step with the median heuristic.
2. Uncertainty decomposition: predictive entropy split into epistemic (mutual information) and aleatoric parts.

It used 5 particles, rank 4, 7 epochs, batch size 32, learning rate 1e-4, with LoRA on every linear layer.
These are the results from my presentation:

| Metric | Version 1 | Paper |
|---|---|---|
| Accuracy % | 95.58 | 97.57 |
| ECE % | 4.60 | ~1.0 |
| MCE % | 41.07 | ~26 |
| Brier | 0.0691 | ~0.32 |
| AUROC % | 93.54 | – |
| MI, correct / wrong predictions | 0.0079 / 0.0771 | – |

When I went back over this version later, I found three problems. The model had no classification head:
it trained the 512-dim CLIP embedding directly as a 512-class softmax, so the calibration numbers above aren't
valid even though the accuracy is. To avoid running out of memory, the SVGD repulsion was computed on only
the first 8,192 numbers of one layer's ΔW. And with the open_clip version I used, the adapters attached to
attention `out_proj` never ran. The code is in `bella_v1/`.

## Second version (November 2026)

I rebuilt the implementation with help from Claude, an AI assistant. I used it to go through my first version
and the official code and to rewrite the notebook. I ran everything on a Kaggle T4 on 29 Nov 2026 (about
2.5 hours in total) and pushed it here the same day.

What changed in training:

- a frozen CLIP zero-shot head built from class-name prompts, instead of no head
- the SVGD kernel computed exactly on ΔW for all layers, as in the paper's appendix
- LoRA only on the MLP layers (`c_fc`, `c_proj`) of all 12 blocks, like the official code: 368,640 parameters per particle
- one shared backbone in memory instead of one copy per particle
- AdamW with lr 1e-3, weight decay 0.1, 200 warmup steps then cosine decay
- 3 epochs, batch size 64, mixed precision, horizontal flips, 45k train / 5k validation images

Both extensions from the first version are still in: the kernel bandwidth is recomputed every step with
the median heuristic, and every method reports total, epistemic (MI) and aleatoric uncertainty.

I trained four variants with 5 particles each:

- `ensemble`: five independent LoRAs, no repulsion
- `svgd_param`: SVGD with the kernel on the raw LoRA weights (what the official code does)
- `svgd_delta`: SVGD with the kernel on ΔW (the paper's equation)
- `svgd_func`: SVGD with the kernel on predicted probabilities (my addition)

I also added a zero-shot CLIP baseline, temperature scaling, CIFAR-10-C (7 corruptions × 5 severities,
generated with the constants from the official script), OOD tests against CIFAR-100 and SVHN, and paired
significance tests between methods.

## Results

Compared with the paper (CIFAR-10, one seed):

| | Paper | Mine |
|---|---|---|
| Bella SVGD accuracy % | 97.57 ± 0.38 | 98.25 |
| Bella ensemble accuracy % | 97.32 ± 0.37 | 98.21 |
| Single model accuracy % | 96.86 ± 0.43 | 97.97 |
| Bella SVGD ECE % | ~1 | 0.53 |
| Bella ensemble ECE % | 1.4 | 0.43 |
| Trainable parameters (5 particles) | 1.84M | 1.84M |
| CIFAR-10-C mean accuracy, SVGD % | 83.77 | 84.11 |

All variants:

| | zero-shot | ensemble | svgd_param | svgd_delta | svgd_func |
|---|---|---|---|---|---|
| Accuracy % | 93.27 | 98.21 | 98.29 | 98.25 | 98.34 |
| NLL | 0.220 | 0.055 | 0.054 | 0.054 | 0.055 |
| ECE % | 1.70 | 0.43 | 0.44 | 0.53 | 0.43 |
| CIFAR-10-C accuracy % | 73.84 | 84.18 | 84.01 | 84.11 | 84.05 |
| OOD AUROC vs CIFAR-100 (MI) | – | 95.10 | 95.39 | 95.96 | 94.90 |
| OOD AUROC vs SVHN (MI) | – | 96.56 | 97.06 | 97.49 | 96.23 |
| Particle disagreement % | 0 | 1.31 | 1.27 | 1.32 | 1.43 |

![reliability diagrams](results/cifar10/figs/reliability.png)
![accuracy under corruption](results/cifar10/figs/cifar10c.png)

The full table and per-image outputs are in `results/cifar10/`.

## What I found

My numbers are close to the paper's and a little higher. The parameter count is exactly the same, and
calibration is better. I think the accuracy gap comes from the training setup rather than the method: in the
official code the learning-rate schedule only reaches the last particle's optimizer, so the other four train
at a constant rate, and I also used flips. I haven't tested which of these matters.

Most of the gain comes from fine-tuning. Zero-shot CLIP gets 93.27% and every LoRA variant gets about 98.2–98.3%.
The four variants are statistically tied: no pair differs significantly (McNemar p ≥ 0.08), and 131 of the
roughly 170 errors per method are the same images. Averaging the 5 particles adds 0.2–0.4 points on clean
images and about 1.3 on corrupted ones, and halves the ECE of a single particle.

SVGD with the paper's kernel gave the best OOD detection using mutual information, about 0.9 AUROC points
above the plain ensemble on both CIFAR-100 and SVHN. When I looked at the trained adapters, 98.6% of its
weight change was in a single layer, the MLP `c_proj` of block 10. So the particles end up far apart in
weight space but still agree on almost every clean test image. Plain confidence was a better OOD score than
mutual information for every method, which also points to the particles being too similar.

## Conclusion

Bella reproduces well. With LoRA particles, a 5-particle Bayesian ensemble on CLIP trains on one free T4,
with the same parameter count and similar accuracy and calibration to the paper. What I couldn't confirm is
that SVGD beats a plain ensemble. In my run they are tied, and SVGD's only gain is a small improvement in OOD
detection that seems to come from one layer. Most of the benefit here comes from averaging the particles.

## Limitations

- Only one seed, so differences below about 0.15 points are noise.
- 3 epochs at batch size 64 instead of the official 7 epochs at 128.
- γ was not tuned.
- CIFAR-10-C is 7 of the 15 corruptions on 2,000 test images, not the official files.
- The paper doesn't define its Brier score or AUROC, so I didn't compare those.
- No full fine-tuning baseline.
- Only CIFAR-10 has been run. The notebook also supports CIFAR-100.

## Running it

Open `notebooks/BELLA_Fixed_and_Extended.ipynb`, set `DATASET` to `'cifar10'` or `'cifar100'` at the top,
and run all cells. To redo the statistics from the saved results:

```bash
pip install -r requirements.txt
python analysis/analyse.py results/cifar10
```

## Files

```
notebooks/          notebook I ran (CIFAR-10, CIFAR-100)
results/cifar10/    results table, per-method JSON, figures
analysis/           significance tests and weight analysis
bella_v1/           first version (May 2026)
```

## References

- Paper: Doan et al., *Bayesian Low-Rank LeArning (Bella): A Practical Approach to Bayesian Neural Networks*, [arXiv:2407.20891](https://arxiv.org/abs/2407.20891)
- Official Bella code: [github.com/BNN-Bella/BNN-Bella](https://github.com/BNN-Bella/BNN-Bella)
- Liu and Wang, *Stein Variational Gradient Descent*, NeurIPS 2016
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022
- Depeweg et al., *Decomposition of Uncertainty in Bayesian Deep Learning*, ICML 2018
- open_clip: [github.com/mlfoundations/open_clip](https://github.com/mlfoundations/open_clip)

```bibtex
@article{doan2024bella,
  title   = {Bayesian Low-Rank LeArning (Bella): A Practical Approach to Bayesian Neural Networks},
  author  = {Doan, Bao Gia and Shamsi, Afshar and Guo, Xiao-Yu and Mohammadi, Arash and Alinejad-Rokny, Hamid and Sejdinovic, Dino and Teney, Damien and Ranasinghe, Damith C. and Abbasnejad, Ehsan},
  journal = {arXiv preprint arXiv:2407.20891},
  year    = {2024}
}
```
