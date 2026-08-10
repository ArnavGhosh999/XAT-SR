<h1 align="center">XAT-SR: Uncertainty-gated attribution control fields for intervention-verifiable single image super-resolution.</h1>


<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" />
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-orange" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
</p>

<hr>

## Overview

Transformer-based super-resolution models have made substantial progress on reconstruction fidelity, yet nearly all treat explainability as a post-hoc operation — a saliency map or attention visualisation computed after the forward pass, with no mechanism to verify whether the highlighted regions are causally responsible for the output. This leaves a structural gap between what a model produces and what can be honestly claimed about why it produced it.

XAT-SR closes this gap by deriving an attribution control field $X \in [0,1]^{H \times W}$ jointly from feature saliency $A$, a structural spatial prior $S$, and reconstruction uncertainty $U$, then injecting $X$ directly into the query and key projections of a dedicated XATMDTA attention block. Because disabling $X$ recovers the unmodified Restormer backbone exactly, the causal contribution of the field can be measured through direct intervention rather than post-hoc correlation — the standard deletion-insertion faithfulness protocol applied to the field's own masking rather than to input pixels.

<hr>

## Method

XAT-SR operates in two feedforward passes. Pass 1 runs the backbone with $X \equiv 0$ to produce an initial estimate $I_{SR}^{(0)}$. Pass 2 computes $A$, $S$, and $U$ from $I_{SR}^{(0)}$ (detached from the computation graph), assembles the control field, and re-runs the backbone with $X$ active to produce the final output $I_{SR}^{X}$.

**Attribution control field**

$$X = \sqrt{\,\mathcal{N}\!\left(\sigma\!\left(\tau\,(\alpha A + \gamma S)\right)\cdot(1 - U)\right) + \varepsilon}$$

The $(1 - U)$ term suppresses $X$ in regions of high reconstruction uncertainty, concentrating attribution signal where the initial estimate is already reliable. Learnable scalars $\alpha \in [0.5, 2.0]$ and $\gamma \in [0.01, 0.5]$ are clamped throughout training.

**Query and key modulation inside XATMDTA**

$$q_X = \hat{q} \odot \bigl(1 + \tanh(\tilde{X})\bigr), \qquad k_X = \hat{k} \odot \bigl(1 + 2X + 0.1X\bigr)$$

where $\tilde{X} = X - \bar{X}$ is mean-centred. The query modulation controls the direction of attention redistribution; the key modulation controls its magnitude. Setting $X \equiv 0$ recovers standard MDTA exactly.

**Uncertainty-alignment training objective**

$$\mathcal{L}_{ux} = -\,\mathbb{E}\!\left[\,U_{sr} \cdot \bigl|I_{SR}^{X} - I_{SR}^{\emptyset}\bigr|\,\right]$$

This encourages the attribution-driven output shift to concentrate in regions the network itself reports as uncertain, coupling the explanatory signal to the reconstruction difficulty map.

**Intervention sensitivity metric**

$$\text{InterventionD} = \mathbb{E}_{p}\!\left[\bigl|I_{SR}^{X}(p) - I_{SR}^{\emptyset}(p)\bigr|\right] \times 100\%$$

A higher InterventionD indicates that the control field is more causally consequential to the output. The uncertainty-stratified ratio $\text{hiU/loU}$ measures whether this effect concentrates in high-uncertainty regions as intended.

<hr>

## Results

**Benchmark performance** — PSNR (dB) / SSIM at $\times 4$ upscaling, Y-channel, 4-pixel border crop.

| Method | Set5 | Set14 | BSD100 | Manga109 |
|---|---|---|---|---|
| Vanilla Restormer (baseline) | 31.92 / 0.9043 | 28.46 / 0.7960 | 28.14 / 0.7286 | 29.89 / 0.9084 |
| **XAT-SR (ours)** | **32.19 / 0.9095** | **28.75 / 0.8121** | **28.41 / 0.7462** | **30.45 / 0.9132** |

XAT-SR outperforms the byte-identical vanilla baseline on every benchmark and metric, isolating the reconstruction gain as a contribution of the XAT mechanism rather than any difference in training schedule, loss design, or output head architecture.

**Attribution faithfulness** — area-between-curves (ABC) metric against a random-pixel control on Set5. Higher is better. Deletion ABC is the primary metric.

| Method | Deletion ↑ | Insertion ↑ |
|---|---|---|
| Grad-CAM | 1.913 | 1.431 |
| Integrated Gradients | 0.463 | 1.107 |
| Attention Rollout | 0.552 | 0.579 |
| LAM (Gu & Dong, CVPR 2021) | 4.113 | 3.188 |
| **XAT-SR (Ours)** | **4.238** | 1.104 |

XAT-SR achieves the highest deletion faithfulness among all compared methods, confirming that the control field identifies genuinely more causally consequential regions than gradient-based post-hoc attribution.

**Component ablation** — InterventionD and hiU/loU across signal configurations.

| Configuration | PSNR (dB) | InterventionD (%) | hiU/loU |
|---|---|---|---|
| $U$ only | 28.94 | 4.81 | 2.26 |
| $A$+$U$ | 28.95 | 5.92 | 2.33 |
| $S$+$U$ | 29.29 | 3.47 | 2.91 |
| $A$ only | 29.09 | 9.43 | 2.55 |
| $S$ only | 29.17 | 9.26 | 2.65 |
| $A$+$S$ | 29.15 | 10.33 | 2.62 |
| no-$\mathcal{L}_{ux}$ ($A$+$S$+$U$, $\lambda_{ux}=0$) | 29.32 | 3.22 | 3.22 |
| Full (150ep, reference) | 30.05 | 14.50 | 2.57 |

Removing $\mathcal{L}_{ux}$ collapses InterventionD from ~10% to 3.22% while PSNR remains comparable, confirming that the training objective rather than the architectural signal injection drives the causal attribution behaviour.

<hr>

## Visualisations

<p align="center">
  <img src="figures/xat_framework_proof.png" width="100%">
  <br>
  <em>Qualitative SR results across Set14, BSD100, and Manga109 with the X control field and intervention difference map.</em>
</p>

<p align="center">
  <img src="figures/xat_v4_visualisation.png" width="100%">
  <br>
  <em>Full qualitative grid: LR input, bicubic, XAT-SR output, HR ground truth, feature saliency A, uncertainty U, X control field, and intervention map.</em>
</p>

<p align="center">
  <img src="figures/xat_v4_attention_analysis.png" width="100%">
  <br>
  <em>Attribution-modulated attention shift across all heads in the XATMDTA bottleneck blocks.</em>
</p>

<p align="center">
  <img src="figures/xat_faithfulness_curves.png" width="100%">
  <br>
  <em>Deletion and insertion faithfulness curves against random-region controls across Set5, Set14, and BSD100.</em>
</p>

<hr>

## Repository Structure

```
XAT-SR/
├── xat_sr_v4.ipynb                   # Primary training notebook — ImageNet subset, 150-epoch schedule
├── xat_component_ablation.ipynb      # Signal component ablation across A / S / U configurations
├── vanilla_restormer_baseline.ipynb  # Identical-hyperparameter Restormer baseline without XAT
├── attribution_comparison.ipynb      # Faithfulness comparison: Grad-CAM, IG, LAM, Attention Rollout
├── xat_sr_revision.ipynb             # Sensitivity sweep and λ_ux = 0 ablation
└── figures/                          # All generated visualisations
```

<hr>

## Requirements

```
python >= 3.10
torch >= 2.0
torchvision
scikit-image
numpy
Pillow
matplotlib
tqdm
```
