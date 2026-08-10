<h1 align="center">XAT-SR: Uncertainty-Gated Attribution Control Fields for Intervention-Verifiable Super-Resolution</h1>

<p align="center"><em>Explainability wired directly into attention — verified causally, not just visualised.</em></p>

<p align="center">
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.0%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)
</p>

<hr>

## 🔍 About

XAT-SR is a Restormer-based single image super-resolution model that builds explainability into the attention mechanism itself rather than adding it as a post-hoc layer. It derives a learned attribution control field X from feature saliency, spatial structure, and reconstruction uncertainty, uses it to modulate query and key projections inside dedicated XATMDTA blocks, and verifies its causal role through a deletion-insertion faithfulness protocol rather than relying on visualisation alone.

## 📊 Results

### Benchmark PSNR/SSIM (x4)

| Dataset  | PSNR  | SSIM   |
|---------:|:-----:|:------:|
| Set5     | 32.19 | 0.9095 |
| Set14    | 28.75 | 0.8121 |
| BSD100   | 28.41 | 0.7462 |
| Manga109 | 30.45 | 0.9132 |

### Attribution Faithfulness (ABC metric, Set5)

| Method                 | ABC Deletion ↑ | ABC Insertion ↑ |
|:-----------------------|:--------------:|:---------------:|
| Grad-CAM               | 1.913          | 1.431           |
| Integrated Gradients   | 0.463          | 1.107           |
| Attention Rollout      | 0.552          | 0.579           |
| LAM (CVPR 2021)        | 4.113          | 3.188           |
| **XAT-SR (Ours)**      | **4.238**      | **1.104**       |

## 🖼️ Visualisations

<div align="center">
	<img src="figures/xat_framework_proof.png" alt="framework" width="100%" />
	<p>Qualitative reconstruction across Set14, BSD100 and Manga109</p>
</div>

<div align="center">
	<img src="figures/xat_v4_visualisation.png" alt="visualisation" width="100%" />
	<p>SR output, X control field, and intervention difference map</p>
</div>

<div align="center">
	<img src="figures/xat_v4_attention_analysis.png" alt="attention" width="100%" />
	<p>Attribution-modulated attention shift analysis</p>
</div>

## 📁 Repository Structure

```
XAT-SR/
├── xat_sr_v4.ipynb                  # Main training notebook (ImageNet, 150 epochs)
├── xat_component_ablation.ipynb     # Signal component ablation (A / S / U configs)
├── vanilla_restormer_baseline.ipynb # Vanilla Restormer-SR baseline (no XAT)
├── attribution_comparison.ipynb     # Grad-CAM / IG / LAM / Rollout vs XAT-SR
├── xat_sr_revision.ipynb            # Sensitivity analysis and λu=0 ablation
└── figures/                         # All visualisations and figures
```

## ⚙️ Requirements

```
Python >= 3.10
PyTorch >= 2.0
torchvision
scikit-image
numpy
Pillow
matplotlib
tqdm
```
