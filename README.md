# Pisot-QB-RFPOpt — Planar Complex Pisot Fractal Sensing & Beurling-Calibrated Spectrum Design

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25150133.svg)](https://doi.org/10.5281/zenodo.25150133)

Official reproducible Python implementation and numerical benchmarks for the manuscript:  
**"Diophantine Quasi-Brillouin Riesz-Kernel Sensing and Beurling-Calibrated Sparse Recovery on Planar Pisot Self-Similar Measures with Dense Rotations"**  
**Author:** Magdoleen Mutseam Mudawi — Department of Mathematics, Sudan International University, Khartoum, Sudan  
**ORCID:** [0009-0002-7409-9835](https://orcid.org/0009-0002-7409-9835)

---

## Overview
Deterministic Fourier spectrum design for reconstructing sparse multiscale signals in $L^2(\mu)$ supported on planar self-similar fractal measures with irrational contractions and dense rotations ($\lambda = \theta^{-1} \in \mathbb{C}\setminus\mathbb{R}$, $\arg\theta \notin \pi\mathbb{Q}$) faces three coupled obstructions: collapse of exact lattice periodicity, tomographic singular-ray aliasing when $\dim_H(K) > 1$, and strict upper Beurling dimension contraction ($\dim_B(\Lambda) < \dim_H(K)$) under biased measure weights. This repository implements **Pisot-QB-RFPOpt**, built upon:

- **Diophantine Quasi-Brillouin Folding & Galois Envelope Theorem:** Exploits algebraic trace identities $\mathrm{Tr}_{\mathbb{Q}(\theta)/\mathbb{Q}}(\theta^m) \in \mathbb{Z}$ to establish depth-uniform exponential phase-dictionary decay $\mathcal{O}(\rho_{\mathrm{gal}}^r)$ governed by the contracting Galois conjugate $\rho_{\mathrm{gal}} = |\alpha| < 1$, while confining rescaled frequencies to a zero-free planar Quasi-Brillouin Disk $\mathcal{D}_{\mathrm{QBZ}}^{(n)}$.
- **Exact $\mathcal{O}(nq)$ Planar Complex Riesz-Product Identity & Tomographic Escape:** Collapses the $N \times N$ ($N = q^n$) Frobenius frame potential $\|A^*A\|_F^2$ into an $m \times m$ rotational Riesz-kernel sum without forming $N$-dimensional matrices, overcoming the $\dim_H(K) > 1$ coherence bottleneck of fixed-angle Radon ray designs.
- **Beurling-Calibrated Bandwidth Principle & Two-Stage Optimization:** Adapts the Quasi-Brillouin radius to the biased Beurling dimension drop, combining $\mathcal{O}(nqmM)$ golden-spiral Wynn–Fedorov Riesz-kernel exchange with continuous $\mathbb{R}^{2m}$ Log-Sum-Exp (LSE) L-BFGS minimax coherence polishing.

---

## Key Benchmark Highlights
- **Zero-Curve Avoidance & Frame Conditioning (Table 1, $N = 256, m = 64$):** Bounds $|\mathcal{F}(\mu)|^2 \ge 0.5266$, keeps whitened noise inflation near unity ($1.19\text{--}1.32$ vs. $>10^4$ for wideband 2D sampling), and prevents D-optimal central-lobe coherence collapse ($\mu_{\mathrm{coh}} \approx 0.35$ vs. $0.998$).
- **Solver-Agnostic 30-Trial Paired Recovery (Table 2, $N = 256, m = 58, s = 20, \mathrm{SNR} = 25\,\mathrm{dB}$):** Consistently outperforms baselines across **HTG-ADMM**, **Convex $\ell_1$ FISTA-LASSO**, and **OMP**, reducing mean relative $L^2(\mu)$ reconstruction error over Zero-Avoiding 2D Random sampling by **46.3%** on uniform cubic Pisot ($X^3+X^2+10X+1$), **73.4%** on biased Pisot ($\dim_B \le 0.6772 < \dim_H$), and **71.1%** on $X^3-X^2+7X-1$.
- **Large-Scale $\mathcal{O}(nq)$ Scalability & Ablation (Tables 3 & 4, up to $N = 4096$):** Completes deterministic offline spectrum synthesis in **1.89 s** at $N=1024$ ($26.8\%$ error reduction) and **5.30 s** at $N=4096$ ($27.8\%$ error reduction).

---

## Repository Contents
| File | Description |
|---|---|
| `pisot_qb_rfpopt_benchmark.py` | Complete standalone reproducible Python script generating Tables 1–4, Diophantine trace verification, and 300-DPI figures |
| `paper3_pisot_attractor_and_qbz.png` | Figure 1: Planar complex Pisot attractor ($\dim_H = 1.2089$), 2D Fourier mask zero valleys with Quasi-Brillouin disk, and 30-trial paired recovery comparison |
| `paper3_beurling_phase_transition.png` | Figure 2: Sample-complexity phase-transition curves comparing uniform ($\dim_B \le \dim_H$) and biased ($\dim_B < \dim_H$) planar complex Pisot regimes |

---

## Requirements & Reproduction
Requires Python 3.9+ (`numpy`, `scipy`, `matplotlib`):

```bash
python -m pip install numpy scipy matplotlib
python pisot_qb_rfpopt_benchmark.py
```

---

## Citation & Archival DOI
Archived permanently on Zenodo: [https://doi.org/10.5281/zenodo.25150133](https://doi.org/10.5281/zenodo.25150133)
