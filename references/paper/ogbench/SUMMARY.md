# OGBench: Benchmarking Offline Goal-Conditioned RL

**Authors:** Seohong Park, Kevin Frans, Benjamin Eysenbach, Sergey Levine (UC Berkeley, Princeton)
**Year:** 2025 (ICLR 2025)
**arXiv:** [2410.20092](https://arxiv.org/abs/2410.20092)

## TL;DR
Standard benchmark suite and reference implementations for offline goal-conditioned RL across locomotion (`AntMaze`, `HumanoidMaze`) and manipulation (`Cube`, `Scene`, `Puzzle`), comparing GCBC, GCIVL, GCIQL, QRL, CRL, and HIQL under unified protocols.

## Key Methods Reused Here
- **GCIVL (Goal-Conditioned Implicit V-Learning):** learns `V(s, g)` from offline trajectories using HER goal sampling (20% current, 50% geometric future `k ~ Geom(1 − γ)`, 30% random), sparse reward `r ∈ {−1, 0}`, twin value networks with target EMA, and expectile regression (`τ = 0.9`). Policy extracted via AWR.
- **QRL (Quasimetric RL, Wang et al. 2023, [arXiv:2304.01203](https://arxiv.org/abs/2304.01203)):** learns an asymmetric IQE quasimetric `d(φ(s), φ(g))` via a constrained optimization (push random pairs apart subject to 1-step distance ≤ 1).
- **CRL (Contrastive RL, Eysenbach et al. 2022, [arXiv:2206.07568](https://arxiv.org/abs/2206.07568)):** symmetric InfoNCE between state `φ(s)` and geometric-future goal `ψ(g)`.

## Relevance to Our Project
- Provides two of our three main environments (**OGBench Cube** and **Visual AntMaze**) and the reference formulations for our `gcivl`, `hilp`, `qrl`, and `crl` cost heads (`code/h_jepa/train_cost_head.py`).
- Also defines the standard **GCIVL / HILP AWR policy baselines** we plan to add to our results tables to diagnose Cube and compare model-based planning against model-free offline GCRL on the same frozen latents.
