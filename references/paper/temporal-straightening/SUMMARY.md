# Temporal Straightening for Latent Planning

**Authors:** Ying Wang, Oumayma Bounou, Gaoyue Zhou, Randall Balestriero, Tim G. J. Rudner, Yann LeCun, Mengye Ren (NYU, Brown, U. Toronto)
**Year:** 2026 (ICML 2026)
**arXiv:** [2603.12231](https://arxiv.org/abs/2603.12231)

## TL;DR
Adds a first-order curvature regularizer `L_curv = 1 − cos(v_t, v_{t+1})` (with `v_t = z_{t+1} − z_t`) to a JEPA world model trained jointly (encoder + predictor). Straighter latent trajectories make Euclidean latent distance a better proxy for geodesic distance and improve the conditioning of the gradient-descent planning Hessian, lifting GD planning success by 20–60% (open-loop) and 20–30% (MPC) over DINO-WM.

## Method
- Latent velocities `v_t = z_{t+1} − z_t`, `v_{t+1} = z_{t+2} − z_{t+1}`; curvature loss `L_curv = 1 − cos(v_t, v_{t+1})` (scale-invariant, first-order only).
- Joint loss: `L = L_pred + λ L_curv` (`λ = 0.1` default), with stop-gradient on target embeddings in `L_pred`.
- Theory (linear dynamics `z_{t+1} = A z_t + B a_t`): `ε`-straightness (`‖A − I‖₂ ≤ ε`) bounds the planning Hessian condition number, accelerating GD convergence.
- Long-horizon planning combines local spatial cost with a global aggregated-head cost: `L_plan = L_spatial + 0.1 L_agg`.
- Smoothness (`‖v_t‖²`) and temporal contrastive regularizers underperform straightening; strong smoothness collapses embeddings.

## Key Results
- Benchmarks: Wall, PointMaze (UMaze, Medium), Push-T (DINO-WM setup, 50 episodes × 3 seeds).
- DINOv2 patch + projector + `L_curv` (MPC, GD): Wall 90.7 → 100%, UMaze 81.3 → 100%, Medium 96.7 → 98.7%, Push-T 78.7 → 85.3%.
- ResNet from scratch collapses on Wall without straightening (6.7%) and recovers with it (100%).

## Relevance to Our Project
- Basis of our `straight` head (`--head straight`, with `--chord` and SIGReg).
- Key difference: Wang et al. straighten the world model **jointly** with `L_pred` (which prevents collapse). On a **frozen** world model, `1 − cos` alone can suffer dimensional collapse (mapping trajectories onto a line), so we add SIGReg and monitor RankMe effective rank.
- Our experiments test whether post-hoc straightening on frozen LeWM latents recovers the joint-training benefit (so far, it does not beat L2 on Push-T or Cube).
