# LeWorldModel (LeWM)

**Authors:** Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, Randall Balestriero
**Year:** 2026
**arXiv:** [2603.19312](https://arxiv.org/abs/2603.19312)

## TL;DR
End-to-end pixel-based action-conditioned JEPA world model trained stably with only two loss terms: next-latent MSE prediction plus SIGReg (Sketched Isotropic Gaussian Regularizer). Needs no EMA, stop-gradient, pretrained encoder, pixel reconstruction, or reward; plans up to 48× faster than DINO-WM thanks to a compact single-vector `[CLS]` latent (192-d).

## Method
- **Architecture:** ViT-tiny encoder (~5M params) with a BN-MLP projector on `[CLS]` (192-d latent) + causal transformer predictor (~10M params) with zero-initialized AdaLN action conditioning.
- **Loss:** `L = ‖ẑ_{t+1} − z_{t+1}‖² + λ · SIGReg(Z)` (`λ = 0.1` default), where SIGReg applies the Epps–Pulley normality test along `M = 1024` random 1D projections per timestep `(T, B, d)`.
- **Planning:** CEM / GD MPC with squared L2 latent distance `‖ẑ_H − z_g‖²`.

## Key Results
- Push-T: 96% (vs DINO-WM 74% pixels-only / 92% with proprio, PLDM 78%, GCBC 75%).
- OGBench Cube: 74% (DINO-WM 86%, PLDM 65%); Reacher: 86%; Two-Room: 87%.
- Exhibits emergent temporal straightening without an explicit curvature loss.

## Relevance to Our Project
- The frozen world models in our repo (`<env>_lewm`, `num_levels: 1` checkpoints from H-JEPA) use this exact LeWM architecture and SIGReg objective (with proprio fusion on Visual AntMaze).
- SIGReg is also reused directly in our `straight` and `query` cost heads (`code/h_jepa/loss.py`) to prevent dimensional collapse.
