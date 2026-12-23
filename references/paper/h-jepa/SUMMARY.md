# H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning

**Authors:** Wancong Zhang*, Basile Terver*, Michael Rabbat, Yann LeCun, Randall Balestriero (NYU, AMI Labs, INRIA, Brown)
**Year:** 2026
**arXiv:** [2610.06805](https://arxiv.org/abs/2610.06805) · **Code:** [kevinghst/H-JEPA](https://github.com/kevinghst/H-JEPA)

## TL;DR
Trains a stack of action-conditioned JEPAs end-to-end at progressively coarser temporal strides (`s_ℓ = 2` in sim) using SIGReg as the sole anti-collapse regularizer. Top-down gradient-based planning (AdamW GD) uses higher-level rollouts as subgoals for lower levels, lifting Visual AntMaze success from 18.0% (flat LeWM) to 73.3% (3 levels) at lower planner compute.

## Method
- Each level `ℓ` encodes the previous level's latents (pointwise MLP, window `w_ℓ = 1`) and predicts macro-steps conditioned on pooled macro-actions.
- Top-down GD planning: top level optimizes terminal L2 cost to `z_g^(L)`; lower levels optimize toward upper-level subgoals.
- Ablations decompose hierarchical gains into (i) temporal decomposition vs (ii) measuring level-1 planning cost in the level-2 latent space (`l2_project`).

## Relevance to Our Project
- Our repository forks `kevinghst/H-JEPA` and freezes its published 1-level checkpoints (`<env>_lewm`, seeds 42, 43, 44) with the exact same AdamW GD planner and evaluation protocol (`code/h_jepa/config/eval/<env>_flat.yaml`).
- On Visual AntMaze, our label-free `hilp` cost head on the *flat* 1-level LeWM reaches 59.3–64.7% (from 15.3% L2), closing much of the gap toward H-JEPA's 3-level hierarchy (73.3%) purely through a better planning cost.
