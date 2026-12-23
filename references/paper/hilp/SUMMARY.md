# Foundation Policies with Hilbert Representations (HILP)

**Authors:** Seohong Park, Tobias Kreiman, Sergey Levine (UC Berkeley)
**Year:** 2024 (ICML 2024)
**arXiv:** [2402.15567](https://arxiv.org/abs/2402.15567)

## TL;DR
Learns a Hilbert representation `φ(s) ∈ R^d` from reward-free offline trajectories using IQL expectile regression such that the Euclidean distance `‖φ(s) − φ(g)‖₂` approximates the optimal temporal distance (negative goal-conditioned value `−V*(s, g)`).

## Method
- Parameterizes `V(s, g) = −‖φ(s) − φ(g)‖₂` (two networks `φ_1, φ_2` + target networks `φ̄_1, φ̄_2` updated by EMA `τ_ema = 0.005`).
- Trains with the sparse goal-reaching IQL / GCIVL expectile TD loss (`r = 0` when `s = g`, `r = −1` otherwise; HER goal sampling: current / geometric future / random).
- Because distances are constrained to a Euclidean space, `φ(s)` preserves triangle inequality and yields a smooth, well-conditioned metric for both zero-shot RL and planning.

## Relevance to Our Project
- Exact objective of our **`hilp` head** (`HilpHead` in `code/h_jepa/cost_heads.py`), which is currently our **strongest label-free cost head on Visual AntMaze** (59.3–64.7% confirmation success vs 15.3% L2, matching supervised position oracles).
- Next benchmark to add: model-free **HILP policy extraction** (AWR on the same frozen latents and `φ`) as a reference against MPC planning with `HilpHead`.
