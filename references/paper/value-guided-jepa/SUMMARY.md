# Value-Guided Action Planning with JEPA World Models

**Authors:** Matthieu Destrade (École Polytechnique, ENS Paris), Oumayma Bounou (NYU), Quentin Le Lidec (NYU), Jean Ponce (ENS Paris, NYU), Yann LeCun (NYU)
**Year:** 2026 (World Modeling Workshop 2026; arXiv Dec 2025)
**arXiv:** [2601.00844](https://arxiv.org/abs/2601.00844)

## TL;DR
Shapes the latent representation space of a JEPA world model using an Implicit Q-Learning (IQL) goal-reaching loss so that the negative Euclidean distance (or an IQE quasimetric) between state embeddings approximates the optimal goal-conditioned value function `V*(s, g)`. Evaluated with MPPI planning on Wall and PointMaze, value-guided representations substantially outperform standard prediction-only JEPA (`pred_VCReg`, `pred_EMA`) and contrastive/regressive baselines.

## Method
- **Goal-conditioned value parameterization (HILP-style):** `V_θ(s, g) = −‖E_θ(s) − E_θ(g)‖₂` (variant `VF`), or replaced with an Interval Quasimetric Embedding (IQE, Wang & Isola 2022) `V_θ(s, g) = −d_IQE(E_θ(s), E_θ(g))` (variant `VF_quasi`).
- **Objective (Eq. 1):** Expectile TD loss on offline random trajectories `(s_t)` and goals `(g_n)` (trajectory end states + random batch states) with sparse reaching cost `−1_{s_t ≠ g_n}`:
  `L_VF(θ) = Σ L_τ²(−1_{s_t ≠ g_n} + γ V_{θ̄}(s_{t+1}, g_n) − V_θ(s_t, g_n))`
  where `L_τ²(x) = |τ − 1_{x < 0}| x²` and `θ̄` is stop-gradient.
- **Two training regimes ("Sep" vs joint):**
  - `Sep` (✓): train state encoder `E_θ` with `L_VF` alone first, then freeze `E_θ` and train the predictor with `L_pred`.
  - Joint (×): train encoder and predictor jointly with `L_VF + L_pred` (and optionally `+ L_VCReg`).
- **Architecture & planner:** 64×64 pixel observations (+ velocity on Maze), 2.2M conv-ResNet encoder (512-d latent), 1.3M MLP predictor (built on PLDM / Sobal et al. 2025). Planned with **MPPI** (2000 samples / H=96 on WS, 500 samples / H=100 on Maze).
- **Tuned hyperparameters (App. 7.3):** `γ = 0.98, τ = 0.80` for `VF`; `γ = 0.93, τ = 0.60` for `VF_quasi`. Both `γ` and `τ` close to 1 help up to an instability point where performance drops.

## Key Results (Table 2, MPPI planning success rate)
| Method | Sep | Wall-Small (WS) | Wall-Big (WB) | PointMaze |
|---|---:|---:|---:|---:|
| `pred_EMA` | × | 0.46 | 0.43 | 0.04 |
| `pred_VCReg` | ✓/× | 0.55 | 0.89 | 0.54 |
| `Contrastive` | ✓ | 0.49 | 0.59 | 0.50 |
| `Regressive` | ✓ | 0.54 | 0.57 | 0.46 |
| `VF` | ✓ | 0.63 | 0.94 | 0.49 |
| `VF_pred` | × | 0.55 | 0.75 | 0.49 |
| **`VF_quasi`** | ✓ | **0.71** | **0.96** | **0.63** |
| `VF_quasi_pred` | × | 0.61 | 0.85 | 0.43 |
| `VF_VCReg` | ✓ | 0.49 | 0.75 | 0.39 |

- **Main takeaways from ablations:**
  1. `VF_quasi` beats Euclidean `VF` on every environment, even when the true value function is symmetric (higher expressiveness eases optimization).
  2. **Adding `L_pred` or `L_VCReg` to `L_VF` consistently degrades planning** (`VF_quasi` 0.63 → `VF_quasi_pred` 0.43 on Maze).
  3. **Appendix 7.3 ("Separate predictive and planning representations"):** training two encoders — `pred_VCReg` for dynamics rollouts and `VF` for the planning cost — achieved 0.60 on WS (above `pred_VCReg` 0.55, slightly below `VF` 0.63).
  4. **Section 5 discussion:** value accuracy degrades for distant `(s, g)` pairs due to sparse triplet coverage and vanishing discounted gradients; the authors explicitly suggest hierarchical representation spaces as a remedy.

## Relevance to Our Project
- **Direct conceptual predecessor:** Destrade et al. train the *encoder* itself with IQL (`VF` = HILP objective, `VF_quasi` = IQE quasimetric) on simple 2D pixel envs and plan with MPPI. Our project asks the complementary question: **can we recover these gains post-hoc with a lightweight cost head on top of a frozen JEPA world model (`<env>_lewm`)**, on harder benchmarks (Push-T, OGBench Cube, Visual AntMaze), using gradient-based planning (AdamW GD) and CEM?
- **Actionable ideas to test from this paper:**
  - Their `VF_quasi` (IQE quasimetric trained with IQL expectile loss, as opposed to QRL's Lagrange-multiplier loss) beat Euclidean `VF` everywhere — worth comparing against our `hilp` and `qrl` heads.
  - Their `γ, τ` sensitivity curve (Fig. 3: `γ=0.93, τ=0.60` vs `γ=0.98, τ=0.80`) motivates checking lower `τ` (`0.6–0.7`) on Push-T and Cube.
  - Their Appendix 7.3 test is the closest analogue to our frozen-WM + cost-head setup, and only tested 1 environment (WS) without comparing across cost families or planners.
