# Research Plan: Modular Cost Heads and Policy-Guided Planning on Frozen JEPA World Models

**Working title (TBD):** *Task-Agnostic World Models Need Modular Task Heads: Diagnosing Proposal and Imagination Bottlenecks in Frozen JEPA Planning*

## 1. Vision & Core Thesis

Build a **clean, modular planning recipe on top of a strictly frozen, decoder-free, reward-free JEPA world model** (encoder `E_θ`, predictor `F_ψ`) that beats both **model-free offline GCRL policies** and **hierarchical JEPA planners (H-JEPA)** across navigation and manipulation benchmarks.

Rather than backpropagating task rewards, values, or policy gradients into the world model (as in implicit MBRL) or building multi-level hierarchical world models, we attach lightweight **post-hoc task heads** to frozen flat JEPA latents:
1. A **global cost / value head** (`HILP`, `GCIVL`, `VF_quasi`, or a non-RL task-relevant projector `p_φ`) to provide non-myopic, obstacle-aware guidance.
2. An optional **proposal policy** (*policy-warm-started CEM*) to resolve action-discovery bottlenecks in contact-rich manipulation without sacrificing multi-step planning or multimodal trajectory optimization.

---

## 2. Unified Modular Recipe

All experiments share a **single flat (`num_levels=1`), strictly frozen LeWM world model** per environment (3 independent WM seeds: 42, 43, 44):

- **Frozen World Model (`E_θ`, `F_ψ`):** Offline-pretrained, decoder-free, reward-free JEPA encoder and action-conditioned latent predictor. Zero gradients from rewards, values, or policies ever update `E_θ` or `F_ψ`.
- **Post-Hoc Cost / Value Heads (small MLPs on frozen `z`):**
  - *Offline RL value / distance heads:* `GCIVL`, `HILP`, `VF_quasi` (`arXiv:2601.00844`), trained on frozen encoded latents (with optional rollout-augmented TD training `--pred-p` to close the Imagination Gap).
  - *Non-RL task-relevant projector `p_φ` (LeCun Cost Module track):* trained by continuous metric learning (**Rank-N-Contrast**, `arXiv:2210.01189`) to isolate task-relevant factors, with planning cost `‖p_φ(ẑ_t) − p_φ(z_g)‖₂`.
  - *Baselines:* raw latent L2 distance, linear Slow Feature Analysis (`SlowHead`), and supervised state oracles (`sup_tout`, `sup_obj`, `sup_xy`).
- **Model-Free Policy Baselines (same frozen latents):** `GCBC` and `AWR` (`GCIVL-AWR`, `HILP-AWR`, `VF_quasi-AWR`) acting directly on `(z_t, z_g)`.
- **Planners:** Derivative-free **CEM** (with optional **policy warm-start** injecting policy-rolled-out action proposals) and gradient-based **AdamW GD**.

---

## 3. Benchmark Scope & Audited Status

**Ambition:** Establish a clear new SOTA by beating both model-free baselines and H-JEPA across all H-JEPA benchmarks (**Visual AntMaze**, **Push-T**, **OGBench Cube**, **DROID**), and scale to multi-step manipulation (**OGBench `cube-double`** and, if compute permits, **RoboCasa-365**).

| Domain | Baselines & Targets | Headline Metric | Audited Status (3 seeds unless noted) |
|---|---|---|---|
| **Visual AntMaze** *(core navigation)* | L2, `SlowHead`, `GCBC`, `AWR`, `VF_quasi`, **3-level H-JEPA (73.3%)** | `conf50` success ↑ (`d=3`, plus long-range `d=5, 7`) | **Flat 1-level LeWM + `pwcem_hilp_g95` hits `94.00 ± 2.00%`** (`92, 98, 92`) and `pwcem_gcivl_g95` **`90.67 ± 1.33%`**, beating Gaussian CEM `hilp` (`84.00 ± 3.06%`), matched-HP `cem_vf_quasi_g95_e90` (`85.33 ± 3.71%`), non-RL `cem_rnc_xy` (`83.00 ± 3.00%`, 2s), 3-level H-JEPA (`73.3%`), AWR (`41.33%`), and L2 (`0.0%`). At **`d=5` (2s)**: `pwcem_hilp_g95` **`72.00 ± 2.00%`** > `cem_rnc_xy` `50.00 ± 8.00%` > `cem_hilp` `49.0%` > AWR `10%`. At **`d=7` (2s)**: `pwcem_hilp_g95` **`36.00 ± 4.00%`** (`40, 32`) where every prior method scored `0–2%`. |
| **OGBench Cube** *(core manipulation)* | L2, `GCBC`, `AWR`, `VF_quasi`, H-JEPA | `conf50` & held-out `val50` success ↑ | **2×2 Proposal vs. Imagination Gap complete (3 seeds `conf50`):** Gaussian CEM `hilp` `39.33 ± 2.40%` → `+pred05` `50.00 ± 2.31%` (`+10.7 pp`) → `pwcem_hilp` `96.67 ± 0.67%` (`+57.3 pp`) → **`pwcem_hilp_pred05` `100.00 ± 0.00%`** (`100, 100, 100`). **Synergy control with weak `GCBC` (`37.33 ± 4.81%`):** `pwcem_gcbc_hilp_pred05` **`76.67 ± 7.69%`**, `pwcem_gcbc_l2` `76.67 ± 5.70%` (proves planning-over-policy synergy without the 100% AWR ceiling). Non-RL `RnC`: `cem_rnc_tout` `52.67 ± 1.76%`, `pwcem_rnc_tout` **`99.33 ± 0.67%`**. |
| **Push-T** *(multimodal manipulation)* | L2, `GCBC`, `AWR`, `Flow-BC`, `VF_quasi`, H-JEPA | `conf50` success ↑ | **Matched 3-seed `conf50` 3-module ablation complete:** standalone `pol_flow_bc` `0.00 ± 0.00%`, `pol_flow_awr_vfq` `2.00 ± 2.00%` (covariate shift, not only unimodal MSE); `cem_l2` `4.67 ± 1.76%` → `pwcem_flow_l2` `10.67 ± 3.71%`; `cem_vf_quasi` `43.33 ± 6.67%` → `pwcem_flow_vf_quasi` `50.00 ± 3.46%`; `cem_hilp` `52.67 ± 4.67%` → **`pwcem_flow_hilp_g95` `66.00 ± 1.15%`** (`66, 64, 68`, **3.5× faster than GD** `302s` vs `1047s`, vs `gd_vf_quasi` `48.0%`). Non-RL `RnC`: **`gd_rnc_tout` `78.00 ± 1.15%`** (`78, 80, 76`, vs `gd_rnc_obj` `16%` s42 and `gd_l2` `35.3%`). |
| **OGBench `cube-double`** *(multi-step manipulation)* | AWR policies, L2 CEM, Policy-warm CEM + value | Multi-cube goal success ↑ | `TBD`. Priority next benchmark: tests whether policy proposal + world model + value beats pure AWR policies when manipulation requires multi-step sequencing. |
| **DROID** *(real-world robotics)* | Flat LeWM L2, H-JEPA, AWR, Policy-warm CEM + cost head | Trajectory / planning metrics ↑ | `TBD`. Required to match full H-JEPA benchmark coverage. |
| **RoboCasa** *(stretch / large-scale manipulation)* | Reactive policy heads, L2 planning, Policy-warm CEM + cost head | Closed-loop task success ↑ | `TBD`. Target stretch benchmark (textless goal-image atomic/composite tasks). |

---

## 4. Core Scientific Hypotheses & Falsification Gates

- **H1 (Navigation vs. Manipulation Asymmetry):** Long-horizon navigation around obstacles is bottlenecked by *global topological credit assignment* (where value-guided planning beats both L2 and model-free AWR policies), whereas short-horizon contact-rich manipulation is bottlenecked by *local action discovery* (where AWR policies outperform Gaussian-sampled planning) and *multimodal action averaging* (where MSE AWR fails on Push-T while planning succeeds).
- **H2 (Proposal Bottleneck vs. Imagination Gap / Actor Divergence) — CONFIRMED:** On Cube, the gap between AWR policy and Gaussian value-guided CEM decomposes cleanly: fixing Imagination Gap (`--pred-p 0.5`) yields `+10.7 pp` (`39.3% → 50.0%`), fixing Proposal Bottleneck (`pwcem`) yields `+57.3 pp` (`39.3% → 96.7%`), and both reach `100.0 ± 0.0%`. Using weak `GCBC` (`37.3%`) as proposal confirms true planning-over-policy synergy (`76.7%`).
- **H3 (Flat Frozen JEPA + Modular Value Beats Multi-Level Hierarchy) — CONFIRMED:** Flat 1-level frozen LeWM + `pwcem_hilp_g95` reaches `94.0%` (`d=3`, vs 3-level H-JEPA `73.3%`), `72.0%` (`d=5`), and `36.0%` (`d=7`, where all prior methods scored `0–2%`).
- **H4 (Non-RL Task-Relevant Cost Projector `p_φ`) — CONFIRMED (with clean RL boundary):** Rank-N-Contrast (`‖p_φ(ẑ_t) − p_φ(z_g)‖₂`, trained on task-relevant state factors) reaches `78.0%` on Push-T (`gd_rnc_tout` vs `35.3%` L2; `obj`-only `16%` confirms agent+object factors are both needed), `99.3%` on Cube (`pwcem_rnc_tout`), and `83.0%` on AntMaze `d=3`, while trailing RL value propagation on long-horizon obstacle navigation (`d=5`: `50.0%` vs `72.0%`).

---

## 5. Sibling Doc Map & Active PR Stack

- **Positioning & MBRL framing:** [positioning.md](positioning.md)
- **RL & control literature grounding:** [related_work.md](related_work.md)
- **Paper summary cards:** `../references/README.md` (PR #2)
- **Full experiment logs:** `../resultats/README.md`
- **PR stack on `7Romain7/H-JEPA`:**
  - PR #1 (`perf/planning-and-cost-heads`): 1.8× eager / >3× compiled planning speedups + `SumHead`/RNG bugfixes.
  - PR #2 (`docs/references-bank`): `references/` paper bank.
  - PR #3 (`feat/gcrl-policy-baseline`): model-free GCRL policy baselines (`GCBC`, `AWR`) + `VFQuasiHead` + audited 3-seed tables.
  - PR #4 (this PR, `docs/paper-foundation`): `paper/` scientific foundation docs.
  - PR #5 (`feat/policy-warm-cem-and-imagination-gap`): policy-warm-started CEM + rollout-augmented TD (`--pred-p`) + audited 3-seed Cube 2×2, GCBC synergy, and AntMaze `d=3/5/7` results.
  - PR #6 (`feat/rnc-projector-and-flow-policy`): non-RL Rank-N-Contrast cost projector `p_φ` + Push-T Multimodal Flow-Matching proposal policy (`LatentFlowActor`) + audited 3-seed tables.
