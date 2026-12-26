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
| **Visual AntMaze** *(core navigation)* | L2, `SlowHead`, `GCBC`, `AWR`, `VF_quasi`, **3-level H-JEPA (73.3%)** | `conf50` success ↑ (`d=3`, plus long-range `d=5, 7`) | **Flat 1-level LeWM + `cem_hilp` hits `84.0 ± 3.1%`** (`cem_gcivl` `81.3 ± 2.7%`) vs `cem_l2` `0.0%`, AWR `41.3–43.3%`, `gd_vf_quasi` `56.7%`, and H-JEPA `73.3%`. At **`d=5` (s42)**: `cem_hilp` `60.0%` > `cem_gcivl` `44.0%` > AWR `8–10%` > `SlowHead`/`L2` `0–2%`. In flight: policy-warm CEM (`d=3, 5, 7`), matched-HP `VF_quasi`, `RnC` projector. |
| **OGBench Cube** *(core manipulation)* | L2, `GCBC`, `AWR`, `VF_quasi`, H-JEPA | `conf50` & held-out `val50` success ↑ | **AWR policies hit `100.0%` (`hilp`), `99.3%` (`gcivl`)** on `val50`, while pure planning gets `cem_l2` `56.0 ± 3.1%` > `cem_hilp` `39.3 ± 2.4%` > `gd_l2` `31.3%` > `vf_quasi` `25.3%`. Matched replanning (`rh=1`, s42) stays `44–56%`. In flight: **2×2 Proposal vs. Imagination Gap** ablation (`policy-warm CEM` × `--pred-p`) + `RnC` projector. |
| **Push-T** *(multimodal manipulation)* | L2, `GCBC`, `AWR`, `VF_quasi`, H-JEPA | `conf50` success ↑ | **`gd_vf_quasi` hits `48.0 ± 2.0%`** vs `gd_l2` `35.3 ± 10.3%`, `cem_l2` `24%` (s42). Standard unimodal MSE AWR policies collapse (`0–3.3%`; early-stopped 3k-step control `0–4%` conf) due to action multimodality. In flight: `RnC` projector. Next: multimodal (diffusion/flow) policy baseline. |
| **OGBench `cube-double`** *(multi-step manipulation)* | AWR policies, L2 CEM, Policy-warm CEM + value | Multi-cube goal success ↑ | `TBD`. Priority next benchmark: tests whether policy proposal + world model + value beats pure AWR policies when manipulation requires multi-step sequencing. |
| **DROID** *(real-world robotics)* | Flat LeWM L2, H-JEPA, AWR, Policy-warm CEM + cost head | Trajectory / planning metrics ↑ | `TBD`. Required to match full H-JEPA benchmark coverage. |
| **RoboCasa** *(stretch / large-scale manipulation)* | Reactive policy heads, L2 planning, Policy-warm CEM + cost head | Closed-loop task success ↑ | `TBD`. Target stretch benchmark (textless goal-image atomic/composite tasks). |

---

## 4. Core Scientific Hypotheses & Falsification Gates

- **H1 (Navigation vs. Manipulation Asymmetry):** Long-horizon navigation around obstacles is bottlenecked by *global topological credit assignment* (where value-guided planning beats both L2 and model-free AWR policies), whereas short-horizon contact-rich manipulation is bottlenecked by *local action discovery* (where AWR policies outperform Gaussian-sampled planning) and *multimodal action averaging* (where MSE AWR fails on Push-T while planning succeeds).
- **H2 (Proposal Bottleneck vs. Imagination Gap / Actor Divergence):** On Cube, the gap between 100% AWR policy success and ~39% value-guided CEM decomposes cleanly into the **Proposal Bottleneck** (POPLIN) and **Imagination Gap / Actor Divergence** (LOOP). *Gate:* 2×2 controlled ablation (`policy-warm CEM` × rollout-augmented TD `--pred-p`) on Cube `conf50` (3 seeds, in flight).
- **H3 (Flat Frozen JEPA + Modular Value Beats Multi-Level Hierarchy):** A flat 1-level frozen LeWM paired with a post-hoc value head and CEM outperforms 3-level H-JEPA on Visual AntMaze (already confirmed at `d=3`: 84.0% vs 73.3%) and extends to long-range `d=5` and DROID without needing hierarchical predictor training.
- **H4 (Non-RL Task-Relevant Cost Projector `p_φ`):** A projector trained without RL via Rank-N-Contrast (`‖p_φ(ẑ_t) − p_φ(z_g)‖₂`) recovers task-relevant geometry on frozen latents and improves over raw L2 planning on manipulation, while revealing where temporal/topological RL values remain necessary (navigation around walls). *Gate:* 3-env evaluation (`AntMaze`, `Push-T`, `Cube`, in flight).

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
  - Upcoming PR (`feat/policy-warm-cem-and-imagination-gap`): policy-warm-started CEM + 2×2 Proposal vs. Imagination Gap results.
