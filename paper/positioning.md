# Positioning Statement

## 1. Position Relative to Model-Based RL (MBRL)

A natural reviewer question is: *how does planning with a learned value head and proposal policy on a JEPA world model differ from standard Model-Based RL (MBRL)?*

Classic MBRL spans two main families, both of which couple world-model training to task objectives or pixel reconstruction:

1. **Implicit / Value-Equivalent MBRL** (e.g., **MuZero**, **TD-MPC**, **TD-MPC2** `arXiv:2310.16828`, **PWM**): the encoder and latent dynamics model are trained end-to-end with gradients from the reward predictor, value function, and/or policy. While highly effective for single- or fixed-suite RL, the resulting latent dynamics are shaped by the task reward and cannot be reused strictly frozen for unseen tasks or objectives without retraining.
2. **Pixel-Reconstruction MBRL** (e.g., **PlaNet**, **DreamerV3**): the world model is partly task-agnostic because it is anchored by an image reconstruction objective, yet it still typically co-trains a reward head that backpropagates task gradients into the latent state and spends model capacity reconstructing task-irrelevant visual details.

**Our regime (Strictly Frozen JEPA + Modular Post-Hoc Task Heads):**
We study a **decoder-free, reward-free, offline-pretrained, and strictly frozen JEPA world model** (`E_θ`, `F_ψ`). Zero gradients from rewards, values, or policies ever enter the encoder or predictor. All task specialization lives in lightweight post-hoc modules attached on top of frozen latents:
- a **cost / value module** (`HILP`, `GCIVL`, `VF_quasi`, or a non-RL task-relevant projector `p_φ`) for global guidance, and
- an optional **proposal policy** (*policy-warm-started CEM*) for contact-rich action discovery.

This directly instantiates LeCun's modular *World Model + Cost Module + Configurator* architecture: one shared, task-agnostic visual dynamics model serves arbitrary downstream objectives without ever unfreezing the backbone.

---

## 2. Position Relative to Concurrent Frozen-JEPA & GCRL Work

| Family / Method | Decoder-Free WM | Strictly Frozen WM (0 task grads) | No Multi-Level Hierarchy Needed | Handles Global Navigation (Walls) | Handles Multimodal Actions (Push-T) | Resolves Proposal + Imagination Bottlenecks |
|---|---|---|---|---|---|---|
| **Implicit MBRL** (TD-MPC2, MuZero) | Yes | No (value/policy/reward grads) | Yes | Yes | Partial | Yes (co-trained) |
| **Pixel MBRL** (DreamerV3, PlaNet) | No (pixel decoder) | Partial (co-trained reward head) | Yes | Yes | Partial | Partial |
| **Model-Free GCRL** (GCIVL-AWR, HILP-AWR) | N/A | Yes (on frozen latents) | Yes | Weak at long range (`d=5`) | No (MSE averages modes) | N/A (no planner) |
| **H-JEPA** (hierarchical L2 planning) | Yes | Yes | No (3 levels required) | Moderate (`73.3%` AntMaze) | Moderate | No (L2 cost only) |
| **Value-Guided JEPA** (`2601.00844`) | Yes | Yes | Yes | Strong when HP-matched (`85.3%` AntMaze `d=3`) | Good (`48.0%` GD Push-T) | No (no policy proposal or 2×2 diagnosis) |
| **Ours (Frozen JEPA + Modular Cost & Proposal)** | **Yes** | **Yes** | **Yes (flat 1-level)** | **SOTA (`94.0%` d=3, `72.0%` d=5, `36.0%` d=7)** | **Strong (`66.0%` Flow-CEM `hilp`, `78.0%` `RnC`)** | **Yes (2×2 diagnosis + policy-warm CEM + non-RL `p_φ`)** |

---

## 3. Core Contributions (Target Paper Claims)

1. **Controlled Empirical Synthesis on Strictly Frozen JEPA Latents:** First apples-to-apples multi-seed comparison across model-free GCRL policies (`GCBC`, `AWR`), L2 planning, linear slow features (`SlowHead`), offline RL value heads (`GCIVL`, `HILP`, `VF_quasi`), and non-RL task-relevant projectors (`Rank-N-Contrast`) on the exact same frozen flat LeWM checkpoints.
2. **Formal Diagnosis of the Navigation vs. Manipulation Asymmetry:** We connect our empirical findings to the RL/control literature, showing that pure value-guided planning on frozen world models fails on contact-rich manipulation due to two separable mechanisms: the **Proposal Bottleneck** (**POPLIN**) and the **Imagination Gap / Actor Divergence** (**LOOP**), whereas standard MSE AWR policies fail on multimodal manipulation (**Diffusion Policy**) and long-horizon obstacle navigation.
3. **Flat Frozen World Model + Modular Heads Beats Hierarchy:** A single-level frozen JEPA world model with a modular value head and CEM outperforms 3-level H-JEPA on Visual AntMaze while using substantially less planning compute than gradient-based planning.
4. **Unified Modular Solution (RL and Non-RL Costs + Policy Warm-Start):** Combining policy-warm-started CEM with modular cost heads bridges manipulation and navigation without unfreezing the world model, and we systematically compare RL value heads against a non-RL task-relevant projector `p_φ` (`‖p_φ(ẑ_t) − p_φ(z_g)‖₂`).
