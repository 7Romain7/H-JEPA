# Related Work & RL / Control Literature Grounding

This document formalizes our empirical findings in the context of Model-Based RL, optimal control, offline Goal-Conditioned RL (GCRL), and representation learning, providing the verified citations for Section 2 of the paper.

---

## 1. Planning with Frozen Latent World Models and JEPAs

Joint-Embedding Predictive Architectures (**JEPA**; LeCun, 2022) learn action-conditioned dynamics purely in latent space without pixel reconstruction decoders, avoiding wasted capacity on task-irrelevant visual details. Recent world models in this family include **DINO-WM**, **LeWM**, and **H-JEPA** (hierarchical multi-level JEPA planning). Most existing JEPA planners default to raw latent L2 distance `‖ẑ_t − z_g‖₂` as the planning cost, which is myopic around obstacles and sensitive to task-irrelevant latent dimensions.

Closest to our work are recent efforts attaching learned value or temporal-distance heads to frozen JEPA world models:
- **TD-JEPA** (`arXiv:2510.00739`): learns temporal-distance representations over JEPA latents for goal-conditioned planning.
- **Value-Guided JEPA** (`arXiv:2601.00844`): trains a quasimetric value function (`VF_quasi`) on top of frozen JEPA representations and plans with it.
- **Temporal Straightening**: encourages smooth, linear latent trajectories so that Euclidean distance aligns better with temporal progress.

Our work extends this line by (i) benchmarking directly against model-free GCRL policies trained on the *exact same* frozen latents, (ii) diagnosing why value-guided planning underperforms on contact-rich manipulation while excelling on navigation, and (iii) comparing RL value heads against non-RL task-relevant projectors `p_φ`.

---

## 2. Policy-Guided Planning and the Proposal Bottleneck

In continuous control with narrow contact manifolds (such as grasping and pushing in OGBench Cube), sampling action sequences from an isotropic Gaussian prior (standard CEM or MPPI) often fails to discover valid interaction trajectories within a finite rollout budget.

- **POPLIN** (Wang & Ba, ICLR 2020, `arXiv:1906.08649`, *Exploring Model-based Planning with Policy Networks*): directly identifies this **Proposal Bottleneck** in model-based planning and demonstrates that initializing or parameterizing MPC action proposals with a learned policy network dramatically improves continuous-control performance over pure action-space CEM.
- **TD-MPC2** (Hansen et al., ICLR 2024, `arXiv:2310.16828`): combines MPPI planning with policy-generated proposal trajectories and a learned terminal value function in latent space. Unlike TD-MPC2, which co-trains its encoder and dynamics model with value, reward, and policy gradients (implicit MBRL), we apply policy-warm-started CEM strictly post-hoc on a frozen, task-agnostic JEPA world model.

---

## 3. Off-Policy Value Functions under Online Planning: The Imagination Gap / Actor Divergence

Even when a value function achieves near-100% accuracy on real encoded states `z_t` (as our `HILP` and `GCIVL` value heads do on Cube when extracted via AWR), optimizing that same value function over *imagined* rollouts `ẑ_t` can degrade sharply.

- **LOOP** (Sikchi, Zhou, Held, CoRL 2021, `arXiv:2008.10066`, *Learning Off-Policy with Online Planning*): formally characterizes this exact failure mode as **Actor Divergence**. Because an off-policy value function is trained on the offline dataset (or actor) distribution while an online planner actively searches for high-value action sequences, the planner drives imagined trajectories off the training manifold into regions where the value function overestimates unrealistic states. LOOP introduces *Actor Regularized Control* (ARC) to keep planned trajectories close to the policy support.
- **MBPO** (Janner et al., NeurIPS 2019, `arXiv:1906.08253`) and **MOPO** (Yu et al., NeurIPS 2020, `arXiv:2005.13239`): analyze compounding model rollout error and offline model exploitation when optimizing policies or plans inside learned dynamics models.
- **VAML** (Farahmand et al., AISTATS 2017, `arXiv:1611.00877`, *Value-Aware Loss Function for Model Learning*): formalizes the objective mismatch between a dynamics model learned without value awareness and its downstream use for value optimization.

Our 2×2 controlled ablation on Cube (`policy-warm CEM` × rollout-augmented TD training `--pred-p`) cleanly separates the **Proposal Bottleneck** (POPLIN) from **Actor Divergence / Imagination Gap** (LOOP) in the strictly frozen JEPA setting.

---

## 4. Offline GCRL, Navigation vs. Manipulation, and Action Multimodality

- **OGBench** (Park et al., 2024), **GCIVL** (Goal-Conditioned Implicit V-Learning), and **HILP** (Hilbert Foundation Policies): establish strong offline goal-conditioned value and distance learning methods. In long-horizon navigation with obstacles (Visual AntMaze `d=3, 5`), global value propagation resolves non-convex shortest-path topology where Euclidean latent distance and linear Slow Feature Analysis (`SlowHead`) walk into walls.
- **AWR** (*Advantage-Weighted Regression*) and **Diffusion Policy** (Chi et al., RSS 2023, `arXiv:2303.04137`): standard offline GCRL policies extract actions via AWR-weighted MSE regression using a deterministic unimodal MLP. While highly effective on largely unimodal manipulation (OGBench Cube), unimodal MSE regression collapses on multimodal tasks such as **Push-T** (where pushing from the left or right are both valid modes, causing MSE to average them into an invalid intermediate action). Trajectory-level planning on a world model avoids mode averaging because it evaluates and commits to a single coherent rollout at a time.

---

## 5. Non-RL Task-Relevant Cost Projectors and Metric Learning

An alternative to RL value learning is to keep the cost purely geometric by learning a lightweight projector `p_φ` on top of frozen JEPA representations `z = E_θ(o)` that retains only task-relevant factors and discards distractors, then planning with `‖p_φ(ẑ_t) − p_φ(z_g)‖₂` (following LeCun's *Cost Module* framing).

- **Rank-N-Contrast (RnC)** (Zha, Cao, Son, Yang, Katabi, NeurIPS 2023 Spotlight, `arXiv:2210.01189`): learns continuous representations by contrasting samples ordered by their target-space distance, preserving global distance rankings without discretizing continuous task variables.
- Comparing `RnC` projectors against offline RL value heads (`HILP`, `GCIVL`, `VF_quasi`) directly tests when a purely task-relevant metric suffices (manipulation geometry) versus when Bellman / topological backup is indispensable (long-horizon obstacle navigation).
