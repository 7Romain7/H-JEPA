# TD-MPC2: Scalable, Robust World Models for Continuous Control

**Authors:** Nicklas Hansen, Hao Su, Xiaolong Wang (UC San Diego)
**Year:** 2024 (ICLR 2024; arXiv Oct 2023)
**arXiv:** [2310.16828](https://arxiv.org/abs/2310.16828)

## TL;DR
Implicit (decoder-free) latent world model jointly trained with dynamics prediction, reward prediction, and a TD-learned terminal value function `Q(z, a)` + policy prior, planned with MPPI in latent space. Scales cleanly across 104 continuous-control tasks (up to a 317M-parameter multi-task agent) with a single set of hyperparameters.

## Method
- **Components:** encoder `z = h(s)`, latent dynamics `z' = d(z, a)`, reward predictor `R(z, a)`, twin/ensemble TD value function `Q(z, a)`, and a policy prior `π(a | z)` (all trained jointly end-to-end without pixel reconstruction).
- **Planning (MPPI + terminal value + policy prior):** rolls out candidate action sequences (seeded by `π`) in latent space over a short horizon `H`, scoring trajectories by predicted cumulative reward plus the **terminal value** `γ^H Q(ẑ_H, a_H)`.
- **Key architectural/training tricks:** SimNorm on latents, LayerNorm + Mish MLPs, distributional cross-entropy (two-hot symlog) targets for rewards and Q-values.

## Relevance to Our Project
- **Canonical template for "latent world model + terminal value in MPC":** TD-MPC2 shows how a learned terminal value function lets short-horizon latent MPC solve long-horizon control tasks.
- **Key contrast with our setup:** TD-MPC2 trains the world model, reward head, and Q-function *jointly* with task rewards (and is known to struggle purely offline due to OOD action exploitation — e.g. in `stable-worldmodel` Push-T benchmarks). Our project studies the **reward-free, offline, frozen-JEPA** regime: can a post-hoc goal-conditioned value/cost head (`hilp`, `gcivl`, `vf_quasi`, `crl`) play the same terminal-cost role on top of a frozen LeWM?
