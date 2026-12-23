# TD-JEPA: Latent-predictive Representations for Zero-Shot Reinforcement Learning

**Authors:** Marco Bagatella, Matteo Pirotta, Ahmed Touati, Alessandro Lazaric, Andrea Tirinzoni (Meta FAIR / ETH Zurich)
**Year:** 2025
**arXiv:** [2510.00739](https://arxiv.org/abs/2510.00739)

## TL;DR
Uses temporal-difference (TD) latent prediction on offline, reward-free transitions to learn state and task encoders, a policy-conditioned multi-step latent predictor, and latent-space policies for zero-shot RL. Theoretically avoids collapse with proper initialization and recovers a low-rank factorization of long-term policy dynamics (successor features in latent space).

## Method
- Learns explicit state and task encoders alongside a policy-conditioned multi-step latent predictor via TD bootstrapping (generalizing 1-step JEPA prediction to multi-step discounted future distributions across policies).
- Recovers successor features in latent space, enabling zero-shot optimization of arbitrary downstream reward functions at test time without task-specific retraining.
- Evaluated across 13 ExoRL and OGBench datasets, including zero-shot RL from pixels across locomotion, navigation, and manipulation.

## Relevance to Our Project
- **Closely related value/JEPA coupling:** bridges JEPA latent prediction with TD-based long-horizon value / successor-feature representations on OGBench (including pixels).
- **Important naming distinction:** do not confuse **TD-JEPA** (Bagatella et al., `2510.00739`, successor features for zero-shot RL) with **Temporal-Distance JEPA** (`2607.25337`, directed temporal planning cost on frozen LeWM).
- Useful reference for positioning model-based planning with learned cost heads on a frozen JEPA world model against zero-shot TD-predictive latent RL.
