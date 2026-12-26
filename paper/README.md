# Paper Foundation (`paper/`)

This folder holds the living scientific foundation for our paper on **modular planning cost functions and policy-guided planning on top of strictly frozen JEPA world models**.

## Documents

- [research_plan.md](research_plan.md): Vision, unified modular recipe, benchmark scope and audited 3-seed status table, scientific hypotheses, and falsification gates.
- [positioning.md](positioning.md): Concise positioning relative to Model-Based RL (implicit/value-equivalent MBRL and pixel-reconstruction MBRL), model-free GCRL, H-JEPA, and concurrent frozen-JEPA value methods (`2601.00844`, `2510.00739`).
- [related_work.md](related_work.md): Literature synthesis grounding our empirical findings in RL and optimal control (POPLIN, LOOP / Actor Divergence, TD-MPC2, MBPO, MOPO, VAML, Diffusion Policy, OGBench / HILP / GCIVL, Rank-N-Contrast).

## Working Conventions

- **Audited numbers only:** every score reported here comes from verified multi-seed runs (or is explicitly tagged as single-seed or `TBD`).
- **Single source of truth:** raw experiment logs and full tables live in `resultats/README.md` and the PR descriptions; this folder synthesizes claims, positioning, and open gates.
- **References bank:** full paper summary cards and arXiv PDF fetch scripts live in `references/` (PR #2).
