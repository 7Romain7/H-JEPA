# References

Banque d'articles liés au projet (coûts de planification et fonctions de valeur sur world models JEPA gelés).
Chaque dossier sous `paper/<slug>/` contient une fiche `SUMMARY.md` centrée sur la méthode, les résultats clés et le lien avec notre dépôt. Les PDF ne sont pas suivis par git (`paper/.gitignore`) ; `bash references/fetch_pdfs.sh` les télécharge localement depuis arXiv.

## 1. World models JEPA et planification guidée par la valeur / géométrie

| Dossier | Article | Lien avec le projet |
|---|---|---|
| [`value-guided-jepa/`](paper/value-guided-jepa/SUMMARY.md) | **Value-Guided Action Planning with JEPA World Models** (Destrade, Bounou, Le Lidec, Ponce, LeCun, 2026) — [arXiv:2601.00844](https://arxiv.org/abs/2601.00844) | Façonne l'encodeur JEPA par IQL (`VF` = HILP, `VF_quasi` = IQE) pour le planning MPPI ; `VF_quasi` bat `VF` et les JEPA standards ; Annexe 7.3 teste une séparation représentation prédictive / coût. Prédécesseur direct de notre approche post-hoc sur world model gelé. |
| [`temporal-straightening/`](paper/temporal-straightening/SUMMARY.md) | **Temporal Straightening for Latent Planning** (Wang et al., ICML 2026) — [arXiv:2603.12231](https://arxiv.org/abs/2603.12231) | Régulariseur de courbure `1 − cos(v_t, v_{t+1})` entraîné conjointement avec le world model pour conditionner le planning par gradient. Origine de notre tête `straight`. |
| [`le-wm/`](paper/le-wm/SUMMARY.md) | **LeWorldModel (LeWM)** (Maes et al., 2026) — [arXiv:2603.19312](https://arxiv.org/abs/2603.19312) | JEPA pixel bout-en-bout régularisé par SIGReg seul, latent `[CLS]` 192-d. Architecture des checkpoints gelés `<env>_lewm` utilisés dans toutes nos expériences. |
| [`h-jepa/`](paper/h-jepa/SUMMARY.md) | **H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning** (Zhang*, Terver*, Rabbat, LeCun, Balestriero, 2026) — [arXiv:2610.06805](https://arxiv.org/abs/2610.06805) | Code de départ du dépôt, checkpoints `<env>_lewm`, planner AdamW GD et protocole d'évaluation sur Push-T, Cube et Visual AntMaze. |
| [`td-jepa/`](paper/td-jepa/SUMMARY.md) | **TD-JEPA: Latent-predictive Representations for Zero-Shot Reinforcement Learning** (Bagatella, Pirotta, Touati, Lazaric, Tirinzoni, 2025) — [arXiv:2510.00739](https://arxiv.org/abs/2510.00739) | Prédiction latente par TD (successor features) pour le RL zero-shot sur OGBench / ExoRL depuis les pixels (à ne pas confondre avec Temporal-Distance JEPA `2607.25337`). |
| [`td-mpc2/`](paper/td-mpc2/SUMMARY.md) | **TD-MPC2: Scalable, Robust World Models for Continuous Control** (Hansen, Su, Wang, ICLR 2024) — [arXiv:2310.16828](https://arxiv.org/abs/2310.16828) | Référence canonique du couplage world model latent sans décodeur + valeur terminale TD + MPPI (entraînement conjoint avec récompenses, en contraste avec notre cadre JEPA gelé offline). |
| `svreg/` *(à résumer)* | **The Content–Geometry Tradeoff in World Models: When JEPA Learns Latent Maps (SVReg / Slow SVReg)** (Ren et al., 2026) — [arXiv:2611.35007](https://arxiv.org/abs/2611.35007) | Analyse le compromis contenu/géométrie en JEPA et introduit des canaux lents (*slow channels*) ; lien direct avec notre tête `slow` qui gagne +37 pts sur AntMaze. |
| `configwm/` *(à résumer)* | **ConfigWM** (Shen et al., 2026) — [arXiv:2610.27914](https://arxiv.org/abs/2610.27914) | Perception configurable par requête (InfoNCE + SIGReg). Inspiration de notre tête `query`. |

## 2. Méthodes GCRL offline (valeurs, quasimétriques, RL contrastif) et diagnostics

| Dossier | Article | Lien avec le projet |
|---|---|---|
| [`hilp/`](paper/hilp/SUMMARY.md) | **Foundation Policies with Hilbert Representations (HILP)** (Park, Kreiman, Levine, ICML 2024) — [arXiv:2402.15567](https://arxiv.org/abs/2402.15567) | Paramétrisation `V(z, g) = −‖φ(z) − φ(g)‖₂` entraînée par expectile TD (GCIVL). Notre meilleure tête sans label sur Visual AntMaze (59–65 % vs 15,3 % L2). |
| [`ogbench/`](paper/ogbench/SUMMARY.md) | **OGBench: Benchmarking Offline Goal-Conditioned RL** (Park et al., ICLR 2025) — [arXiv:2410.20092](https://arxiv.org/abs/2410.20092) | Environnements Cube et Visual AntMaze, implémentation de référence de GCIVL (dérivé d'IQL, [arXiv:2110.06169](https://arxiv.org/abs/2110.06169)) et des policies AWR de comparaison. |
| `qrl/` *(à résumer)* | **Optimal Goal-Reaching RL via Quasimetric Learning (QRL)** (Wang, Torralba, Isola, Zhang, ICML 2023) — [arXiv:2304.01203](https://arxiv.org/abs/2304.01203) | Quasimétrique IQE (`code/h_jepa/cost_heads.py:QRLHead`). |
| `crl/` *(à résumer)* | **Contrastive Learning as Goal-Conditioned RL (CRL)** (Eysenbach et al., NeurIPS 2022) — [arXiv:2206.07568](https://arxiv.org/abs/2206.07568) | Critique métrique contrastif (`CrlHead`), confirmé à 56–57 % sur Visual AntMaze. |
| `rankme/` *(à résumer)* | **RankMe: Assessing the Downstream Performance of Pretrained SSL Representations by Their Rank** (Garrido et al., ICML 2023) — [arXiv:2210.02885](https://arxiv.org/abs/2210.02885) | Métrique d'`effective_rank` utilisée pour détecter le collapse des projecteurs (`cost_heads.py:effective_rank`). |

## 3. Travaux récents (2026) sur les coûts de planning sur world model gelé

Articles concurrents / connexes à lire et situer dans la rédaction du papier :

- **Trajectory Reachability Metrics (TRM)** — [arXiv:2605.22164](https://arxiv.org/abs/2605.22164) : tête de reachability par paires comme coût terminal sur LeWM / PLDM gelé.
- **Temporal-Distance JEPA** — [arXiv:2607.25337](https://arxiv.org/abs/2607.25337) : coût temporel dirigé sur LeWM avec négatifs inter-trajectoires et cohérence de rollout.
- **Monotone Planning Costs** — [arXiv:2608.09073](https://arxiv.org/abs/2608.09073) : coût monotone sur DINO gelé ; montre que les négatifs temporels d'InfoNCE déforment la géométrie.
- **ARC-Bench** — [arXiv:2609.05461](https://arxiv.org/abs/2609.05461) : montre que le replanning en boucle fermée masque souvent un mauvais classement d'actions des coûts L2.
- **AnyGoal** — [arXiv:2610.26844](https://arxiv.org/abs/2610.26844) : généralisation des world models hors trajectoires expertes.

## Ajouter un article

1. Créer `references/paper/<slug>/SUMMARY.md` (auteurs, arXiv, TL;DR, méthode, résultats clés, lien avec le projet).
2. Ajouter l'entrée dans `references/README.md` et son ID arXiv dans `references/fetch_pdfs.sh`.
3. Lancer `bash references/fetch_pdfs.sh` pour récupérer le PDF en local (ignoré par git).
