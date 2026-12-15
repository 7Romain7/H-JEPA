# PSC X2025 : coûts de planification sur un world model JEPA

Ce dépôt réunit le code et les comptes rendus de notre projet scientifique
collectif. Il part d'un fork de [H-JEPA](docs/README_H-JEPA.md) dont nous
reprenons le code.

## Le sujet

Un world model JEPA encode chaque image en un vecteur appelé latent, puis prédit
le latent qui suivra une suite d'actions. Pour atteindre un goal donné sous forme
d'image, le planner cherche la suite d'actions dont le latent prédit à la fin est
le plus proche du latent du goal. Cette proximité est le coût de planification,
qui vaut par défaut la distance L2 entre les deux latents.

Nous cherchons si un autre coût planifie mieux quand tout le reste est fixé. Le
world model est gelé, ce qui veut dire que ni son encodeur ni son prédicteur ne
sont réentraînés. Le planner garde lui aussi ses réglages d'origine. Une tête de
coût est un petit réseau entraîné sur les latents gelés pour remplacer le L2 ou
s'y ajouter.

## D'où vient la question

Wang et al. ([Temporal Straightening for Latent Planning](https://arxiv.org/abs/2603.12231),
2026) partent du constat que les trajectoires encodées par un encodeur visuel
pré-entraîné sont souvent très courbes, si bien que la distance euclidienne entre
deux latents représente mal la distance géodésique le long des transitions
possibles. Ils ajoutent à l'entraînement conjoint de l'encodeur et du prédicteur
d'un JEPA un régulariseur de courbure qui redresse localement les trajectoires
latentes. D'après leurs expériences, ce redressement rapproche la distance
euclidienne de la distance géodésique et stabilise le planning par gradient, avec
un success rate nettement plus élevé sur leurs tâches d'atteinte de goal.

Destrade et al. ([Value-Guided Action Planning with JEPA World Models](https://arxiv.org/abs/2601.00844),
2025) façonnent eux aussi l'espace latent pendant l'entraînement, de sorte que
l'opposé de la fonction de valeur conditionnée au goal soit approché par une
distance ou une quasi-distance entre latents. Ils rapportent un planning
nettement meilleur qu'avec un JEPA standard sur des tâches de contrôle simples.

Comme ces deux travaux modifient l'entraînement du world model lui-même, nous
avons voulu savoir si un coût appris à part sur un world model gelé en retrouve
une partie des bénéfices. Ce cadre permet en outre de juger toutes les têtes sur
un même world model avec les mêmes tâches et le même planner. Le world model
gelé est LeWM (Maes et al., [LeWorldModel](https://arxiv.org/abs/2603.19312), 2026), un JEPA entraîné de bout
en bout depuis les pixels avec une loss de prédiction du latent suivant et un
régulariseur, SIGReg, qui pousse les latents vers une loi gaussienne.

## Les têtes de coût et leur origine

Les têtes sans label n'utilisent que les latents gelés et les actions des
trajectoires d'entraînement.

| Tête | Coût | Origine |
|---|---|---|
| `straight` | L2 dans un projecteur appris pour que les trajectoires y soient droites, régularisé par SIGReg | le redressement de Wang et al., appliqué ici à une tête sur des latents gelés au lieu du world model |
| `hilp` | distance dans une représentation où elle suit la distance temporelle entre états, c'est-à-dire le nombre minimal de pas pour aller de l'un à l'autre | représentation de Hilbert de Park et al. ([HILP](https://arxiv.org/abs/2402.15567), 2024) |
| `crl` | distance entre deux plongements appris par apprentissage contrastif sur les trajectoires | RL contrastif d'Eysenbach et al. ([2022](https://arxiv.org/abs/2206.07568)) |
| `gcivl` | opposé d'une valeur conditionnée au goal, apprise par régression d'expectile avec la récompense « goal atteint » | GCIVL tel que l'implémente OGBench (Park et al., [2024](https://arxiv.org/abs/2410.20092)), dérivé d'IQL (Kostrikov et al., [2021](https://arxiv.org/abs/2110.06169)) |
| `qrl` | valeur quasimétrique | QRL de Wang et al. ([2023](https://arxiv.org/abs/2304.01203)) |
| `steps` | régression du logarithme du nombre de pas entre deux états | proposition de notre part, comme forme la plus simple de distance temporelle |
| `slow` | L2 restreint aux directions du latent qui varient le moins d'un pas au suivant | proposition de notre part, sur le principe de l'analyse en composantes lentes |
| `knn` | L2 plus la distance du latent prédit au plus proche latent du jeu d'entraînement | proposition de notre part, pour garder le plan près des données |
| tête à query | distance sous une query qui désigne l'objet ou l'agent | écrite d'après une description de ConfigWM |

Les têtes `sup` et `geo` lisent l'état du simulateur, comme la
position de l'agent ou la longueur du plus court chemin dans le labyrinthe.
Elles indiquent ce qu'un meilleur coût peut espérer et ne comptent pas comme
résultats sans label. Le préfixe `sum:` additionne le L2 et une tête.

## Résultats en bref

Sur Visual AntMaze, des têtes sans label battent nettement le L2 sur un jeu de
tâches réservé à la confirmation, où la tête `hilp` atteint 59,3 % contre 15,3 %
pour le L2. Sur Push-T et Cube aucune tête sans label ne bat encore le L2 de
façon confirmée. Le montage, le protocole, les chiffres, les limites et la façon de
refaire les runs sont dans [`resultats/`](resultats/README.md).

## Organisation du dépôt

| Chemin | Contenu |
|---|---|
| [`resultats/`](resultats/README.md) | comptes rendus d'expériences et fichiers bruts des runs |
| `h_jepa/cost_heads.py` | les têtes de coût, branchées dans `planning_eval.py` par l'option `++cost_head=` |
| `h_jepa/encode_latents.py`, `train_cost_head.py` | cache des latents gelés et entraînement des têtes |
| `h_jepa/cost_diagnostic.py`, `cost_probe.py` | diagnostic offline et linear probe |
| `h_jepa/scripts/cost_heads/job.sh` | point d'entrée de tous les jobs |
| `h_jepa/scripts/cost_heads/paired_table.py` | tableaux de planning et écart apparié au L2 |
| `stable_worldmodel/solver/cem.py` | planner CEM ajouté par nous |
| `docs/` | documentation du dépôt d'origine, en anglais |

## Code de départ

Le code d'entraînement et de planification vient de H-JEPA (Zhang, Terver et al.,
2026), lui-même construit sur LeWM et stable-worldmodel. Son
[README d'origine](docs/README_H-JEPA.md) décrit l'installation, les jeux de
données et l'entraînement des world models que nous gelons ensuite. Le tout reste
sous licence MIT (voir `LICENSE`).
