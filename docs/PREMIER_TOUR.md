# Premier tour des têtes de coût : synthèse

État au 1er décembre 2026.

Le premier tour a évalué les mêmes têtes de coût sur deux world models gelés, le
niveau 1 du H-JEPA à deux niveaux et LeWM à plat. Ce document réunit les
résultats des deux montages, dont le détail est dans
[`COST_HEADS.md`](COST_HEADS.md) pour H-JEPA et
[`COST_HEADS_LEWM.md`](COST_HEADS_LEWM.md) pour LeWM. Les chiffres sont des
moyennes sur les seeds 42, 43 et 44 du world model, suivies de l'erreur standard
quand elle est donnée.

## Montages

| Point | H-JEPA, niveau 1 | LeWM |
|---|---|---|
| World model gelé | `pusht_hjepa_l2` | `pusht_lewm`, `cube_lewm` |
| Environnements | Push-T | Push-T et OGBench Cube |
| Planner | GD du dépôt, CEM-300 et iCEM-3000 | GD du dépôt |
| Données d'entraînement des têtes | 4 000 épisodes | 3 000 épisodes sur Push-T, 1 500 sur Cube |
| Projector du straightening | MLP avec LayerNorm, sortie 128, 30 000 pas | MLP sans LayerNorm, sortie 192, 4 000 pas |
| Loss de straightening | 1 − cos entre déplacements consécutifs | la même, plus une variante « corde » |
| QRL | quasimétrique IQE, 100 000 pas | quasimétrique MRN, 20 000 pas |
| GCIVL | 100 000 pas | 30 000 pas |
| Diagnostic | 939 segments de 15 pas | 179 fenêtres de 15 pas, plus des fenêtres de 8 et 4 pas |
| Tête à query et linear probe | non | oui |
| Têtes entraînées sur le latent de niveau 2 | oui | non |

La variante « corde » remplace le déplacement suivant par le vecteur qui va de
l'état courant au dernier état d'un segment de 8 pas.

Le diagnostic sur LeWM ne prend qu'une frame sur cinq comme point de départ alors
que celui sur H-JEPA part de chaque frame, d'où l'écart entre 179 et 939
segments sur les mêmes 21 épisodes.

Une remise à l'échelle du coût par égalité des médianes avec le L2 a été essayée
sur LeWM. Elle est sans effet, puisque le planner utilise AdamW puis garde le
candidat de coût minimal et qu'une constante positive devant le coût ne change
donc pas le plan.

## Push-T : diagnostic offline

Spearman calculé segment par segment puis moyenné, à 15 pas latents du goal.

| Coût | Spearman encodé, H-JEPA | LeWM | Spearman prédit, H-JEPA | LeWM | Monotonicité prédit, H-JEPA | LeWM | Effective rank, H-JEPA | LeWM |
|---|---|---|---|---|---|---|---|---|
| L2 | 0,64 | 0,74 | 0,45 | 0,38 | 0,62 | 0,61 | 103 / 192 | 125 / 192 |
| straightening, SIGReg 0 | 0,67 | 0,66 | 0,57 | 0,48 | 0,68 | 0,64 | 2 / 128 | 5 / 192 |
| straightening, SIGReg 0,001 | 0,74 | 0,73 | 0,64 | 0,50 | 0,70 | 0,66 | 17 / 128 | 9 / 192 |
| straightening, SIGReg 0,01 | 0,67 | 0,73 | 0,46 | 0,43 | 0,61 | 0,62 | 67 / 128 | 38 / 192 |
| straightening, SIGReg 0,1 | 0,56 | 0,61 | 0,29 | 0,32 | 0,58 | 0,58 | 126 / 128 | 93 / 192 |
| corde, SIGReg 0,01 | | 0,76 | | 0,49 | | 0,67 | | 30 / 192 |
| SIGReg seul | 0,36 | 0,50 | 0,20 | 0,14 | 0,55 | 0,54 | 127 / 128 | 112 / 192 |
| QRL | 0,83 | 0,77 | 0,46 | 0,39 | 0,63 | 0,62 | 9 / 512 | |
| GCIVL | 0,88 | 0,85 | 0,33 | 0,23 | 0,62 | 0,62 | | |

Les deux world models donnent le même classement. Sur les latents prédits le
straightening avec un SIGReg faible arrive en tête et le contrôle « SIGReg seul »
en dernier. QRL et GCIVL, excellents sur les latents encodés, y perdent leur
avance. Le projector s'effondre sans SIGReg sur les deux world models.

Les valeurs sur H-JEPA sont plus élevées sur les latents prédits, de 0,05 à
0,14. Comme les world models diffèrent et que les têtes y sont entraînées sept
fois plus longtemps, on ne peut pas dire laquelle des deux causes domine.

## Push-T : planning avec le planner GD

Success rate en pourcentage, 50 tâches par seed.

| Coût | H-JEPA, niveau 1 | LeWM |
|---|---|---|
| L2 | 40,7 ± 1,8 | 38,0 ± 5,3 |
| L2 dans le latent de niveau 2 | 43,3 ± 2,7 | 42,0 ± 4,2 |
| straightening, SIGReg 0 | 0,7 ± 0,7 | |
| straightening, SIGReg 0,001 | 22,7 ± 2,4 | |
| straightening, SIGReg 0,01 | 28,7 ± 2,7 | |
| straightening, SIGReg 0,1 | 21,3 ± 1,8 | |
| corde, SIGReg 0,01 | | 33,3 ± 4,8 |
| QRL | 6,7 ± 0,7 | 8,7 ± 1,8 |
| GCIVL | 33,3 ± 2,7 | 39,3 ± 5,2 |
| tête à query, query bloc | | 20,0 ± 3,5 |
| tête à query, query agent | | 6,7 ± 1,8 |

Le L2 dans le latent de niveau 2 est la même expérience lancée de deux façons
différentes, dont les résultats s'accordent.

Aucune tête entraînée ne bat le L2. GCIVL est la meilleure tête entraînée sur
les deux world models, au niveau du L2 sur LeWM et 7 points dessous sur H-JEPA,
tandis que QRL s'effondre sur les deux. Avec CEM-300 et iCEM-3000, évalués sur
H-JEPA seulement, le classement des coûts reste celui du GD alors que le CEM
optimise beaucoup moins bien le coût prédit.

## Cube, sur LeWM

Diagnostic à 4 pas latents du goal, qui est la distance des tâches sur Cube.

| Coût | Spearman prédit | Monotonicité prédit | Success rate GD |
|---|---|---|---|
| L2 | 0,83 | 0,90 | 26,7 ± 0,7 |
| straightening consécutif, SIGReg 0,01 | 0,86 | 0,92 | 6,0 ± 0,0 |
| corde, SIGReg 0,01 | 0,85 | 0,92 | 8,0 ± 2,0 |
| SIGReg seul | 0,82 | 0,89 | |
| QRL | 0,83 | 0,91 | 12,7 ± 2,7 |
| GCIVL | 0,76 | 0,86 | 11,3 ± 0,7 |
| L2 dans le latent de niveau 2 | | | 14,0 ± 1,2 |
| tête à query, query cube | 0,67 | 0,80 | 24,7 ± 1,8 |
| tête à query, query bras | 0,51 | 0,70 | 21,3 ± 1,8 |
| tête à query, contrôle sans query | 0,57 | 0,74 | 18,7 ± 6,8 |

Sur Cube l'écart entre diagnostic et planning est encore plus net que sur Push-T.
Le straightening et QRL égalaient ou dépassaient le L2 au diagnostic puis
tombent à moins de la moitié de son success rate, alors que la tête à query,
dernière au diagnostic, est la seule qui approche le L2 en planning. Le L2 natif
du niveau 1 de `cube_hjepa_l2` donne 24,7 ± 2,9 %.

## Linear probe, sur LeWM

R² d'une régression ridge des latents vers l'état du simulateur, ajustée sur les
latents encodés d'entraînement puis évaluée sur la validation.

| Latents | Push-T, bloc | Push-T, agent | Cube, cube | Cube, bras |
|---|---|---|---|---|
| encodés | 0,93 | 0,94 | 0,58 | 0,96 |
| prédits à 4 pas | 0,91 | 0,94 | 0,58 | 0,97 |
| prédits à 8 pas | 0,56 | 0,92 | 0,58 | 0,96 |
| prédits à 15 pas | négatif | 0,90 | 0,58 | 0,95 |

Ces scores sont des moyennes sur les composantes de l'objet, qui mêlent sa
position avec le cosinus et le sinus de son angle, ce qui rend la moyenne
trompeuse sur Cube. Le probe refait par composante avec `cost_probe.py`
(seed 42, 300 épisodes d'entraînement) donne le détail suivant.

| Latents, Cube | x | y | z | cos de l'angle | sin de l'angle |
|---|---|---|---|---|---|
| encodés | 0,99 | 0,99 | 0,99 | −0,21 | −0,14 |
| prédits à 4 pas | 0,99 | 0,99 | 0,99 | −0,19 | −0,13 |
| prédits à 15 pas | 0,98 | 0,99 | 0,99 | −0,17 | −0,13 |

La position du cube se décode très bien, y compris des latents prédits à 15 pas,
et seul son angle ne se décode pas. Le score de 0,58 du tableau précédent vient
de l'angle et ne signale pas une position mal encodée. Sur Push-T la moyenne
chute dans le rollout au-delà de 8 pas ; le détail par composante sur les trois
seeds, donné dans `COST_HEADS_LEWM.md`, montre que l'angle du bloc se perd dès
8 pas et sa position à 15 pas, qui est l'horizon de planning de Push-T.

## Conclusions du premier tour

Le diagnostic offline ne prédit pas le succès en planning, constat qui tient
avec les deux world models et les trois planners, sur Push-T comme sur Cube.
`COST_HEADS.md` l'explique par le fait que le Spearman le long de trajectoires
expertes ne dit rien des états que l'optimiseur visite hors de ces trajectoires.
Sur Cube le linear probe écarte une autre cause possible, puisque la position du
cube est bien portée par les latents prédits.

Le coût dans le latent de niveau 2 est le seul à égaler ou dépasser le L2 sur
Push-T avec les deux world models, alors que sur Cube il fait nettement moins
bien.

Les chiffres sur LeWM ont été obtenus avec un ancien code depuis porté dans
`h_jepa/` et n'ont pas encore été refaits avec le code actuel.
