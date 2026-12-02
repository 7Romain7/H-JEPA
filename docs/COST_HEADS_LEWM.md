# Têtes de coût sur LeWM à plat, Push-T et Cube

Résultats du second montage du protocole du tuteur. La comparaison avec le
premier est dans [`COMPARAISON_COST_HEADS.md`](COMPARAISON_COST_HEADS.md).

## D'où viennent ces chiffres

Les têtes de ce document ont été entraînées et évaluées avec un code écrit à
part, l'ancien dossier `psc/`, qu'on retrouve au commit `16dde15`. Ce dossier a
été retiré le 1er décembre 2026 après le portage de ses fonctions dans
`h_jepa/`. Les têtes d'alors ne sont pas versionnées.

Elles diffèrent de celles de `h_jepa/cost_heads.py` sur trois points. Le
projector du straightening n'avait pas de LayerNorm et sortait en dimension 192.
QRL utilisait une quasimétrique MRN au lieu de l'IQE. Les entraînements étaient
plus courts, de 4 000 à 30 000 pas. Refaire ces lignes avec le code actuel peut
donc donner d'autres valeurs.

## Ce qu'on a repris du dépôt

Les checkpoints LeWM publiés (`<env>_lewm`, seeds 42, 43 et 44), les 50 tâches
fixes de chaque environnement et le planner à gradient des configs
`<env>_flat`.

## Refaire avec le code actuel

`job.sh` prend l'environnement et le world model dans les variables `ENV` et
`MODEL`. Depuis la racine du dépôt, avec `$HJEPA_HOME` qui contient les
checkpoints et les jeux de données :

```bash
export ENV=cube MODEL=lewm
J=h_jepa/scripts/cost_heads/job.sh
bash $J encode                                  # latents et facteurs du simulateur
bash $J train 42 chord --head straight --sigreg 0.01 --chord 7
bash $J train 42 query --head query --sigreg 0.01
bash $J diag 42 l2=l2 chord=$HJEPA_HOME/cube_lewm/heads/chord/seed42/head.pt
bash $J probe 42
bash $J plan cube_flat 42 chord gd_chord        # tête seule
bash $J plan cube_flat 42 sum:chord gd_sum_chord        # L2 + tête
bash $J plan cube_flat 42 query1:query gd_query_bras    # tête à query sous la query 1
```

Les sorties vont dans `$HJEPA_HOME/cube_lewm/`.

## Résultats

Les fichiers bruts sont dans `results/cost_heads_lewm/<env>/`, avec la même
arborescence que `results/cost_heads/`. Les chemins de machine y sont remplacés
par `$PSC_ROOT`.

| Dossier | Contenu |
|---|---|
| `plan/gd_<tête>/seed<s>/metrics.yaml` | planning à gradient, `gd_l2` étant la baseline |
| `diag/` | diagnostics offline du L2 et des têtes |
| `probe/` | linear probe |
| `train/` | historiques d'entraînement du straightening, avec l'effective rank |

Success rate en planning, 50 tâches et 3 seeds. Les colonnes « gagnés » et
« perdus » comptent, sur 150 couples (tâche, seed), ceux que la tête réussit
quand le L2 échoue et l'inverse. La dernière colonne est la p-valeur du test des
signes. Ces tableaux sortent de `h_jepa/scripts/cost_heads/paired_table.py`.

Push-T :

| Coût | Success rate (%) | Gagnés | Perdus | p |
|---|---|---|---|---|
| L2 + straightening corde, deuxième entraînement | 52,0 ± 3,1 | 38 | 17 | 0,006 |
| L2 + straightening corde | 50,0 ± 3,1 | 36 | 18 | 0,020 |
| L2 + GCIVL | 48,0 ± 6,0 | 40 | 25 | 0,082 |
| L2 + straightening corde, code actuel | 47,3 ± 1,8 | 31 | 17 | 0,059 |
| L2 + straightening corde, troisième entraînement | 43,3 ± 4,7 | 29 | 21 | 0,32 |
| GCIVL | 39,3 ± 5,2 | 35 | 33 | 0,90 |
| L2 (baseline) | 38,0 ± 5,3 | | | |
| GCIVL, second entraînement | 38,0 ± 1,2 | 39 | 39 | 1,00 |
| straightening corde, SIGReg 0,01 | 33,3 ± 4,8 | 30 | 37 | 0,46 |
| straightening corde, code actuel | 33,3 ± 2,9 | 23 | 30 | 0,41 |
| tête à query entraînée sans query | 26,7 ± 2,4 | 17 | 34 | 0,024 |
| tête à query, query bloc | 20,0 ± 3,5 | 11 | 38 | < 0,001 |
| QRL | 8,7 ± 1,8 | 10 | 54 | < 0,001 |
| tête à query, query agent | 6,7 ± 1,8 | 5 | 52 | < 0,001 |

OGBench Cube :

| Coût | Success rate (%) | Gagnés | Perdus | p |
|---|---|---|---|---|
| L2 (baseline) | 26,7 ± 0,7 | | | |
| tête à query, query cube | 24,7 ± 1,8 | 17 | 20 | 0,74 |
| L2 + GCIVL | 22,7 ± 3,5 | 18 | 24 | 0,44 |
| L2 + tête à query, query cube | 22,7 ± 3,3 | 18 | 24 | 0,44 |
| tête à query, query cube, troisième entraînement | 22,7 ± 1,8 | 17 | 23 | 0,43 |
| L2 + straightening corde | 21,3 ± 1,8 | 15 | 23 | 0,26 |
| tête à query, query bras | 21,3 ± 1,8 | 16 | 24 | 0,27 |
| L2 + QRL | 20,7 ± 4,1 | 18 | 27 | 0,23 |
| tête à query entraînée sans query | 18,7 ± 6,8 | 16 | 28 | 0,10 |
| tête à query, query cube, second entraînement | 18,7 ± 1,8 | 12 | 24 | 0,065 |
| GCIVL, second entraînement | 17,3 ± 4,8 | 14 | 28 | 0,044 |
| QRL | 12,7 ± 2,7 | 9 | 30 | 0,001 |
| GCIVL | 11,3 ± 0,7 | 9 | 32 | < 0,001 |
| straightening corde, SIGReg 0,01 | 8,0 ± 2,0 | 7 | 35 | < 0,001 |
| straightening consécutif, SIGReg 0,01 | 6,0 ± 0,0 | 5 | 36 | < 0,001 |

Les lignes « code actuel » viennent de têtes entraînées avec
`h_jepa/train_cost_head.py`, toutes les autres de l'ancien dossier `psc/`.

Aucune tête utilisée seule ne dépasse le L2. GCIVL l'égale sur Push-T, résultat
qui se répète avec un second entraînement. Sur Cube elle passe de 11,3 % à
17,3 % d'un entraînement à l'autre et reste sous le L2. La tête à query avec la
bonne query donne 24,7 %, 18,7 % et 22,7 % sur Cube selon l'entraînement. Sur
Push-T elle fait mieux entraînée sans query (26,7 %) qu'avec la query du bloc
(20,0 %), si bien que rien ne montre que la query apporte quelque chose.

Les lignes « L2 + tête » additionnent le L2 et le coût de la tête, chacun divisé
par sa médiane sur le premier lot de candidats. Sur Push-T la somme du L2 et du
straightening corde a été mesurée avec quatre têtes entraînées séparément, trois
avec l'ancien code et une avec le code actuel, dont l'architecture diffère. Elle
donne 50,0 %, 52,0 %, 43,3 % et 47,3 %, contre 38,0 % pour le L2. Les quatre
sont au-dessus de la baseline et deux le sont au seuil de 5 %. Le gain moyen est
de 10 points. La tête seule reste sous le L2 dans les deux codes, à 33,3 %. Ces
mesures portent toutes sur les 50 tâches de test et sur les mêmes trois runs du
L2, donc les quatre p-valeurs ne sont pas indépendantes. Sur Cube aucune somme
ne dépasse le L2, alors que chacune fait bien mieux que la tête seule.

## Linear probe par composante

`cost_probe.py` ajuste une régression ridge des latents encodés vers l'état du
simulateur, puis l'évalue sur les latents encodés et prédits de la validation.
Les fichiers sont `results/cost_heads_lewm/<env>/probe/seed<s>.json`. R² moyen
sur les trois seeds du world model :

| Latents, Push-T | x du bloc | y du bloc | cos de l'angle | sin de l'angle | agent |
|---|---|---|---|---|---|
| encodés | 0,96 | 0,96 | 0,93 | 0,90 | 0,93 |
| prédits à 4 pas | 0,94 | 0,94 | 0,90 | 0,87 | 0,93 |
| prédits à 8 pas | 0,84 | 0,83 | 0,25 | 0,16 | 0,92 |
| prédits à 15 pas | −0,57 | 0,06 | −3,8 | −7,1 | 0,88 |

| Latents, Cube | x | y | z | cos de l'angle | sin de l'angle | bras |
|---|---|---|---|---|---|---|
| encodés | 0,99 | 0,99 | 0,99 | −0,04 | −0,04 | 0,94 à 0,98 |
| prédits à 4 pas | 0,99 | 0,99 | 0,99 | −0,04 | −0,04 | 0,94 à 0,98 |
| prédits à 15 pas | 0,97 | 0,99 | 0,98 | −0,05 | −0,03 | 0,94 à 0,98 |

Sur Cube la position du cube se lit à tous les horizons et seul son angle ne se
lit pas. Sur Push-T l'état du bloc se lit bien jusqu'à 4 pas, l'angle se perd à
8 pas et plus rien du bloc ne se lit à 15 pas, alors que l'agent reste lisible.
Or 15 pas est l'horizon de planning de Push-T. Le L2 y compare donc au goal un
latent prédit dont la partie « bloc » n'est plus lisible par ce probe. Un R²
aussi négatif indique que les latents prédits sortent de la distribution des
latents encodés. Il ne prouve pas que l'information a disparu, ce qu'un probe
réajusté sur les latents prédits permettrait de trancher.

## Horizon de planning plus court sur Push-T

Même planner avec `plan_config.horizon=8` puis `4` au lieu de 15, le goal
restant à 15 pas latents. Têtes du code actuel, 50 tâches et 3 seeds. Les
couples gagnés et perdus comparent la somme au L2 du même horizon.

| Horizon | L2 | L2 + straightening corde | Gagnés | Perdus | p |
|---|---|---|---|---|---|
| 15 | 38,0 ± 5,3 | 47,3 ± 1,8 | 31 | 17 | 0,059 |
| 8 | 28,7 ± 8,7 | 28,7 ± 1,8 | 22 | 22 | 1,00 |
| 4 | 8,0 ± 1,2 | 14,7 ± 2,9 | 21 | 11 | 0,11 |

Raccourcir l'horizon dégrade les deux coûts. Un plan plus court que la distance
au goal ne peut pas l'atteindre, donc ce test ne dit pas si le L2 souffre de la
dérive du prédicteur à 15 pas. La somme n'est jamais sous le L2 en moyenne et
son écart n'est net qu'à l'horizon 15.

Le probe réajusté sur les latents prédits (`refit` dans les fichiers de probe)
n'est pas exploitable sur Push-T. Le jeu de validation n'a que 21 épisodes et
l'ajustement sur la moitié d'entre eux surapprend, y compris sur les latents
encodés.

## Limites

Un seul entraînement par tête et par world model, sans recherche
d'hyperparamètres. QRL et la tête à query ont été écrits d'après le mail du
tuteur, sans partir des codes d'origine. Toutes les évaluations de planning ont
été faites sur les 50 tâches de test, le jeu de développement prévu par le cadre
commun n'existant pas encore.
