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
| L2 + straightening corde | 50,0 ± 3,1 | 36 | 18 | 0,020 |
| L2 + GCIVL | 48,0 ± 6,0 | 40 | 25 | 0,082 |
| GCIVL | 39,3 ± 5,2 | 35 | 33 | 0,90 |
| L2 (baseline) | 38,0 ± 5,3 | | | |
| GCIVL, second entraînement | 38,0 ± 1,2 | 39 | 39 | 1,00 |
| straightening corde, SIGReg 0,01 | 33,3 ± 4,8 | 30 | 37 | 0,46 |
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
| L2 + straightening corde | 21,3 ± 1,8 | 15 | 23 | 0,26 |
| tête à query, query bras | 21,3 ± 1,8 | 16 | 24 | 0,27 |
| L2 + QRL | 20,7 ± 4,1 | 18 | 27 | 0,23 |
| tête à query entraînée sans query | 18,7 ± 6,8 | 16 | 28 | 0,10 |
| tête à query, query cube, second entraînement | 18,7 ± 1,8 | 12 | 24 | 0,065 |
| QRL | 12,7 ± 2,7 | 9 | 30 | 0,001 |
| GCIVL | 11,3 ± 0,7 | 9 | 32 | < 0,001 |
| straightening corde, SIGReg 0,01 | 8,0 ± 2,0 | 7 | 35 | < 0,001 |
| straightening consécutif, SIGReg 0,01 | 6,0 ± 0,0 | 5 | 36 | < 0,001 |

Aucune tête utilisée seule ne dépasse le L2. GCIVL l'égale sur Push-T, résultat
qui se répète avec un second entraînement, puis s'effondre sur Cube. La tête à
query avec la bonne query s'en approche sur Cube au premier entraînement et
retombe à 18,7 % au second.

Les lignes « L2 + tête » additionnent le L2 et le coût de la tête, chacun divisé
par sa médiane sur le premier lot de candidats. Sur Push-T la somme du L2 et du
straightening corde atteint 50,0 % contre 38,0 % pour le L2, avec 36 couples
gagnés pour 18 perdus. C'est le seul coût du projet qui dépasse la baseline au
seuil de 5 %. Il reste fragile. Il vient d'un seul entraînement de la tête et a
été mesuré sur les 50 tâches de test. Six sommes ont en outre été essayées au
total, ce qui affaiblit une p-valeur de 0,02. Des réplications sont en cours.
Sur Cube aucune somme ne dépasse le L2, alors que chacune fait bien mieux que
la tête seule. Sur Push-T la mauvaise query fait chuter le
success rate comme attendu. Sur Cube elle le change à peine, ce qui laisse un
doute sur ce que la query sélectionne réellement dans cet environnement.

## Limites

Un seul entraînement par tête et par world model, sans recherche
d'hyperparamètres. QRL et la tête à query ont été écrits d'après le mail du
tuteur, sans partir des codes d'origine. Toutes les évaluations de planning ont
été faites sur les 50 tâches de test, le jeu de développement prévu par le cadre
commun n'existant pas encore.
