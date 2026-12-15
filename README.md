# PSC X2025 : coûts de planification sur un world model JEPA

Ce dépôt réunit le code et les comptes rendus de notre projet scientifique
collectif. Il part d'un fork de [H-JEPA](docs/README_H-JEPA.md) dont
nous reprenons le code. Ce qui suit décrit l'état au 14 décembre 2026.

## Le sujet

Un world model JEPA encode chaque image en un vecteur appelé latent, puis prédit
le latent qui suivra une suite d'actions. Pour atteindre un goal donné sous forme
d'image, le planner cherche la suite d'actions dont le latent prédit à la fin est
le plus proche du latent du goal. Cette proximité est le coût de planification,
qui vaut par défaut la distance L2 entre les deux latents.

Nous cherchons si un autre coût planifie mieux quand tout le reste est fixé. Le
world model est gelé, ce qui veut dire que ni son encodeur ni son prédicteur ne
sont réentraînés. Le planner garde lui aussi ses réglages d'origine. Une tête de coût
est un petit réseau entraîné sur les latents gelés pour remplacer le L2 ou s'y
ajouter. La plupart n'utilisent aucune information sur l'état du simulateur ;
celles qui lisent cet état, comme la position de l'agent ou de l'objet, servent
de référence supervisée.

## Montage

Les world models sont les checkpoints publiés avec H-JEPA, que nous n'avons pas
entraînés nous-mêmes, à raison de trois seeds par environnement (42, 43 et 44).
Le travail actuel porte sur LeWM, le world model à un seul niveau sur lequel
H-JEPA est construit, alors que le premier tour utilisait le niveau 1 d'un H-JEPA
à deux niveaux. Le planner est la descente de gradient des configs `<env>_flat`.

| Environnement | Tâche |
|---|---|
| Push-T | pousser un bloc en T jusqu'à la position et l'orientation du goal |
| OGBench Cube | déplacer un cube avec un bras robotique |
| Visual AntMaze | amener un robot à quatre pattes jusqu'à une case d'un labyrinthe |

Un success rate est la part des 50 tâches réussies, moyennée sur les trois
seeds. Comme on règle facilement un coût sur les tâches qui servent à le juger,
chaque environnement a deux jeux de 50 tâches tirés d'épisodes que les têtes
n'ont pas vus. Les réglages se font sur le jeu de développement, puis seul un
coût qui y bat le L2 passe sur le jeu de confirmation, sur lequel rien n'est
réglé. Un coût bat le L2 quand l'intervalle à 95 % de son écart au L2, mesuré
tâche par tâche, reste au-dessus de 0.

## Résultats

Sur Visual AntMaze, des têtes sans label d'état battent nettement le L2 et la
confirmation le maintient. Sur le jeu de confirmation, la tête de Hilbert (HILP)
atteint 59,3 % et la tête qui ne garde que les 8 directions les plus lentes du
latent 52,0 %, contre 15,3 % pour le L2. Une tête supervisée qui lit la position
du robot y fait 62,0 %, si bien qu'une tête sans label approche le niveau
supervisé.

Sur Push-T, seule la somme du L2 et d'une tête GCIVL bat le L2 en
développement, pour une graine d'entraînement de la tête sur trois et sans
confirmation à ce jour. Sur Cube aucun coût ne bat le L2, pas même une tête
supervisée qui lit l'état du simulateur.

Le premier tour, sur Push-T et Cube seuls, n'avait trouvé aucune tête qui batte
nettement le L2. Le diagnostic offline, qui note un coût sur des trajectoires
expertes sans lancer le planner, y classait les têtes dans un ordre que le
planning ne confirme pas. Sur les tâches de test de Push-T, une
baseline supervisée qui lit la position du bloc et de l'agent atteignait 64,7 %
contre 38,0 % pour le L2.

Presque toutes les têtes n'ont qu'une graine d'entraînement, alors que l'écart
au L2 d'une même tête varie de 1 à 19 points d'une graine à l'autre sur Push-T.
Comme les tâches d'AntMaze sont toutes à trois cases du goal, rien ne dit encore
ce que deviennent ces écarts pour des goals plus lointains. Deux passages du L2
sur les mêmes tâches diffèrent déjà de quelques points, ce qui rend illisible un
écart de cet ordre. Les chiffres du premier tour sur
LeWM ont enfin été obtenus avec un ancien code retiré depuis et n'ont pas été
refaits.

## Documents

| Document | Contenu |
|---|---|
| [`docs/COUTS_LEWM_TROIS_ENVS.md`](docs/COUTS_LEWM_TROIS_ENVS.md) | résultats actuels sur LeWM : protocole, description de chaque tête, tableaux des trois environnements, commandes pour refaire un run, limites |
| [`docs/BASELINE_SUPERVISEE.md`](docs/BASELINE_SUPERVISEE.md) | coût qui lit l'état du simulateur à travers une tête supervisée, sur Push-T |
| [`docs/COST_HEADS.md`](docs/COST_HEADS.md) | premier tour sur le niveau 1 d'un H-JEPA à deux niveaux, Push-T, planners GD, CEM et iCEM |
| [`docs/COST_HEADS_LEWM.md`](docs/COST_HEADS_LEWM.md) | premier tour sur LeWM, Push-T et Cube, avec une tête à query et un linear probe |
| [`docs/PREMIER_TOUR.md`](docs/PREMIER_TOUR.md) | synthèse du premier tour sur les deux world models |
| [`docs/TABLEAU_PUSHT_PREMIER_TOUR.md`](docs/TABLEAU_PUSHT_PREMIER_TOUR.md) | tableau complet du premier tour sur Push-T |

## Refaire les résultats

1. Installer l'environnement puis télécharger les jeux de données, les tâches
   de test et les checkpoints en suivant les sections 1, 3.1, 3.2 et 3.4 du
   [README d'origine](docs/README_H-JEPA.md). Les checkpoints LeWM sont les
   dossiers `<env>_lewm` parmi les modèles de la section 3.4. Tout est rangé
   sous `$HJEPA_HOME`.
2. Lancer les jobs avec `h_jepa/scripts/cost_heads/job.sh`, qui lit
   l'environnement et le world model dans les variables `ENV` et `MODEL`. Il
   encode les latents gelés, fabrique les tâches de développement et de
   confirmation, entraîne une tête puis lance le planning. Chaque job demande un
   GPU. La suite exacte des commandes est dans la section « Refaire un run » de
   [`docs/COUTS_LEWM_TROIS_ENVS.md`](docs/COUTS_LEWM_TROIS_ENVS.md).
3. Calculer les tableaux avec `paired_table.py` à partir des dossiers de
   résultats écrits sous `$HJEPA_HOME`, par exemple pour AntMaze :

```bash
python h_jepa/scripts/cost_heads/paired_table.py $HJEPA_HOME/ant_lewm/results/plan_dev --paired
python h_jepa/scripts/cost_heads/paired_table.py $HJEPA_HOME/ant_lewm/results/plan_conf --paired
```

Les fichiers bruts de nos runs, dont sont tirés les tableaux des documents,
ne sont pas versionnés, pas plus que les têtes entraînées.

## Où est quoi

| Chemin | Contenu |
|---|---|
| `h_jepa/cost_heads.py` | les têtes de coût, branchées dans `planning_eval.py` par l'option `++cost_head=` |
| `h_jepa/encode_latents.py`, `train_cost_head.py` | cache des latents gelés et entraînement des têtes |
| `h_jepa/cost_diagnostic.py`, `cost_probe.py` | diagnostic offline et linear probe |
| `h_jepa/scripts/cost_heads/job.sh` | point d'entrée de tous les jobs |
| `h_jepa/scripts/cost_heads/paired_table.py` | tableau de planning, success rate moyen ± erreur standard par coût, écart apparié au L2 avec `--paired` |
| `stable_worldmodel/solver/cem.py` | planner CEM ajouté par nous |
| `docs/` | documents de résultats, en français pour les nôtres |

## Code de départ

Le code d'entraînement et de planification vient de H-JEPA (Zhang, Terver et al.,
2026), lui-même construit sur LeWM et stable-worldmodel. Son
[README d'origine](docs/README_H-JEPA.md) décrit l'installation, les jeux de
données et l'entraînement des world models que nous gelons ensuite. Les documents
`docs/RESULTS.md` et `docs/SLURM.md` viennent aussi du dépôt d'origine, ce qui
explique qu'ils soient en anglais. Le tout reste sous licence MIT (voir `LICENSE`).
