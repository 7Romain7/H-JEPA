# Résultats et protocoles

Ce dossier réunit nos comptes rendus d'expériences et, dans `bruts/`, les
fichiers produits par chaque run. Le sujet est présenté dans le
[README du dépôt](../README.md). Ce qui suit décrit l'état au 14 décembre 2026.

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
planning ne confirme pas. Sur les tâches de test de Push-T, une baseline
supervisée qui lit la position du bloc et de l'agent atteignait 64,7 % contre
38,0 % pour le L2.

## Limites

Presque toutes les têtes n'ont qu'une graine d'entraînement, alors que l'écart
au L2 d'une même tête varie de 1 à 19 points d'une graine à l'autre sur Push-T.
Comme les tâches d'AntMaze sont toutes à trois cases du goal, rien ne dit encore
ce que deviennent ces écarts pour des goals plus lointains. Deux passages du L2
sur les mêmes tâches diffèrent déjà de quelques points, ce qui rend illisible un
écart de cet ordre. Les chiffres du premier tour sur LeWM ont enfin été obtenus
avec un ancien code retiré depuis et n'ont pas été refaits.

## Documents

| Document | Contenu |
|---|---|
| [`PROTOCOLE.md`](PROTOCOLE.md) | ce qui est gelé et ce qui est entraîné, pertes des meilleures têtes et intégration du coût dans le planner |
| [`COUTS_LEWM_TROIS_ENVS.md`](COUTS_LEWM_TROIS_ENVS.md) | résultats actuels sur LeWM : protocole, description de chaque tête, tableaux des trois environnements, commandes pour refaire un run, limites |
| [`BASELINE_SUPERVISEE.md`](BASELINE_SUPERVISEE.md) | coût qui lit l'état du simulateur à travers une tête supervisée, sur Push-T |
| [`PREMIER_TOUR.md`](PREMIER_TOUR.md) | synthèse du premier tour sur les deux world models |
| [`COST_HEADS.md`](COST_HEADS.md) | premier tour sur le niveau 1 d'un H-JEPA à deux niveaux, Push-T, planners GD, CEM et iCEM |
| [`COST_HEADS_LEWM.md`](COST_HEADS_LEWM.md) | premier tour sur LeWM, Push-T et Cube, avec une tête à query et un linear probe |
| [`TABLEAU_PUSHT_PREMIER_TOUR.md`](TABLEAU_PUSHT_PREMIER_TOUR.md) | tableau complet du premier tour sur Push-T |
| `bruts/cost_heads_lewm/<env>/` | fichiers des runs sur LeWM, `plan_dev/` et `plan_conf/` selon le jeu de tâches |
| `bruts/cost_heads/<env>/` | fichiers des runs du premier tour sur le niveau 1 de `<env>_hjepa_l2` |

Un run de planning est rangé sous `<run>/seed<s>/metrics.yaml`. Les têtes
entraînées ne sont pas versionnées.

## Refaire les résultats

1. Installer l'environnement puis télécharger les jeux de données, les tâches
   de test et les checkpoints en suivant les sections 1, 3.1, 3.2 et 3.4 du
   [README d'origine de H-JEPA](../docs/README_H-JEPA.md). Les checkpoints LeWM
   sont les dossiers `<env>_lewm` parmi les modèles de la section 3.4. Tout est
   rangé sous `$HJEPA_HOME`.
2. Lancer les jobs avec `h_jepa/scripts/cost_heads/job.sh`, qui lit
   l'environnement et le world model dans les variables `ENV` et `MODEL`. Il
   encode les latents gelés, fabrique les tâches de développement et de
   confirmation, entraîne une tête puis lance le planning. Chaque job demande un
   GPU. La suite exacte des commandes est dans la section « Refaire un run » de
   [`COUTS_LEWM_TROIS_ENVS.md`](COUTS_LEWM_TROIS_ENVS.md).
3. Copier les dossiers de runs écrits sous `$HJEPA_HOME/<env>_lewm/results/`
   dans `bruts/cost_heads_lewm/<env>/`, puis calculer les tableaux depuis la
   racine du dépôt :

```bash
python h_jepa/scripts/cost_heads/paired_table.py resultats/bruts/cost_heads_lewm/ant/plan_dev --paired
python h_jepa/scripts/cost_heads/paired_table.py resultats/bruts/cost_heads_lewm/ant/plan_conf --paired
```
