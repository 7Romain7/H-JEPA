# PSC X2025 : coûts de planification sur un world model JEPA

Ce dépôt réunit le code, les résultats et les documents de notre projet
scientifique collectif. Il part d'un fork de [H-JEPA](docs/README_H-JEPA.md) dont
nous reprenons le code. Nous cherchons quel coût planifie le mieux quand le
world model est gelé, en essayant de comprendre d'où vient l'écart. Le coût de
référence est la distance L2 entre le latent prédit et le latent du but.

## Par où commencer

| Document | Contenu |
|---|---|
| [`docs/CADRE_COMMUN.md`](docs/CADRE_COMMUN.md) | ce qui est gelé, ce qu'une tête de coût a le droit de faire, l'échelle d'évaluation, les arms à répartir |
| [`docs/COST_HEADS.md`](docs/COST_HEADS.md) | têtes de coût sur le niveau 1 d'un H-JEPA à deux niveaux, Push-T, planners GD, CEM et iCEM |
| [`docs/COST_HEADS_LEWM.md`](docs/COST_HEADS_LEWM.md) | les mêmes têtes sur LeWM à plat, Push-T et OGBench Cube, avec une tête à query et un linear probe |
| [`docs/COMPARAISON_COST_HEADS.md`](docs/COMPARAISON_COST_HEADS.md) | les deux montages côte à côte |
| [`docs/BASELINE_SUPERVISEE.md`](docs/BASELINE_SUPERVISEE.md) | coût qui lit l'état du simulateur à travers une tête supervisée, protocole et résultats sur Push-T |
| [`docs/COUTS_LEWM_TROIS_ENVS.md`](docs/COUTS_LEWM_TROIS_ENVS.md) | têtes de coût sur LeWM gelé pour Push-T, Cube et Visual AntMaze, avec tâches de développement et de confirmation et écart apparié au L2 |

## Où est quoi

| Chemin | Contenu |
|---|---|
| `h_jepa/cost_heads.py` | les têtes de coût, branchées dans `planning_eval.py` par l'option `++cost_head=` |
| `h_jepa/encode_latents.py`, `train_cost_head.py` | cache des latents gelés et entraînement des têtes |
| `h_jepa/cost_diagnostic.py`, `cost_probe.py` | diagnostic offline et linear probe |
| `h_jepa/scripts/cost_heads/job.sh` | point d'entrée de tous les jobs, pour un environnement `ENV` et un world model `MODEL` |
| `h_jepa/scripts/cost_heads/paired_table.py` | tableau de planning, success rate moyen ± erreur standard par coût, écart apparié au baseline avec `--paired` |
| `stable_worldmodel/solver/cem.py` | planner CEM ajouté par nous |
| `results/cost_heads/<env>/` | résultats sur le niveau 1 de `<env>_hjepa_l2` |
| `results/cost_heads_lewm/<env>/` | résultats sur LeWM à plat |
| `checkpoints/cost_heads/` | têtes entraînées du premier montage |

Dans les deux arborescences de résultats, un run de planning est rangé sous
`plan/<planner>_<tête>/seed<s>/metrics.yaml`. Les runs sur LeWM gelé des trois
environnements sont sous `plan_dev/` et `plan_conf/`, selon le jeu de tâches.
Le tableau d'un environnement s'obtient par

```bash
python h_jepa/scripts/cost_heads/paired_table.py results/cost_heads_lewm/pusht/plan
python h_jepa/scripts/cost_heads/paired_table.py results/cost_heads_lewm/ant/plan_dev --paired
```

## Où on en est

Sur Visual AntMaze, des têtes de coût sans label d'état battent le L2 sur des
tâches de développement puis sur un jeu de tâches réservé à la confirmation,
où la tête de Hilbert fait 59,3 % et la tête qui garde les directions lentes du
latent 46,7 % contre 15,3 % pour le L2. Sur Push-T seule une graine
d'entraînement d'une somme du L2 et d'une tête GCIVL bat le L2, sans
confirmation à ce jour, tandis que sur Cube aucun coût ne le bat, pas même une
tête supervisée qui lit l'état du simulateur. Le détail est dans
[`docs/COUTS_LEWM_TROIS_ENVS.md`](docs/COUTS_LEWM_TROIS_ENVS.md).

Les montages précédents, sur Push-T et Cube seuls, n'avaient trouvé aucune tête
qui batte nettement le L2. Le diagnostic offline demandé par le tuteur y classe
les têtes dans un ordre que le planning ne confirme pas. Sur les tâches de test
de Push-T, une baseline supervisée atteint 64,7 % contre 38,0 % pour le L2.

Le code est commun aux deux montages depuis le 1er décembre 2026. Les résultats
du second montage ont en revanche été obtenus avec l'ancien dossier `psc/`,
retiré depuis. Ils n'ont pas encore été refaits avec le code actuel.

## Code de départ

Le code d'entraînement et de planification vient de H-JEPA (Zhang, Terver et al.,
2026), lui-même construit sur LeWM et stable-worldmodel. Son
[README d'origine](docs/README_H-JEPA.md) décrit l'installation, les jeux de
données et l'entraînement des world models que nous gelons ensuite. Les documents
`docs/RESULTS.md` et `docs/SLURM.md` viennent aussi du dépôt d'origine, ce qui
explique qu'ils soient en anglais. Le tout reste sous licence MIT (voir `LICENSE`).

## Règles du dépôt

Le travail se fait sur des branches de ce dépôt et revient sur `main`. Aucune
pull request ni issue ne doit partir vers le dépôt d'origine des auteurs de
H-JEPA. GitHub le propose comme cible par défaut, il faut donc vérifier le
champ « base repository » avant de créer une pull request.

Les figures reprises d'articles et les rapports qui en contiennent ne sont pas
versionnés ici.
