# PSC X2025 : coûts de planification sur un world model JEPA

Ce dépôt est un fork de H-JEPA sur lequel nous menons notre projet scientifique
collectif. Nous cherchons quel coût planifie le mieux quand le world model est
gelé, en essayant de comprendre d'où vient l'écart. Le coût de référence est la distance L2 entre le
latent prédit et le latent du but.

## Par où commencer

| Document | Contenu |
|---|---|
| [`docs/CADRE_COMMUN.md`](docs/CADRE_COMMUN.md) | ce qui est gelé, ce qu'une tête de coût a le droit de faire, l'échelle d'évaluation, les arms à répartir |
| [`docs/COST_HEADS.md`](docs/COST_HEADS.md) | têtes de coût sur le niveau 1 d'un H-JEPA à deux niveaux, Push-T, planners GD, CEM et iCEM |
| [`docs/COST_HEADS_LEWM.md`](docs/COST_HEADS_LEWM.md) | les mêmes têtes sur LeWM à plat, Push-T et OGBench Cube, avec une tête à query et un linear probe |
| [`docs/COMPARAISON_COST_HEADS.md`](docs/COMPARAISON_COST_HEADS.md) | les deux montages côte à côte |
| [`docs/BASELINE_SUPERVISEE.md`](docs/BASELINE_SUPERVISEE.md) | coût qui lit l'état du simulateur à travers une tête supervisée, protocole et résultats sur Push-T |

## Où est quoi

| Chemin | Contenu |
|---|---|
| `h_jepa/cost_heads.py` | les têtes de coût, branchées dans `planning_eval.py` par l'option `++cost_head=` |
| `h_jepa/encode_latents.py`, `train_cost_head.py` | cache des latents gelés et entraînement des têtes |
| `h_jepa/cost_diagnostic.py`, `cost_probe.py` | diagnostic offline et linear probe |
| `h_jepa/scripts/cost_heads/job.sh` | point d'entrée de tous les jobs, pour un environnement `ENV` et un world model `MODEL` |
| `h_jepa/scripts/cost_heads/paired_table.py` | tableau de planning, success rate moyen ± erreur standard par coût |
| `stable_worldmodel/solver/cem.py` | planner CEM ajouté par nous |
| `results/cost_heads/<env>/` | résultats sur le niveau 1 de `<env>_hjepa_l2` |
| `results/cost_heads_lewm/<env>/` | résultats sur LeWM à plat |
| `checkpoints/cost_heads/` | têtes entraînées du premier montage |

Dans les deux arborescences de résultats, un run de planning est rangé sous
`plan/<planner>_<tête>/seed<s>/metrics.yaml`. Le tableau d'un environnement
s'obtient par

```bash
python h_jepa/scripts/cost_heads/paired_table.py results/cost_heads_lewm/pusht/plan
```

## Où on en est

Aucune tête entraînée ne bat nettement le L2 sur les deux environnements. Le
diagnostic offline demandé par le tuteur classe les têtes dans un ordre que le
planning ne confirme pas, constat commun aux deux montages. Sur Push-T une
baseline supervisée atteint 64,7 % contre 38,0 % pour le L2, ce qui montre
qu'un meilleur coût peut y rapporter beaucoup. Le détail et les chiffres sont
dans les documents ci-dessus.

Le code est commun aux deux montages depuis le 1er décembre 2026. Les résultats
du second montage ont en revanche été obtenus avec l'ancien dossier `psc/`,
retiré depuis. Ils n'ont pas encore été refaits avec le code actuel.

## Règles du dépôt

Le travail se fait sur des branches de ce dépôt et revient sur `main`. Aucune
pull request ni issue ne doit partir vers le dépôt d'origine des auteurs de
H-JEPA. GitHub le propose comme cible par défaut, il faut donc vérifier le
champ « base repository » avant de créer une pull request.

Les figures reprises d'articles et les rapports qui en contiennent ne sont pas
versionnés ici.
