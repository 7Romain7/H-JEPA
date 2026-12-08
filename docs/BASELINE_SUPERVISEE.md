# Baseline supervisée

Le tuteur a demandé une baseline « supervisée » à côté des têtes du protocole.
Nous l'avons comprise comme un coût qui lit l'état du simulateur à travers une
tête entraînée avec cet état pour label. Cette lecture reste à lui faire
confirmer.

## Principe

Les têtes du protocole s'entraînent sur les latents seuls. Celle-ci reçoit en
plus, pour chaque latent $z_t$ du jeu d'entraînement, l'état $s_t$ que le
simulateur a enregistré au même instant. Un MLP $g_\psi$ apprend à prédire $s_t$
depuis $z_t$ en minimisant l'erreur quadratique

$$
\mathcal{L}(\psi) = \mathbb{E}_t \, \lVert g_\psi(z_t) - s_t \rVert^2 .
$$

Le planner minimise ensuite la distance entre l'état prédit pour le latent du
rollout et l'état prédit pour le latent du goal :

$$
c_{\mathrm{sup}}(z, z_g) = \lVert g_\psi(z) - g_\psi(z_g) \rVert^2 .
$$

Pendant le planning ce coût ne reçoit que des latents, comme les autres têtes,
et l'état vrai du goal ne lui est jamais fourni. Il sait en revanche d'avance
quelles variables définissent le succès, ce qui en fait une borne haute pour
les têtes non supervisées.

## Réglages

Tout ce qui n'est pas la tête est repris sans changement du second montage
décrit dans [`COST_HEADS_LEWM.md`](COST_HEADS_LEWM.md).

| Élément | Valeur |
|---|---|
| World model | checkpoints `pusht_lewm` publiés, seeds 42, 43 et 44, gelés |
| Planner | `GradientSolver` de la config `pusht_flat` |
| Tâches | les 50 tâches de test du dépôt |
| Données | latents du jeu d'entraînement, 2 000 épisodes et 239 900 images, avec les états du même fichier |
| Tête | `ProjHead`, deux couches cachées de 512 unités avec LayerNorm et GELU |
| Entraînement | 20 000 pas d'AdamW, batch de 1 024, learning rate 3e-4, `--train-seed 0` |

Une tête est entraînée par seed du world model, sur les latents de ce world
model.

## Cibles

Les cibles sont les facteurs que la tête à query utilise déjà pour choisir ses
positifs (`query_factors` dans `h_jepa/train_cost_head.py`). Sur Push-T il
s'agit de la position du bloc, du cosinus et du sinus de son angle et de la
position de l'agent. Les positions sont centrées et réduites sur le jeu
d'entraînement, alors que le cosinus et le sinus sont laissés tels quels.

L'option `--sup-query` choisit le sous-ensemble régressé.

| `--sup-query` | Cibles | Sorties |
|---|---|---|
| 2 | bloc et agent | 6 |
| 0 | bloc seul | 4 |
| 1 | agent seul | 2 |

## Commandes

Les latents doivent avoir été encodés avec les facteurs du simulateur, ce que
fait `job.sh encode`.

```bash
export ENV=pusht MODEL=lewm
J=h_jepa/scripts/cost_heads/job.sh
bash $J train 42 sup_tout --head sup --sup-query 2
bash $J plan pusht_flat 42 sup_tout gd_sup_tout
```

## Résultats sur Push-T

Success rate en planning (%), 50 tâches par seed. Les fichiers sont dans
`results/cost_heads_lewm/pusht/plan/gd_sup_<cibles>/`.

| Coût | Seed 42 | Seed 43 | Seed 44 | Moyenne ± erreur standard |
|---|---|---|---|---|
| Supervisé, bloc et agent | 64 | 60 | 70 | 64,7 ± 2,9 |
| L2 (baseline) | 28 | 46 | 40 | 38,0 ± 5,3 |
| Supervisé, bloc seul | 10 | 24 | 20 | 18,0 ± 4,2 |
| Supervisé, agent seul | 0 | 0 | 0 | 0,0 ± 0,0 |

La version complète dépasse le L2 de 27 points en moyenne et le dépasse sur
chacune des trois seeds, à world model et planner identiques. Sur ces tâches le success rate du L2 n'est
donc pas un plafond imposé par le prédicteur ou par le planner. Le meilleur
coût non supervisé que nous ayons, la somme du L2 et du straightening corde,
se situe entre 43 % et 52 % selon l'entraînement.

La version restreinte au bloc passe sous le L2. Le critère de succès de Push-T
(`eval_state` dans `stable_worldmodel/envs/pusht/env.py`) mesure la position de
l'agent et celle du bloc dans une même norme, si bien qu'un coût qui ignore
l'agent laisse celui-ci loin de sa position dans le goal. La version restreinte
à l'agent ne réussit aucune tâche, puisque rien n'y pousse le bloc.

## Limites

Chaque tête n'a été entraînée qu'une fois, alors que deux entraînements d'une
même tête non supervisée diffèrent de 6 à 9 points en planning. Les mesures
portent sur les tâches de test et sur Push-T seulement. Le poids relatif de la
position et de l'angle dans le coût vient de la standardisation choisie et n'a
pas été réglé. La tête est entraînée sur des latents encodés alors que le
planner l'applique à des latents prédits à 15 pas, sur lesquels nous n'avons
pas mesuré son erreur.

## Suite

La même baseline reste à mesurer sur Cube, où les facteurs existent déjà
(position et angle du cube, position de l'effecteur, ouverture de la pince).
Sur Cube aucune tête ni aucune somme ne dépasse le L2. Si la baseline
supervisée ne le dépasse pas non plus, le coût n'y est sans doute pas le
facteur limitant.
