# Méthode : théorie, protocole et code

Ce document réunit tout ce qu'il faut pour comprendre et refaire nos expériences.
Il présente le problème, ce que nous gelons et ce que nous entraînons, le
planner, chaque tête de coût avec sa perte, le protocole d'évaluation et enfin
la carte du code. Le [README](README.md) présente le sujet et les résultats
principaux. Les tableaux complets sont dans [`resultats/`](resultats/README.md).

## 1. Le problème

On note $o_t$ l'observation au temps $t$ (une image, avec la proprioception du
robot sur AntMaze), $a_t$ l'action, $f$ l'encodeur et $P$ le prédicteur du world
model, de sorte que

$$
z_t = f(o_t), \qquad \hat z_{t+1} = P(\hat z_t, a_t).
$$

Pour atteindre un goal donné par une image $o_g$, le planner cherche les
actions dont les latents prédits finissent près de $g = f(o_g)$, ce qui demande
un coût $c(z, g)$ à minimiser. Le coût de base est le L2

$$
c_{L2}(z, g) = \lVert z - g \rVert^2 .
$$

Rien ne garantit qu'il mesure la difficulté d'aller de $z$ à $g$. Deux états
proches pour le simulateur peuvent avoir des latents éloignés ou l'inverse,
par exemple quand le latent encode des détails visuels sans rapport avec la
tâche. Notre question est de savoir si un coût appris après coup sur les latents
d'un world model gelé planifie mieux que le L2.

Un pas de modèle $t \to t+1$ regroupe 5 pas de l'environnement
(`FRAMESKIP` dans `cost_heads_data.py`). Dans tout ce document, $z_{t+1}$ est
donc le latent de l'image prise 5 pas plus loin dans le même épisode.

## 2. Ce qui est gelé et ce qui est appris

Le world model est un H-JEPA à un seul étage (`num_levels: 1` dans
`code/h_jepa/config/train/<env>_lewm.yaml`), que les auteurs de H-JEPA appellent
LeWM parce qu'il reprend l'architecture de LeWorldModel (Maes et al., 2026).
Nous utilisons leurs checkpoints publiés `<env>_lewm`, seeds 42, 43 et 44. Nous ne l'avons jamais entraîné ni modifié.

1. **Geler le world model.** L'encodeur $f$ et le prédicteur $P$ restent fixes
   pendant tout le travail.
2. **Encoder une fois le jeu d'entraînement.** `encode_latents.py` passe toutes
   les images des épisodes d'entraînement dans $f$ et enregistre les latents sur
   disque, un fichier par seed du world model. Les têtes n'apprennent que sur
   ces latents, sans repasser par les images.
3. **Entraîner une tête de coût** $c(z, g)$ avec `train_cost_head.py`. Une tête
   sans label ne voit ni l'état du simulateur ni une récompense de
   l'environnement ni un label humain. Elle n'utilise que l'ordre temporel des
   latents dans chaque épisode. Comme les latents changent d'un checkpoint à
   l'autre, une tête est entraînée séparément pour chaque seed du world model.
4. **Planifier avec ce coût** à la place du L2, sans rien changer d'autre.
   `install_cost_head` remplace le critère du world model par $c$.

Les têtes supervisées (section 4.4) lisent en plus l'état du simulateur pendant
leur entraînement. Elles ne comptent pas comme résultats et servent de
référence haute.

## 3. Le planner

Le planner est la descente de gradient des configs `<env>_flat`
(`code/stable_worldmodel/solver/gd.py`). À chaque replanification, il part de
l'observation courante encodée en $z_0$ et tire $N$ suites d'actions
$a_{0:H-1}$. Il les déroule dans le prédicteur gelé et minimise pour chacune

$$
J(a_{0:H-1}) = c(\hat z_{H-1}, g) + c(\hat z_H, g),
$$

c'est-à-dire le coût des deux derniers latents prédits (`cost_last_n: 2`). Les
actions sont optimisées par AdamW pendant au plus 90 itérations, le gradient
traversant le prédicteur et la tête, qui restent gelés. La suite de plus faible
coût est retenue et ses deux premiers pas de modèle sont exécutés dans le
simulateur, puis le planner recommence depuis la nouvelle observation jusqu'à
épuiser le budget.

| Environnement | Horizon $H$ | Suites $N$ | Taux d'apprentissage | Budget |
|---|---|---|---|---|
| Push-T | 15 pas de modèle | 800 | 0,05 | 90 pas |
| OGBench Cube | 4 | 800 | 0,05 | 30 pas |
| Visual AntMaze | 23 | 100 | 0,3 | 350 pas |

Le planner a besoin que $c$ soit dérivable par rapport à son premier argument,
puisque le gradient de $J$ passe par $\nabla_z c$. Une tête doit donc classer les états selon leur distance au goal tout en
offrant un paysage que la descente de gradient puisse descendre.

## 4. Les têtes de coût

### 4.1 Réglages communs

Les têtes entraînées sont des MLP à couches cachées de largeur 512, chacune
suivie d'une LayerNorm et d'une GELU (`mlp` dans `cost_heads.py`).
L'entraînement dure 20 000 pas avec des lots de 1024 latents, l'optimiseur
AdamW, un pas de $3 \cdot 10^{-4}$ et un weight decay de $10^{-4}$. `--train-seed` change la graine de
l'initialisation et du tirage des lots, ce qui permet de mesurer la variance
d'entraînement d'une tête.

Plusieurs têtes reposent sur une valeur conditionnée au goal $V(z, g)$, qui doit
approcher l'opposé du nombre de pas nécessaires pour aller de $z$ à $g$. Le coût
est alors $c = -V$.

**Tirage des goals** (`sample_goals`). Pour un latent $z_t$ tiré au hasard, le
goal $g$ est le latent courant lui-même avec probabilité $0{,}2$, un latent du
même épisode $k$ pas de modèle plus loin avec probabilité $0{,}5$ (où $k$ suit
une loi géométrique de paramètre $1 - \gamma$) ou un latent quelconque du jeu de
données avec probabilité $0{,}3$. C'est le tirage d'OGBench.

**Perte de GCIVL** (`gcivl_loss`). La récompense est creuse et vaut $r = 0$
quand $g = z_t$ et $r = -1$ sinon. Le masque $m$ vaut 1 tant que le goal n'est
pas atteint. Deux réseaux $V_1$ et $V_2$ sont entraînés ensemble. Des copies
$\bar V_k$ mises à jour par moyenne glissante
($\bar\theta \leftarrow \bar\theta + 0{,}005\,(\theta - \bar\theta)$) donnent les
cibles

$$
q_k = r + \gamma\, m\, \bar V_k(z_{t+1}, g), \qquad
A = r + \gamma\, m \min\big(\bar V_1, \bar V_2\big)(z_{t+1}, g) - \tfrac12 \big(\bar V_1 + \bar V_2\big)(z_t, g).
$$

La perte est une régression en expectile de paramètre $\tau = 0{,}9$, pondérée
selon le signe de l'avantage $A$ :

$$
\mathcal L_{\mathrm{GCIVL}} = \sum_{k=1}^{2} \mathbb E \Big[ \lvert \tau - \mathbf 1_{A < 0} \rvert \, \big(q_k - V_k(z_t, g)\big)^2 \Big].
$$

Le facteur d'actualisation vaut $\gamma = 0{,}95$ dans tous nos runs.

### 4.2 Têtes sans entraînement

**`l2`, la baseline.** $c(z, g) = \lVert z - g \rVert^2$. `sqrt:l2` prend la
norme simple $\lVert z - g \rVert$, qui donne le même classement des états mais
un autre gradient.

**`slow`, directions lentes du latent.** Proposition de notre part, inspirée du
principe de l'analyse en composantes lentes (`slow_basis`). On centre le latent
et on le blanchit avec sa covariance, puis on calcule dans cette base la
covariance de ses variations $\Delta z = z_{t+1} - z_t$. Ses vecteurs propres de
plus petites valeurs propres sont les directions où le latent change le moins
vite d'un pas à l'autre. La matrice $W \in \mathbb{R}^{D \times d}$ garde les
$d$ plus lentes (`--out-dim`) et

$$
c(z, g) = \lVert W^\top (z - g) \rVert^2 .
$$

Notre hypothèse en la proposant était que, dans un labyrinthe, la position de
l'agent change lentement alors que la posture des pattes change à chaque pas,
si bien qu'un L2 sur tout le latent serait dominé par des directions rapides qui
ne disent rien de la distance au goal. Comme rien n'y dépend d'un tirage,
`--train-seed` est sans effet sur cette tête.

**`knn`, rester près des données.** Proposition de notre part (`KnnHead`). Avec
une banque $B$ de 10 000 latents d'entraînement,

$$
c(z, g) = \lVert z - g \rVert^2 + \lambda \min_{b \in B} \lVert z - b \rVert^2 ,
$$

où le second terme pénalise les latents prédits qui sortent de la zone couverte
par les données (`--knn-lam` pour $\lambda$).

### 4.3 Têtes apprises sans label

**`straight`, redressement temporel.** D'après Wang et al. (2026). Un MLP $h$
plonge le latent en dimension 128. Avec $v_0 = h(z_{t+1}) - h(z_t)$ et
$v_1 = h(z_{t+2}) - h(z_{t+1})$, la perte pousse deux pas consécutifs à être
alignés (`straight_loss`) :

$$
\mathcal L = \mathbb E \big[ 1 - \cos(v_0, v_1) \big] + \beta\, \mathrm{SIGReg}(h(z)) .
$$

SIGReg empêche $h$ de tout écraser sur une droite en poussant la loi de $h(z)$
vers une gaussienne isotrope, avec $\beta = 0{,}01$. Avec `--chord 7`, la perte
compare plutôt $h(z_{t+1}) - h(z_t)$ et $h(z_{t+k}) - h(z_t)$ pour $k$ tiré
entre 2 et 7. Le coût est $c(z, g) = \lVert h(z) - h(g) \rVert^2$. Une
différence importante avec l'article est que Wang et al. redressent le latent
pendant l'entraînement du world model, alors que nous redressons après coup un
latent gelé.

**`steps`, régression du nombre de pas.** Proposition de notre part
(`steps_loss`). Pour deux latents $z_t$ et $z_{t+k}$ du même épisode, avec $k$
uniforme jusqu'à `--max-steps`, deux réseaux de valeur régressent
$-\log(1 + k)$ en moindres carrés. Le coût est $\tfrac12(-V_1 - V_2)$, qui
estime $\log(1 + k)$. `--grad-pen 1` ajoute une pénalité pour que la norme du
gradient du coût le long du segment de $z_t$ à $z_{t+k}$ corresponde à la pente
moyenne attendue.

**`hilp`, représentation de Hilbert.** D'après Park et al. (2024). Deux réseaux
$\varphi_1$ et $\varphi_2$, MLP à trois couches cachées, envoient le latent dans
$\mathbb{R}^{32}$ et définissent

$$
V_k(z, g) = - \lVert \varphi_k(z) - \varphi_k(g) \rVert ,
$$

entraînées par la perte de GCIVL (section 4.1). La valeur est donc contrainte à
être une distance dans un espace euclidien. Le coût est la moyenne des deux
distances.

**`gcivl`, valeur conditionnée au goal.** D'après la méthode GCIVL d'OGBench
(Park et al., 2024), elle-même tirée d'IQL. Deux réseaux $V_1$ et $V_2$, MLP à
trois couches cachées, prennent la concaténation $(z, g)$ et renvoient un
scalaire. La perte est celle de la section 4.1, sans contrainte de forme sur
$V$. Le coût vaut $-\tfrac12 (V_1 + V_2)$.

**`qrl`, quasimétrique.** D'après Wang et al. (2023). Un MLP $\varphi$ envoie le
latent dans 64 composantes de dimension 8. La distance $d(\varphi(z), \varphi(g))$ est
la distance IQE, qui peut être asymétrique. L'objectif pousse les paires
aléatoires à être loin tout en gardant à moins de 1 la distance entre deux pas
consécutifs, cette contrainte étant tenue par un multiplicateur de Lagrange
appris (`qrl_loss`). Le coût est $d(\varphi(z), \varphi(g))$.

**`crl`, contrastive RL métrique.** D'après Eysenbach et al. (2022), dans la
variante où le critique est une distance. Un réseau $\varphi$ encode l'état et
un réseau $\psi$ encode le goal, tous deux dans $\mathbb{R}^{64}$. Dans un lot de
$n$ latents $z_{t_i}$, le positif de $z_{t_i}$ est $z_{t_i + k_i}$ dans le même
épisode, avec $k_i$ géométrique de paramètre $1 - \gamma$. Les autres latents du
lot servent de négatifs. Avec
$\ell_{ij} = - \lVert \varphi(z_{t_i}) - \psi(z_{t_j + k_j}) \rVert$, la perte est
l'InfoNCE symétrique (`crl_loss`)

$$
\mathcal L = - \frac1n \sum_{i} \log \frac{e^{\ell_{ii}}}{\sum_j e^{\ell_{ij}}}
- \frac1n \sum_{j} \log \frac{e^{\ell_{jj}}}{\sum_i e^{\ell_{ij}}} ,
$$

et le coût est $c(z, g) = \lVert \varphi(z) - \psi(g) \rVert$.

### 4.4 Têtes qui lisent l'état du simulateur

Ces têtes servent de références. Elles mesurent ce qu'un coût qui connaîtrait
le vrai état pourrait apporter avec ce world model et ce planner.

**`sup`, régression de l'état.** Un MLP $h$ régresse en moindres carrés l'état
standardisé $s$ (position du robot sur AntMaze, agent et bloc sur Push-T, bras
et cube sur Cube). `--sup-query` choisit l'objet seul, l'agent seul ou les deux.
Le coût est $c(z, g) = \lVert h(z) - h(g) \rVert^2$.

**`geo` et `geo_eu`, distance dans le labyrinthe.** Sur AntMaze seulement
(`geo_loss`). Deux réseaux de valeur régressent l'opposé de la longueur du plus
court chemin entre les positions du robot dans deux images (de la distance en
ligne droite pour `geo_eu`). Le coût est l'opposé de la valeur.

**`query`, coût configurable.** Tête du premier tour, écrite d'après une
description de ConfigWM. Un MLP modulé par FiLM selon une requête $q$ (objet,
agent ou tout) est entraîné par InfoNCE, le positif d'un latent étant le latent
le plus proche de lui dans les facteurs du simulateur que désigne $q$
(`query_loss`). Le coût est $\lVert h(z, q) - h(g, q) \rVert^2$.

### 4.5 Combinaisons de coûts

**`sum:`** additionne le L2 et une tête (`SumHead`). Chaque terme est divisé par
sa médiane, calculée sur le premier lot de candidats du planner puis gardée :

$$
c(z, g) = \frac{\lVert z - g \rVert^2}{s_{L2}} + \frac{c_{\mathrm{tête}}(z, g)}{s_{\mathrm{tête}}} .
$$

Multiplier un coût seul par une constante ne change pas le plan retenu alors que
dans une somme l'échelle relative des deux termes compte. La division par les
médianes les met donc à la même échelle.

**`ens:` et `ensp:`** prennent la moyenne des coûts de trois graines
d'entraînement d'une même tête (`EnsHead`), avec en plus leur écart-type pour
`ensp:`, ce qui pénalise les états où les graines ne s'accordent pas.

## 5. Évaluation

Chaque environnement a deux jeux de 50 tâches, l'un pour le développement et
l'autre pour la confirmation. Ils n'ont aucune tâche en commun et ne recoupent
ni les tâches de test du dépôt d'origine ni les épisodes sur lesquels les têtes
s'entraînent.

| Environnement | Développement | Confirmation | Entraînement des têtes |
|---|---|---|---|
| Push-T | épisodes 2000 à 2099 du jeu d'entraînement | épisodes 2100 à 2199 | épisodes 0 à 1999 |
| Cube | 50 tâches tirées des épisodes d'indice 4206 et plus | épisodes 4000 à 4199 | épisodes 0 à 3999 |
| AntMaze | générateur des tâches de test, graine 2026 | même générateur, graine 2027 | 4000 premiers épisodes de `visual_antmaze_medium_explore_stitch` |

Sur AntMaze les 100 tâches sont toutes à trois cases de grille entre départ et
goal. Les tâches de développement de Cube ont été construites à la main avant
ce protocole, avec une règle de tirage qui n'a pas été conservée.

Un coût est évalué sur les trois seeds du world model. Le taux de réussite est
la part des 50 tâches réussies, moyennée sur les seeds. L'écart au L2 est la
différence de réussite tâche par tâche, moyennée sur les seeds communes, avec un
intervalle bootstrap à 95 % qui rééchantillonne les tâches (2000 tirages). Un
coût bat le L2 quand cet intervalle reste au-dessus de 0.

Comme beaucoup de coûts ont été comparés sur les mêmes 50 tâches de
développement, le meilleur d'entre eux est favorisé par la sélection. Tous les
réglages se font donc sur le jeu de développement. Seul un coût qui y bat le
L2 passe sur le jeu de confirmation, où rien n'est réglé. Il est dit confirmé si
son écart y reste au-dessus de 0. Le L2 est aussi rejoué plusieurs fois sur les
mêmes tâches, ce qui mesure le bruit du planning à coût identique.

## 6. Carte du code

Nos fichiers sont rangés dans l'arborescence de H-JEPA. Tout le reste du dépôt
vient du code d'origine.

| Fichier | Fonction ou classe | Rôle |
|---|---|---|
| `code/h_jepa/cost_heads_data.py` | `encode_frames`, `read_episodes`, `read_proprio`, `Latents` | lecture des jeux HDF5, encodage par le world model gelé, accès aux latents par épisode |
| `code/h_jepa/encode_latents.py` | `main` | encode une fois le jeu d'entraînement pour les trois seeds (section 2) |
| `code/h_jepa/train_cost_head.py` | `sample_goals`, `gcivl_loss` | tirage des goals et perte de GCIVL, communs à `gcivl` et `hilp` (section 4.1) |
| | `straight_loss`, `steps_loss`, `qrl_loss`, `crl_loss`, `geo_loss`, `query_loss` | pertes des autres têtes (sections 4.3 et 4.4) |
| | `slow_basis` | base des directions lentes (section 4.2) |
| | `main` | choisit la tête selon `--head`, l'entraîne et enregistre `head.pt` |
| `code/h_jepa/cost_heads.py` | `L2Head`, `SlowHead`, `KnnHead`, `ProjHead`, `QRLHead`, `GCIVLHead`, `HilpHead`, `CrlHead`, `QueryHead` | une classe par tête, chacune avec sa méthode `pair_cost(z, g)` |
| | `SumHead`, `EnsHead`, `PowHead` | combinaisons `sum:`, `ens:`, `ensp:` et `sqrt:` (section 4.5) |
| | `build_head` | construit une tête à partir de son nom ou du chemin de `head.pt` |
| | `install_cost_head` | remplace le critère du world model par la tête, c'est le seul point de contact avec le planner (section 3) |
| `code/h_jepa/planning_eval.py` | option `++cost_head=` | script de planning du dépôt d'origine, où nous avons seulement ajouté le chargement de la tête |
| `code/h_jepa/scripts/cost_heads/job.sh` | `encode`, `devtasks`, `train`, `plan` | point d'entrée de tous les jobs, un GPU par job |
| `code/h_jepa/scripts/cost_heads/paired_table.py` | `main` | tableaux de réussite et écart apparié au L2 avec son intervalle bootstrap (section 5) |
| `code/h_jepa/cost_diagnostic.py`, `code/h_jepa/cost_probe.py` | `main` | outils du premier tour, à savoir le classement des coûts sur des trajectoires expertes sans planner et un linear probe de l'état |
| `code/stable_worldmodel/solver/cem.py` | | planner CEM ajouté au premier tour pour comparer avec la descente de gradient |

### Refaire un run

Il faut d'abord installer l'environnement depuis `code/`, où se trouve
`pyproject.toml`, puis télécharger les jeux de données,
les tâches de test et les checkpoints en suivant les sections 1, 3.1, 3.2 et
3.4 du [README d'origine de H-JEPA](code/docs/README_H-JEPA.md). Les checkpoints LeWM
sont les dossiers `<env>_lewm` de la section 3.4. Tout est rangé sous
`$HJEPA_HOME`. Depuis la racine du dépôt, pour la tête `hilp` sur AntMaze :

```bash
export ENV=ant MODEL=lewm
J=code/h_jepa/scripts/cost_heads/job.sh
H=$HJEPA_HOME
bash $J encode                                   # latents gelés du jeu d'entraînement
bash $J devtasks                                 # 50 tâches de développement
bash $J devtasks conf                            # 50 tâches de confirmation
bash $J train 42 hilp_g95 --head hilp --gamma 0.95 --out-dim 32
bash $J plan ant_flat 42 hilp_g95 gd_hilp_g95 \
  load_eval_trajs_path=$H/dev_tasks/ant_dev50.pt output.dir=$H/ant_lewm/results/plan_dev/gd_hilp_g95/seed42
bash $J train 42 slow4 --head slow --out-dim 4      # rien à apprendre, la base est calculée
bash $J plan ant_flat 42 sum:slow4 gd_sum_slow4 \
  load_eval_trajs_path=$H/dev_tasks/ant_conf50.pt output.dir=$H/ant_lewm/results/plan_conf/gd_sum_slow4/seed42
```

Le nom d'une tête entraînée suffit après `plan`, le script la retrouve sous
`$HJEPA_HOME/<env>_lewm/heads/<nom>/seed<s>/head.pt`. Une tête réutilisée sur
une autre seed doit être entraînée sur cette seed. Les dossiers de runs écrits
sous `$HJEPA_HOME/<env>_lewm/results/` se copient dans
`resultats/bruts/cost_heads_lewm/<env>/`, puis les tableaux se calculent par

```bash
python code/h_jepa/scripts/cost_heads/paired_table.py resultats/bruts/cost_heads_lewm/ant/plan_dev --paired
python code/h_jepa/scripts/cost_heads/paired_table.py resultats/bruts/cost_heads_lewm/ant/plan_conf --paired
```
