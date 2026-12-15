# Protocole : du world model gelé au coût du planner

Cette page décrit ce que nous gelons, ce que nous entraînons et comment le coût
appris entre dans le planner. Elle ne détaille que les têtes qui ont donné nos
meilleurs résultats, à savoir `hilp`, `crl` et `slow` sur Visual AntMaze et la
somme du L2 et de `gcivl` sur Push-T. Les autres têtes sont décrites dans
[`COUTS_LEWM_TROIS_ENVS.md`](COUTS_LEWM_TROIS_ENVS.md). Les numéros de ligne
renvoient à `h_jepa/train_cost_head.py`.

## Processus général

On note $o_t$ l'observation au temps $t$ (une image, avec la proprioception du
robot sur AntMaze), $a_t$ l'action, $f$ l'encodeur et $P$ le prédicteur du world
model LeWM, de sorte que

$$
z_t = f(o_t), \qquad \hat z_{t+1} = P(\hat z_t, a_t).
$$

Le world model est celui publié avec H-JEPA, avec trois checkpoints par
environnement (seeds 42, 43 et 44).

1. **Geler le world model.** L'encodeur $f$ et le prédicteur $P$ ne sont jamais
   modifiés. Nous n'entraînons aucun world model.
2. **Encoder une fois le jeu d'entraînement.** `encode_latents.py` passe toutes
   les images des épisodes d'entraînement dans $f$ et enregistre les latents sur
   disque, à raison d'un fichier par seed du world model. Une tête n'apprend
   ensuite que sur ces latents, sans repasser par les images.
3. **Entraîner une tête de coût** $c(z, g)$ sur ces latents avec
   `train_cost_head.py`. Aucune tête sans label ne voit l'état du simulateur, une
   récompense de l'environnement ou un label humain. Elle n'utilise que l'ordre temporel des latents
   dans chaque épisode. Une tête est entraînée séparément pour chaque seed du
   world model, puisque les latents diffèrent d'un checkpoint à l'autre.
4. **Planifier avec ce coût** à la place du L2, sans rien changer d'autre au
   planner. `install_cost_head` (`cost_heads.py`) remplace le critère du world
   model par $c$, puis le planning est évalué sur 50 tâches.

Un pas de modèle $t \to t+1$ regroupe 5 pas de l'environnement. Dans les pertes
ci-dessous, $z_{t+1}$ désigne donc le latent de l'image prise 5 pas plus loin
dans le même épisode.

## Le planner

Le planner est la descente de gradient des configs `<env>_flat`
(`stable_worldmodel/solver/gd.py`). À chaque replanification, il part de
l'observation courante $o_0$ et de l'image du goal $o_g$, encodées en $z_0$ et
$g = f(o_g)$. Il tire $N$ suites d'actions $a_{0:H-1}$, les déroule dans le
prédicteur gelé et minimise pour chacune

$$
J(a_{0:H-1}) = c(\hat z_{H-1}, g) + c(\hat z_H, g),
$$

c'est-à-dire le coût des deux derniers latents prédits de l'horizon. Les
actions sont optimisées par AdamW pendant 90 itérations, le gradient traversant
le prédicteur et la tête, qui restent gelés. La suite de plus faible coût est
retenue, ses deux premiers pas de modèle sont exécutés dans le simulateur puis
le planner recommence depuis la nouvelle observation, jusqu'à épuiser le budget.

| Environnement | Horizon $H$ | Suites $N$ | Taux d'apprentissage | Budget |
|---|---|---|---|---|
| Push-T | 15 pas de modèle | 800 | 0,05 | 90 pas |
| OGBench Cube | 4 | 800 | 0,05 | 30 pas |
| Visual AntMaze | 23 | 100 | 0,3 | 350 pas |

Pour le L2, $c(z, g) = \lVert z - g \rVert^2$. Changer de tête ne modifie que
cette fonction.

## Réglages d'entraînement communs

Les têtes entraînées sont des MLP à couches cachées de largeur 512, chacune
suivie d'une LayerNorm et d'une GELU. L'entraînement dure 20 000 pas avec des
lots de 1024 latents, l'optimiseur AdamW, un pas de $3 \cdot 10^{-4}$ et un
weight decay de $10^{-4}$. Pour `hilp`, `crl` et `gcivl` le facteur d'actualisation
vaut $\gamma = 0{,}95$.

## `hilp` : représentation de Hilbert

D'après HILP (Park et al., 2024). Deux réseaux $\varphi_1$ et $\varphi_2$, MLP à
trois couches cachées, envoient le latent dans $\mathbb{R}^{32}$. Chacun définit
une valeur conditionnée au goal

$$
V_k(z, g) = - \lVert \varphi_k(z) - \varphi_k(g) \rVert, \qquad k \in \{1, 2\},
$$

qui doit approcher l'opposé du nombre de pas nécessaires pour aller de $z$ à $g$.

**Tirage des goals** (`sample_goals`, ligne 83). Pour un latent $z_t$ tiré au
hasard, le goal $g$ est le latent courant lui-même avec probabilité $0{,}2$, un
latent du même épisode $k$ pas de modèle plus loin avec probabilité $0{,}5$ (où
$k$ suit une loi géométrique de paramètre $1 - \gamma$) ou un latent quelconque
du jeu de données avec probabilité $0{,}3$.

**Perte** (`gcivl_loss`, ligne 102). La récompense est creuse et vaut $r = 0$
quand $g = z_t$ et $r = -1$ sinon. Le masque $m$ vaut 1 tant que le goal n'est pas atteint.
Des copies $\bar V_k$ des réseaux, mises à jour par moyenne glissante
($\bar\theta \leftarrow \bar\theta + 0{,}005\,(\theta - \bar\theta)$), donnent les
cibles

$$
q_k = r + \gamma\, m\, \bar V_k(z_{t+1}, g), \qquad
A = r + \gamma\, m \min\big(\bar V_1, \bar V_2\big)(z_{t+1}, g) - \tfrac12 \big(\bar V_1 + \bar V_2\big)(z_t, g).
$$

La perte est une régression en expectile de paramètre $\tau = 0{,}9$, pondérée
selon le signe de l'avantage $A$ :

$$
\mathcal L = \sum_{k=1}^{2} \mathbb E \Big[ \lvert \tau - \mathbf 1_{A < 0} \rvert \, \big(q_k - V_k(z_t, g)\big)^2 \Big].
$$

**Coût dans le planner.** $c(z, g) = \tfrac12 \big( \lVert \varphi_1(z) - \varphi_1(g) \rVert + \lVert \varphi_2(z) - \varphi_2(g) \rVert \big)$,
seul et sans le L2.

**Résultat.** Sur AntMaze, 59,3 % en confirmation contre 15,3 % pour le L2.

## `crl` : contrastive RL métrique

D'après Eysenbach et al. (2022), dans la variante où le critique est une
distance. Un réseau $\varphi$ encode l'état et un réseau $\psi$ encode le goal,
tous deux à valeurs dans $\mathbb{R}^{64}$.

**Perte** (`crl_loss`, ligne 119). Dans un lot de $n$ latents $z_{t_i}$, le
positif de $z_{t_i}$ est le latent $z_{t_i + k_i}$ du même épisode, avec $k_i$
géométrique de paramètre $1 - \gamma$. Les autres latents du lot servent de
négatifs. Avec $\ell_{ij} = - \lVert \varphi(z_{t_i}) - \psi(z_{t_j + k_j}) \rVert$,
la perte est l'InfoNCE symétrique

$$
\mathcal L = - \frac1n \sum_{i} \log \frac{e^{\ell_{ii}}}{\sum_j e^{\ell_{ij}}}
- \frac1n \sum_{j} \log \frac{e^{\ell_{jj}}}{\sum_i e^{\ell_{ij}}}.
$$

Deux latents proches dans le temps doivent donc être proches dans l'espace
appris.

**Coût dans le planner.** $c(z, g) = \lVert \varphi(z) - \psi(g) \rVert$, seul.

**Résultat.** Sur AntMaze, 56,0 % en confirmation contre 15,3 % pour le L2.

## `slow` : directions lentes du latent

Proposition de notre part, inspirée du principe de l'analyse en composantes
lentes. Cette tête n'a pas de paramètre appris par descente de gradient
(`slow_basis`, ligne 250). On centre et on blanchit le latent à l'aide de sa
covariance, puis on calcule la covariance de ses variations
$\Delta z = z_{t+1} - z_t$ sur un pas de modèle dans cette base blanchie. Ses
vecteurs propres de plus petites valeurs propres sont les directions où le
latent change le moins vite. La matrice $W \in \mathbb{R}^{D \times 8}$ garde les
8 plus lentes.

**Coût dans le planner.** $c(z, g) = \lVert W^\top (z - g) \rVert^2$, seul.
C'est un L2 restreint aux directions où le latent varie le moins d'un pas à
l'autre.

**Résultat.** Sur AntMaze, 52,0 % en confirmation contre 15,3 % pour le L2.

## L2 + `gcivl` : valeur conditionnée au goal

D'après la méthode GCIVL d'OGBench (Park et al., 2024), elle-même tirée d'IQL.
Deux réseaux $V_1$ et $V_2$, MLP à trois couches cachées, prennent la
concaténation $(z, g)$ et renvoient un scalaire. Les goals, la récompense, les
copies $\bar V_k$ et la perte en expectile sont exactement ceux de `hilp`, la
seule différence étant que $V_k$ n'est plus contrainte à être une distance.

**Coût dans le planner.** La valeur seule ne bat pas le L2 sur Push-T. Nous
l'ajoutons donc au L2 (`SumHead`), chaque terme étant divisé par sa médiane
$s_{L2}$ ou $s_V$ calculée sur le premier lot de candidats du planner :

$$
c(z, g) = \frac{\lVert z - g \rVert^2}{s_{L2}} + \frac{-\tfrac12 \big(V_1(z, g) + V_2(z, g)\big)}{s_V}.
$$

La division par les médianes met les deux termes à la même échelle, sans quoi
l'un écraserait l'autre dans la somme.

**Résultat.** Sur Push-T, 67,3 % en développement contre 48,0 % pour le L2. La
tête n'est meilleure que pour une graine d'entraînement sur trois et la
confirmation n'a tourné que sur une seed, ce qui en fait un résultat à
confirmer.

## Évaluation

Chaque environnement a deux jeux de 50 tâches qui n'ont aucun épisode en commun
avec l'entraînement des têtes. Tous les réglages se font sur le jeu de
développement. Seul un coût qui y bat le L2 passe sur le jeu de confirmation,
sur lequel rien n'est réglé. L'écart au L2 est la différence de réussite tâche
par tâche, moyennée sur les trois seeds, avec un intervalle bootstrap à 95 % qui
rééchantillonne les tâches. Un coût bat le L2 quand cet intervalle reste
au-dessus de 0.
