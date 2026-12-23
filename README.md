# PSC X2025 : coûts de planification sur un world model JEPA

Ce dépôt réunit le code et les comptes rendus de notre projet scientifique
collectif. Il part d'un fork de [H-JEPA](code/docs/README_H-JEPA.md) dont nous
reprenons le code.

## Le sujet

Un world model JEPA encode chaque image en un vecteur appelé latent, puis prédit
le latent qui suivra une suite d'actions. Pour atteindre un goal donné sous forme
d'image, le planner cherche la suite d'actions dont le latent prédit à la fin est
le plus proche du latent du goal. Cette proximité est le coût de planification,
qui vaut par défaut la distance L2 entre les deux latents.

Nous cherchons si un autre coût planifie mieux quand tout le reste est fixé. Le
world model est gelé, ce qui veut dire que ni son encodeur ni son prédicteur ne
sont réentraînés. Le planner garde lui aussi ses réglages d'origine. Une tête de
coût est un petit réseau entraîné sur les latents gelés pour remplacer le L2 ou
s'y ajouter.

## D'où vient la question

Wang et al. ([Temporal Straightening for Latent Planning](https://arxiv.org/abs/2603.12231),
2026) partent du constat que les trajectoires encodées par un encodeur visuel
pré-entraîné sont souvent très courbes, si bien que la distance euclidienne entre
deux latents représente mal la distance géodésique le long des transitions
possibles. Ils ajoutent à l'entraînement conjoint de l'encodeur et du prédicteur
d'un JEPA un régulariseur de courbure qui redresse localement les trajectoires
latentes. D'après leurs expériences, ce redressement rapproche la distance
euclidienne de la distance géodésique et stabilise le planning par gradient, avec
un success rate nettement plus élevé sur leurs tâches d'atteinte de goal.

Destrade et al. ([Value-Guided Action Planning with JEPA World Models](https://arxiv.org/abs/2601.00844),
2025) façonnent eux aussi l'espace latent pendant l'entraînement, de sorte que
l'opposé de la fonction de valeur conditionnée au goal soit approché par une
distance ou une quasi-distance entre latents. Ils rapportent un planning
nettement meilleur qu'avec un JEPA standard sur des tâches de contrôle simples.

Comme ces deux travaux modifient l'entraînement du world model lui-même, nous
avons voulu savoir si un coût appris à part sur un world model gelé en retrouve
une partie des bénéfices. Ce cadre permet en outre de juger toutes les têtes sur
un même world model avec les mêmes tâches et le même planner. Le world model
gelé est un H-JEPA à un seul étage, publié avec H-JEPA sous le nom `<env>_lewm`.
Il reprend l'architecture de LeWM (Maes et al.,
[LeWorldModel](https://arxiv.org/abs/2603.19312), 2026), un JEPA entraîné de
bout en bout depuis les pixels avec une loss de prédiction du latent suivant et
un régulariseur, SIGReg, qui pousse les latents vers une loi gaussienne. Les
checkpoints ont été entraînés par les auteurs de H-JEPA avec leur propre code et
`num_levels: 1`.

## Les têtes de coût et leur origine

Les têtes sans label n'utilisent que les latents gelés et les actions des
trajectoires d'entraînement.

| Tête | Coût | Origine |
|---|---|---|
| `straight` | L2 dans un projecteur appris pour que les trajectoires y soient droites, régularisé par SIGReg | le redressement de Wang et al., appliqué ici à une tête sur des latents gelés au lieu du world model |
| `hilp` | distance dans une représentation où elle suit la distance temporelle entre états, c'est-à-dire le nombre minimal de pas pour aller de l'un à l'autre | représentation de Hilbert de Park et al. ([HILP](https://arxiv.org/abs/2402.15567), 2024) |
| `crl` | distance entre deux plongements appris par apprentissage contrastif sur les trajectoires | RL contrastif d'Eysenbach et al. ([2022](https://arxiv.org/abs/2206.07568)) |
| `gcivl` | opposé d'une valeur conditionnée au goal, apprise par régression d'expectile avec la récompense « goal atteint » | GCIVL tel que l'implémente OGBench (Park et al., [2024](https://arxiv.org/abs/2410.20092)), dérivé d'IQL (Kostrikov et al., [2021](https://arxiv.org/abs/2110.06169)) |
| `qrl` | valeur quasimétrique | QRL de Wang et al. ([2023](https://arxiv.org/abs/2304.01203)) |
| `steps` | régression du logarithme du nombre de pas entre deux états | proposition de notre part, comme forme la plus simple de distance temporelle |
| `slow` | L2 restreint aux directions du latent qui varient le moins d'un pas au suivant | proposition de notre part, sur le principe de l'analyse en composantes lentes |
| `knn` | L2 plus la distance du latent prédit au plus proche latent du jeu d'entraînement | proposition de notre part, pour garder le plan près des données |
| tête à query | distance sous une query qui désigne l'objet ou l'agent | écrite d'après une description de ConfigWM |

Les têtes `sup` et `geo` lisent l'état du simulateur, comme la
position de l'agent ou la longueur du plus court chemin dans le labyrinthe.
Elles indiquent ce qu'un meilleur coût peut espérer et ne comptent pas comme
résultats sans label. Le préfixe `sum:` additionne le L2 et une tête.

## Résultats en bref

Une tâche donne un état de départ et une image du goal. Le planner ne voit que des
images et doit amener le système au goal dans un budget de pas fixé. Sur Push-T
et Cube, départ et goal sont deux images d'un même épisode du jeu de données,
alors que sur AntMaze un générateur place le goal à trois cases du départ.

| Environnement | Tâche | Réussite | Budget |
|---|---|---|---|
| Push-T | pousser un bloc en T sur une table 2D jusqu'à la pose du goal, situé 75 pas plus loin dans l'épisode | bloc et agent à moins de 20 pixels du goal et bloc tourné de moins de 20° | 90 pas |
| OGBench Cube | saisir un cube avec un bras robotique et le déplacer, le goal étant pris 20 pas plus loin autour de la prise | cube à moins de 4 cm de sa position dans le goal | 30 pas |
| Visual AntMaze | amener un robot à quatre pattes jusqu'à une case d'un labyrinthe, à trois cases du départ | critère de réussite de l'environnement OGBench | 350 pas |

Le tableau suivant donne le taux de réussite moyen sur 50 tâches et sur les trois
seeds du world model. Le L2 est la baseline, la tête supervisée lit l'état du
simulateur pendant son entraînement et sert de référence haute, tandis que la
tête sans label n'utilise que les latents.

| Environnement | L2 | Meilleure tête sans label | Tête supervisée |
|---|---|---|---|
| Visual AntMaze | 15,3 % | **59,3 %** (`hilp`) | 62,0 % (distance entre positions du robot) |
| Push-T | 35,3 % | 72,0 % (L2 + `gcivl`), une seule seed | 75,3 % (L2 + position du bloc et de l'agent) |
| OGBench Cube | 35,3 % | 31,3 % (L2 + `straight`) | 27,3 % (L2 + position du bras) |

Les chiffres d'AntMaze et de Push-T viennent du jeu de confirmation, sur lequel
aucun réglage n'est fait. Sur Cube aucun coût n'a battu le L2 sur le jeu de
développement, si bien qu'aucun n'est passé en confirmation et que la ligne
donne les chiffres de développement. Sur AntMaze, une tête apprise sans label sur
le world model gelé quadruple donc presque le taux de réussite du L2 et approche
la tête supervisée. Sur Push-T, la tête `gcivl` ajoutée au L2 doit encore être
confirmée sur les trois seeds, alors que sur Cube ni les têtes sans label ni les
têtes supervisées ne font mieux que le L2. Ce qui est gelé, ce qui est
entraîné, la perte de chaque tête et la façon dont le coût entre dans le
planner sont décrits dans [`METHODE.md`](METHODE.md). Les tableaux complets et
les limites sont dans [`resultats/`](resultats/README.md).

## Organisation du dépôt

| Document | Contenu |
|---|---|
| [`METHODE.md`](METHODE.md) | théorie, ce qui est gelé et ce qui est appris, planner, toutes les têtes avec leur perte, protocole d'évaluation, carte du code et commandes pour refaire un run |
| [`resultats/`](resultats/README.md) | tableaux complets par environnement, limites et fichiers bruts de chaque run |
| [`references/`](references/README.md) | banque d'articles clés (`SUMMARY.md` + script de téléchargement des PDF) |
| [`code/`](code/docs/README_H-JEPA.md) | code de H-JEPA avec nos ajouts, et sa documentation d'origine en anglais dans `code/docs/` |

Notre code se trouve dans `code/h_jepa/`, au milieu du code de H-JEPA. La carte du
code de [`METHODE.md`](METHODE.md) indique quels fichiers sont les nôtres.

## Code de départ

Le code d'entraînement et de planification vient de H-JEPA (Zhang, Terver et al.,
2026), lui-même construit sur LeWM et stable-worldmodel. Son
[README d'origine](code/docs/README_H-JEPA.md) décrit l'installation, les jeux de
données et l'entraînement des world models que nous gelons ensuite. Le tout reste
sous licence MIT (voir `LICENSE`).
