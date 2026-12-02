# Têtes de coût pour la planification latente (Push-T)

Branche `cost-heads`. Le document a trois parties :

1. **Têtes de coût sur un world model gelé** : on garde le checkpoint publié et on change seulement
   l'espace où se mesure la distance au but (sections Principe à Résultats).
2. **Entraînement joint** : le straightening est ajouté à l'entraînement du world model lui-même,
   comme dans l'article Temporal Straightening.
3. **Entraînement joint, 6 époques** : même idée, avec λ_curv fixé et le poids SIGReg de la tête
   qui varie.

## Principe

On part d'un world model H-JEPA **gelé** : l'encodeur et le prédicteur ne sont jamais
réentraînés. Ce sont les checkpoints publiés `pusht_hjepa_l2`, 3 seeds (42, 43, 44).

**Ce qui change d'une ligne du tableau à l'autre, c'est l'espace dans lequel on mesure la
distance au but.** La procédure de planification reste la même :

1. on propose une séquence d'actions sur 15 pas ;
2. le prédicteur de niveau 1 prédit l'état final ẑ ;
3. on mesure la distance entre ẑ et le latent du but g ;
4. on ajuste les actions pour réduire cette distance (descente de gradient ou CEM) ;
5. on exécute les premières actions, puis on recommence.

Par défaut, la distance est ‖ẑ − g‖² dans l'espace latent z de l'encodeur. C'est la baseline L2.

**Une « tête »** est un petit réseau h posé au-dessus de l'encodeur gelé. Il envoie z vers un
nouvel espace, et la distance devient ‖h(ẑ) − h(g)‖². On entraîne h après coup, sur les latents
du world model gelé, avec une loss propre à chaque méthode. Pour le straightening, c'est L_curv
(trajectoires droites dans l'espace de h) + SIGReg (contre le collapse, voir la section Têtes). **Cette loss ne sert
qu'à façonner l'espace de h : elle n'est jamais calculée pendant la planification.** En
planification, on minimise toujours une distance au but.

**Différence avec l'article Temporal Straightening (Wang et al. 2026).** Dans cet article, L_curv est ajoutée à
l'entraînement du world model lui-même : l'encodeur et le prédicteur apprennent ensemble dans
l'espace redressé. Ici, le world model est gelé, comme le demande le protocole, et on redresse
après coup avec une tête. Le prédicteur prédit donc toujours dans l'espace z d'origine, et h
est appliquée à ses prédictions. C'est une version post-hoc du straightening, pas la méthode
de l'article.

**Planificateur « plat ».** H-JEPA a deux niveaux. Le niveau 1 est le prédicteur pas à pas ;
le niveau 2 est un niveau plus abstrait, qui peut fixer des sous-buts. Ici, on n'utilise pas la
hiérarchie : toutes les lignes planifient avec le seul prédicteur de niveau 1. La ligne
« latent niveau 2 » se sert de l'encodeur de niveau 2 uniquement comme espace de distance,
comme une tête qu'on n'aurait pas besoin d'entraîner.

Réglages communs :
- horizon de 15 pas modèle ;
- distance calculée sur les 2 derniers pas prédits (`cost_last_n`) ;
- replanification toutes les 10 actions, budget de 90 actions ;
- 50 tâches fixes `goal_offset_75_val`, but à 75 pas d'env.

## Têtes

| nom | coût | entraînement |
|---|---|---|
| L2 | ‖z − g‖² dans le latent de niveau 1 | aucun (coût natif) |
| straight_c1_s{λ} | ‖h(z) − h(g)‖², h MLP 192→512→512→128 | 1 − cos(v_t, v_{t+1}) sur h + λ·SIGReg(h(z)), 30k pas |
| sigreg_only | idem | SIGReg seul (contrôle) |
| qrl (b) | IQE d(φ(z) → φ(g)), 64 composantes × 8 | méthode de l'article QRL (Wang et al. 2023), contrainte d(s, s') ≤ 1, 100k pas |
| gcivl (c) | −V(z, g) | GCIVL, de l'article OGBench (Park et al. 2024), récompense sparse « but atteint », γ 0,99, expectile 0,9, 100k pas |
| level2 (d) | ‖E₂(z) − E₂(g)‖², E₂ encodeur de niveau 2 d'H-JEPA | aucun (coût de `pusht_l2_project`) |

Un pas = un pas modèle = 5 pas d'env. Les têtes s'entraînent sur les latents gelés de
4 000 épisodes de `pusht_expert_train` (498k frames, `encode_latents.py`). Les lettres (b), (c),
(d) renvoient aux pistes de la consigne de Basile.

Ce que fait chaque tête :

- **L2** : la distance euclidienne dans l'espace latent z du world model, sans rien entraîner.
  C'est le coût d'origine d'H-JEPA et la référence de tout le document.
- **straight_c1_s{λ}** (straightening) : un MLP h envoie z dans un espace de dimension 128. On
  l'entraîne pour que les trajectoires expertes y deviennent des lignes droites :
  L_curv = 1 − cos(v_t, v_{t+1}), où v_t = h(z_{t+1}) − h(z_t) est la vitesse le long de la
  trajectoire. L_curv est nulle quand deux vitesses successives ont la même direction. Sur une
  trajectoire droite, la distance au but décroît régulièrement, ce qui devrait guider
  l'optimiseur. Seule, cette loss a une solution triviale : envoyer tous les états sur une même
  droite, voire un même point (collapse). On ajoute donc SIGReg, une régularisation tirée de
  l'article LeJEPA (Balestriero et LeCun 2025), qui pousse la distribution de h(z) vers une
  gaussienne isotrope et l'empêche de s'écraser. « c1 » est le poids de L_curv (1) ; « s{λ} » est
  le poids λ de SIGReg.
- **sigreg_only** : la même tête, entraînée avec SIGReg seul. C'est un contrôle : il vérifie que
  ce qui change le classement vient bien du straightening et pas de la régularisation.
- **qrl (b)** : la méthode de l'article Quasimetric RL (Wang et al. 2023). Elle apprend une
  quasi-distance d(z → g) : une distance qui peut être asymétrique (aller de A à B peut coûter
  plus que de B à A) mais respecte l'inégalité triangulaire. Elle est paramétrée par un IQE (Interval Quasimetric Embedding, article de Wang et Isola 2022). L'entraînement écarte au maximum
  des paires d'états tirées au hasard, sous la contrainte d ≤ 1 entre deux états consécutifs. d
  approche donc le nombre minimal de pas pour aller de z à g.
- **gcivl (c)** : GCIVL (goal-conditioned implicit V-learning), une méthode de RL hors ligne
  conditionnée par un but, tirée de l'article OGBench (Park et al. 2024). On apprend une fonction
  de valeur V(z, g) avec une récompense sparse (0 si le but est atteint, −1 sinon) et une
  régression par expectile (0,9), qui estime une valeur optimiste à partir des seules données
  expertes. −V(z, g) mesure alors, à l'actualisation γ près, le nombre de pas restants jusqu'au
  but ; c'est le coût utilisé.
- **level2 (d)** : la distance dans l'espace du niveau 2 d'H-JEPA. L'encodeur de niveau 2, E₂,
  prend le latent de niveau 1 et produit une représentation plus abstraite, entraînée à prédire à
  un pas de temps double (stride 2). Ici E₂ sert seulement d'espace de distance, comme une tête
  déjà entraînée par H-JEPA ; la planification reste au niveau 1.

## Diagnostic offline (étape 2)

`cost_diagnostic.py`, sur `pusht_expert_val` (21 épisodes experts, held-out) : 939 segments
de 15 pas (but = dernière frame, 75 pas d'env comme les tâches). Spearman entre c et le nombre
de pas restants (moyenne par segment), monotonie (fraction des pas où c baisse), sur les latents
encodés et sur les latents prédits par le prédicteur en boucle ouverte avec les actions expertes
(historique 1, comme en planification). Effective rank (RankMe, article de Garrido et al. 2023) de l'espace du coût sur 10k
états d'entraînement.

## Planification (étapes 1 et 4)

- **GD** : `pusht_flat` inchangé (AdamW, 800 échantillons × 90 pas), le planificateur plat de
  l'article H-JEPA.
- **CEM-300** : `pusht_flat_cem`, réglage par défaut de l'article LeWorldModel (LeWM) (300 échantillons, 30 élites, 30 itérations).
- **iCEM-3000** : `pusht_flat_icem`, CEM avec momentum 0,5 et 30 élites conservées,
  3000 échantillons × 60 itérations (calcul comparable au GD).

## Résultats

Push-T, 939 segments de 15 pas (but à 75 pas d'env). **3 seeds** de world model (42, 43, 44) :
chaque valeur est la moyenne ± erreur standard sur ces 3 seeds, sauf mention contraire dans la
ligne (une tête est entraînée et évaluée sur les latents du world model de même seed).

| coût | Spearman (encodé) | Spearman (prédit) | monotonicité (encodé / prédit) | effective rank | success rate CEM-300 | success rate iCEM-3000 | success rate GD |
|---|---|---|---|---|---|---|---|
| L2 (latent niveau 1) | 0.64 ± 0.01 | 0.45 ± 0.02 | 0.67 ± 0.00 / 0.62 ± 0.01 | 103.4 ± 0.9 (/192) | 10.0 ± 1.2 | 16.7 ± 1.3 | 40.7 ± 1.8 |
| latent niveau 2 H-JEPA (d) | 0.69 ± 0.01 | 0.55 ± 0.01 | 0.70 ± 0.00 / 0.65 ± 0.00 | 86.4 ± 0.3 (/192) | **12.7 ± 3.5** | **23.3 ± 4.1** | **43.3 ± 2.7** |
| straight_c1_s0 | 0.67 ± 0.06 | 0.57 ± 0.03 | 0.71 ± 0.03 / 0.68 ± 0.01 | 2.0 ± 0.0 (/128) | – | – | 0.7 ± 0.7 |
| straight_c1_s0.001 | 0.74 ± 0.01 | 0.64 ± 0.02 | 0.75 ± 0.01 / **0.70 ± 0.01** | 16.6 ± 0.3 (/128) | 12.0 ± 2.3 | 16.0 ± 2.3 | 22.7 ± 2.4 |
| straight_c1_s0.01 | 0.67 ± 0.00 | 0.46 ± 0.01 | 0.67 ± 0.01 / 0.61 ± 0.01 | 66.9 ± 0.5 (/128) | – | – | 28.7 ± 2.7 |
| straight_c1_s0.1 | 0.56 ± 0.02 | 0.29 ± 0.01 | 0.66 ± 0.00 / 0.58 ± 0.00 | 125.9 ± 0.1 (/128) | – | – | 21.3 ± 1.8 |
| straight_c1_s1 | 0.44 ± 0.02 | 0.22 ± 0.02 | 0.61 ± 0.01 / 0.55 ± 0.00 | 127.2 ± 0.0 (/128) | – | – | – |
| SIGReg seul (contrôle) | 0.36 ± 0.01 | 0.20 ± 0.02 | 0.59 ± 0.00 / 0.55 ± 0.00 | 127.3 ± 0.0 (/128) | – | – | – |
| QRL (b) | 0.83 ± 0.00 | 0.46 ± 0.02 | 0.76 ± 0.00 / 0.63 ± 0.01 | 9.0 ± 0.5 (/512) | – | – | 6.7 ± 0.7 |
| GCIVL (c) | 0.88 ± 0.00 | 0.33 ± 0.03 | **0.79 ± 0.00** / 0.62 ± 0.01 | – | – | – | 33.3 ± 2.7 |
| niveau 2 + straight_c1_s0.001 (2 seeds : 42, 43) | 0.76 ± 0.00 | **0.66 ± 0.01** | 0.77 ± 0.00 / 0.69 ± 0.00 | 16.4 ± 0.3 (/128) | – | – | 29.0 ± 3.0 |
| niveau 2 + straight_c1_s0.01 | 0.66 ± 0.01 | 0.46 ± 0.02 | 0.67 ± 0.00 / 0.60 ± 0.01 | 66.0 ± 0.6 (/128) | – | – | 26.7 ± 2.4 |
| niveau 2 + straight_c1_s0.1 | 0.57 ± 0.01 | 0.29 ± 0.00 | 0.65 ± 0.00 / 0.58 ± 0.00 | 125.2 ± 0.1 (/128) | – | – | 23.3 ± 1.3 |
| niveau 2 + SIGReg seul (contrôle) | 0.39 ± 0.00 | 0.20 ± 0.01 | 0.60 ± 0.00 / 0.55 ± 0.00 | 127.2 ± 0.0 (/128) | – | – | 18.7 ± 2.4 |
| niveau 2 + QRL (b) | 0.83 ± 0.01 | 0.50 ± 0.03 | 0.76 ± 0.00 / 0.64 ± 0.01 | 8.5 ± 0.2 (/512) | – | – | 10.0 ± 1.2 |
| niveau 2 + GCIVL (c) | **0.89 ± 0.00** | 0.33 ± 0.02 | **0.79 ± 0.00** / 0.61 ± 0.00 | – | – | – | 28.7 ± 2.9 |

En gras : meilleur résultat de chaque colonne. En CEM-300, l'écart avec straight_c1_s0.001
(12,0) est dans le bruit. Pas de gras pour l'effective rank : ce n'est pas un score à maximiser,
seulement un indicateur de collapse (un rang très bas signale un collapse).
Lignes `straight_c1_s{λ}` : straightening (poids 1) + SIGReg de poids λ.
Lignes « niveau 2 + … » : même tête, entraînée sur les latents de niveau 2 E₂(z) au lieu de z
(coût ‖h(E₂(ẑ)) − h(E₂(g))‖²). « niveau 2 + straight_c1_s0.001 » : 2 seeds (42, 43), le job de la
seed 44 est mort pendant l'entraînement (machine injoignable). « – » = non évalué (voir plus bas).

### Lecture

- **Collapse.** Sans SIGReg, la tête straightening tombe à un effective rank de 2/128 ; en
  planification GD elle s'effondre aussi (0,7 %). SIGReg l'évite ; SIGReg seul est le pire coût
  au diagnostic, le gain de classement vient donc du straightening.
- **Diagnostic ≠ planification.** straight_c1_s0.001 a le meilleur Spearman sur latents prédits
  (0,64) mais planifie moins bien que L2 en GD (22,7 % contre 40,7 %). Les variantes de rang plus
  élevé (λ 0,01 : 28,7 % ; λ 0,1 : 21,3 %) ne rattrapent pas L2. Le Spearman le long de
  trajectoires expertes ne mesure pas si le coût sépare des états hors de ces trajectoires, que
  l'optimiseur visite.
- **Latent de niveau 2 (d)** : meilleur coût en planification avec les trois planificateurs
  (43,3 % en GD, 23,3 % en iCEM), et 2ᵉ au diagnostic sur latents prédits parmi les têtes non
  effondrées (0,55).
- **QRL / GCIVL** : excellents sur latents encodés (0,83 / 0,88), beaucoup moins sur latents
  prédits (0,46 / 0,33). En GD pourtant, GCIVL (33,3 %) planifie mieux que toutes les têtes
  straightening, alors que QRL s'effondre (6,7 %) avec un Spearman prédit équivalent à celui de L2 :
  le diagnostic ne prédit pas le classement en planification.
- **Têtes sur le niveau 2.** Entraîner les têtes sur E₂(z) plutôt que z ne change presque rien au
  diagnostic (straightening λ 0,001 : 0,66 contre 0,64 sur latents prédits). En GD, cela aide un peu
  le straightening (29,0 % contre 22,7 %) et QRL (10,0 % contre 6,7 %), dégrade un peu GCIVL (28,7 %
  contre 33,3 %). Aucune tête ne bat le latent de niveau 2 seul (43,3 %) ni même L2 (40,7 %) : la
  distance brute dans l'espace du world model reste le meilleur coût.
- **CEM.** Sur ce problème (horizon 15 × 10 dimensions d'action), le CEM optimise bien moins que
  le GD : coût prédit médian atteint sur 16 segments val 380 (CEM-300) et 274 (iCEM-3000), contre
  47 (GD) et 258 (actions expertes) (`debug_solvers.py`). iCEM et GD classent les trois coûts
  évalués dans le même ordre (niveau 2 > L2 ≥ straightening) ; en CEM-300 les écarts sont dans
  le bruit.

### Pourquoi pas de success rate pour la plupart des têtes

La consigne de Basile (étape 4) dit : « seules les 2 meilleures têtes passent en CEM ». J'ai retenu
les deux meilleures au Spearman sur latents prédits, parmi les têtes non effondrées :
straight_c1_s0.001 (0,64) et level2 (0,55). J'ai ajouté de moi-même la descente de gradient pour
trois autres variantes de straightening, comme contrôles.

Avec le recul, ce filtre est discutable. Le tableau montre justement que le diagnostic prédit mal
la planification. Et QRL (0,46 sur latents prédits) est au niveau de L2 (0,45), donc l'écarter
n'était pas évident. Faire planifier QRL et GCIVL en descente de gradient coûterait 6 jobs
(2 têtes × 3 seeds) et compléterait le tableau.

## Entraînement joint

Ici le world model n'est plus gelé : L_curv = 1 − cos(v_t, v_{t+1}) est ajoutée à la perte
d'entraînement de H-JEPA (`level1.curv.weight` = λ_curv), soit directement sur z (`wm_z_*`, coût
de planification L2 dans z), soit sur une tête h entraînée conjointement avec SIGReg
(`level1.curv.head=true`, `wm_h_*`, coût de planification ‖h(ẑ) − h(g)‖², `cost_head=curv_head`).
λ_curv ∈ {0 (`wm_base`), 0,1, 1}, **3 seeds** (42, 43, 44) par valeur, soit 15 world models,
config `pusht_hjepa_l2`.

**Niveaux d'H-JEPA.** La config `pusht_hjepa_l2` entraîne les deux niveaux ensemble, mais seul le
niveau 1 sert ici. L_curv n'est appliquée qu'au latent de niveau 1 (`level1.curv`), et le
diagnostic comme la planification (`pusht_flat`) utilisent uniquement le niveau 1. Le niveau 2 est
entraîné avec sa perte habituelle, sans straightening, et n'est pas utilisé ensuite. Il en va de
même dans la partie 3.

Le SIGReg de la tête h a un poids fixe de 0,09 (`level1.curv.head_sigreg_weight`, le même que le
SIGReg du world model sur z), non multiplié par λ_curv : la perte ajoutée est
λ_curv · L_curv(h(z)) + 0,09 · SIGReg(h(z)), soit un rapport straightening / SIGReg de ≈ 1,1
(λ_curv 0,1) et ≈ 11 (λ_curv 1).

**Budget réduit** : batch 64 et 3 époques (79 755 pas), contre la config par défaut (batch 128,
9 époques) des checkpoints publiés. Le batch 128 ne tenait pas en mémoire GPU sur les machines du
cluster (fuite par cycle de références, corrigée depuis par un `gc.collect()` périodique), et
3 époques tiennent en une soirée. Les entraînements ont été coupés par le nettoyage quotidien de
la DSI (≈ 00h30) et repris le lendemain depuis `lightning_resume/last.ckpt`, parfois sur une autre machine. La
comparaison se fait donc avec `wm_base` (même budget, λ_curv 0). Le checkpoint publié, entraîné
avec un autre budget, n'est pas une référence valable pour cette partie ni pour la suivante.

| coût | Spearman (encodé) | Spearman (prédit) | monotonicité (encodé / prédit) | effective rank | success rate GD |
|---|---|---|---|---|---|
| `wm_base` : WM réentraîné, L2 (λ_curv 0) | 0.67 ± 0.02 | 0.52 ± 0.03 | 0.67 ± 0.01 / 0.64 ± 0.01 | 59.8 ± 1.0 (/192) | **26.0 ± 5.3** |
| WM + L_curv 0,1 sur z, L2 | 0.61 ± 0.05 | 0.49 ± 0.07 | 0.65 ± 0.03 / 0.62 ± 0.02 | 42.2 ± 2.0 (/192) | 11.3 ± 5.7 |
| WM + L_curv 1 sur z, L2 | 0.69 ± 0.02 | -0.01 ± 0.50 | 0.46 ± 0.23 / 0.41 ± 0.20 | 10.6 ± 6.1 (/192) | 0.0 ± 0.0 (2 seeds : 43, 44) ¹ |
| WM + L_curv 0,1 sur h, coût dans h | 0.72 ± 0.01 | 0.50 ± 0.01 | 0.72 ± 0.01 / 0.64 ± 0.01 | 67.5 ± 0.2 (/128) | 25.3 ± 7.7 |
| WM + L_curv 0,1 sur h, L2 dans z | **0.76 ± 0.01** | 0.61 ± 0.02 | 0.73 ± 0.00 / 0.67 ± 0.00 | 64.8 ± 0.8 (/192) | – |
| WM + L_curv 1 sur h, coût dans h | 0.72 ± 0.01 | **0.65 ± 0.01** | **0.74 ± 0.01** / **0.69 ± 0.00** | 24.3 ± 0.2 (/128) | 5.3 ± 2.4 |
| WM + L_curv 1 sur h, L2 dans z | 0.69 ± 0.03 | **0.65 ± 0.01** | 0.68 ± 0.01 / 0.66 ± 0.01 | 45.0 ± 4.1 (/192) | – |
| idem après 2 époques (1 seed : 42), coût dans h | 0.72 | 0.61 | 0.74 / 0.68 | 24.5 (/128) | 10.0 |
| idem après 2 époques (1 seed : 42), L2 dans z | 0.72 | 0.58 | 0.71 / 0.63 | 49.2 (/192) | – |

Moyenne ± erreur standard sur 3 seeds (42, 43, 44), sauf mention dans la ligne.
GD par seed (42 / 43 / 44) : `wm_base` 28 / 16 / 34 ; z λ 0,1 : 16 / 0 / 18 ; z λ 1 : – / 0 / 0 ;
h λ 0,1 : 14 / 40 / 22 ; h λ 1 : 10 / 2 / 4.
¹ La planification de z λ 1 seed 42 a été coupée par un redémarrage des machines (22h41) après
40 tâches sur 50 : 1 succès sur 40 (2,5 %), non compté dans la moyenne. « – » = non évalué (les
variantes h planifient avec le coût dans h). Les lignes « 2 époques » viennent d'un test du
pipeline sur le checkpoint de l'époque 2 de `wm_h_c1` seed 42.

### Lecture

- **L_curv sur z dégrade le world model.** λ 0,1 réduit le rang (42 contre 60) et la
  planification (11,3 %) ; λ 1 effondre l'espace latent (rang 1,0 sur la seed 43, Spearman prédit
  −1,0, i.e. le prédicteur a perdu l'information utile) et la planification (≈ 0 %).
- **L_curv sur une tête h avec SIGReg protège z.** Le rang de z reste à 45–65 et le diagnostic
  s'améliore sur toutes les colonnes (meilleur Spearman encodé et prédit de toute l'étude sur un
  world model réentraîné). Avec λ 0,1, la planification dans h égale `wm_base` (25,3 % contre
  26,0 %, dans le bruit) ; avec λ 1, h a un rang de 24/128 et la planification s'effondre (5,3 %),
  comme la tête straightening gelée de la partie 1 (rang 17/128 avec λ SIGReg 0,001).
- **Rapport straightening / SIGReg.** À rapport comparable (≈ 11 pour `wm_h_c1`, 10 pour la tête
  gelée `straight_c1_s0.1`), h s'effondre bien plus en entraînement joint (rang 24 contre 126/128).
  Hypothèse : z bouge aussi et se plie au straightening. Un seul poids SIGReg a été testé ici.
- **Conclusion.** L'entraînement joint ne bat pas le coût L2 du world model réentraîné au même
  budget. Un coût plus « droit » le long des
  trajectoires expertes n'aide pas l'optimiseur GD. Non testé : la planification L2 dans z pour les
  variantes h (le world model de `wm_h_c0.1` a le meilleur diagnostic L2 de cette section), et le
  budget complet (batch 128, 9 époques). La partie 3 traite le premier point.

### Entraînement joint, 6 époques : poids SIGReg de h

La partie 2 laisse deux questions ouvertes. D'une part, avec λ_curv 1, la tête h s'effondre
(rang 24/128) et la planification aussi : le poids SIGReg de h, fixé à 0,09, était peut-être trop
faible face au straightening. D'autre part, 3 époques et 3 seeds donnent des écarts dans le bruit.
On reprend donc la meilleure variante, L_curv 0,1 sur h, avec plus d'époques, plus de seeds et
plusieurs poids SIGReg.

Pour séparer l'effet du straightening de celui du poids SIGReg de la tête h, λ_curv est fixé à 0,1
(sur h) et le poids SIGReg de h varie : λ_SIGReg ∈ {0,01 ; 0,03 ; 0,09 ; 0,3 ; 1}
(`level1.curv.head_sigreg_weight`), soit un rapport straightening / SIGReg de 10 à 0,1. Référence au
même budget : `wm6_base` (λ_curv 0). Batch 64, **6 époques** (159 510 pas), **5 seeds** (42 à 46) par configuration, soit 30 world
models prévus (27 terminés). Chaque
world model avec tête est planifié deux fois en GD : coût dans h (`gd_wm6_…`) et L2 dans z
(`gd_wm6_…_z`).

| coût | seeds | Spearman (encodé) | Spearman (prédit) | monotonicité (encodé / prédit) | effective rank | GD coût dans h | GD L2 dans z |
|---|---|---|---|---|---|---|---|
| `wm6_base`, L2 (λ_curv 0) | 5 (42–46) | 0.71 ± 0.01 | 0.55 ± 0.01 | 0.70 / 0.65 | 65.1 (/192) | – | **36.4 ± 5.6** |
| λ_SIGReg 0,01 | 4 (42–45) | 0.72 / 0.68 | 0.58 / 0.55 | 0.74 / 0.68 ; 0.69 / 0.65 | 27.8 (/128) ; 61.5 (/192) | 27.0 ± 3.0 | 33.5 ± 8.6 |
| λ_SIGReg 0,03 | 5 (42–46) | 0.60 / 0.65 | 0.38 / 0.47 | 0.67 / 0.60 ; 0.66 / 0.63 | 46.2 ; 57.6 | 14.4 ± 4.5 | 22.0 ± 5.6 |
| λ_SIGReg 0,09 | 3 (42, 43, 45) | 0.64 / 0.71 | 0.49 / 0.59 | 0.70 / 0.63 ; 0.70 / 0.66 | 69.1 ; 63.0 | 19.3 ± 5.8 | 22.0 ± 4.2 |
| λ_SIGReg 0,3 | 5 (42–46) | 0.80 / 0.80 | 0.52 / 0.63 | 0.76 / 0.64 ; 0.76 / 0.67 | 76.5 ; 73.9 | **36.4 ± 4.4** | **36.8 ± 3.1** |
| λ_SIGReg 1 | 5 (42–46) | 0.82 / 0.83 | 0.51 / 0.64 | 0.76 / 0.64 ; 0.77 / 0.67 | 80.2 ; 77.3 | 23.6 ± 3.5 | 28.8 ± 2.9 |

Lignes λ_SIGReg : diagnostic « dans h / L2 dans z » ; effective rank de h (/128) puis de z (/192).
Moyenne ± erreur standard sur les seeds de la colonne « seeds » (diagnostic et GD portent sur les
mêmes seeds). Tableau complet : `results/cost_heads/pusht/tableau_pusht.md`.

GD par seed (42 / 43 / 44 / 45 / 46, coût dans h puis L2 dans z) :

| run | coût dans h | L2 dans z |
|---|---|---|
| `wm6_base` | – | 48 / 40 / 34 / 44 / 16 |
| λ_SIGReg 0,01 | 30 / 18 / 30 / 30 / – | 44 / 8 / 44 / 38 / – |
| λ_SIGReg 0,03 | 0 / 12 / 16 / 28 / 16 | 0 / 24 / 28 / 28 / 30 |
| λ_SIGReg 0,09 | 18 / 30 / – / 10 / – | 16 / 30 / – / 20 / – |
| λ_SIGReg 0,3 | 38 / 34 / 52 / 32 / 26 | 34 / 42 / 42 / 26 / 40 |
| λ_SIGReg 1 | 30 / 18 / 34 / 16 / 20 | 26 / 24 / 26 / 28 / 40 |

**Runs manquants** (« – ») : λ_SIGReg 0,09 seeds 44 et 46, λ_SIGReg 0,01 seed 46. Les salles 35/36
ont redémarré le 28/11 vers 19h (11 runs tués) : les runs ont repris depuis
`lightning_resume/last.ckpt`, sur leur machine ou, quand elle était occupée, sur une autre machine
(checkpoint copié par `scp -3`). Les trois runs déplacés ont été tués à 00h33 dans la nuit de
dimanche à lundi par le nettoyage de la DSI, pendant leur dernière époque ; ils seront complétés.

#### Lecture

- **Budget.** Passer de 3 à 6 époques fait monter la baseline réentraînée de 26,0 % à 36,4 % en
  GD : 3 époques ne suffisaient probablement pas à entraîner le world model (écart dans la marge
  de bruit, voir Précision statistique).
- **Le poids SIGReg contrôle le rang de h**, de façon monotone (28 → 80/128 de λ 0,01 à 1). Le
  diagnostic sur latents encodés suit (0,72 à λ 0,01, 0,82 à λ 1, avec un creux à 0,03–0,09).
- **Planification.** Seul λ_SIGReg 0,3 égale `wm6_base` (36,4 % dans h, 36,8 % en L2 dans z, contre
  36,4 %) ; seed par seed, les écarts avec la baseline vont dans les deux sens (−18 à +24 points).
  Les autres poids font moins bien, sans tendance monotone (0,03 est le pire), et l'erreur standard
  (3 à 9 points, sur 3 à 5 seeds selon la ligne) est du même ordre que les écarts entre poids.
- **Coût dans h ou L2 dans z** : sur un même world model, L2 dans z fait aussi bien ou mieux que le
  coût dans h pour tous les poids SIGReg.
- **Conclusion.** Avec λ_curv 0,1, le straightening joint ne dégrade pas le world model si h est
  assez régularisé (λ_SIGReg ≥ 0,3), mais n'améliore pas la planification par rapport à la
  baseline au même budget.

## Précision statistique

Les success rates sont des moyennes sur peu de seeds (3 dans les parties 1 et 2, 3 à 5 dans la
partie 3), et sur 50 tâches par seed. Le bruit n'est pas le même selon les parties.

- **Partie 1 (world model gelé).** Les seeds varient peu : L2 en GD donne 40,7 ± 1,8 % (écart-type
  ≈ 3 points entre seeds). Avec 3 seeds, les écarts de 5 à 10 points entre têtes sont lisibles.
- **Parties 2 et 3 (world model réentraîné).** Chaque seed est un entraînement complet, et le
  success rate GD varie beaucoup d'une seed à l'autre : `wm6_base` donne 48 / 40 / 34 / 44 / 16 %,
  soit un écart-type σ ≈ 12 points.

Écart minimal lisible entre deux configurations, avec σ ≈ 12 et environ deux erreurs standard de
la différence (σ·√(2/n)) :

| seeds par configuration | erreur standard de la différence | écart minimal lisible |
|---|---|---|
| 3 | ≈ 10 points | ≈ 20 points |
| 5 | ≈ 8 points | ≈ 16 points |
| 10 | ≈ 5,6 points | ≈ 11 points |
| 20 | ≈ 4 points | ≈ 8 points |

**D'où vient le bruit.** Avec 50 tâches par seed et un taux de succès p ≈ 0,36, le seul tirage des
tâches donne un écart-type d'environ 7 points par seed (√(p(1−p)/50)), soit environ un tiers de la
variance observée entre seeds. Le reste vient de l'entraînement du world model.

**Conclusions solides** (écarts de 20 points ou plus) :
- L_curv sur z dégrade le world model : ≈ 0 % de succès avec λ_curv 1, contre 26 % pour `wm_base`.
- L_curv 1 sur h effondre la tête et la planification (5,3 % contre 26,0 %).
- λ_SIGReg 0,03 planifie nettement moins bien que `wm6_base` (14,4 % contre 36,4 %).
- En partie 1, les écarts entre têtes (par exemple straightening 22,7 % contre L2 40,7 %).

**Conclusions fragiles** (écarts dans le bruit) :
- l'égalité entre λ_SIGReg 0,3 et `wm6_base` (36,4–36,8 % contre 36,4 %) : on ne peut exclure ni un
  gain ni une perte d'environ 15 points ;
- le classement entre les poids SIGReg 0,01, 0,09 et 1 (19 à 34 %) ;
- l'avantage de L2 dans z sur le coût dans h (0 à 8 points selon le poids) ;
- en partie 2, l'égalité entre L_curv 0,1 sur h et `wm_base` (25,3 % contre 26,0 %).
- le gain de 3 à 6 époques pour la baseline réentraînée (26,0 ± 5,3 % → 36,4 ± 5,6 %) : environ
  10 points pour une erreur standard de la différence d'environ 8, donc probable mais pas établi.

**Pour gagner en précision**, par ordre de coût :
1. **Plus de tâches par seed** (150 au lieu de 50) : planification seule sur les checkpoints
   existants, environ 1 h par modèle. Cela retire une bonne partie du bruit dû aux tâches, pas celui
   de l'entraînement.
2. **Comparaisons seed par seed** avec la baseline de même seed : gratuit, mais gain limité, car
   la même seed ne donne pas le même entraînement une fois la perte modifiée.
3. **Plus de seeds** : le levier principal, mais le plus cher (environ 14 h par world model à
   6 époques). Passer à 10 seeds pour `wm6_base` et λ_SIGReg 0,3 demanderait environ 10 runs de plus.

## Checkpoints

- **World model gelé** : checkpoints publiés `pusht_hjepa_l2` (3 seeds : 42, 43, 44), téléchargés par
  `hjepa_setup.sh` (non versionnés ici).
- **Têtes entraînées** : `checkpoints/cost_heads/pusht/<tête>/seed<s>/` (24 têtes, 54 Mo), avec
  `head.pt` (module complet, `torch.save`), `args.json` (hyperparamètres) et `metrics.jsonl`
  (pertes et effective rank pendant l'entraînement). La seed de la tête = la seed du world model
  dont elle utilise les latents. Chargement : `build_head('<chemin>/head.pt')` (`h_jepa/cost_heads.py`,
  nécessite `h_jepa` dans le `PYTHONPATH`). Pour planifier avec une tête :
  `bash h_jepa/scripts/cost_heads/job.sh plan pusht_flat <seed> <chemin>/head.pt <nom>`.
- **World models entraînés conjointement** : `checkpoints/wm_joint/<nom>/seed<s>/<nom>_object.ckpt`
  (15 checkpoints `wm_*` de la série à 3 époques et 27 `wm6_*` de la série à 6 époques, 93–95 Mo
  chacun, non versionnés : `.gitignore`). Ils sont chargeables comme
  `policy=` dans `eval.py` ; journaux d'entraînement dans `results/cost_heads/pusht/wm_runs/`.

## Reproduire

```bash
bash h_jepa/scripts/cost_heads/hjepa_setup.sh          # env + checkpoints + tâches (cluster)
python h_jepa/scripts/cost_heads/make_jobs_ch.py A|B|C|D|E|F|G  # listes de jobs (x-cluster/cluster.py)
python h_jepa/scripts/cost_heads/aggregate_ch.py $HJEPA_HOME/results
```
