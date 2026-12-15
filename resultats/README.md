# Résultats complets

Ce dossier contient les tableaux complets de nos expériences sur LeWM gelé et,
dans `bruts/`, les fichiers produits par chaque run. La méthode, les têtes et le
protocole sont décrits dans [`METHODE.md`](../METHODE.md), où les sections 4 et 5
définissent chaque tête et les jeux de développement et de confirmation. Ce qui
suit décrit l'état au 14 décembre 2026.

Sur Visual AntMaze, cinq coûts appris sans label d'état battent le L2 sur les tâches de
développement puis sur un second jeu de tâches réservé à la confirmation, de 29 à 49 points selon
le coût et la graine d'entraînement. Push-T n'a qu'une somme du L2 et d'une tête GCIVL qui le
batte en développement, pour une graine d'entraînement sur trois et sans confirmation à ce jour,
tandis que sur Cube aucun coût ne le bat, pas même une tête supervisée qui lit l'état du
simulateur.

## Résultats

Dans les tableaux, « dév. » et « conf. » donnent le success rate moyen ± erreur standard sur les
trois seeds, sur les tâches de développement et de confirmation. Les écarts sont en points, avec
l'intervalle à 95 %. Seuls les runs sur trois seeds figurent ici ; les autres sont dans les fichiers.

### Visual AntMaze

Sans label d'état :

| run | réglage | dév. (%) | écart dév. | conf. (%) | écart conf. | verdict |
|---|---|---|---|---|---|---|
| `gd_hilp_g95` | `--head hilp --gamma 0.95 --out-dim 32` | 65,3 ± 1,8 | +40,0 [+27,3 ; +51,3] | 59,3 ± 3,5 | +44,0 [+32,7 ; +54,7] | confirmé |
| `gd_hilp_g95_t1` | `--head hilp --gamma 0.95 --out-dim 32 --train-seed 1` | 64,7 ± 5,5 | +39,3 [+26,7 ; +50,7] | 64,7 ± 2,7 | +49,3 [+38,0 ; +60,0] | confirmé |
| `gd_crl_g95` | `--head crl --gamma 0.95 --out-dim 64` | 58,7 ± 4,7 | +33,3 [+19,3 ; +46,7] | 56,0 ± 4,0 | +40,7 [+30,7 ; +51,3] | confirmé |
| `gd_crl_g95_t1` | `--head crl --gamma 0.95 --out-dim 64 --train-seed 1` | 58,7 ± 3,5 | +33,3 [+22,7 ; +44,0] | 57,3 ± 3,7 | +42,0 [+32,0 ; +52,0] | confirmé |
| `gd_slow8` | `--head slow --out-dim 8` | 58,7 ± 2,4 | +33,3 [+22,0 ; +44,0] | 52,0 ± 4,2 | +36,7 [+28,0 ; +45,3] | confirmé |
| `gd_slow8_t1` | `--head slow --out-dim 8` (rejeu) | 52,0 ± 4,0 | +26,7 [+16,0 ; +37,3] | 55,0 ± 5,0 (2 seeds) | +40,0 [+28,0 ; +52,0] | bat |
| `gd_slow4_t1` | `--head slow --out-dim 4` (rejeu) | 50,0 ± 2,3 | +24,7 [+14,0 ; +34,7] | 53,0 ± 1,0 (2 seeds) | +37,0 [+25,0 ; +49,0] | bat |
| `gd_slow4` | `--head slow --out-dim 4` | 48,7 ± 5,8 | +23,3 [+12,7 ; +34,0] | 46,7 ± 2,9 | +31,3 [+21,3 ; +41,3] | confirmé |
| `gd_sum_slow4` | L2 + `--head slow --out-dim 4` | 48,7 ± 4,1 | +23,3 [+13,3 ; +33,3] | 48,0 ± 3,1 | +32,7 [+21,3 ; +43,3] | confirmé |
| `gd_slow4_t2` | `--head slow --out-dim 4` (rejeu) | 46,0 ± 6,0 | +20,7 [+10,7 ; +30,7] | 44,0 ± 2,0 | +28,7 [+19,3 ; +38,7] | confirmé |
| `gd_slow2` | `--head slow --out-dim 2` | 38,0 ± 4,2 | +12,7 [+0,7 ; +24,7] |  |  | bat |
| `gd_steps_m100` | `--head steps --max-steps 100` | 30,7 ± 1,8 | +5,3 [-4,0 ; +15,3] |  |  |  |
| `gd_l2` | `l2` | 25,3 ± 0,7 | témoin | 15,3 ± 0,7 |  |  |

Avec labels d'état :

| run | réglage | dév. (%) | écart dév. | conf. (%) | écart conf. | verdict |
|---|---|---|---|---|---|---|
| `gd_geo_eu` | `--head geo --geo-euclid` | 65,3 ± 5,7 | +40,0 [+28,7 ; +50,7] | 62,0 ± 4,2 | +46,7 [+36,7 ; +56,7] | confirmé |
| `gd_sup_xy` | `--head sup --sup-query 2` | 60,0 ± 2,0 | +34,7 [+24,7 ; +44,0] | 53,3 ± 6,4 | +38,0 [+26,7 ; +48,7] | confirmé |
| `gd_geo` | `--head geo` | 58,0 ± 6,9 | +32,7 [+22,7 ; +43,3] |  |  | bat |
| `gd_sup_xy_t1` | `--head sup --sup-query 2 --train-seed 1` | 54,7 ± 7,0 | +29,3 [+18,0 ; +40,0] | 56,7 ± 4,4 | +41,3 [+30,0 ; +52,7] | confirmé |
| `gd_sup_xy_t2` | `--head sup --sup-query 2 --train-seed 2` | 53,3 ± 6,6 | +28,0 [+16,7 ; +40,0] | 54,0 ± 6,9 | +38,7 [+27,3 ; +49,3] | confirmé |
| `gd_l2` | `l2` | 25,3 ± 0,7 | témoin | 15,3 ± 0,7 |  |  |

Le L2 rejoué sur les mêmes tâches (`gd_l2_arch`) fait 24,7 ± 3,7 % en développement et
14,7 ± 1,8 % en confirmation, à -0,7 point du premier passage dans les deux cas.

La tête de Hilbert sans label atteint le niveau des têtes qui lisent la position de la fourmi,
puisque `gd_hilp_g95` est à 0,0 [-11,3 ; +10,7] de `gd_geo_eu` en développement et que ses deux
graines d'entraînement passent la confirmation. Avec `slow`, l'écart au L2 en développement passe
de +12,7 à +23,3 puis +33,3 points quand on garde 2, 4 puis 8 directions ; la somme avec le L2
n'apporte en revanche rien à `slow4`. Le L2 tombe de 25,3 % à 15,3 % entre les deux jeux tandis
que les têtes gardent à peu près leur niveau, ce qui élargit l'écart sur le jeu de confirmation.

### Push-T

Sans label d'état :

| run | réglage | dév. (%) | écart dév. | conf. (%) | écart conf. | verdict |
|---|---|---|---|---|---|---|
| `gd_sum_gcivl_g95_t2` | L2 + `--head gcivl --gamma 0.95 --train-seed 2` | 67,3 ± 3,7 | +19,3 [+8,6 ; +30,7] | 72,0 (1 seed) | +16,0 [-2,0 ; +34,0] | bat |
| `gd_sum_hilp_g95_t1` | L2 + `--head hilp --gamma 0.95 --out-dim 32 --train-seed 1` | 57,3 ± 5,5 | +9,3 [-0,7 ; +18,7] |  |  |  |
| `gd_sum_hilp_g95` | L2 + `--head hilp --gamma 0.95 --out-dim 32` | 54,7 ± 5,2 | +6,7 [-2,0 ; +16,0] |  |  |  |
| `gd_sum_hilp_g95_t2` | L2 + `--head hilp --gamma 0.95 --out-dim 32 --train-seed 2` | 54,7 ± 1,8 | +6,7 [-2,0 ; +15,3] |  |  |  |
| `gd_gcivl_g95_t2` | `--head gcivl --gamma 0.95 --train-seed 2` | 52,0 ± 7,2 | +4,0 [-9,3 ; +17,3] |  |  |  |
| `gd_sum_gcivl_g95_t1` | L2 + `--head gcivl --gamma 0.95 --train-seed 1` | 52,0 ± 2,0 | +4,0 [-5,3 ; +14,0] |  |  |  |
| `gd_sum_steps_m30_gp1` | L2 + `--head steps --max-steps 30 --grad-pen 1` | 51,3 ± 0,7 | +3,3 [-6,7 ; +13,3] |  |  |  |
| `gd_sum_hilp_g95_e70` | L2 + `--head hilp --gamma 0.95 --out-dim 32 --expectile 0.7` | 50,0 ± 2,3 | +2,0 [-7,3 ; +11,3] |  |  |  |
| `gd_sum_gcivl_g95` | L2 + `--head gcivl --gamma 0.95` | 49,3 ± 4,7 | +1,3 [-9,3 ; +10,7] |  |  |  |
| `gd_l2` | `l2` | 48,0 ± 3,1 | témoin | 35,3 ± 10,3 |  |  |
| `gd_sum_ensp_steps` | L2 + moyenne et écart-type de 3 graines de `--head steps --max-steps 30` | 48,0 ± 2,0 | +0,0 [-7,3 ; +7,3] |  |  |  |
| `gd_sum_steps_m30` | L2 + `--head steps --max-steps 30` | 46,7 ± 1,8 | -1,3 [-10,0 ; +8,0] |  |  |  |
| `gd_hilp_g95_e70` | `--head hilp --gamma 0.95 --out-dim 32 --expectile 0.7` | 44,0 ± 4,6 | -4,0 [-12,7 ; +4,7] |  |  |  |
| `gd_hilp_g95_t1` | `--head hilp --gamma 0.95 --out-dim 32 --train-seed 1` | 44,0 ± 3,1 | -4,0 [-14,7 ; +6,0] |  |  |  |
| `gd_sum_ens_steps` | L2 + moyenne de 3 graines de `--head steps --max-steps 30` | 42,0 ± 0,0 | -6,0 [-14,7 ; +2,0] |  |  |  |
| `gd_sum_steps_m30_t2` | L2 + `--head steps --max-steps 30 --train-seed 2` | 41,3 ± 2,9 | -6,7 [-16,0 ; +2,7] |  |  |  |
| `gd_steps_m30_gp1` | `--head steps --max-steps 30 --grad-pen 1` | 40,0 ± 4,2 | -8,0 [-16,7 ; +1,3] |  |  |  |
| `gd_gcivl_g95_t1` | `--head gcivl --gamma 0.95 --train-seed 1` | 38,7 ± 7,1 | -9,3 [-20,0 ; +1,3] |  |  |  |
| `gd_hilp_g95` | `--head hilp --gamma 0.95 --out-dim 32` | 38,0 ± 1,2 | -10,0 [-20,0 ; +0,0] |  |  |  |
| `gd_sum_steps_m30_t1` | L2 + `--head steps --max-steps 30 --train-seed 1` | 38,0 ± 4,2 | -10,0 [-19,3 ; -1,3] |  |  |  |
| `gd_sum_chord` | L2 + `--head straight --sigreg 0.01 --chord 7` | 37,3 ± 1,8 | -10,7 [-20,0 ; -2,0] |  |  |  |
| `gd_sum_straight_c0` | L2 + `--head straight --sigreg 0.01 --chord 0` | 37,3 ± 5,2 | -10,7 [-20,7 ; -1,3] |  |  |  |
| `gd_gcivl_g95` | `--head gcivl --gamma 0.95` | 34,7 ± 10,9 | -13,3 [-26,0 ; -1,3] |  |  |  |
| `gd_hilp_g95_t2` | `--head hilp --gamma 0.95 --out-dim 32 --train-seed 2` | 33,3 ± 3,7 | -14,7 [-25,3 ; -4,7] |  |  |  |
| `gd_sum_qrl` | L2 + `--head qrl` | 32,7 ± 2,9 | -15,3 [-24,0 ; -8,0] |  |  |  |
| `gd_straight_c0` | `--head straight --sigreg 0.01 --chord 0` | 30,0 ± 5,3 | -18,0 [-28,7 ; -7,3] |  |  |  |
| `gd_chord` | `--head straight --sigreg 0.01 --chord 7` | 29,3 ± 1,3 | -18,7 [-28,0 ; -9,3] |  |  |  |
| `gd_sum_crl_g95` | L2 + `--head crl --gamma 0.95 --out-dim 64` | 24,0 ± 3,1 | -24,0 [-34,7 ; -14,0] |  |  |  |
| `gd_knn_l1` | `--head knn --knn-lam 1` | 22,7 ± 2,7 | -25,3 [-34,7 ; -16,7] |  |  |  |
| `gd_steps_m30` | `--head steps --max-steps 30` | 21,3 ± 2,4 | -26,7 [-36,0 ; -17,3] |  |  |  |
| `gd_steps_m30_t1` | `--head steps --max-steps 30 --train-seed 1` | 17,3 ± 2,4 | -30,7 [-40,7 ; -20,7] |  |  |  |
| `gd_knn_l4` | `--head knn --knn-lam 4` | 8,7 ± 2,7 | -39,3 [-48,0 ; -30,7] |  |  |  |
| `gd_qrl` | `--head qrl` | 6,7 ± 0,7 | -41,3 [-50,7 ; -32,0] |  |  |  |
| `gd_crl_g95` | `--head crl --gamma 0.95 --out-dim 64` | 4,7 ± 2,9 | -43,3 [-53,3 ; -34,0] |  |  |  |

Avec labels d'état :

| run | réglage | dév. (%) | écart dév. | conf. (%) | écart conf. | verdict |
|---|---|---|---|---|---|---|
| `gd_sum_sup_tout` | L2 + `--head sup --sup-query 2` | 64,7 ± 2,7 | +16,7 [+6,7 ; +27,3] | 75,3 ± 1,8 | +40,0 [+30,7 ; +48,7] | confirmé |
| `gd_sup_tout_t2` | `--head sup --sup-query 2 --train-seed 2` | 61,3 ± 1,8 | +13,3 [+2,0 ; +23,3] | 72,0 ± 3,5 | +36,7 [+26,7 ; +47,3] | confirmé |
| `gd_ensp_sup` | moyenne et écart-type de 3 graines de `--head sup --sup-query 2` | 57,3 ± 3,7 | +9,3 [-2,7 ; +20,7] |  |  |  |
| `gd_sup_w03` | `--head sup --sup-query 2 --sup-agent-weight 0.3` | 57,3 ± 4,7 | +9,3 [-1,3 ; +19,3] |  |  |  |
| `gd_ens_sup` | moyenne de 3 graines de `--head sup --sup-query 2` | 56,0 ± 3,1 | +8,0 [-3,3 ; +20,0] |  |  |  |
| `gd_sup_tout_t1` | `--head sup --sup-query 2 --train-seed 1` | 54,0 ± 4,2 | +6,0 [-4,7 ; +17,3] | 69,3 ± 4,1 | +34,0 [+22,7 ; +44,7] | réplication |
| `gd_sup_tout` | `--head sup --sup-query 2` | 52,0 ± 3,5 | +4,0 [-6,7 ; +15,3] | 78,0 ± 2,0 | +42,7 [+32,7 ; +52,0] | réplication |
| `gd_sup_w05` | `--head sup --sup-query 2 --sup-agent-weight 0.5` | 52,0 ± 1,2 | +4,0 [-8,7 ; +16,7] |  |  |  |
| `gd_l2` | `l2` | 48,0 ± 3,1 | témoin | 35,3 ± 10,3 |  |  |
| `gd_sup_pred05` | `--head sup --sup-query 2 --pred-p 0.5` | 35,3 ± 1,8 | -12,7 [-22,0 ; -3,3] |  |  |  |

Le seul coût sans label qui bat le L2, `gd_sum_gcivl_g95_t2`, est la troisième graine
d'entraînement d'une somme dont les deux autres graines restent à +1,3 et +4,0 points avec un
intervalle qui contient 0 ; il faudrait donc lire ce résultat comme un tirage favorable tant que
d'autres graines ne l'ont pas reproduit. Les sommes du L2 avec `hilp` restent entre +6,7 et +9,3
points sur leurs trois graines, sans qu'aucune ne sépare son intervalle de 0. Les têtes seules sont
presque toutes sous le L2 ; `crl`, qui bat le L2 de 33 points sur AntMaze, tombe ici à 4,7 %.

La tête supervisée seule ne dépasse le L2 en développement que pour une graine sur trois, alors que ses
trois graines le dépassent largement sur le jeu de confirmation, où le L2 varie lui-même beaucoup
d'une seed à l'autre (35,3 ± 10,3 %). Les runs `gd_sup_tout` et `gd_sup_tout_t1` ont été passés
sur le jeu de confirmation pour répliquer `gd_sup_tout_t2`, sans avoir battu le L2 en
développement.

Sans arrêt anticipé du solveur (`++solver.early_stop_patience=0`), dans des jobs qui rejouent le
L2 au même réglage, `gd_sup_tout_es0` fait 59,3 ± 2,4 % contre 58,0 ± 4,6 % pour `gd_l2_es0`, soit
+1,3 [-10,7 ; +14,0]. Le L2 sans arrêt (`gd_l2_es0_p`) fait 53,3 ± 6,4 % contre 47,3 ± 2,9 % pour
le L2 avec arrêt rejoué dans le même job (`gd_l2_p`), soit +6,0 [-2,7 ; +14,7]. Les rejeux
du L2 avec le réglage standard (`gd_l2_r1`, `gd_l2_r2`, `gd_l2_arch`, `gd_l2_p`) donnent entre
47,3 % et 52,0 % en moyenne, pour 48,0 % au premier passage.

### OGBench Cube

Sans label d'état :

| run | réglage | dév. (%) | écart dév. | conf. (%) | écart conf. | verdict |
|---|---|---|---|---|---|---|
| `gd_l2` | `l2` | 35,3 ± 3,5 | témoin | 34,7 ± 0,7 |  |  |
| `gd_sum_chord` | L2 + `--head straight --sigreg 0.01 --chord 7` | 31,3 ± 4,4 | -4,0 [-12,0 ; +4,0] |  |  |  |
| `gd_sum_hilp_g95` | L2 + `--head hilp --gamma 0.95 --out-dim 32` | 30,0 ± 5,0 | -5,3 [-14,0 ; +2,7] |  |  |  |
| `gd_sqrt_l2` | `sqrt:l2` | 28,7 ± 2,7 | -6,7 [-14,7 ; +1,3] |  |  |  |
| `gd_hilp_g95_t2` | `--head hilp --gamma 0.95 --out-dim 32 --train-seed 2` | 28,0 ± 1,2 | -7,3 [-16,7 ; +2,0] |  |  |  |
| `gd_sum_straight_c0` | L2 + `--head straight --sigreg 0.01 --chord 0` | 27,3 ± 4,1 | -8,0 [-16,0 ; +0,7] |  |  |  |
| `gd_sum_ens_hilp_g95` | L2 + moyenne de 3 graines de `--head hilp --gamma 0.95 --out-dim 32` | 26,7 ± 2,9 | -8,7 [-18,0 ; +1,3] |  |  |  |
| `gd_hilp_g99` | `--head hilp --gamma 0.99 --out-dim 32` | 25,3 ± 5,5 | -10,0 [-18,7 ; -2,0] |  |  |  |
| `gd_ens_hilp_g95` | moyenne de 3 graines de `--head hilp --gamma 0.95 --out-dim 32` | 24,0 ± 3,1 | -11,3 [-20,0 ; -2,7] |  |  |  |
| `gd_hilp_g95_t1` | `--head hilp --gamma 0.95 --out-dim 32 --train-seed 1` | 22,0 ± 2,0 | -13,3 [-21,3 ; -5,3] |  |  |  |
| `gd_hilp_g95` | `--head hilp --gamma 0.95 --out-dim 32` | 21,3 ± 2,4 | -14,0 [-24,0 ; -4,7] |  |  |  |
| `gd_sum_gcivl_g95` | L2 + `--head gcivl --gamma 0.95` | 21,3 ± 6,4 | -14,0 [-22,0 ; -5,3] |  |  |  |
| `gd_ensp_hilp_g95` | moyenne et écart-type de 3 graines de `--head hilp --gamma 0.95 --out-dim 32` | 20,7 ± 1,8 | -14,7 [-24,0 ; -6,0] |  |  |  |
| `gd_sum_hilp_g99` | L2 + `--head hilp --gamma 0.99 --out-dim 32` | 20,0 ± 7,0 | -15,3 [-23,3 ; -8,7] |  |  |  |
| `gd_sum_slow8` | L2 + `--head slow --out-dim 8` | 20,0 ± 3,1 | -15,3 [-24,0 ; -7,3] |  |  |  |
| `gd_sum_steps_m10` | L2 + `--head steps --max-steps 10` | 16,0 ± 2,0 | -19,3 [-28,7 ; -10,7] |  |  |  |
| `gd_gcivl_g95` | `--head gcivl --gamma 0.95` | 14,7 ± 2,4 | -20,7 [-30,7 ; -12,0] |  |  |  |
| `gd_straight_c0` | `--head straight --sigreg 0.01 --chord 0` | 12,7 ± 0,7 | -22,7 [-31,3 ; -14,0] |  |  |  |
| `gd_sum_slow4` | L2 + `--head slow --out-dim 4` | 12,7 ± 2,4 | -22,7 [-31,3 ; -14,0] |  |  |  |
| `gd_chord` | `--head straight --sigreg 0.01 --chord 7` | 12,0 ± 1,2 | -23,3 [-31,3 ; -15,3] |  |  |  |
| `gd_steps_m10` | `--head steps --max-steps 10` | 10,0 ± 4,2 | -25,3 [-34,0 ; -17,3] |  |  |  |
| `gd_sum_crl_g95` | L2 + `--head crl --gamma 0.95 --out-dim 64` | 10,0 ± 1,2 | -25,3 [-34,0 ; -16,7] |  |  |  |
| `gd_slow4` | `--head slow --out-dim 4` | 8,0 ± 3,1 | -27,3 [-36,0 ; -19,3] |  |  |  |
| `gd_slow8` | `--head slow --out-dim 8` | 8,0 ± 0,0 | -27,3 [-36,0 ; -19,3] |  |  |  |
| `gd_crl_g95` | `--head crl --gamma 0.95 --out-dim 64` | 0,0 ± 0,0 | -35,3 [-44,7 ; -27,3] |  |  |  |

Avec labels d'état :

| run | réglage | dév. (%) | écart dév. | conf. (%) | écart conf. | verdict |
|---|---|---|---|---|---|---|
| `gd_l2` | `l2` | 35,3 ± 3,5 | témoin | 34,7 ± 0,7 |  |  |
| `gd_sum_sup_bras` | L2 + `--head sup --sup-query 1` | 27,3 ± 1,8 | -8,0 [-16,7 ; +0,7] |  |  |  |
| `gd_sum_sup_tout` | L2 + `--head sup --sup-query 2` | 26,0 ± 7,0 | -9,3 [-17,3 ; -0,7] |  |  |  |
| `gd_sum_sup_w03` | L2 + `--head sup --sup-query 2 --sup-agent-weight 0.3` | 21,3 ± 1,3 | -14,0 [-24,0 ; -3,3] |  |  |  |
| `gd_sum_sup_obj` | L2 + `--head sup --sup-query 0` | 20,0 ± 1,2 | -15,3 [-24,7 ; -6,0] |  |  |  |
| `gd_sup_tout` | `--head sup --sup-query 2` | 16,0 ± 2,0 | -19,3 [-28,7 ; -10,7] |  |  |  |
| `gd_sup_w03` | `--head sup --sup-query 2 --sup-agent-weight 0.3` | 11,3 ± 1,3 | -24,0 [-32,0 ; -16,0] |  |  |  |
| `gd_sup_bras` | `--head sup --sup-query 1` | 10,7 ± 0,7 | -24,7 [-34,0 ; -16,0] |  |  |  |
| `gd_sup_obj` | `--head sup --sup-query 0` | 1,3 ± 1,3 | -34,0 [-43,3 ; -26,0] |  |  |  |

Sur Cube une tête qui lit l'état exact du bras et du cube planifie moins bien que le L2, seule
comme en somme. Le coût ne serait donc pas ce qui limite le planning sur cet environnement avec ce
planner, ce qui expliquerait qu'aucune famille de têtes n'y dépasse le L2. La tête `slow`, qui
réussit sur AntMaze, fait 8,0 % sur Cube ; `crl` n'y réussit aucune tâche. Sans arrêt anticipé
du solveur, `gd_sum_hilp_g95_es0` fait 34,0 ± 3,1 % contre 32,0 ± 4,0 % pour le L2 au même réglage,
soit +2,0 [-8,7 ; +13,3]. Trois rejeux du L2 au réglage standard (`gd_l2_r1`, `gd_l2_r2`,
`gd_l2_rs`) donnent entre 31,3 % et 32,0 %, sous les 35,3 % du premier passage.

## Fichiers

Les success rates par tâche de chaque run sont rangés sous
`resultats/bruts/cost_heads_lewm/<env>/plan_dev/<run>/seed<s>/metrics.yaml` et
`resultats/bruts/cost_heads_lewm/<env>/plan_conf/<run>/seed<s>/metrics.yaml`, y compris les runs sur moins
de trois seeds : 23 runs de développement sur AntMaze, 54 sur Push-T et 97 sur Cube. Chaque
tableau de ce document se recalcule par

```bash
python code/h_jepa/scripts/cost_heads/paired_table.py resultats/bruts/cost_heads_lewm/ant/plan_dev --paired
python code/h_jepa/scripts/cost_heads/paired_table.py resultats/bruts/cost_heads_lewm/ant/plan_conf --paired
```

Pour les runs sans arrêt anticipé, la baseline se donne par `--baseline gd_l2_es0` ou
`--baseline gd_l2_p`.

## Limites

Hors de `slow`, presque toutes les têtes n'ont qu'une graine d'entraînement alors que la variance
entre graines est grande, puisque sur Push-T la même somme GCIVL donne +1,3, +4,0 ou +19,3 points
selon la graine. Sur AntMaze les réplications de `hilp` et `crl` par une deuxième graine gardent
leur écart, la troisième graine n'ayant encore tourné que sur deux seeds pour `hilp` et une pour
`crl`. Comme les 100 tâches d'AntMaze sont toutes à trois cases de grille, rien ne dit encore ce
que deviennent ces écarts pour des goals plus lointains. Les rejeux du L2 montrent enfin que deux
passages d'un même coût sur les mêmes tâches peuvent différer de plusieurs points en moyenne, ce
qui place sous le bruit de rejeu tout écart de quelques points.

## Premier tour

Avant ce protocole, un premier tour sur Push-T et Cube seuls, mené sur LeWM et
sur le niveau 1 d'un H-JEPA à deux niveaux, n'avait trouvé aucune tête sans
label qui batte nettement le L2. Un diagnostic offline, qui note un coût sur des
trajectoires expertes sans lancer le planner, y classait les têtes dans un ordre
que le planning ne confirmait pas.
