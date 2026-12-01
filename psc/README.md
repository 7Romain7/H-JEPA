# psc : têtes de coût sur LeWM à plat, Push-T et Cube

Second montage du protocole du tuteur, écrit sans connaître celui de
`h_jepa/cost_heads.py`. La comparaison des deux est dans
[`docs/COMPARAISON_COST_HEADS.md`](../docs/COMPARAISON_COST_HEADS.md).

## Ce qu'on a repris du dépôt

Les checkpoints LeWM publiés (`<env>_lewm`, seeds 42, 43 et 44), les 50 tâches
fixes de chaque environnement, le planner à gradient des configs `<env>_flat` et
la classe `SIGReg` de `h_jepa/loss.py`. Aucun fichier du dépôt n'est modifié par
ce dossier.

## Ce qu'on a ajouté

| Fichier | Rôle |
|---|---|
| `diagnostic.py` | encode des trajectoires, déroule le prédicteur, mesure Spearman et monotonicité d'un coût sur latents encodés et prédits ; sert aussi à écrire le cache de latents |
| `heads.py` | les têtes : `Projector` (3a), `QuasiMetric` (3b), `ValueHead` (3c), `QueryHead` (3e) ainsi que l'effective rank |
| `train_3a.py` | straightening, formes « consécutif » et « corde », avec SIGReg |
| `train_3b.py` | objectif de QRL sur une quasimétrique MRN |
| `train_3c.py` | GCIVL avec goals relabellisés |
| `factors.py` | facteurs lus dans l'état simulateur (objet, agent ou bras) |
| `probe.py` | linear probe des facteurs sur latents encodés et prédits |
| `train_3e.py` | tête conditionnée par une query, d'après la description de ConfigWM donnée par le tuteur |
| `eval_head.py` | évaluation de planning avec une tête à la place du L2 ou avec la somme des deux |
| `run_planning.sh` | enchaîne des évaluations de planning sur une machine |

## Lancer

Depuis `h_jepa/`, avec `$CK` le checkpoint et `$HJEPA_HOME` le dossier des données :

```bash
# cache des latents d'entraînement
python ../psc/diagnostic.py --ckpt $CK --h5 $HJEPA_HOME/pusht_expert_train.h5 \
  --offsets 15 --max-episodes 3000 --save-cache cache.pt --only-cache --out /dev/null
# une tête
python ../psc/train_3a.py --cache cache.pt --out-dir heads --name corde_sig0.01 \
  --straight corde --w-sigreg 0.01
# diagnostic du L2 et des têtes
python ../psc/diagnostic.py --ckpt $CK --h5 $HJEPA_HOME/pusht_expert_val.h5 \
  --offsets 15 8 4 --heads heads/*.pt --out diag.json
# planning
PSC_HEAD=heads/corde_sig0.01.pt python ../psc/eval_head.py --config-name pusht_flat \
  seed=42 policy=$CK output.dir=eval_corde
```

## Résultats

Les fichiers bruts sont dans `results/cost_heads_lewm/<env>/`, avec la même
arborescence que `results/cost_heads/`. Les chemins de machine y sont remplacés
par `$PSC_ROOT`.

| Dossier | Contenu |
|---|---|
| `plan/gd_<tête>/seed<s>/metrics.yaml` | planning à gradient, `gd_l2` étant la baseline |
| `diag/` | diagnostics offline du L2 et des têtes |
| `probe/` | linear probe |
| `train/` | historiques d'entraînement du straightening, avec l'effective rank |

Success rate en planning, 50 tâches et 3 seeds. Les colonnes « gagnés » et
« perdus » comptent, sur 150 couples (tâche, seed), ceux que la tête réussit
quand le L2 échoue et l'inverse. La dernière colonne est la p-valeur du test des
signes. Ces tableaux sortent de `h_jepa/scripts/cost_heads/paired_table.py`.

Push-T :

| Coût | Success rate (%) | Gagnés | Perdus | p |
|---|---|---|---|---|
| GCIVL | 39,3 ± 5,2 | 35 | 33 | 0,90 |
| L2 (baseline) | 38,0 ± 5,3 | | | |
| straightening corde, SIGReg 0,01 | 33,3 ± 4,8 | 30 | 37 | 0,46 |
| tête à query, query bloc | 20,0 ± 3,5 | 11 | 38 | < 0,001 |
| QRL | 8,7 ± 1,8 | 10 | 54 | < 0,001 |
| tête à query, query agent | 6,7 ± 1,8 | 5 | 52 | < 0,001 |

OGBench Cube :

| Coût | Success rate (%) | Gagnés | Perdus | p |
|---|---|---|---|---|
| L2 (baseline) | 26,7 ± 0,7 | | | |
| tête à query, query cube | 24,7 ± 1,8 | 17 | 20 | 0,74 |
| tête à query, query bras | 21,3 ± 1,8 | 16 | 24 | 0,27 |
| tête à query entraînée sans query | 18,7 ± 6,8 | 16 | 28 | 0,10 |
| QRL | 12,7 ± 2,7 | 9 | 30 | 0,001 |
| GCIVL | 11,3 ± 0,7 | 9 | 32 | < 0,001 |
| straightening corde, SIGReg 0,01 | 8,0 ± 2,0 | 7 | 35 | < 0,001 |
| straightening consécutif, SIGReg 0,01 | 6,0 ± 0,0 | 5 | 36 | < 0,001 |

Aucune tête ne dépasse le L2. GCIVL l'égale sur Push-T et s'effondre sur Cube,
tandis que la tête à query avec la bonne query s'en approche sur Cube et fait
deux fois moins bien sur Push-T. Sur Push-T la mauvaise query fait chuter le
success rate comme attendu. Sur Cube elle le change à peine, ce qui laisse un
doute sur ce que la query sélectionne réellement dans cet environnement.

## Limites

Un seul entraînement par tête et par world model, sans recherche
d'hyperparamètres. QRL et la tête à query sont réécrits d'après le mail du
tuteur, sans partir des codes d'origine. Les têtes entraînées ne sont pas
versionnées. Toutes les évaluations de planning ont été faites sur les 50 tâches
de test, le jeu de développement prévu par le cadre commun n'existant pas
encore.
