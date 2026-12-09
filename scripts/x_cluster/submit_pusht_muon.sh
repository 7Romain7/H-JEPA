#!/bin/bash
# Chaîne de nuit sur une seule machine : entraînement pusht_lewm, puis planning GD
# avec AdamW (référence du dépôt) et avec Muon à plusieurs lr. À lancer sur autriche :
#   bash ~/projets/H-JEPA/scripts/x_cluster/submit_pusht_muon.sh
# Variables : MACHINE (brochet), SEED (42), N_TRAIN (6 jobs de 2 h), BEGIN (now la nuit, sinon 18:00),
#             OFFICIAL=1 (checkpoint publié, sans entraînement),
#             MUON_LRS ("0.02 0.05 0.1 0.2").
# Un job d'entraînement déjà fini sort tout de suite ; un job de planning sans modèle
# entraîné sort en erreur (code 5) : relancer le script la nuit suivante suffit.
set -euo pipefail
MACHINE=${MACHINE:-brochet}
SEED=${SEED:-42}
N_TRAIN=${N_TRAIN:-6}
# par défaut : tout de suite la nuit et le week-end, sinon à 18 h
if [ "$(date +%u)" -ge 6 ] || [ "$((10#$(date +%H)))" -ge 18 ] || [ "$((10#$(date +%H)))" -lt 6 ]; then
  BEGIN=${BEGIN:-now}
else
  BEGIN=${BEGIN:-18:00}
fi
# OFFICIAL=1 : pas d'entraînement, planning sur le checkpoint publié (exporté aux jobs)
[ -n "${OFFICIAL:-}" ] && N_TRAIN=0 && export OFFICIAL
MUON_LRS=${MUON_LRS:-"0.02 0.05 0.1 0.2"}
S="$HOME/projets/H-JEPA/scripts/x_cluster/pusht.sbatch"
cd "$HOME"; mkdir -p hjepa_logs

prev=""
submit() {  # submit <nom> <args de pusht.sbatch...>, chaîné après le job précédent
  local name=$1; shift
  local dep=()
  [ -n "$prev" ] && dep=(--dependency="afterany:$prev")
  prev=$(sbatch --parsable -w "$MACHINE" --begin="$BEGIN" "${dep[@]}" \
    -J "$name" --comment="hjepa-$name-s$SEED" "$S" "$@")
  echo "$prev  $name  $*"
}

for i in $(seq 1 "$N_TRAIN"); do submit "pusht-train$i" train "$SEED"; done  # N_TRAIN=0 : aucun
submit pusht-plan-adamw plan pusht_flat "$SEED" gd_adamw_lr0.05
for lr in $MUON_LRS; do
  submit "pusht-plan-muon$lr" plan pusht_flat_muon "$SEED" "gd_muon_lr$lr" \
    solver.optimizer_kwargs.lr="$lr"
done
squeue -u "$USER"
