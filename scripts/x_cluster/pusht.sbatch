#!/bin/bash
# Push-T sur le cluster de l'X : données, entraînement LeWM (1 niveau, SIGReg), planning.
# Toujours lancer depuis ~ (les logs vont dans ~/hjepa_logs/) et sur la MÊME machine (-w) :
# données, venv et checkpoints sont sur son /Data.
#
#   sbatch -w <m> pusht.sbatch data                        télécharge et prépare les données
#   sbatch -w <m> pusht.sbatch train <seed>                entraîne pusht_lewm (reprend si coupé)
#   sbatch -w <m> pusht.sbatch plan <config> <seed> <nom> [overrides Hydra...]
#                                                          planning eval (50 tâches)
#   OFFICIAL=1 sbatch ... plan ...                         idem sur le checkpoint publié
# Voir submit_pusht_muon.sh pour la chaîne complète.
#SBATCH -p SallesInfo
#SBATCH -t 02:00:00
#SBATCH -c 16
#SBATCH -o hjepa_logs/%x_%j_%N.out

set -uo pipefail
REPO="$HOME/projets/H-JEPA"
source "$REPO/scripts/x_cluster/env.sh" || exit 1
export MUJOCO_GL=egl
H="$HJEPA_HOME"
HF=https://huggingface.co
MODEL=pusht_lewm

prepare_data() {  # prepare_data [eval] : "eval" saute le train set (le planning n'en a pas besoin)
  local what="${1:-all}"
  (
    flock -x 8
    set -e
    if [ "$what" != eval ] && { [ ! -s "$H/pusht_expert_train.h5" ] || [ ! -f "$H/.pusht_train_ok" ]; }; then
      echo "[pusht] téléchargement du train set (13 Go compressé)"
      curl -sfL --retry 8 --retry-all-errors --retry-delay 20 -C - -o "$H/train.h5.zst" \
        "$HF/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst"
      unzstd -q -f --rm "$H/train.h5.zst" -o "$H/pusht_expert_train.h5"
      python "$REPO/scripts/data/add_pusht_block_ori.py" "$H/pusht_expert_train.h5"
      touch "$H/.pusht_train_ok"
    fi
    [ -s "$H/pusht_expert_val.h5" ] || curl -sfL --retry 5 -o "$H/pusht_expert_val.h5" \
      "$HF/datasets/jepa-world-models/h-jepa/resolve/main/pusht_expert_val.h5"
    mkdir -p "$H/eval_trajs/pusht"
    [ -s "$H/eval_trajs/pusht/goal_offset_75_val.pt" ] || curl -sfL --retry 5 \
      -o "$H/eval_trajs/pusht/goal_offset_75_val.pt" \
      "$HF/datasets/jepa-world-models/h-jepa/resolve/main/eval_trajs/pusht/goal_offset_75_val.pt"
    # les configs d'éval lisent assets/eval_trajs/... depuis h_jepa/ (dossier ignoré par git)
    mkdir -p "$REPO/h_jepa/assets"
    ln -sfn "$H/eval_trajs" "$REPO/h_jepa/assets/eval_trajs"
  ) 8>"$HJEPA_DATA/pusht_data.lock"
}

kind="${1:?data | train | plan}"; shift
case "$kind" in
  data)
    prepare_data || exit 1
    ls -la "$H"; df -h /Data | tail -1
    ;;
  train)
    seed="${1:?seed}"
    R="$H/ckpts/pusht/$MODEL/seed$seed"
    if [ -f "$R/TRAINING_DONE" ]; then echo "[pusht] $R déjà entraîné"; exit 0; fi
    hjepa_night_guard || exit 3
    hjepa_gpu_guard || exit 4
    prepare_data || exit 1
    cd "$REPO/h_jepa"
    # Entraînement standard de pusht_lewm (config du dépôt). Seuls changements : les évals
    # automatiques de fin sont lancées à part (jobs plan), et l'état complet est sauvé
    # tous les 500 pas pour reprendre après la limite de 2 h (reprise automatique).
    python main_hjepa.py --config-name "$MODEL" seed="$seed" \
      planning_eval.enabled=false final_probing_decoding_eval.enabled=false \
      resume_every_n_steps=500 \
      && touch "$R/TRAINING_DONE"
    ;;
  plan)
    config="${1:?config}"; seed="${2:?seed}"; name="${3:?nom}"; shift 3
    hjepa_night_guard || exit 3
    hjepa_gpu_guard || exit 4
    prepare_data eval || exit 1
    if [ -n "${OFFICIAL:-}" ]; then
      # OFFICIAL=1 : checkpoint publié par les auteurs (même config pusht_lewm), téléchargé ici
      TAG=${MODEL}_official
      R="$H/ckpts/pusht/$TAG/seed$seed"; mkdir -p "$R"
      for f in ${MODEL}_object.ckpt normalizer.pt; do
        [ -s "$R/$f" ] || curl -sfL --retry 5 -o "$R/$f" \
          "$HF/jepa-world-models/h-jepa/resolve/main/pusht/$MODEL/seed$seed/$f" || exit 1
      done
    else
      TAG=$MODEL
      R="$H/ckpts/pusht/$MODEL/seed$seed"
      if [ ! -f "$R/TRAINING_DONE" ]; then echo "[pusht] $R pas encore entraîné" >&2; exit 5; fi
    fi
    out="$H/results/$TAG/plan/$name/seed$seed"
    cd "$REPO/h_jepa"
    python eval.py --config-name "$config" seed="$seed" policy="$R/${MODEL}_object.ckpt" \
      output.dir="$out" "$@"
    # copie des petits résultats dans ~ (le /Data d'une machine n'est pas partagé)
    keep="$HOME/hjepa_results/$TAG/plan/$name/seed$seed"; mkdir -p "$keep"
    find "$out" -maxdepth 2 \( -name "*.yaml" -o -name "*.csv" \) -size -5M -exec cp {} "$keep/" \;
    ;;
  *) echo "type de job inconnu : $kind" >&2; exit 2 ;;
esac
