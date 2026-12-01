#!/usr/bin/env bash
# Petits runs de planning. Usage : psc_runs2.sh <env> "<seeds>" <job> [job ...]
#   head:NOM        tete heads_<env>_seed<s>/NOM.pt a la place du L2
#   sum:NOM         cout combine L2 + tete (medianes)
#   rep3c:K         GCIVL reentrainee avec la seed de tete K, puis planning
#   rep3e:K:QUERY   tete a query reentrainee avec la seed de tete K, puis planning de la query
set -uo pipefail
ENV=$1; SEEDS=$2; shift 2
ROOT=/Data/$USER/psc
export HJEPA_HOME=$ROOT/data HF_HOME=$ROOT/hf XDG_CACHE_HOME=$ROOT/cache HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled MUJOCO_GL=egl
PY=$ROOT/venv/bin/python
S=$ROOT/psc_scripts
W=$ROOT/diag
cd "$ROOT/H-JEPA/h_jepa" || exit 1
plan() {  # plan <etiquette> <fichier de tete> [somme]
  local TAG=$1 HEAD=$2 SUM=${3:-}
  local RUN=$HJEPA_HOME/ckpts/$ENV/${ENV}_lewm/seed$SEED
  local OUT=$RUN/eval_head_$TAG
  echo "=== [$(date +%T)] plan $ENV $TAG seed $SEED"
  local START; START=$(date +%s)
  PSC_HEAD=$HEAD PSC_SUM=$SUM "$PY" "$S/eval_head.py" --config-name "${ENV}_flat" seed="$SEED" \
    policy="$RUN/${ENV}_lewm_object.ckpt" output.dir="$OUT" 2>&1 | grep -E "^\[psc\]|Traceback|Error" -A8 | head -n 30
  echo "=== [$(date +%T)] fini en $(( $(date +%s) - START )) s"
  grep -E "^success_rate" "$OUT/metrics.yaml" | sed "s/^/FINAL $ENV $TAG seed $SEED /"
}
for JOB in "$@"; do
  IFS=: read -r KIND A B <<< "$JOB"
  for SEED in $SEEDS; do
    H=$W/heads_${ENV}_seed$SEED
    C=$W/cache_${ENV}_train_seed$SEED.pt
    case $KIND in
      head) plan "$A" "$H/$A.pt" ;;
      sum)  plan "sum_$A" "$H/$A.pt" 1 ;;
      rep3c)
        echo "=== [$(date +%T)] train gcivl seed de tete $A (world model $SEED)"
        "$PY" "$S/train_3c.py" --cache "$C" --out-dir "${H}_hs$A" --name gcivl --seed "$A" 2>&1 | grep -E 'step": (0|30000),|DONE|Error|Trace' -A4
        plan "gcivl_hs$A" "${H}_hs$A/gcivl.pt" ;;
      rep3e)
        case $ENV in cube) TRAIN=cube_single_expert_train.h5 ;; pusht) TRAIN=pusht_expert_train.h5 ;; esac
        echo "=== [$(date +%T)] train configwm seed de tete $A (world model $SEED)"
        "$PY" "$S/train_3e.py" --env "$ENV" --cache "$C" --h5 "$HJEPA_HOME/$TRAIN" --out-dir "${H}_hs$A" --seed "$A" 2>&1 | grep -E 'step": (0|6000),|DONE|Error|Trace' -A4
        plan "configwm_q_${B}_hs$A" "${H}_hs$A/configwm_q_$B.pt" ;;
    esac
  done
done
echo PLAN_DONE
