#!/bin/bash
# Entry point of the cost-head jobs on the X cluster (one GPU per job).
#   job.sh encode                                  train set -> level-1 latents of seeds 42 43 44
#   job.sh plan <config> <seed> <cost_head> <name> planning eval (50 tasks), cost_head: l2|level2|path
#   job.sh train <seed> <name> <train_cost_head args...>
#   job.sh diag <seed> <name=spec>...              offline diagnostic (step 2)
#   job.sh probe <seed>                            linear probe of the object and agent state
#   job.sh wm / postwm ...                          joint training of a world model (see below)
# Needs HJEPA_HOME (checkpoints, val set, eval tasks, latents, heads, results).
# ENV (pusht, cube) and MODEL (hjepa_l2, lewm) select the environment and the frozen world
# model; default pusht / hjepa_l2. Any other pair works under $HJEPA_HOME/<env>_<model>/.
set -euo pipefail
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/../.."   # h_jepa/
H=${HJEPA_HOME:?HJEPA_HOME not set}
ENV=${ENV:-pusht}
MODEL=${MODEL:-hjepa_l2}
TAG=${ENV}_${MODEL}
# the first setup (pusht / hjepa_l2) keeps its original paths
if [ "$TAG" = pusht_hjepa_l2 ]; then NS=$H; LAT=$H/latents/pusht_train
else NS=$H/$TAG; LAT=$H/latents/${TAG}_train; fi
CKPT_DIR=$H/ckpts/$ENV/$TAG
ckpt() { echo "$CKPT_DIR/seed$1/${TAG}_object.ckpt"; }
case $ENV in
  # Push-T heads read episodes 0..1999 only: episodes 2000..2199 hold the development tasks
  pusht) TRAIN_H5=pusht_expert_train.h5; VAL_H5=pusht_expert_val.h5; GOAL_STEPS=15; MAX_EPISODES=${MAX_EPISODES:-2000} ;;
  cube)  TRAIN_H5=cube_single_expert_train.h5; VAL_H5=cube_single_expert_val.h5; GOAL_STEPS=4 ;;
  ant)   TRAIN_H5=visual_antmaze_medium_explore_stitch_train.h5; VAL_H5=visual_antmaze_medium_stitch_val.h5; GOAL_STEPS=5 ;;
  *) echo "unknown ENV $ENV"; exit 2 ;;
esac
export MUJOCO_GL=${MUJOCO_GL:-egl}

kind=$1; shift
case $kind in
  encode)
    if [ "$ENV" != pusht ]; then  # other train sets are read in place (see the README, 3.1)
      IMG=224; if [ "$ENV" = ant ]; then IMG=64; fi
      python encode_latents.py --h5 "$H/$TRAIN_H5" --out "$LAT" --env "$ENV" --img-size $IMG \
        --ckpt-dir "$CKPT_DIR" --seeds ${SEEDS:-42 43 44} --max-episodes "${MAX_EPISODES:-4000}"
      exit 0
    fi
    TMP=/tmp/$USER/pusht_train; mkdir -p "$TMP"
    if [ ! -s "$TMP/pusht_expert_train.h5" ]; then
      curl -sfL -o "$TMP/train.h5.zst" \
        https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst
      unzstd -q -f --rm "$TMP/train.h5.zst" -o "$TMP/pusht_expert_train.h5"
    fi
    python encode_latents.py --h5 "$TMP/pusht_expert_train.h5" --out "$LAT" --env pusht \
      --ckpt-dir "$CKPT_DIR" --seeds ${SEEDS:-42 43 44} --max-episodes "${MAX_EPISODES:-4000}"
    rm -rf "$TMP"
    ;;
  plan)
    config=$1; seed=$2; head=$3; name=$4; shift 4   # remaining args: extra Hydra overrides
    # a trained head name (heads/<name>/seed<seed>/head.pt) instead of l2 / level2 / a path
    # also behind a prefix: sum:<name> (L2 + head), query<k>:<name> (query head under query k)
    # prefixes stack: sum:query2:<name> is L2 + the query head under query 2
    # ens:<a>+<b>+<c> (mean cost of the heads) and ensp: (mean + std): each name is resolved
    # sq:<name> and sqrt:<name> raise the cost of the head to the power 2 or 0.5 (sqrt:l2 is the L2 norm)
    pre=""; while case $head in sum:*|sumw[0-9]*:*|query[0-9]:*|ens:*|ensp:*|sq:*|sqrt:*) true ;; *) false ;; esac; do pre=$pre${head%%:*}:; head=${head#*:}; done
    r=""; for h in ${head//+/ }; do
      if [ -f "$NS/heads/$h/seed$seed/head.pt" ]; then h="$NS/heads/$h/seed$seed/head.pt"; fi
      r=$r${r:++}$h
    done
    head=$pre$r
    python eval.py --config-name "$config" seed="$seed" policy="$(ckpt "$seed")" \
      ++cost_head="$head" output.dir="$NS/results/plan/$name/seed$seed" "$@"
    ;;
  train)
    seed=$1; name=$2; shift 2
    python train_cost_head.py --latents "$LAT" --seed "$seed" \
      --ckpt "$(ckpt "$seed")" --out "$NS/heads/$name/seed$seed" "$@"
    ;;
  policy)
    # policy <seed> <name> [--value-head <head-name-or-path>] <train_gcrl_policy args...>
    seed=$1; name=$2; shift 2
    args=()
    while [ $# -gt 0 ]; do
      if [ "$1" = --value-head ] && [ $# -ge 2 ]; then
        vh=$2; shift 2
        if [ -f "$NS/heads/$vh/seed$seed/head.pt" ]; then vh="$NS/heads/$vh/seed$seed/head.pt"; fi
        args+=(--value-head "$vh")
      else
        args+=("$1"); shift
      fi
    done
    python train_gcrl_policy.py --latents "$LAT" --seed "$seed" \
      --ckpt "$(ckpt "$seed")" --out "$NS/policies/$name/seed$seed" "${args[@]}"
    ;;
  eval_policy)
    # eval_policy <config> <seed> <policy_name_or_path> <run_name> [extra Hydra overrides...]
    config=$1; seed=$2; pol=$3; name=$4; shift 4
    if [ -f "$NS/policies/$pol/seed$seed/policy.pt" ]; then pol="$NS/policies/$pol/seed$seed/policy.pt"; fi
    python eval.py --config-name "$config" seed="$seed" policy="$(ckpt "$seed")" \
      ++gcrl_policy="$pol" output.dir="$NS/results/plan/$name/seed$seed" "$@"
    ;;
  diag)
    # diag <seed> [tag=<tag>] <name=spec>... -> results/diag/seed<seed>[_<tag>].json
    seed=$1; shift
    if [ "$ENV" = ant ]; then echo "diag is not ported to AntMaze (proprio stream)"; exit 2; fi
    tag=""
    if [[ "${1:-}" == tag=* ]]; then tag="_${1#tag=}"; shift; fi
    args=()
    # an argument that starts with -- is an option of cost_diagnostic.py (--grad-segments=256)
    for spec in "$@"; do case $spec in --*) args+=("$spec") ;; *) args+=(--head "$spec") ;; esac; done
    python cost_diagnostic.py --ckpt-dir "$CKPT_DIR" --seed "$seed" --val-h5 "$H/$VAL_H5" \
      --goal-steps "${GOAL_STEPS_OVERRIDE:-$GOAL_STEPS}" \
      --rank-latents "$LAT" --out "$NS/results/diag/seed$seed$tag.json" "${args[@]}"
    ;;
  pipe)
    # pipe <seed> <name> <train args...>: train the head, diagnose it, plan with GD (pusht_flat)
    seed=$1; name=$2; shift 2
    bash "$SELF" train "$seed" "$name" "$@"
    bash "$SELF" diag "$seed" "tag=$name" "$name=$NS/heads/$name/seed$seed/head.pt"
    bash "$SELF" plan "${ENV}_flat" "$seed" "$name" "gd_$name"
    ;;
  wm)
    # wm <seed> <name> <cost_head l2|curv_head> <hydra overrides...>: train an H-JEPA (pusht_hjepa_l2)
    # on the machine-local disk, then diagnose it and plan with GD (postwm); only results go to $H.
    # WM_RESUME=1: resume the run from its lightning_resume/last.ckpt (local, else one stashed in
    # $H/wm_resume/<name>/seed<seed>/); otherwise start from an empty run dir.
    seed=$1; name=$2; head=$3; shift 3
    T=/tmp/$USER/hjepa_wm; mkdir -p "$T"
    if [ ! -s "$T/pusht_expert_train.h5" ] || [ -s "$T/train.h5.zst" ]; then
      curl -sfL --retry 8 --retry-all-errors --retry-delay 20 -C - -o "$T/train.h5.zst" \
        https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst
      unzstd -q -f --rm "$T/train.h5.zst" -o "$T/pusht_expert_train.h5"
    fi
    [ -s "$T/pusht_expert_val.h5" ] || cp "$H/pusht_expert_val.h5" "$T/"
    python ../scripts/data/add_pusht_block_ori.py "$T/pusht_expert_train.h5"  # step of docs/README_H-JEPA.md (idempotent)
    R=$T/ckpts/pusht/$name/seed$seed
    if [ -n "${WM_RESUME:-}" ]; then
      S=$H/wm_resume/$name/seed$seed/last.ckpt
      if [ ! -s "$R/lightning_resume/last.ckpt" ] && [ -s "$S" ]; then
        mkdir -p "$R/lightning_resume"; cp "$S" "$R/lightning_resume/"
      fi
      ls -la "$R/lightning_resume/last.ckpt"
    else
      rm -rf "$R"   # no resume from an earlier job of the same name
    fi
    HJEPA_HOME=$T python main_hjepa.py --config-name pusht_hjepa_l2 seed="$seed" \
      output_model_name="$name" planning_eval.enabled=false final_probing_decoding_eval.enabled=false \
      num_workers="${NUM_WORKERS:-8}" "$@"
    # small artifacts home: training logs of the run (not the 93 MB checkpoints)
    mkdir -p "$H/wm_runs/$name/seed$seed"
    find "$R" -maxdepth 3 \( -name "*.yaml" -o -name "*.csv" -o -name "*.json" -o -name "*.log" \) \
      -size -5M -exec cp {} "$H/wm_runs/$name/seed$seed/" \; || true
    bash "$SELF" postwm "$seed" "$name" "$head"
    ;;
  postwm)
    # postwm <seed> <name> <cost_head> [epoch]: offline diagnostic + GD planning of a world model
    # trained by `wm` on this machine: its final checkpoint, or the one of epoch <epoch>
    # (results then named <name>_e<epoch>).
    seed=$1; name=$2; head=$3; ep=${4:-}
    T=/tmp/$USER/hjepa_wm; R=$T/ckpts/pusht/$name/seed$seed
    out=$name; D=$T/ckpts/pusht/$name
    if [ -n "$ep" ]; then   # run-dir view whose <out>_object.ckpt is the epoch checkpoint
      out=${name}_e$ep; D=$T/post/$out; mkdir -p "$D/seed$seed"
      for f in "$R"/*; do if [ -f "$f" ]; then ln -sf "$f" "$D/seed$seed/"; fi; done
      ln -sf "$R/${name}_epoch_${ep}_object.ckpt" "$D/seed$seed/${out}_object.ckpt"
    fi
    CK=$D/seed$seed/${out}_object.ckpt
    ls -laL "$CK"
    specs=("$out=l2")
    [ "$head" = curv_head ] && specs+=("${out}_h=curv_head")
    args=(); for spec in "${specs[@]}"; do args+=(--head "$spec"); done
    python cost_diagnostic.py --ckpt-dir "$D" --seed "$seed" --val-h5 "$T/pusht_expert_val.h5" \
      --out "$H/results/diag/seed${seed}_$out.json" "${args[@]}"
    python eval.py --config-name pusht_flat seed="$seed" policy="$CK" \
      ++cost_head="$head" output.dir="$H/results/plan/gd_$out/seed$seed"
    if [ "$head" = curv_head ]; then   # same world model, L2 cost in z
      python eval.py --config-name pusht_flat seed="$seed" policy="$CK" \
        ++cost_head=l2 output.dir="$H/results/plan/gd_${out}_z/seed$seed"
    fi
    ;;
  probe)
    # probe <seed>: linear probe of the simulator factors on encoded and predicted latents
    seed=$1
    python cost_probe.py --ckpt-dir "$CKPT_DIR" --seed "$seed" --env "$ENV" --latents "$LAT" \
      --val-h5 "$H/$VAL_H5" --out "$NS/results/probe/seed$seed.json"
    ;;
  devtasks)
    # devtasks [conf]: 50 development tasks, or with "conf" 50 confirmation tasks. Both sets are
    # disjoint from each other, from the test tasks and from the episodes the heads are trained on
    # -> $H/dev_tasks/<env>_dev50.pt or <env>_conf50.pt (kept if already there)
    SET=${1:-dev}; TSEED=2026; if [ "$SET" = conf ]; then TSEED=2027; fi
    OUT=$H/dev_tasks/${ENV}_${SET}50.pt; mkdir -p "$H/dev_tasks"
    if [ -s "$OUT" ]; then echo "$OUT exists"; exit 0; fi
    case $ENV in
      pusht)  # train episodes 2000..2199 (heads read 0..1999): 2000..2099 for dev, 2100..2199 for conf
        T=$H/tmp_pusht; mkdir -p "$T"
        if [ ! -s "$H/pusht_expert_dev.h5" ]; then
          rm -f "$T/pusht_expert_train.h5"
          curl -sfL --retry 8 --retry-all-errors --retry-delay 20 -C - -o "$T/train.h5.zst" \
            https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst
          unzstd -q -f --rm "$T/train.h5.zst" -o "$T/pusht_expert_train.h5"
          python scripts/cost_heads/subset_h5.py "$T/pusht_expert_train.h5" "$H/pusht_expert_dev.h5" 2000 2200
        fi
        rm -rf "$T"
        [ -s "$H/pusht_expert_devtasks.h5" ] || python scripts/cost_heads/subset_h5.py "$H/pusht_expert_dev.h5" "$H/pusht_expert_devtasks.h5" 0 100
        [ -s "$H/pusht_expert_conftasks.h5" ] || python scripts/cost_heads/subset_h5.py "$H/pusht_expert_dev.h5" "$H/pusht_expert_conftasks.h5" 100 200
        python eval.py --config-name pusht_flat policy=random load_eval_trajs_path=null \
          eval.goal_offset_steps=75 eval.dataset_name=pusht_expert_${SET}tasks seed=$TSEED \
          dump_eval_trajs_path="$OUT"
        ;;
      ant)  # same generator as the test tasks (docs/README_H-JEPA.md, 3.2), another seed
        if [ ! -d "$H/ogbench_experts/ant" ]; then
          mkdir -p "$H/ogbench_experts"
          wget -qO- https://rail.eecs.berkeley.edu/datasets/ogbench/experts.tar.gz \
            | tar xz -C "$H/ogbench_experts" --strip-components=1 experts/ant
        fi
        # the wrapper lets the venv's jax read the expert pickle (saved by an older jax)
        python scripts/cost_heads/jax_pickle_compat.py scripts/generate_maze_expert_grid_eval_tasks.py --config-name ant_flat \
          --output-path "$OUT" --d-low 3 --d-high 3 --num-episodes 50 --rollout-budget 125 --seed $TSEED
        ;;
      cube)  # conf only: train episodes 4000..4199, unread by the heads (0..3999) and below the
        # first episode of the development tasks (4206); same recipe as the test tasks (docs/README_H-JEPA.md, 3.2)
        if [ "$SET" != conf ]; then echo "cube_dev50.pt was built by hand"; exit 2; fi
        [ -s "$H/cube_single_expert_conf.h5" ] || python scripts/cost_heads/subset_h5.py "$H/$TRAIN_H5" "$H/cube_single_expert_conf.h5" 4000 4200
        python scripts/generate_dataset_eval_trajs.py --config-name cube_flat \
          --dataset-name cube_single_expert_conf --traj-sampling-mode cube_pickup_centered \
          --goal-offset-steps 20 --eval-budget 50 --seed $TSEED --output-path "$OUT"
        ;;
      *) echo "no devtasks recipe for $ENV"; exit 2 ;;
    esac
    ;;
  *) echo "unknown job kind $kind"; exit 2 ;;
esac
