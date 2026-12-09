# Environnement H-JEPA sur les machines des salles info de l'X.
# À sourcer au début de chaque job Slurm :   source ~/projets/H-JEPA/scripts/x_cluster/env.sh
#
# Le code reste dans ~ (partagé). L'environnement Python, les caches et les
# données vont sur /Data, disque local de la machine : le venv est donc créé
# une fois par machine, au premier job qui y tourne (verrou flock contre les
# installations simultanées), puis réutilisé.

HJEPA_REPO="${HJEPA_REPO:-$HOME/projets/H-JEPA}"
HJEPA_DATA="/Data/$USER"
HJEPA_VENV="$HJEPA_DATA/hjepa-venv"

export HJEPA_HOME="${HJEPA_HOME:-$HJEPA_DATA/hjepa_home}"   # datasets, checkpoints
export UV_CACHE_DIR="$HJEPA_DATA/uv-cache"
export PIP_CACHE_DIR="$HJEPA_DATA/pip-cache"
export XDG_CACHE_HOME="$HJEPA_DATA/cache"
export HF_HOME="$HJEPA_DATA/hf"
export WANDB_DIR="$HJEPA_DATA/wandb"
export TMPDIR="$HJEPA_DATA/tmp"
export PATH="$HOME/.local/bin:$PATH"   # uv

mkdir -p "$HJEPA_DATA" "$HJEPA_HOME" "$UV_CACHE_DIR" "$XDG_CACHE_HOME" "$HF_HOME" "$WANDB_DIR" "$TMPDIR"
chmod 700 "$HJEPA_DATA"

# Réinstalle si pyproject.toml a changé depuis la dernière installation.
_hjepa_stamp="$(sha1sum "$HJEPA_REPO/pyproject.toml" | cut -c1-12)"

(
  flock -x 9
  if [ "$(cat "$HJEPA_VENV/.installed" 2>/dev/null)" != "$_hjepa_stamp" ]; then
    _free_gb="$(df --output=avail -BG /Data | tail -1 | tr -dc 0-9)"
    if [ "${_free_gb:-0}" -lt 25 ]; then  # venv ~9 Go + cache uv ~9 Go
      echo "[env.sh] /Data de $(hostname) presque plein (${_free_gb} Go libres) : pas d'installation. Exclure cette machine." >&2
      exit 1
    fi
    echo "[env.sh] installation du venv sur $(hostname):$HJEPA_VENV"
    rm -rf "$HJEPA_VENV"
    uv venv --python 3.11 --python-preference only-managed "$HJEPA_VENV" &&
    VIRTUAL_ENV="$HJEPA_VENV" uv pip install -e "$HJEPA_REPO[train,env]" \
      --extra-index-url https://download.pytorch.org/whl/cu128 \
      --index-strategy unsafe-best-match &&
    echo "$_hjepa_stamp" > "$HJEPA_VENV/.installed"
  fi
) 9>"$HJEPA_DATA/hjepa-venv.lock"

if [ ! -f "$HJEPA_VENV/.installed" ]; then
  echo "[env.sh] ERREUR : venv absent ou installation ratée sur $(hostname)" >&2
  return 1 2>/dev/null || exit 1
fi
source "$HJEPA_VENV/bin/activate"

# Garde horaire (règle DSI) : en semaine, pas de calcul lourd entre 8 h et 18 h.
# Un job ne démarre pas entre 6 h et 18 h du lundi au vendredi, pour finir avant 8 h
# (2 h max par job). HJEPA_ALLOW_DAY=1 pour forcer (petit test seulement).
hjepa_night_guard() {
  [ -n "${HJEPA_ALLOW_DAY:-}" ] && return 0
  local dow hour
  dow="$(date +%u)"; hour="$((10#$(date +%H)))"
  if [ "$dow" -le 5 ] && [ "$hour" -ge 6 ] && [ "$hour" -lt 18 ]; then
    echo "[env.sh] $(date '+%a %H:%M') : pas de calcul lourd en semaine en journée, sortie." >&2
    return 1
  fi
}

# Garde GPU : Slurm ne gère pas les GPU, quelqu'un peut déjà l'utiliser hors Slurm.
hjepa_gpu_guard() {
  local used
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)"
  if [ "${used:-0}" -gt 1500 ]; then
    echo "[env.sh] GPU de $(hostname) déjà occupé (${used} MiB) : sortie. Exclure cette machine." >&2
    return 1
  fi
}
