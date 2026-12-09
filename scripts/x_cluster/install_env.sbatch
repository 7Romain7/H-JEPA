#!/bin/bash
# Installe (ou vérifie) le venv H-JEPA sur /Data d'une machine, puis teste torch + CUDA.
#   cd ~ && sbatch -w <machine> ~/projets/H-JEPA/scripts/x_cluster/install_env.sbatch
# (le log va dans ~/hjepa_logs/, chemin relatif au dossier de soumission)
#SBATCH -J hjepa-install
#SBATCH -p SallesInfo
#SBATCH -t 01:00:00
#SBATCH -c 8
#SBATCH --comment=hjepa-install
#SBATCH -o hjepa_logs/install_%j_%N.out

set -u
source "$HOME/projets/H-JEPA/scripts/x_cluster/env.sh" || exit 1

python - <<'EOF'
import torch, stable_worldmodel, mujoco
print("python ok, torch", torch.__version__, "| cuda dispo :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))
    x = torch.randn(256, 256, device="cuda")
    print("matmul GPU ok :", float((x @ x).sum()) == float((x @ x).sum()))
print("mujoco", mujoco.__version__)
EOF
du -sh "$HJEPA_VENV" "$UV_CACHE_DIR"
df -h /Data | tail -1
