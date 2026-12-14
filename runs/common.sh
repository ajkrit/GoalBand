# Shared settings for all runs. Edit GPU / EGL / DATA for your machine (see README: EGL id != GPU index).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CIS6280_KIT="$ROOT/cis6280-final-project"
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU to the nvidia-smi index}
export MUJOCO_EGL_DEVICE_ID=${EGL:?set EGL to the EGL device of that same GPU, see README}
DATA=${DATA:-$ROOT/data}
OUT=${OUT:-$ROOT/runs/out}
PY="$ROOT/.venv/bin/python"
COMMON=(--policy "$DATA/checkpoints/policy/df-smwm-c1-sigma04/policy.pt"
        --world_model "$DATA/checkpoints/jepa/smwm-c3/model.pt"
        --goals "$DATA/dataset/goals/scripted-val300-every80/goals.npz"
        --start_seed 100000 --sample_seed 0 --candidates 16 --generate 16 --n_steps 10 --tau 0.25
        --target_count 4 --horizon 1795 --resolution 128 --threads 4)
