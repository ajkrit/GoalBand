#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=3
cd "${WM_TIPPING:?set WM_TIPPING to the older wm_tipping checkout these sweeps ran from}"
$PYTHON scripts/stack/lockstep.py --policy $STACK/checkpoints/policy/df-smwm-c1-sigma04/policy.pt --world_model $STACK/checkpoints/jepa/smwm-c3/model.pt --goals $STACK/dataset/goals/scripted-val300-every80/goals.npz --out $STACK/runs/dose/dose100.json --rules '{"name":"n1","candidates":1,"execute":1}' '{"name":"n4","candidates":4,"execute":1}' '{"name":"n64","candidates":64,"execute":1}' --scenes 100 --start_seed 100000 --sample_seed 0 --candidates 16 --generate 16 --n_steps 10 --tau 0.25 --target_count 4 --horizon 1795 --resolution 128 --chunk 100 --threads 4 --record 0 --max_minutes 90
touch $STACK/runs/dose/DONE
