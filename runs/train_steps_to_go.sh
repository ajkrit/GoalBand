#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# Steps-to-go network (heads/tg.pt, C12). Arguments copied from the ones stored inside the checkpoint. Not rerun with this script.
#   GPU=3 OUT=<dir> bash runs/head.sh
set -eu; S=$STACK; cd $ROOT
CUDA_VISIBLE_DEVICES=$GPU $PYTHON replan/steps_to_go.py --latents $S/dataset/derived/latents-smwm-c3 \
  --index $S/dataset/derived/jepa-cache-4cube-20k/index.json --dump $S/runs/cf/cf60.npz --out $OUT \
  --policy $S/checkpoints/policy/df-smwm-c1-sigma04/policy.pt --world_model $S/checkpoints/jepa/smwm-c3/model.pt \
  --goals $S/dataset/goals/scripted-val300-every80/goals.npz --steps 20000 --batch 4096 --lr 1e-3 --kmax 128 --tau_q 0.3
