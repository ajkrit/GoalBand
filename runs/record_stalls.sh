#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# C40: stall diagnosis (user 2026-12-07: "yes run it on gpu3"). Training entry (B, noise 0.5, no search), scenes 1-100 x
# seed 0 (= the C36 screen N05 row; lockstep is deterministic, so the run must reproduce it). Recording only (--states).
C=$STACK/c40; R=$ROOT; PY=$PYTHON; LOG=$STACK/runs/official/nights.log
cd $R; export CIS6280_KIT=$R/cis6280-final-project MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=3 MUJOCO_EGL_DEVICE_ID=0
echo "$(date '+%F %T') C40 stall diagnosis: B noise 0.5, scenes 1-100 x seed 0, GPU 3 (one process)" >> $LOG
timeout 1800 $PY replan/lockstep.py --policy data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt --world_model data/checkpoints/jepa/smwm-c3/model.pt \
  --goals data/dataset/goals/scripted-val300-every80/goals.npz --head $STACK/heads/tg.pt --start_seed 100000 \
  --candidates 16 --generate 16 --n_steps 10 --tau 0.25 --target_count 4 --resolution 128 --threads 4 --chunk 100 --record 0 \
  --scenes 100 --sample_seed 0 --horizon 1795 --max_minutes 25 --states $C/states/ep --out $C/run.json \
  --rules '{"name": "c36_N05", "candidates": 1, "generate": 16, "execute": 1, "policy": "$STACK/c35/B/policy.pt", "noise": 0.5}' > $C/run.log 2>&1
echo "$(date '+%F %T') C40: exit $?, $(grep ': n 100' $C/run.log)" >> $LOG
