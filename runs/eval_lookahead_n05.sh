#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# Official-evaluator run of the new Planning-track config (user 2026-12-07: "can we run it in gpu 2 as one proc?").
# Config = the C21 submission (lookahead steps-to-go score, w 0.5, 16 candidates) + noise 0.5 (C39 PASS in lockstep).
# Frozen released policy and world model. Kit evaluate.py via replan.official_eval --single-process (thread pool, ONE GPU
# process), official protocol: 300 val scenes x seeds 0, 2, 3. Smoke 1 scene first. GPU 2. Cap 11 h (timeout).
set -u
D=$STACK/runs/official; R=$ROOT; PY=$PYTHON; LOG=$D/nights.log
cd $R; export GPU=2; source runs/manifest.sh; gpu_watch $GPU $D/plan_n05_gpu_watch.csv $$ &
export CIS6280_KIT=$R/cis6280-final-project
say () { echo "$(date '+%F %T') $*" >> $LOG; }
u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU); id=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
if [ "$u" -ge 1000 ] || nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$id"; then
  say "official plan: GPU $GPU busy ($u MiB), not started"; exit 1; fi
CFG='{"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "score": "lookahead", "head": "tg", "w": 0.5, "noise": 0.5}'
ARGS=(data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt --world-model data/checkpoints/jepa/smwm-c3/model.pt --kind goal
      --goals data/dataset/goals/scripted-val300-every80/goals.npz --split val --start-seed 100000 --target-count 4
      --horizon 1795 --resolution 128 --videos 0 --gpus $GPU --workers 8)
t0=$(date +%s)
timeout 1800 $PY -m replan.official_eval --single-process "${ARGS[@]}" --scenes 1 --sample-seeds 0 --configs "$CFG" \
  --out-dir $D/plan_n05_smoke > $D/plan_n05_smoke.log 2>&1
rc=$?; n=$(grep -c mean_max_placed $D/plan_n05_smoke.log); say "official plan smoke: exit $rc, reports $n, $(( ($(date +%s) - t0 + 59) / 60 )) min"
[ "$n" -ge 1 ] || { say "official plan: smoke FAILED"; exit 1; }
t0=$(date +%s); say "official plan: full run (300 scenes x seeds 0, 2, 3) on GPU $GPU, one process"
CMD=($PY -m replan.official_eval --single-process "${ARGS[@]}" --scenes 300 --sample-seeds 0 2 3 --configs "$CFG" --out-dir $D/plan_n05)
manifest $D/plan_n05_manifest.json "official planning run" "${CMD[@]}"
timeout 39600 "${CMD[@]}" > $D/plan_n05.log 2>&1
rc=$?; say "official plan: exit $rc, $(( ($(date +%s) - t0 + 59) / 60 )) min, reports $(grep -c mean_max_placed $D/plan_n05.log); $(grep -o '"mean_max_placed": [0-9.]*' $D/plan_n05.log | tail -1)"
