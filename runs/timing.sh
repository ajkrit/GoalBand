#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# Compute-ratio timing for the rubric (user 2026-12-07: "run the baseline timing on gpu 2 after this").
# Rubric: a config counts only if its mean agent_s per episode <= 3x the baseline planner's on the same GPU.
# Same GPU (2), same mode (replan.official_eval --single-process, 8 threads, the mode of our official runs), same 48 val
# scenes x seed 0, one config per invocation, run back to back: kit baseline planner, Training entry (B + noise 0.5, 1
# candidate), Planning config (lookahead w 0.5 + noise 0.5, 16 candidates). Starts after C43a. JSONs kept (bonus rule).
set -u
D=$STACK/runs/official; R=$ROOT; PY=$PYTHON; LOG=$D/nights.log
cd $R; export CIS6280_KIT=$R/cis6280-final-project; GPU=2
say () { echo "$(date '+%F %T') $*" >> $LOG; }
while pgrep -f "[r]uns/c43a.sh" > /dev/null || pgrep -f "[r]eplan/lockstep.py" > /dev/null; do sleep 60; done
COMMON=(--world-model data/checkpoints/jepa/smwm-c3/model.pt --kind goal --goals data/dataset/goals/scripted-val300-every80/goals.npz
        --split val --start-seed 100000 --target-count 4 --horizon 1795 --resolution 128 --videos 0 --gpus $GPU --workers 8
        --scenes 48 --sample-seeds 0)
REL=data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt; B=$STACK/c35/B/policy.pt
one () {  # $1 label, $2 checkpoint, $3 config
  local t0; t0=$(date +%s); say "timing $1: start (GPU $GPU, single process, 8 threads, 48 scenes x seed 0)"
  timeout 7200 $PY -m replan.official_eval --single-process $2 "${COMMON[@]}" --configs "$3" --out-dir $D/timing_$1 > $D/timing_$1.log 2>&1
  say "timing $1: exit $?, $(( ($(date +%s) - t0 + 59) / 60 )) min, $(grep -o '"agent_s": [0-9.]*' $D/timing_$1.log | tail -1), $(grep -o '"mean_max_placed": [0-9.]*' $D/timing_$1.log | tail -1)"
}
one kit   $REL '{"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}'
one entry $B   '{"candidates": 1, "generate": 16, "execute": 1, "tau": 0.25, "score": "plain", "gc": true, "noise": 0.5}'
one plan  $REL '{"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "score": "lookahead", "head": "tg", "w": 0.5, "noise": 0.5}'
say "timing: done"
