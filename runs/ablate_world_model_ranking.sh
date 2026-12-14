#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# C43 stage 0 + planner-combination arms (user 2026-12-07: "yes kill it and start on gpu 2"). Pre-run plan: docs/decisions.md (c43).
# Evaluation only, no training. Screen = scenes 1-100 x seeds 0, 2 (200 episodes per arm), paired vs B + noise 0.5 (40k):
#   seed 0 control = the C40 run (B 40k + noise 0.5, reproduced the C36 N05 row exactly); seed 2 control run here.
#   stage 0: B checkpoints 10k / 20k / 30k + noise 0.5 (rule: the shortest within 0.10 of 40k sets the stage-1 training length)
#   combination: B + our lookahead planner (16 candidates, w 0.5) + noise 0.5; the same with 4 candidates;
#                search only when stuck (= the C41 search arm; its seed-0 run is re-used, seed 2 run here)
# One lockstep process at a time on GPU 2 (EGL 1). Own ledger $STACK/c43/gpu_minutes (C43 cap 360 min).
set -u
C=$STACK/c43; D=$STACK/runs/official/ls; B=$STACK/c35/B
R=$ROOT; PY=$PYTHON; LOG=$STACK/runs/official/nights.log
mkdir -p $C; cd $R
export CIS6280_KIT=$R/cis6280-final-project MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=2 MUJOCO_EGL_DEVICE_ID=1
say () { echo "$(date '+%F %T') $*" >> $LOG; }
used_min () { [ -f $C/gpu_minutes ] && awk '{s+=$1} END {print int(s)}' $C/gpu_minutes || echo 0; }
charge () { echo "$(( ($(date +%s) - $1 + 59) / 60 )) $2" >> $C/gpu_minutes; }
COMMON=(--policy data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt --world_model data/checkpoints/jepa/smwm-c3/model.pt
        --goals data/dataset/goals/scripted-val300-every80/goals.npz --head $STACK/heads/tg.pt --start_seed 100000
        --candidates 16 --generate 16 --n_steps 10 --tau 0.25 --target_count 4 --resolution 128 --threads 4 --chunk 100 --record 0
        --scenes 100 --horizon 1795)
N='"candidates": 1, "generate": 16, "execute": 1, "noise": 0.5'
P='"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "score": "lookahead", "head": "tg", "w": 0.5, "noise": 0.5'
CTRL="{\"name\": \"c43_B40k\", $N, \"policy\": \"$B/policy.pt\"}"
K10="{\"name\": \"c43_B10k\", $N, \"policy\": \"$B/step-010000.pt\"}"
K20="{\"name\": \"c43_B20k\", $N, \"policy\": \"$B/step-020000.pt\"}"
K30="{\"name\": \"c43_B30k\", $N, \"policy\": \"$B/step-030000.pt\"}"
PL16="{\"name\": \"c43_Bplan16\", $P, \"policy\": \"$B/policy.pt\"}"
PL4="{\"name\": \"c43_Bplan4\", ${P/\"candidates\": 16/\"candidates\": 4}, \"policy\": \"$B/policy.pt\"}"
SE="{\"name\": \"c41_search\", \"candidates\": 1, \"generate\": 16, \"execute\": 1, \"policy\": \"$B/policy.pt\", \"noise\": 0.5, \"stuck\": 32, \"kick\": 1.0, \"stuck_candidates\": 16, \"score\": \"lookahead\", \"head\": \"tg\", \"w\": 0.5}"
run () {  # $1 seed, $2 tag, rest rules
  local sd=$1 tag=$2; shift 2; local t0; t0=$(date +%s); say "C43a seed $sd: $# arms ($tag), GPU 2"
  timeout 7200 $PY replan/lockstep.py "${COMMON[@]}" --sample_seed $sd --max_minutes 110 --out $D/c43a_s$sd.json \
    --rules "$@" > $D/c43a_s$sd.log 2>&1
  local rc=$?; charge $t0 "c43a seed $sd"; say "C43a seed $sd: exit $rc, rules finished $(grep -c ': n 100' $D/c43a_s$sd.log), GPU used $(used_min) min"
}
run 0 "B10k B20k B30k plan16 plan4" "$K10" "$K20" "$K30" "$PL16" "$PL4"
run 2 "control B40k B10k B20k B30k plan16 plan4 search" "$CTRL" "$K10" "$K20" "$K30" "$PL16" "$PL4" "$SE"
say "C43a: done"
