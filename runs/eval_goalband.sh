#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# Official-evaluator run of the Training-track entry (user 2026-12-06: order C38 -> C37 -> official run, GPU 3, one process).
# Waits for C37 to finish; picks the entry by the pre-registered confirmations (analysis/pick_best_policy.py); smoke (1 scene);
# then the course's official protocol: 300 val scenes x seeds 0, 2, 3, kit evaluate.py via replan.official_eval in
# --single-process mode (thread pool, ONE GPU process), GCAgent (config "gc": true), no search. Cap 9 h.
set -u
D=$STACK/runs/official; R=$ROOT; PY=$PYTHON; LOG=$D/nights.log
cd $R
GPU=${GPU:-3}
export CIS6280_KIT=$R/cis6280-final-project
say () { echo "$(date '+%F %T') $*" >> $LOG; }
say "official GC entry: waiting for C37 to finish"
until grep -qE "C37: done|C37: M below|C37 .*exit [1-9]|C37: GPU [0-9] busy|C37 .*GPU cap" $LOG; do sleep 60; done
sleep 30
u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU); id=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
if [ "$u" -ge 1000 ] || nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$id"; then
  say "official GC entry: GPU $GPU busy ($u MiB), not started"; exit 1; fi
read CK NOISE < <($PY analysis/pick_best_policy.py $D/ls 2> $D/gc_entry_pick.txt)
say "official GC entry: $(tail -1 $D/gc_entry_pick.txt) ($CK)"
CFG="{\"candidates\": 1, \"generate\": 16, \"execute\": 1, \"tau\": 0.25, \"score\": \"plain\", \"gc\": true, \"noise\": $NOISE}"
ARGS=($CK --world-model data/checkpoints/jepa/smwm-c3/model.pt --kind goal --goals data/dataset/goals/scripted-val300-every80/goals.npz
      --split val --start-seed 100000 --target-count 4 --horizon 1795 --resolution 128 --videos 0 --gpus $GPU --workers 8)
timeout 1800 $PY -m replan.official_eval --single-process "${ARGS[@]}" --scenes 1 --sample-seeds 0 --configs "$CFG" \
  --out-dir $D/gc_entry_smoke > $D/gc_entry_smoke.log 2>&1
rc=$?; n=$(grep -c mean_max_placed $D/gc_entry_smoke.log); say "official GC entry smoke: exit $rc, reports $n"
[ "$n" -ge 1 ] || { say "official GC entry: smoke FAILED"; exit 1; }
say "official GC entry: full run (300 scenes x seeds 0, 2, 3) on GPU $GPU, one process"
timeout 32400 $PY -m replan.official_eval --single-process "${ARGS[@]}" --scenes 300 --sample-seeds 0 2 3 --configs "$CFG" \
  --out-dir $D/gc_entry > $D/gc_entry.log 2>&1
rc=$?; say "official GC entry: exit $rc, reports $(grep -c mean_max_placed $D/gc_entry.log); $(grep -o '"mean_max_placed": [0-9.]*' $D/gc_entry.log | tail -1)"
