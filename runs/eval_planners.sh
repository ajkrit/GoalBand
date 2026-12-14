#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# C20: wait for a completely free card among GPUs 3, 2, 0 (no compute process, < 1000 MiB), then run all 6 configs
# through the official evaluator with 32 worker processes on that one card. All arguments explicit. Cap 12 h.
D=$STACK/runs/official
PY=$PYTHON
cd $ROOT
free_gpu () {
  for g in 3 2 0; do
    uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)
    if ! nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$uuid" && [ "$used" -lt 1000 ]; then
      echo $g; return; fi
  done
}
echo "$(date '+%F %T') waiting for a free card (3, 2, 0)" >> $D/all_driver.log
while true; do G=$(free_gpu); [ -n "$G" ] && break; sleep 120; done
echo "$(date '+%F %T') GPU $G free; launching 6 configs x 300 scenes x 3 seeds, 32 workers" >> $D/all_driver.log
C='"candidates":16,"generate":16,"execute":1,"tau":0.25'
timeout 43200 $PY -m replan.official_eval data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model data/checkpoints/jepa/smwm-c3/model.pt --kind goal \
  --goals data/dataset/goals/scripted-val300-every80/goals.npz --split val --start-seed 100000 --scenes 300 \
  --target-count 4 --horizon 1795 --resolution 128 --videos 0 --sample-seeds 0 2 3 \
  --configs "{$C}" "{$C,\"score\":\"head\",\"head\":\"tg\"}" \
            "{$C,\"score\":\"split\",\"head\":\"tg\",\"delta\":0.05}" "{$C,\"score\":\"split\",\"head\":\"tg\",\"delta\":0.1}" \
            "{$C,\"score\":\"lookahead\",\"head\":\"tg\",\"w\":0.5}" "{$C,\"score\":\"lookahead\",\"head\":\"tg\",\"w\":1.0}" \
  --gpus $G --workers 32 --out-dir $D/all > $D/all.log 2>&1
echo "$(date '+%F %T') run exit $?" >> $D/all_driver.log
