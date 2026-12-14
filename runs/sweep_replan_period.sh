#!/usr/bin/env bash
# Gate: does replanning every block beat replanning every 2/4/8 blocks? (100 scenes, ~40 min on one GPU)
source "$(dirname "$0")/common.sh"; mkdir -p "$OUT/gate"
"$PY" "$ROOT/replan/lockstep.py" "${COMMON[@]}" --out "$OUT/gate/gate100.json" --scenes 100 --chunk 100 --record 1 \
  --max_minutes 60 --rules '{"name":"e1","execute":1}' '{"name":"e2","execute":2}' '{"name":"e4","execute":4}' \
  '{"name":"e8","execute":8}'
"$PY" "$ROOT/analysis/analyze_replan_period.py" "$OUT/gate/gate100.json"
