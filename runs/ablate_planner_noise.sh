#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# C39: planning track, noise 0.5 alone on the current planner (lookahead w 0.5, 16 candidates, released policy) vs the
# C32 base arm (ls/final_s*.json rule "base"), scenes 101-300 x seeds 0, 2, 3, 600 pairs (user 2026-12-06: "yes, half
# randomness alone, queue it"). Audit outputs/report_audit_course_c39.md. Pre-registered: adopt iff the paired bootstrap
# 95% CI lower bound of peak boxes > 0. ONE process on ONE card ($GPU, default 3), queued after the official GC run.
# Cap 120 GPU-min (own ledger).
set -u
C=$STACK/c39; D=$STACK/runs/official/ls
R=$ROOT; PY=$PYTHON; LOG=$STACK/runs/official/nights.log
INIT=data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt; WM=data/checkpoints/jepa/smwm-c3/model.pt
GOALS=data/dataset/goals/scripted-val300-every80/goals.npz; HEAD=$STACK/heads/tg.pt; CAP_MIN=120
mkdir -p $C; cd $R
GPU=${GPU:-3}; declare -A EGL=([3]=0 [2]=1 [0]=2 [1]=3)
export CIS6280_KIT=$R/cis6280-final-project MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=${EGL[$GPU]}
say () { echo "$(date '+%F %T') $*" >> $LOG; }
used_min () { [ -f $C/gpu_minutes ] && awk '{s+=$1} END {print int(s)}' $C/gpu_minutes || echo 0; }
left_min () { echo $(( CAP_MIN - $(used_min) )); }
charge () { echo "$(( ($(date +%s) - $1 + 59) / 60 )) $2" >> $C/gpu_minutes; }
say "C39: waiting for the official GC run to finish"
until grep -qE "official GC entry: exit|official GC entry: smoke FAILED|official GC entry: GPU [0-9] busy" $LOG; do sleep 120; done
sleep 30
u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU); id=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
if [ "$u" -ge 1000 ] || nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$id"; then
  say "C39: GPU $GPU busy ($u MiB), not started"; exit 1; fi
COMMON=(--policy $INIT --world_model $WM --goals $GOALS --head $HEAD --start_seed 100000 --candidates 16 --generate 16
        --n_steps 10 --tau 0.25 --target_count 4 --resolution 128 --threads 4 --chunk 100 --record 0)
RULE='{"name": "noise", "candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "score": "lookahead", "head": "tg", "w": 0.5, "noise": 0.5}'
SL=$($PY -c "import sys; sys.path.insert(0,'replan'); import lockstep as L; print(','.join(map(str, L.scene_list(100000, 300)[100:])))")
for sd in 0 2 3; do
  m=$(( $(left_min) - 3 )); [ $m -gt 10 ] || { say "C39 seed $sd: GPU cap reached"; exit 1; }
  t0=$(date +%s); say "C39 seed $sd: noise 0.5 on the planner, GPU $GPU (one process)"
  timeout $(( m * 60 + 300 )) $PY replan/lockstep.py "${COMMON[@]}" --scene_list $SL --scenes 200 --sample_seed $sd --horizon 1795 \
    --max_minutes $m --out $D/c39_s$sd.json --rules "$RULE" > $D/c39_s$sd.log 2>&1
  rc=$?; charge $t0 "seed $sd"
  say "C39 seed $sd: exit $rc, $(grep ': n 200' $D/c39_s$sd.log), GPU used $(used_min) of $CAP_MIN min"
  [ "$(grep -c ': n 200' $D/c39_s$sd.log)" -ge 1 ] || exit 1
done
G=$($PY - <<PYEOF
import json, numpy as np
by = {}
for s in (0, 2, 3):
    for f in ("$D/final_s%d.json" % s, "$D/c39_s%d.json" % s):
        for e in json.load(open(f))["episodes"]:
            by.setdefault(e["rule"], {})[(s, e["scene"])] = e
k = sorted(set(by["noise"]) & set(by["base"]))
out = []
for key in ("max_placed", "placed_final"):
    x = np.array([by["noise"][i][key] - by["base"][i][key] for i in k], float)
    bs = x[np.random.default_rng(0).integers(0, len(x), (10000, len(x)))].mean(1)
    out.append(f"{key} {x.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
print(f"n {len(k)}; " + "; ".join(out))
PYEOF
)
say "C39 noise - base: $G"
say "C39: done"
