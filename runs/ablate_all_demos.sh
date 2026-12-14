#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# C38: band policy trained on ALL low-noise demos (min_placed 0) instead of successful ones only (user 2026-12-06:
# "yes go with that order on gpu3"). Hindsight goals: a later frame of a failed demo is still a goal its own actions
# reach, so the success filter (borrowed from goal-free cloning) throws away 62% of the data, including off-script states.
# ONE process at a time on ONE card ($GPU, default 3). Waits for C36 (incl. its confirmation). Train A -> screen vs B
# (C35 screen row) -> pre-registered: A - B >= +0.15 -> confirmation on scenes 101-300 x seeds 0, 2, 3 vs B's C35
# confirmation row. Cap 120 GPU-min (own ledger).
set -u
C=$STACK/c38; D=$STACK/runs/official/ls
R=$ROOT; PY=$PYTHON; LOG=$STACK/runs/official/nights.log
DATA=$STACK/dataset/derived; INIT=data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt
WM=data/checkpoints/jepa/smwm-c3/model.pt; GOALS=data/dataset/goals/scripted-val300-every80/goals.npz
HEAD=$STACK/heads/tg.pt; CAP_MIN=120
mkdir -p $C; cd $R
GPU=${GPU:-3}; declare -A EGL=([3]=0 [2]=1 [0]=2 [1]=3)
export CIS6280_KIT=$R/cis6280-final-project MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=${EGL[$GPU]}
say () { echo "$(date '+%F %T') $*" >> $LOG; }
used_min () { [ -f $C/gpu_minutes ] && awk '{s+=$1} END {print int(s)}' $C/gpu_minutes || echo 0; }
left_min () { echo $(( CAP_MIN - $(used_min) )); }
charge () { echo "$(( ($(date +%s) - $1 + 59) / 60 )) $2" >> $C/gpu_minutes; }
say "C38: waiting for C36 (confirmation) to finish"
until grep -qE "C36: done|C36: no lever|C36 .*GPU cap|C36 screen: exit [1-9]" $LOG; do sleep 30; done
sleep 30
u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU); id=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
if [ "$u" -ge 1000 ] || nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$id"; then
  say "C38: GPU $GPU busy ($u MiB), not started"; exit 1; fi
N="\"candidates\": 1, \"generate\": 16, \"execute\": 1"
COMMON=(--policy $INIT --world_model $WM --goals $GOALS --head $HEAD --start_seed 100000 --candidates 16 --generate 16
        --n_steps 10 --tau 0.25 --target_count 4 --resolution 128 --threads 4 --chunk 100 --record 0)
t0=$(date +%s); say "C38 train A (band:1:24, all low-noise demos) on GPU $GPU (one process)"
$PY replan/train_gc.py --cache $DATA/jepa-cache-4cube-20k --latents $DATA/latents-smwm-c3 --init $INIT --out $C/A \
  --offsets band:1:24 --max_sigma 0.04 --min_placed 0 --batch 1024 --lr 3e-4 --weight_decay 1e-2 --steps 40000 \
  --warmup 2000 --ema 0.999 --eval_every 5000 --save_every 10000 --check_step 5000 --max_minutes 63 --seed 0 > $C/A.log 2>&1
rc=$?; charge $t0 "train A"; say "C38 train A: exit $rc, $(head -1 $C/A.log | grep -o '"train_episodes": [0-9]*'), GPU used $(used_min) of $CAP_MIN min"
[ $rc -eq 0 ] || exit 1
t0=$(date +%s); m=$(( $(left_min) - 3 ))
timeout $(( m * 60 + 300 )) $PY replan/lockstep.py "${COMMON[@]}" --scenes 100 --sample_seed 0 --horizon 1795 --max_minutes $m \
  --out $D/c38_screen.json --rules "{\"name\": \"gcA_nosearch\", $N, \"policy\": \"$C/A/policy.pt\"}" > $D/c38_screen.log 2>&1
rc=$?; charge $t0 "screen"; say "C38 screen: exit $rc, $(grep ': n 100' $D/c38_screen.log), GPU used $(used_min) of $CAP_MIN min"
[ "$(grep -c ': n 100' $D/c38_screen.log)" -ge 1 ] || exit 1
G=$($PY - <<PYEOF
import json, numpy as np
b = {e["scene"]: e["max_placed"] for e in json.load(open("$D/c35_screen.json"))["episodes"] if e["rule"] == "gcB_nosearch"}
m = {e["scene"]: e["max_placed"] for e in json.load(open("$D/c38_screen.json"))["episodes"]}
x = np.array([m[s] - b[s] for s in sorted(set(b) & set(m))], float)
bs = x[np.random.default_rng(0).integers(0, len(x), (10000, len(x)))].mean(1)
print(f"{x.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] n {len(x)}")
PYEOF
)
say "C38 screen A - B: $G"
awk -v g="${G%% *}" 'BEGIN {exit !(g >= 0.15)}' || { say "C38: A below +0.15 on the screen; no confirmation"; exit 0; }
SL=$($PY -c "import sys; sys.path.insert(0,'replan'); import lockstep as L; print(','.join(map(str, L.scene_list(100000, 300)[100:])))")
for sd in 0 2 3; do
  m=$(( $(left_min) - 3 )); [ $m -gt 10 ] || { say "C38 confirm seed $sd: GPU cap reached"; exit 1; }
  t0=$(date +%s)
  timeout $(( m * 60 + 300 )) $PY replan/lockstep.py "${COMMON[@]}" --scene_list $SL --scenes 200 --sample_seed $sd --horizon 1795 \
    --max_minutes $m --out $D/c38_confirm_s$sd.json --rules "{\"name\": \"gcA_nosearch\", $N, \"policy\": \"$C/A/policy.pt\"}" > $D/c38_confirm_s$sd.log 2>&1
  rc=$?; charge $t0 "confirm s$sd"
  say "C38 confirm seed $sd: exit $rc, $(grep ': n 200' $D/c38_confirm_s$sd.log), GPU used $(used_min) of $CAP_MIN min"
done
say "C38: done"
