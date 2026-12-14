#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# C37: goal distances measured in closed loop -> training distribution (audit outputs/report_audit_course_c37.md).
# ONE process at a time on ONE card ($GPU, default 3). Waits for C36 to finish. Steps:
#   1. dump run: band policy B, no search, scenes 1-100 x seed 0, per-tick latents saved
#   2. analysis/measure_goal_distances.py: steps-to-go head distance to the active subgoal at every tick -> hist.npy (k = 1..64)
#   3. train arm M (offsets hist:hist.npy), otherwise identical to C35 arms
#   4. screen M (no search, scenes 1-100 x seed 0) vs B (C35 screen row gcB_nosearch)
#   5. pre-registered: M - B >= +0.15 -> confirmation on scenes 101-300 x seeds 0, 2, 3 vs C35 confirmation B row
# Cap 135 GPU-min (own ledger).
set -u
C=$STACK/c37; D=$STACK/runs/official/ls; B=$STACK/c35/B/policy.pt
R=$ROOT; PY=$PYTHON; LOG=$STACK/runs/official/nights.log
DATA=$STACK/dataset/derived; INIT=data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt
WM=data/checkpoints/jepa/smwm-c3/model.pt; GOALS=data/dataset/goals/scripted-val300-every80/goals.npz
HEAD=$STACK/heads/tg.pt; CAP_MIN=135
mkdir -p $C; cd $R
GPU=${GPU:-3}; declare -A EGL=([3]=0 [2]=1 [0]=2 [1]=3)
export CIS6280_KIT=$R/cis6280-final-project MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=${EGL[$GPU]}
say () { echo "$(date '+%F %T') $*" >> $LOG; }
used_min () { [ -f $C/gpu_minutes ] && awk '{s+=$1} END {print int(s)}' $C/gpu_minutes || echo 0; }
left_min () { echo $(( CAP_MIN - $(used_min) )); }
charge () { echo "$(( ($(date +%s) - $1 + 59) / 60 )) $2" >> $C/gpu_minutes; }
say "C37: waiting for C38 to finish"
until grep -qE "C38: done|C38: A below|C38 .*exit [1-9]|C38: GPU [0-9] busy|C38 .*GPU cap" $LOG; do sleep 60; done
sleep 30
u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU); id=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
if [ "$u" -ge 1000 ] || nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$id"; then
  say "C37: GPU $GPU busy ($u MiB), not started"; exit 1; fi
N="\"candidates\": 1, \"generate\": 16, \"execute\": 1"
COMMON=(--policy $INIT --world_model $WM --goals $GOALS --head $HEAD --start_seed 100000 --candidates 16 --generate 16
        --n_steps 10 --tau 0.25 --target_count 4 --resolution 128 --threads 4 --chunk 100 --record 0)
# 1. dump run
t0=$(date +%s); say "C37 dump run: B no search, scenes 1-100 x seed 0, GPU $GPU (one process)"
timeout 1800 $PY replan/lockstep.py "${COMMON[@]}" --scenes 100 --sample_seed 0 --horizon 1795 --max_minutes 25 \
  --dump $C/dump.npz --out $C/dump.json --rules "{\"name\": \"gcB_nosearch\", $N, \"policy\": \"$B\"}" > $C/dump.log 2>&1
rc=$?; charge $t0 "dump"; say "C37 dump run: exit $rc, $(grep ': n 100' $C/dump.log)"
[ "$(grep -c ': n 100' $C/dump.log)" -ge 1 ] || exit 1
# 2. histogram
t0=$(date +%s)
$PY analysis/measure_goal_distances.py --dump $C/dump.npz --run $C/dump.json --goals $GOALS --world_model $WM --head $HEAD \
  --rule gcB_nosearch --K 64 --out $C/hist.npy > $C/hist.json 2> $C/hist.err
rc=$?; charge $t0 "hist"; say "C37 histogram: exit $rc, $(cat $C/hist.json)"
[ $rc -eq 0 ] || exit 1
# 3. train M
t0=$(date +%s); m=$(( 63 < $(left_min) - 30 ? 63 : $(left_min) - 30 ))
[ $m -gt 30 ] || { say "C37 train M: GPU cap reached"; exit 1; }
$PY replan/train_gc.py --cache $DATA/jepa-cache-4cube-20k --latents $DATA/latents-smwm-c3 --init $INIT --out $C/M \
  --offsets hist:$C/hist.npy --max_sigma 0.04 --min_placed 4 --batch 1024 --lr 3e-4 --weight_decay 1e-2 --steps 40000 \
  --warmup 2000 --ema 0.999 --eval_every 5000 --save_every 10000 --check_step 5000 --max_minutes $m --seed 0 > $C/M.log 2>&1
rc=$?; charge $t0 "train M"; say "C37 train M: exit $rc, GPU used $(used_min) of $CAP_MIN min"
[ $rc -eq 0 ] || exit 1
# 4. screen
t0=$(date +%s); m=$(( $(left_min) - 3 ))
timeout $(( m * 60 + 300 )) $PY replan/lockstep.py "${COMMON[@]}" --scenes 100 --sample_seed 0 --horizon 1795 --max_minutes $m \
  --out $D/c37_screen.json --rules "{\"name\": \"gcM_nosearch\", $N, \"policy\": \"$C/M/policy.pt\"}" > $D/c37_screen.log 2>&1
rc=$?; charge $t0 "screen"; say "C37 screen: exit $rc, $(grep ': n 100' $D/c37_screen.log), GPU used $(used_min) of $CAP_MIN min"
[ "$(grep -c ': n 100' $D/c37_screen.log)" -ge 1 ] || exit 1
# 5. pre-registered selection and confirmation
G=$($PY - <<EOF
import json, numpy as np
b = {e["scene"]: e["max_placed"] for e in json.load(open("$D/c35_screen.json"))["episodes"] if e["rule"] == "gcB_nosearch"}
m = {e["scene"]: e["max_placed"] for e in json.load(open("$D/c37_screen.json"))["episodes"]}
x = np.array([m[s] - b[s] for s in sorted(set(b) & set(m))], float)
bs = x[np.random.default_rng(0).integers(0, len(x), (10000, len(x)))].mean(1)
print(f"{x.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] n {len(x)}")
EOF
)
say "C37 screen M - B: $G"
awk -v g="${G%% *}" 'BEGIN {exit !(g >= 0.15)}' || { say "C37: M below +0.15 on the screen; no confirmation"; exit 0; }
SL=$($PY -c "import sys; sys.path.insert(0,'replan'); import lockstep as L; print(','.join(map(str, L.scene_list(100000, 300)[100:])))")
for sd in 0 2 3; do
  m=$(( $(left_min) - 3 )); [ $m -gt 10 ] || { say "C37 confirm seed $sd: GPU cap reached"; exit 1; }
  t0=$(date +%s)
  timeout $(( m * 60 + 300 )) $PY replan/lockstep.py "${COMMON[@]}" --scene_list $SL --scenes 200 --sample_seed $sd --horizon 1795 \
    --max_minutes $m --out $D/c37_confirm_s$sd.json --rules "{\"name\": \"gcM_nosearch\", $N, \"policy\": \"$C/M/policy.pt\"}" > $D/c37_confirm_s$sd.log 2>&1
  rc=$?; charge $t0 "confirm s$sd"
  say "C37 confirm seed $sd: exit $rc, $(grep ': n 200' $D/c37_confirm_s$sd.log), GPU used $(used_min) of $CAP_MIN min"
done
say "C37: done"
