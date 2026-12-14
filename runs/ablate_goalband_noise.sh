#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# C36: free levers on the band policy (audit outputs/report_audit_course_c36.md). ONE process at a time on ONE card
# ($GPU; user 2026-12-06: "go on gpu3"). Screen (5 rows, scenes 1-100 x seed 0) -> pre-registered selection
# (analysis/select_noise_rule.py) -> confirmation of the selected rule on scenes 101-300 x seeds 0, 2, 3. Cap 2 GPU-h.
set -u
C=$STACK/c36; D=$STACK/runs/official/ls; POL=$STACK/c35/B/policy.pt
R=$ROOT; PY=$PYTHON; LOG=$STACK/runs/official/nights.log
CAP_MIN=120; mkdir -p $C; cd $R
GPU=${GPU:-3}; declare -A EGL=([3]=0 [2]=1 [0]=2 [1]=3)
export CIS6280_KIT=$R/cis6280-final-project MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=${EGL[$GPU]}
say () { echo "$(date '+%F %T') $*" >> $LOG; }
used_min () { [ -f $C/gpu_minutes ] && awk '{s+=$1} END {print int(s)}' $C/gpu_minutes || echo 0; }
left_min () { echo $(( CAP_MIN - $(used_min) )); }
charge () { echo "$(( ($(date +%s) - $1 + 59) / 60 )) $2" >> $C/gpu_minutes; }
u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU); id=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
if [ "$u" -ge 1000 ] || nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$id"; then
  say "C36: GPU $GPU busy ($u MiB), not started"; exit 1; fi
N="\"candidates\": 1, \"generate\": 16, \"execute\": 1, \"policy\": \"$POL\""
RULES=("{\"name\": \"P16\", $N, \"patience\": 16}" "{\"name\": \"P32\", $N, \"patience\": 32}"
       "{\"name\": \"N05\", $N, \"noise\": 0.5}" "{\"name\": \"N0\", $N, \"noise\": 0.0}"
       "{\"name\": \"E4\", \"candidates\": 1, \"generate\": 16, \"execute\": 4, \"policy\": \"$POL\"}")
COMMON=(--policy data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt --world_model data/checkpoints/jepa/smwm-c3/model.pt
        --goals data/dataset/goals/scripted-val300-every80/goals.npz --head $STACK/heads/tg.pt
        --start_seed 100000 --candidates 16 --generate 16 --n_steps 10 --tau 0.25 --target_count 4 --resolution 128
        --threads 4 --chunk 100 --record 0)
t0=$(date +%s); say "C36 screen: smoke on GPU $GPU (one process)"
timeout 900 $PY replan/lockstep.py "${COMMON[@]}" --scenes 100 --sample_seed 0 --horizon 25 --max_minutes 14 --out $D/c36_smoke.json --rules "${RULES[@]}" > $D/c36_smoke.log 2>&1
n=$(grep -c ": n 100" $D/c36_smoke.log); say "C36 smoke: rules finished $n of 5"
[ "$n" -ge 5 ] || { charge $t0 "smoke"; exit 1; }
m=$(( $(left_min) - 5 ))
timeout $(( m * 60 + 300 )) $PY replan/lockstep.py "${COMMON[@]}" --scenes 100 --sample_seed 0 --horizon 1795 --max_minutes $m \
  --out $D/c36_screen.json --rules "${RULES[@]}" > $D/c36_screen.log 2>&1
rc=$?; charge $t0 "screen"
say "C36 screen: exit $rc, rules finished $(grep -c ': n 100' $D/c36_screen.log), GPU used $(used_min) of $CAP_MIN min"
[ "$(grep -c ': n 100' $D/c36_screen.log)" -ge 5 ] || exit 1
SEL=$($PY analysis/select_noise_rule.py $D $POL 2> $D/c36_select.txt | tail -1)
[ -n "$SEL" ] || { say "C36: no lever reached +0.15; no confirmation"; exit 0; }
say "C36 selected: $SEL"
SL=$($PY -c "import sys; sys.path.insert(0,'replan'); import lockstep as L; print(','.join(map(str, L.scene_list(100000, 300)[100:])))")
for sd in 0 2 3; do
  m=$(( $(left_min) - 3 )); [ $m -gt 10 ] || { say "C36 confirm seed $sd: GPU cap reached"; exit 1; }
  t0=$(date +%s)
  timeout $(( m * 60 + 300 )) $PY replan/lockstep.py "${COMMON[@]}" --scene_list $SL --scenes 200 --sample_seed $sd --horizon 1795 \
    --max_minutes $m --out $D/c36_confirm_s$sd.json --rules "$SEL" > $D/c36_confirm_s$sd.log 2>&1
  rc=$?; charge $t0 "confirm s$sd"
  say "C36 confirm seed $sd: exit $rc, rules finished $(grep -c ': n 200' $D/c36_confirm_s$sd.log), GPU used $(used_min) of $CAP_MIN min"
done
say "C36: done"
