#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# C35 (Training track): goal-conditioned policy. ONE process at a time on ONE card ($GPU, default 3; user 2026-12-06: "use gpu1").
#   bash runs/c35.sh pilot    500-step pilot: finite loss, val loss vs released, steps/s (sets the training cap)
#   bash runs/c35.sh train    fine-tune arm F (goal offset 16) then arm B (band 1-24), successful demos only
#   bash runs/c35.sh screen   2x2 on scenes 1-100 x seed 0: {F, B} x {no search, our lookahead ranker (16 candidates)}
#   bash runs/c35.sh confirm  scenes 101-300 x seeds 0, 2, 3: gcB_rank (pre-registered), gcB_nosearch, gcF_nosearch (reference)
# Caps: per training run --max_minutes $TRAIN_MIN (default 105 = 1.5 x 70 min; set from the pilot); total GPU time
# for C35 6 h, kept in $C/gpu_minutes (each stage gets only what is left).
set -u
STAGE=$1
C=$STACK/c35; D=$STACK/runs/official/ls
R=$ROOT; PY=$PYTHON; LOG=$STACK/runs/official/nights.log
DATA=$STACK/dataset/derived; INIT=data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt
TRAIN_MIN=${TRAIN_MIN:-105}; CAP_MIN=360
mkdir -p $C; cd $R
GPU=${GPU:-3}; declare -A EGL=([3]=0 [2]=1 [0]=2 [1]=3)       # nvidia-smi index -> EGL device (PCI order, C3)
export CIS6280_KIT=$R/cis6280-final-project MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=${EGL[$GPU]}
say () { echo "$(date '+%F %T') $*" >> $LOG; }
used_min () { [ -f $C/gpu_minutes ] && awk '{s+=$1} END {print int(s)}' $C/gpu_minutes || echo 0; }
left_min () { echo $(( CAP_MIN - $(used_min) )); }
charge () { echo "$(( ($(date +%s) - $1 + 59) / 60 )) $2" >> $C/gpu_minutes; }
gpu_free () { local u id; u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU)
              id=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
              if [ "$u" -ge 1000 ] || nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$id"; then
                say "C35 $STAGE: GPU $GPU busy ($u MiB), not started"; exit 1; fi; }
train () {   # $1 arm name, $2 offsets, $3 steps, $4 max minutes
  local t0; t0=$(date +%s)
  local m=$(( $4 < $(left_min) ? $4 : $(left_min) ))
  [ $m -gt 5 ] || { say "C35 train $1: skipped, GPU cap reached ($(used_min) of $CAP_MIN min)"; return 1; }
  $PY replan/train_gc.py --cache $DATA/jepa-cache-4cube-20k --latents $DATA/latents-smwm-c3 --init $INIT --out $C/$1 \
    --offsets $2 --max_sigma 0.04 --min_placed 4 --batch 1024 --lr 3e-4 --weight_decay 1e-2 --steps $3 --warmup 2000 \
    --ema 0.999 --eval_every $(( $3 < 5000 ? $3 : 5000 )) --save_every 10000 --check_step $(( $3 < 5000 ? $3 : 5000 )) \
    --max_minutes $m --seed 0 > $C/$1.log 2>&1
  local rc=$?; charge $t0 "train $1"
  say "C35 train $1 ($2, $3 steps): exit $rc, $(grep -o '"steps_per_s": [0-9.]*' $C/$1/train-log.jsonl | tail -1), GPU used $(used_min) of $CAP_MIN min"
  return $rc
}
gpu_free
case $STAGE in
  pilot) train pilot band:1:24 500 15 ;;
  train) train F fixed:16 40000 $TRAIN_MIN && train B band:1:24 40000 $TRAIN_MIN ;;
  screen)
    B='"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "score": "lookahead", "head": "tg", "w": 0.5'
    N='"candidates": 1, "generate": 16, "execute": 1'
    RULES=("{\"name\": \"gcF_nosearch\", $N, \"policy\": \"$C/F/policy.pt\"}"
           "{\"name\": \"gcB_nosearch\", $N, \"policy\": \"$C/B/policy.pt\"}"
           "{\"name\": \"gcF_rank\", $B, \"policy\": \"$C/F/policy.pt\"}"
           "{\"name\": \"gcB_rank\", $B, \"policy\": \"$C/B/policy.pt\"}")
    COMMON=(--policy $INIT --world_model data/checkpoints/jepa/smwm-c3/model.pt
            --goals data/dataset/goals/scripted-val300-every80/goals.npz --head $STACK/heads/tg.pt
            --start_seed 100000 --candidates 16 --generate 16 --n_steps 10 --tau 0.25 --target_count 4 --resolution 128
            --threads 4 --chunk 100 --record 0 --scenes 100 --sample_seed 0)
    t0=$(date +%s); say "C35 screen: smoke on GPU $GPU (one process)"
    timeout 900 $PY replan/lockstep.py "${COMMON[@]}" --horizon 25 --max_minutes 14 --out $D/c35_smoke.json --rules "${RULES[@]}" > $D/c35_smoke.log 2>&1
    n=$(grep -c ": n 100" $D/c35_smoke.log); say "C35 smoke: rules finished $n of 4"
    [ "$n" -ge 4 ] || { charge $t0 "screen smoke"; exit 1; }
    m=$(( $(left_min) - 15 )); [ $m -gt 30 ] || { charge $t0 "screen smoke"; say "C35 screen: GPU cap reached"; exit 1; }
    timeout $(( m * 60 + 300 )) $PY replan/lockstep.py "${COMMON[@]}" --horizon 1795 --max_minutes $m --out $D/c35_screen.json --rules "${RULES[@]}" > $D/c35_screen.log 2>&1
    rc=$?; charge $t0 "screen"
    say "C35 screen: exit $rc, rules finished $(grep -c ': n 100' $D/c35_screen.log), GPU used $(used_min) of $CAP_MIN min" ;;
  confirm)
    B='"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "score": "lookahead", "head": "tg", "w": 0.5'
    N='"candidates": 1, "generate": 16, "execute": 1'
    RULES=("{\"name\": \"gcB_rank\", $B, \"policy\": \"$C/B/policy.pt\"}"
           "{\"name\": \"gcB_nosearch\", $N, \"policy\": \"$C/B/policy.pt\"}"
           "{\"name\": \"gcF_nosearch\", $N, \"policy\": \"$C/F/policy.pt\"}")
    SL=$($PY -c "import sys; sys.path.insert(0,'replan'); import lockstep as L; print(','.join(map(str, L.scene_list(100000, 300)[100:])))")
    COMMON=(--policy $INIT --world_model data/checkpoints/jepa/smwm-c3/model.pt
            --goals data/dataset/goals/scripted-val300-every80/goals.npz --head $STACK/heads/tg.pt
            --start_seed 100000 --candidates 16 --generate 16 --n_steps 10 --tau 0.25 --target_count 4 --resolution 128
            --threads 4 --chunk 100 --record 0 --scene_list $SL --scenes 200)
    for sd in 0 2 3; do
      [ "$(grep -c ': n 200' $D/c35_confirm_s$sd.log 2>/dev/null)" -ge 3 ] && continue
      m=$(( $(left_min) - 5 )); [ $m -gt 20 ] || { say "C35 confirm seed $sd: GPU cap reached"; exit 1; }
      t0=$(date +%s); say "C35 confirm seed $sd: start on GPU $GPU (one process)"
      timeout $(( m * 60 + 300 )) $PY replan/lockstep.py "${COMMON[@]}" --horizon 1795 --sample_seed $sd --max_minutes $m \
        --out $D/c35_confirm_s$sd.json --rules "${RULES[@]}" > $D/c35_confirm_s$sd.log 2>&1
      rc=$?; charge $t0 "confirm s$sd"
      say "C35 confirm seed $sd: exit $rc, rules finished $(grep -c ': n 200' $D/c35_confirm_s$sd.log), GPU used $(used_min) of $CAP_MIN min"
    done ;;
  *) echo "usage: c35.sh pilot|train|screen|confirm"; exit 2 ;;
esac
