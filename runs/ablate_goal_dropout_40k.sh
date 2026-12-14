#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# C45 (user 2026-12-11: "yes you can, but we should wrap it up"): full-length guidance test, then the Planning score-vs-compute curve.
# Pre-run plan: docs/decisions.md (c43), final stage. GPU 3 (EGL 0), one process at a time. Cap 300 min.
set -u
C=$STACK/c45; D=$STACK/runs/official/ls; B=$STACK/c35/B/policy.pt
R=$ROOT; PY=$PYTHON; LOG=$STACK/runs/official/nights.log
DATA=$STACK/dataset/derived; INIT=data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt; CAP_MIN=300
mkdir -p $C; cd $R; GPU=3
export CIS6280_KIT=$R/cis6280-final-project MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=0
source runs/manifest.sh; gpu_watch $GPU $C/gpu_watch.csv $$ &
say () { echo "$(date '+%F %T') $*" >> $LOG; }
used_min () { [ -f $C/gpu_minutes ] && awk '{s+=$1} END {print int(s)}' $C/gpu_minutes || echo 0; }
left_min () { echo $(( CAP_MIN - $(used_min) )); }
charge () { echo "$(( ($(date +%s) - $1 + 59) / 60 )) $2" >> $C/gpu_minutes; }
gpu_free () { local u; u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU)
              [ "$u" -lt 1000 ] || { say "C45: GPU $GPU busy ($u MiB), stopped"; exit 1; }; }
COMMON=(--policy $INIT --world_model data/checkpoints/jepa/smwm-c3/model.pt
        --goals data/dataset/goals/scripted-val300-every80/goals.npz --head $STACK/heads/tg.pt --start_seed 100000
        --candidates 16 --generate 16 --n_steps 10 --tau 0.25 --target_count 4 --resolution 128 --threads 4 --chunk 100 --record 0
        --horizon 1795)
N='"candidates": 1, "generate": 16, "execute": 1, "noise": 0.5'
GUID="{\"name\": \"c45_guid\", $N, \"guidance\": 2.0, \"policy\": \"$C/drop40k/policy.pt\"}"
ENTRY="{\"name\": \"c36_N05\", $N, \"policy\": \"$B\"}"
SL=$($PY -c "import sys; sys.path.insert(0,'replan'); import lockstep as L; print(','.join(map(str, L.scene_list(100000, 300)[100:])))")
ls_run () {  # $1 tag, $2 seed, $3 scene count (100 = scenes 1-100, 200 = scenes 101-300), rest rules
  local tag=$1 sd=$2 n=$3; shift 3; gpu_free; local t0 m rc; t0=$(date +%s); m=$(left_min)
  [ $m -gt 10 ] || { say "C45 $tag: GPU cap reached"; return 1; }
  local S=(--scenes $n); [ $n = 200 ] && S=(--scenes 200 --scene_list $SL)
  local CMD=($PY replan/lockstep.py "${COMMON[@]}" "${S[@]}" --sample_seed $sd --max_minutes $m --out $D/c45_$tag.json --rules "$@")
  manifest $C/manifest_$tag.json "c45 $tag" "${CMD[@]}"
  timeout $(( m * 60 + 300 )) "${CMD[@]}" > $D/c45_$tag.log 2>&1
  rc=$?; charge $t0 "$tag"; say "C45 $tag: exit $rc, rules finished $(grep -c ": n $n" $D/c45_$tag.log) of $#, GPU used $(used_min) of $CAP_MIN min"
  [ "$(grep -c ": n $n" $D/c45_$tag.log)" -eq $# ]; }
guidance () {
  local t0 rc v; gpu_free; t0=$(date +%s)
  local CMD=($PY replan/train_gc.py --cache $DATA/jepa-cache-4cube-20k --latents $DATA/latents-smwm-c3 --init $INIT --out $C/drop40k \
    --offsets band:1:24 --max_sigma 0.04 --min_placed 4 --batch 1024 --lr 3e-4 --weight_decay 1e-2 --steps 40000 --warmup 2000 \
    --ema 0.999 --eval_every 5000 --save_every 10000 --check_step 5000 --max_minutes 85 --seed 0 --goal_dropout 0.1)
  manifest $C/manifest_drop40k.json "c45 train drop40k" "${CMD[@]}"
  timeout 5400 "${CMD[@]}" > $C/drop40k.log 2>&1
  rc=$?; charge $t0 "train drop40k"; say "C45 train drop40k: exit $rc, last $(tail -1 $C/drop40k/train-log.jsonl | grep -o '"step": [0-9]*'), GPU used $(used_min) min"
  [ $rc -eq 0 ] && grep -q '"step": 40000' $C/drop40k/train-log.jsonl || return 1
  ls_run screen_s0 0 100 "$GUID" && ls_run screen_s2 2 100 "$GUID" || return 1
  v=$($PY analysis/compare_cfg_dropout.py screen 2>&1); say "C45 $v"; [ "$(tail -1 <<< "$v")" = GO ] || return 0
  for sd in 0 2 3; do ls_run confirm_s$sd $sd 200 "$GUID" || return 1; done
  for sd in 4 5; do ls_run confirm_s$sd $sd 200 "$GUID" "$ENTRY" || return 1; done
  v=$($PY analysis/compare_cfg_dropout.py confirm 2>&1); say "C45 $v"; }
say "C45: start (GPU $GPU)"
guidance || say "C45 guidance: did not finish"
CURVE=(); for n in 1 4 8 32; do
  CURVE+=("{\"name\": \"plan_n$n\", \"candidates\": $n, \"generate\": 16, \"execute\": 1, \"tau\": 0.25, \"score\": \"lookahead\", \"head\": \"tg\", \"w\": 0.5, \"noise\": 0.5}"); done
ls_run curve_s0 0 200 "${CURVE[@]}"
say "C45: done"
