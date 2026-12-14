#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# C43 stage 1, reduced (user 2026-12-08: "go ahead, do the minimum amount of meaningful experiments"). Pre-run plan: docs/decisions.md (c43).
#   train ctrl10k: B's recipe (band 1-24), 10k steps, warmup 500 (B's 5% share), own cosine schedule; seed 0
#   train drop10k: the same + --goal_dropout 0.1
#   screen: scenes 1-100 x seeds 0, 2 (200 episodes per arm), noise 0.5, 1 candidate; arms ctrl10k, drop10k g1, drop10k g2
# One process at a time on GPU 2 (EGL 1). Ledger $STACK/c43/gpu_minutes (C43 cap 450 min).
set -u
C=$STACK/c43; D=$STACK/runs/official/ls
R=$ROOT; PY=$PYTHON; LOG=$STACK/runs/official/nights.log
DATA=$STACK/dataset/derived; INIT=data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt; CAP_MIN=450
mkdir -p $C; cd $R
GPU=2; export CIS6280_KIT=$R/cis6280-final-project MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=1
say () { echo "$(date '+%F %T') $*" >> $LOG; }
used_min () { [ -f $C/gpu_minutes ] && awk '{s+=$1} END {print int(s)}' $C/gpu_minutes || echo 0; }
left_min () { echo $(( CAP_MIN - $(used_min) )); }
charge () { echo "$(( ($(date +%s) - $1 + 59) / 60 )) $2" >> $C/gpu_minutes; }
gpu_free () { local u id; u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU)
              id=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
              if [ "$u" -ge 1000 ] || nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$id"; then
                say "C43b: GPU $GPU busy ($u MiB), stopped"; exit 1; fi; }
train () {   # $1 name, rest extra args
  local name=$1; shift; local t0; t0=$(date +%s); gpu_free
  local m=$(( 25 < $(left_min) ? 25 : $(left_min) )); [ $m -gt 5 ] || { say "C43b train $name: GPU cap reached"; exit 1; }
  timeout $(( m * 60 + 300 )) $PY replan/train_gc.py --cache $DATA/jepa-cache-4cube-20k --latents $DATA/latents-smwm-c3 --init $INIT \
    --out $C/$name --offsets band:1:24 --max_sigma 0.04 --min_placed 4 --batch 1024 --lr 3e-4 --weight_decay 1e-2 --steps 10000 \
    --warmup 500 --ema 0.999 --eval_every 5000 --save_every 10000 --check_step 5000 --max_minutes $m --seed 0 "$@" > $C/$name.log 2>&1
  local rc=$?; charge $t0 "c43b train $name"
  say "C43b train $name: exit $rc, GPU used $(used_min) of $CAP_MIN min"
  [ $rc -eq 0 ] && [ -f $C/$name/policy.pt ] || exit 1
}
COMMON=(--policy $INIT --world_model data/checkpoints/jepa/smwm-c3/model.pt
        --goals data/dataset/goals/scripted-val300-every80/goals.npz --head $STACK/heads/tg.pt --start_seed 100000
        --candidates 16 --generate 16 --n_steps 10 --tau 0.25 --target_count 4 --resolution 128 --threads 4 --chunk 100 --record 0
        --scenes 100 --horizon 1795)
N='"candidates": 1, "generate": 16, "execute": 1, "noise": 0.5'
RULES=("{\"name\": \"c43_ctrl10k\", $N, \"policy\": \"$C/ctrl10k/policy.pt\"}"
       "{\"name\": \"c43_drop_g1\", $N, \"policy\": \"$C/drop10k/policy.pt\"}"
       "{\"name\": \"c43_drop_g2\", $N, \"guidance\": 2.0, \"policy\": \"$C/drop10k/policy.pt\"}")
screen () {  # $1 seed
  local sd=$1 t0; t0=$(date +%s); gpu_free
  local m=$(( 60 < $(left_min) ? 60 : $(left_min) )); [ $m -gt 10 ] || { say "C43b screen: GPU cap reached"; exit 1; }
  say "C43b screen seed $sd: 3 arms, GPU $GPU"
  timeout $(( m * 60 + 300 )) $PY replan/lockstep.py "${COMMON[@]}" --sample_seed $sd --max_minutes $m --out $D/c43b_s$sd.json \
    --rules "${RULES[@]}" > $D/c43b_s$sd.log 2>&1
  local rc=$?; charge $t0 "c43b screen seed $sd"
  say "C43b screen seed $sd: exit $rc, rules finished $(grep -c ': n 100' $D/c43b_s$sd.log), GPU used $(used_min) of $CAP_MIN min"
}
say "C43b: start"
train ctrl10k
train drop10k --goal_dropout 0.1
screen 0
screen 2
say "C43b: done"
