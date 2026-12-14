#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# C46 (user 2026-12-12: "use gpu 2"): goal-free fine-tuning control, then the kit planner with noise 0.5.
# Pre-run plan: docs/decisions.md (c46). GPU 2 (EGL 1), one process at a time. Cap 200 min.
set -u
C=$STACK/c46; D=$STACK/runs/official/ls
R=$ROOT; PY=$PYTHON; LOG=$STACK/runs/official/nights.log
DATA=$STACK/dataset/derived; INIT=data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt; CAP_MIN=200
mkdir -p $C; cd $R; GPU=2
export CIS6280_KIT=$R/cis6280-final-project MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=1
source runs/manifest.sh; gpu_watch $GPU $C/gpu_watch.csv $$ &
say () { echo "$(date '+%F %T') $*" >> $LOG; }
used_min () { [ -f $C/gpu_minutes ] && awk '{s+=$1} END {print int(s)}' $C/gpu_minutes || echo 0; }
left_min () { echo $(( CAP_MIN - $(used_min) )); }
charge () { echo "$(( ($(date +%s) - $1 + 59) / 60 )) $2" >> $C/gpu_minutes; }
gpu_free () { local u; u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU)
              [ "$u" -lt 1000 ] || { say "C46: GPU $GPU busy ($u MiB), stopped"; exit 1; }; }
COMMON=(--policy $INIT --world_model data/checkpoints/jepa/smwm-c3/model.pt
        --goals data/dataset/goals/scripted-val300-every80/goals.npz --head $STACK/heads/tg.pt --start_seed 100000
        --candidates 16 --generate 16 --n_steps 10 --tau 0.25 --target_count 4 --resolution 128 --threads 4 --chunk 100 --record 0
        --horizon 1795)
SL=$($PY -c "import sys; sys.path.insert(0,'replan'); import lockstep as L; print(','.join(map(str, L.scene_list(100000, 300)[100:])))")
ls_run () {  # $1 tag, $2 seed, rest rules (scenes 101-300)
  local tag=$1 sd=$2; shift 2; gpu_free; local t0 m rc; t0=$(date +%s); m=$(left_min)
  [ $m -gt 10 ] || { say "C46 $tag: GPU cap reached"; return 1; }
  local CMD=($PY replan/lockstep.py "${COMMON[@]}" --scenes 200 --scene_list $SL --sample_seed $sd --max_minutes $m --out $D/c46_$tag.json --rules "$@")
  manifest $C/manifest_$tag.json "c46 $tag" "${CMD[@]}"
  timeout $(( m * 60 + 300 )) "${CMD[@]}" > $D/c46_$tag.log 2>&1
  rc=$?; charge $t0 "$tag"; say "C46 $tag: exit $rc, rules finished $(grep -c ': n 200' $D/c46_$tag.log) of $#, GPU used $(used_min) of $CAP_MIN min"; }
say "C46: start (GPU $GPU)"
gpu_free; t0=$(date +%s)
CMD=($PY replan/train_gc.py --cache $DATA/jepa-cache-4cube-20k --latents $DATA/latents-smwm-c3 --init $INIT --out $C/nogoal \
  --offsets band:1:24 --max_sigma 0.04 --min_placed 4 --batch 1024 --lr 3e-4 --weight_decay 1e-2 --steps 40000 --warmup 2000 \
  --ema 0.999 --eval_every 5000 --save_every 10000 --check_step 5000 --max_minutes 70 --seed 0 --goal_dropout 1.0)
manifest $C/manifest_nogoal.json "c46 train nogoal" "${CMD[@]}"
timeout 4800 "${CMD[@]}" > $C/nogoal.log 2>&1; rc=$?; charge $t0 "train nogoal"
say "C46 train nogoal: exit $rc, GPU used $(used_min) min"
if [ $rc -eq 0 ] && [ -f $C/nogoal/policy.pt ]; then
  $PY -c "import torch; s=torch.load('$C/nogoal/policy.pt',map_location='cpu',weights_only=False)['state_dict']; a=sum(float(v.abs().sum()) for k,v in s.items() if k.startswith('goal_in.2')); print('adapter last layer abs sum', a)" >> $C/nogoal.log 2>&1
  NG="{\"name\": \"c46_nogoal\", \"candidates\": 1, \"generate\": 16, \"execute\": 1, \"noise\": 0.5, \"policy\": \"$C/nogoal/policy.pt\"}"
  ls_run nogoal_s0 0 "$NG"; ls_run nogoal_s2 2 "$NG"
fi
KN='{"name": "c46_kit_n05", "candidates": 16, "generate": 16, "execute": 1, "noise": 0.5}'
for sd in 0 2 3; do ls_run kitn05_s$sd $sd "$KN"; done
say "C46: done"
