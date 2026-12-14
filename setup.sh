#!/usr/bin/env bash
# One-time setup: course kit (pinned), Python env with the kit's exact lock, models + subgoals.
# Usage: DATA=/path/with/space bash setup.sh      (DATA defaults to ./data; ~350 MB)
set -euo pipefail
cd "$(dirname "$0")"
KIT_COMMIT=9540172640099ac764e3eeca52d09265dbb018fb
DATA=${DATA:-$PWD/data}
[ -d cis6280-final-project ] || git clone https://github.com/GMLR-Penn/cis6280-final-project.git
git -C cis6280-final-project checkout -q $KIT_COMMIT
python3.12 -m venv .venv
.venv/bin/pip install -r cis6280-final-project/requirements-worldmodel-lock.txt
.venv/bin/pip install -e cis6280-final-project --no-deps
.venv/bin/python cis6280-final-project/scripts/fetch_assets.py
mkdir -p "$DATA"
.venv/bin/python - "$DATA" <<'PY'
import sys
from huggingface_hub import hf_hub_download as d
out = sys.argv[1]
for f in ["jepa/smwm-c3/model.pt", "policy/df-smwm-c1-sigma04/policy.pt"]:
    print(d("YongYong/cis6280-stack-world-models-v2", f, local_dir=f"{out}/checkpoints"))
for f in ["goals/scripted-val300-every80/goals.npz"]:
    print(d("YongYong/cis6280-stack-datasets-v2", f, repo_type="dataset", local_dir=f"{out}/dataset"))
PY
echo "done. Before running anything, read the GPU note in README.md."
