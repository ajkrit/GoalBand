ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); STACK=${CIS6280_STACK:-$ROOT/stack}; PYTHON=${CIS6280_PYTHON:-$ROOT/.venv/bin/python}  # see README
# Provenance for the report. source it, then: manifest <out.json> <tag> <command...> (call right before the run)
manifest () { local out=$1 tag=$2; shift 2
  $PYTHON - "$out" "$tag" "$@" <<'PY'
import hashlib, json, os, platform, subprocess, sys, time
from importlib.metadata import version, PackageNotFoundError
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
def ver(p):
    try: return version(p)
    except PackageNotFoundError: return None
def sha(f): return hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
out, tag, cmd = sys.argv[1], sys.argv[2], sys.argv[3:]
gpu = os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("GPU", "")
files = [c for c in cmd if os.path.isfile(c) and os.path.getsize(c) < 3e9]
json.dump(dict(tag=tag, start=time.strftime("%F %T"), command=cmd, commit=sh("git rev-parse HEAD"), dirty=sh("git status --short"),
    kit_commit=sh("git -C cis6280-final-project rev-parse HEAD"), gpu_index=gpu,
    gpu=sh(f"nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader -i {gpu}") if gpu else None,
    env={k: os.environ.get(k) for k in ("MUJOCO_GL", "MUJOCO_EGL_DEVICE_ID", "CUDA_VISIBLE_DEVICES", "CIS6280_KIT")},
    python=platform.python_version(), cpus=os.cpu_count(), versions={p: ver(p) for p in ("torch", "numpy", "mujoco")},
    sha256_16={f: sha(f) for f in files}), open(out, "w"), indent=1)
PY
}
# nvidia-smi sample every 60 s (time, utilisation, memory, power) until the given PID exits
gpu_watch () { local g=$1 f=$2 p=$3; while kill -0 $p 2>/dev/null; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader -i $g >> $f; sleep 60; done; }
