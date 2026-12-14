"""Run the kit's official evaluate.py unchanged, except for one environment fix: the EGL rendering device.

The kit's worker sets MUJOCO_EGL_DEVICE_ID to the nvidia-smi GPU index, but EGL enumerates devices in a different order on
our machine (GPU 3 = EGL 0), so the kit would render on another card (decision C3). Here each worker's EGL id is looked up
by PCI bus so that rendering and compute share the requested physical GPU. Scenes, seeds, horizon, target count and the
metric are untouched; evaluate.py itself is not modified (its report records the kit's clean commit).

Agent construction (allowed by the course rules): a --configs entry with a "score" key builds our ScoredPlanningAgent
(replan/agents.py: the kit's GoalPlanningAgent with only the candidate score changed); with "score" and "gc": true it
builds GCAgent (C35, Training track: the same agent driving our goal-conditioned policy; --checkpoint = its policy.pt);
every other entry builds the kit's agents exactly as evaluate.py does.

Single-process mode (--single-process, our addition): evaluate.py's process pool is replaced by a thread pool in ONE
process, so only one process uses the GPU (one nvidia-smi entry). Each thread runs whole episodes with evaluate.py's own
run_episode; agents are cached per thread (the kit caches one per process); the subgoal file is loaded once up front.
Scenes, seeds, horizon, target count, agents and the metric are unchanged. agent_s is wall time inside agent.step, so it
includes waiting for other threads: compare compute ratios only between runs made in the same mode.

Usage: python -m replan.official_eval [--single-process] <evaluate.py arguments, including --gpus (one GPU)>
"""
import json
import os
import subprocess
import sys

import assignment.training.planning.evaluate as E

_PROBE = (
    "import ctypes,sys\n"
    "from mujoco.egl import egl_ext as X\n"
    "from OpenGL import EGL\n"
    "fn=EGL.eglGetProcAddress(b'eglQueryDeviceAttribEXT')\n"
    "q=ctypes.CFUNCTYPE(ctypes.c_uint,ctypes.c_void_p,ctypes.c_int,ctypes.POINTER(ctypes.c_long))"
    "(ctypes.cast(fn,ctypes.c_void_p).value)\n"
    "cu=ctypes.CDLL('libcuda.so.1'); cu.cuInit(0)\n"
    "for i,dev in enumerate(X.eglQueryDevicesEXT()):\n"
    "    v=ctypes.c_long(-1)\n"
    "    if not q(ctypes.cast(dev,ctypes.c_void_p).value,0x323A,ctypes.byref(v)): continue\n"
    "    h=ctypes.c_int(); b=ctypes.create_string_buffer(32)\n"
    "    if cu.cuDeviceGet(ctypes.byref(h),int(v.value))==0 and cu.cuDeviceGetPCIBusId(b,32,h)==0:\n"
    "        print(i, b.value.decode())\n")


def egl_map(gpus):
    """nvidia-smi index -> EGL device id with the same PCI bus."""
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    out = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, check=True).stdout
    egl_bus = {line.split()[1].lower()[-12:]: int(line.split()[0]) for line in out.strip().splitlines()}
    m = {}
    for g in gpus:
        bus = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader", "-i", str(g)],
                             capture_output=True, text=True, check=True).stdout.strip().lower()[-12:]
        if bus not in egl_bus:
            raise SystemExit(f"no EGL device on the PCI bus of GPU {g} ({bus})")
        m[g] = egl_bus[bus]
    return m


_orig_make_agent = E.make_agent


def make_agent(kind, checkpoint, world_model, config):
    """E.make_agent, plus our agent for configs with a "score" key (same caching as the kit)."""
    if kind != 'goal' or 'score' not in config:
        return _orig_make_agent(kind, checkpoint, world_model, config)
    key = (kind, checkpoint, world_model, json.dumps(config, sort_keys=True))
    if key not in E._worker:
        E._worker.clear()
        from replan.agents import ScoredPlanningAgent, GCAgent
        kwargs = dict(config)
        if world_model:
            kwargs.setdefault('world_model', world_model)
        E._worker[key] = (GCAgent if config.get('gc') else ScoredPlanningAgent)(checkpoint, 'cuda', **kwargs)
    return E._worker[key]


def init_worker(counter, gpus):
    """E.init_worker with the EGL id taken from the PCI-bus map (identical otherwise)."""
    with counter.get_lock():
        rank = counter.value
        counter.value += 1
    gpu = gpus[rank % len(gpus)]
    m = json.loads(os.environ["OFFICIAL_EVAL_EGL_MAP"])
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(m[str(gpu)])
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    import torch
    torch.set_num_threads(1)
    E.make_agent = make_agent       # in the worker process: our agent for configs with a "score" key


import threading
from concurrent.futures import ThreadPoolExecutor

_tls = threading.local()


def make_agent_per_thread(kind, checkpoint, world_model, config):
    """evaluate.make_agent (and ours for "score" configs), with the cache held per thread instead of per process."""
    cache = getattr(_tls, "cache", None)
    if cache is None:
        cache = _tls.cache = {}
    key = (kind, checkpoint, world_model, json.dumps(config, sort_keys=True))
    if key not in cache:
        cache.clear()
        kwargs = dict(config)
        if world_model:
            kwargs.setdefault('world_model', world_model)
        if kind == 'goal' and 'score' in config:
            from replan.agents import ScoredPlanningAgent, GCAgent
            cache[key] = (GCAgent if config.get('gc') else ScoredPlanningAgent)(checkpoint, 'cuda', **kwargs)
        else:   # as evaluate.make_agent
            from assignment.training.planning.agent import GoalPlanningAgent, LatentPolicyAgent
            if kind == 'df':
                cache[key] = LatentPolicyAgent(checkpoint, 'cuda', **kwargs)
            elif kind == 'goal':
                cache[key] = GoalPlanningAgent(checkpoint, 'cuda', **kwargs)
            else:
                raise ValueError(kind)
    return cache[key]


class _ThreadPool(ThreadPoolExecutor):
    """Drop-in for evaluate.py's ProcessPoolExecutor(n, mp_context=..., initializer=..., initargs=...)."""
    def __init__(self, max_workers, mp_context=None, initializer=None, initargs=()):
        super().__init__(max_workers)


def single_process_setup(gpu, egl):
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(egl)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    import torch
    torch.set_num_threads(1)
    E.ProcessPoolExecutor = _ThreadPool
    E.make_agent = make_agent_per_thread


if __name__ == "__main__":
    argv = sys.argv[1:]
    single = "--single-process" in argv
    if single:
        argv.remove("--single-process")
    gpus = [int(g) for g in argv[argv.index("--gpus") + 1].split(",")] if "--gpus" in argv else [0]
    m = egl_map(gpus)
    os.environ["OFFICIAL_EVAL_EGL_MAP"] = json.dumps({str(k): v for k, v in m.items()})
    print(f"EGL map (nvidia-smi -> EGL, by PCI bus): {m}", flush=True)
    if single:
        if len(gpus) != 1:
            raise SystemExit("--single-process uses exactly one GPU")
        single_process_setup(gpus[0], m[gpus[0]])
        if "--goals" in argv:          # load the subgoal file once, before threads share the cache
            from assignment.training.data.signals import scene_split
            seed = int(argv[argv.index("--start-seed") + 1]) if "--start-seed" in argv else 100000
            split = argv[argv.index("--split") + 1] if "--split" in argv else "val"
            while scene_split(seed) != split:
                seed += 1
            E.scene_goal_frames(argv[argv.index("--goals") + 1], seed)
        print("single-process mode: thread pool, one GPU process", flush=True)
    else:
        E.init_worker = init_worker
    sys.argv = ["evaluate"] + argv
    E.main()
