"""C35 official-evaluator agent checks, CPU only (CUDA_VISIBLE_DEVICES= python analysis/check_c35_agent.py <tmp.pt>).
1. GCAgent with a goal-conditioned checkpoint at init (adapter zero) = ScoredPlanningAgent with the released policy
   (candidates 1, noise 1 and 0.5): identical actions over 12 blocks of real frames.
2. GCAgent with the trained band policy B: the first action equals a direct computation with the policy, the normalised
   current latent, the normalised active subgoal latent and the kit's random stream (randn(1, 16, 125) after reset(seed)).
3. Construction leaves the kit's load_policy in place afterwards.
"""
import os as _os; STACK = _os.environ.get("CIS6280_STACK", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "stack"))  # data, checkpoints, runs
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "replan")
import assignment.training.planning.agent as A
from assignment.training.training.policy import save_policy, load_policy
from replan.agents import ScoredPlanningAgent, GCAgent
from gc_policy import from_released, load_gc
POL = "data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt"; WM = "data/checkpoints/jepa/smwm-c3/model.pt"
B = STACK + "/c35/B/policy.pt"; TMP = Path(sys.argv[1])
g = np.load("data/dataset/goals/scripted-val300-every80/goals.npz")
i = 0; goals = g["sub_frames"][i, :g["sub_count"][i]]; init = g["init_frames"][i]
frames = [init] + list(goals[:11])            # real frames from the task as stand-in observations
ok = True
def check(name, cond, detail=""):
    global ok; ok &= bool(cond); print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}", flush=True)

gc, info = from_released(POL, "cpu"); save_policy(TMP, gc, dict(info, gc=True))
for noise in (1.0, 0.5):
    ref = ScoredPlanningAgent(POL, "cpu", score="plain", candidates=1, noise=noise, world_model=WM)
    new = GCAgent(str(TMP), "cpu", score="plain", candidates=1, noise=noise, world_model=WM)
    ref.reset(goals, init, 123); new.reset(goals, init, 123)
    same = all(np.array_equal(ref.step(f), new.step(f)) for f in frames)
    check(f"1. GC at init = kit agent with the released policy (noise {noise}), 12 blocks", same)
check("3. load_policy restored after construction", A.load_policy is load_policy)

agent = GCAgent(B, "cpu", score="plain", candidates=1, noise=1.0, world_model=WM)
agent.reset(goals, init, 7)
a0 = agent.step(frames[0])
pol, inf = load_gc(B, "cpu")
with torch.no_grad():
    z = agent._encode(frames[0][None])[0]
    zn = ((z - agent.z_mean) / agent.z_std)[None, None]
    gl = agent._encode(np.asarray(goals))
    k = agent.index
    gn = ((gl[k] - agent.z_mean) / agent.z_std)[None]
    x = pol.sample(zn, 16, 10, 0, torch.Generator().manual_seed(7), g=gn)
raw = np.clip(x[0, :1].numpy() * agent.a_std + agent.a_mean, -1, 1).reshape(-1, 5, 25)[0]
check("2. trained B: first action = direct computation with the active subgoal", np.allclose(raw, a0, atol=1e-6),
      f"max diff {np.abs(raw - a0).max():.2e}, subgoal index {k}")
TMP.unlink()
print("ALL PASS" if ok else "SOME CHECKS FAILED"); sys.exit(0 if ok else 1)
