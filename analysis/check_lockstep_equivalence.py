"""C35 lockstep checks, CPU only (python analysis/check_c35_lockstep.py <module>, module = lockstep or lockstep_next).
1. Rules without "policy": candidates bitwise equal to the previous lockstep (git HEAD copy, loaded from replan/lockstep.py
   when testing lockstep_next).
2. "policy" = a goal-conditioned checkpoint at init (adapter zero): bitwise the released policy's candidates (pure batch);
   mixed batches (released + GC episodes) agree within float tolerance.
3. With a non-zero adapter: the goal fed is the normalised latent of the active subgoal (coarse target in a coarse
   phase), and changing the active subgoal changes the candidates.
"""
import importlib, sys, types, copy
from pathlib import Path
import torch
sys.path.insert(0, "."); sys.path.insert(0, "replan")
mod = sys.argv[1] if len(sys.argv) > 1 else "lockstep_next"
NEW = importlib.import_module(f"replan.{mod}")
OLD = importlib.import_module("replan.lockstep")
from assignment.training.training.policy import load_policy, save_policy
from gc_policy import from_released
POL = "data/checkpoints/policy/df-smwm-c1-sigma04/policy.pt"
TMP = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/gc_init.pt")
for M in (NEW, OLD):
    M.DEV = "cpu"
torch.manual_seed(0)


def runner(M):
    R = M.Runner.__new__(M.Runner)
    R.policy, info = load_policy(POL, "cpu")
    R.z_mean = torch.tensor(info["z_mean"]); R.z_std = torch.tensor(info["z_std"])
    R.a_mean = __import__("numpy").asarray(info["action_mean"], "float32"); R.a_std = __import__("numpy").asarray(info["action_std"], "float32")
    R.pctx = R.policy.cfg.context
    R.policies = {None: (R.policy, False)}
    R.a = types.SimpleNamespace(generate=16, n_steps=10, candidates=4)
    return R


goals = torch.randn(6, 192) * 3
def ep(rule, idx, seed, coarse=0, target=None):
    return types.SimpleNamespace(rule=rule, history=[torch.randn(192, generator=torch.Generator().manual_seed(seed))],
                                 goals=goals, index=idx, coarse_left=coarse, coarse_target=target, frames=[None])
gens = lambda eps: [torch.Generator().manual_seed(100 + i) for i in range(len(eps))]
ok = True
def check(name, cond, detail=""):
    global ok; ok &= bool(cond); print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}", flush=True)

Rn, Ro = runner(NEW), runner(OLD)
for M in (NEW, OLD):
    M.Runner.past_acts = lambda self, e: []
rules = [{"name": "nop", "candidates": 1}, {"name": "n4", "candidates": 1, "noise": 0.5}]
eps = [ep(rules[i % 2], i % 6, i) for i in range(6)]
bn, _ = Rn.sample_and_rollout(eps, gens(eps)); bo, _ = Ro.sample_and_rollout(eps, gens(eps))
check("1. no policy key: candidates bitwise = previous lockstep", all(bool((a == b).all()) for a, b in zip(bn, bo)))

gc, info = from_released(POL, "cpu")
save_policy(TMP, gc, dict(info, gc=True))
rgc = [{**r, "policy": str(TMP)} for r in rules]
eg = [ep(rgc[i % 2], i % 6, i) for i in range(6)]
bg, _ = Rn.sample_and_rollout(eg, gens(eg))
check("2a. GC at init, pure batch: bitwise = released", all(bool((a == b).all()) for a, b in zip(bg, bn)))
mixed = [ep(rgc[i % 2] if i % 3 == 0 else rules[i % 2], i % 6, i) for i in range(6)]
bm, _ = Rn.sample_and_rollout(mixed, gens(mixed))
d = max(float((a - b).abs().max()) for a, b in zip(bm, bn))
check("2b. GC at init, mixed batch: = released within 1e-5", d < 1e-5, f"max diff {d:.2e}")

pol, is_gc = Rn.policies[str(TMP)]
check("2c. checkpoint recognised as goal-conditioned", is_gc)
with torch.no_grad():
    pol.goal_in[-1].weight.normal_(0, 0.05); pol.goal_in[-1].bias.normal_(0, 0.05)
e1 = [ep(rgc[0], 2, 7)]; b1, _ = Rn.sample_and_rollout(e1, gens(e1))
# direct computation with the goal = normalised goals[2]
g = torch.Generator().manual_seed(100)
x = torch.randn(1, 16, 125, generator=g)
z = e1[0].history[0][None, None]
gz = ((goals[2] - Rn.z_mean) / Rn.z_std)[None]
off = torch.zeros(16)
with torch.no_grad():
    for s in range(10):
        tn = (1 - (s - off) / 10).clamp(0, 1); tx = (1 - (s + 1 - off) / 10).clamp(0, 1)
        x = x + (tx - tn)[None, :, None] * pol(z, x, tn.expand(1, 16), gz).float()
check("3a. goal fed = normalised latent of the active subgoal", bool((b1[0] == x).all()))
e2 = [ep(rgc[0], 3, 7)]; b2, _ = Rn.sample_and_rollout(e2, gens(e2))
check("3b. other subgoal -> other candidates", float((b1[0] - b2[0]).abs().max()) > 1e-3)
e3 = [ep(rgc[0], 0, 7, coarse=5, target=2)]; b3, _ = Rn.sample_and_rollout(e3, gens(e3))
check("3c. coarse phase: goal = coarse target", bool((b3[0] == b1[0]).all()))
TMP.unlink()
print("ALL PASS" if ok else "SOME CHECKS FAILED"); sys.exit(0 if ok else 1)
