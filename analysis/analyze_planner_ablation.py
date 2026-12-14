"""C20 analysis (rules fixed before the run): official means per config, selection on scenes 1-100, paired test of the
selected variant vs head on scenes 101-300, baseline check, compute ratios."""
import os as _os; STACK = _os.environ.get("CIS6280_STACK", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "stack"))  # data, checkpoints, runs
import json, glob, sys
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else STACK + "/runs/official/all"
R = {}
for f in glob.glob(D + "/*.json"):
    r = json.load(open(f)); c = r["config"]
    name = {"head": "head", "split": f"split d={c.get('delta')}", "lookahead": f"lookahead w={c.get('w')}"}.get(c.get("score"), "kit baseline")
    R.setdefault(name, {})[r["sample_seed"]] = r
scenes = sorted({e["scene_seed"] for v in R.values() for r in v.values() for e in r["episodes"]})
rank = {s: i for i, s in enumerate(scenes)}
def table(name):          # (seed, scene index) -> max_placed, agent_s
    out = {}
    for sd, r in R[name].items():
        for e in r["episodes"]:
            out[(sd, rank[e["scene_seed"]])] = (e["max_placed"], e["agent_s"])
    return out
T = {k: table(k) for k in R}
kit_as = np.mean([v[1] for v in T["kit baseline"].values()])
print("| config | seeds done | mean boxes (seed 0 / 2 / 3) | mean | mean agent_s | ratio to kit |")
print("|---|---|---|---|---|---|")
for k in ["kit baseline", "head", "split d=0.05", "split d=0.1", "lookahead w=0.5", "lookahead w=1.0"]:
    if k not in R:
        print(f"| {k} | 0 | not run (12 h cap) | | | |"); continue
    per = [R[k][s]["summary"]["mean_max_placed"] if s in R[k] else float("nan") for s in (0, 2, 3)]
    a = np.mean([v[1] for v in T[k].values()])
    print(f"| {k} | {len(R[k])} | {' / '.join(f'{x:.3f}' for x in per)} | {np.nanmean(per):.3f} | {a:.1f} | {a / kit_as:.2f} |")
variants = [k for k in R if k.startswith(("split", "lookahead")) and len(R[k]) == 3]
dev = {k: np.mean([T[k][(s, i)][0] for s in (0, 2, 3) for i in range(100)]) for k in variants + ["head"]}
print("\nselection, scenes 1-100 (3 seeds):", {k: round(v, 3) for k, v in dev.items()})
best = max(variants, key=dev.get)
pairs = [(T[best][(s, i)][0] - T["head"][(s, i)][0]) for s in (0, 2, 3) for i in range(100, 300)]
rng = np.random.default_rng(0); d = np.array(pairs, float)
boot = np.array([rng.choice(d, d.size).mean() for _ in range(10000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"selected: {best}; scenes 101-300, {d.size} pairs: {best} - head = {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] -> "
      f"{'PASS: submit ' + best if lo > 0 else ('head (estimate <= 0)' if d.mean() <= 0 else 'promising, not established: submit head')}")
for k in ("head", best):
    dd = np.array([T[k][(s, i)][0] - T["kit baseline"][(s, i)][0] for s in (0, 2, 3) for i in range(300)], float)
    b = np.array([rng.choice(dd, dd.size).mean() for _ in range(10000)])
    print(f"{k} - kit baseline, all 900 pairs: {dd.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]")
