"""Collect every closed-loop evaluation and every training run into docs/report_data/ for the report's tables and plots.
  evals.csv     one row per (file, rule): evaluator, settings, scenes, seeds, mean peak boxes + 95% CI (bootstrap over scenes),
                share reaching 1-4 boxes, success, planning seconds, agent seconds
  episodes.csv  one row per episode (for paired comparisons and histograms)
  trainings.csv one row per training run with all its arguments and final losses
  curves.csv    training and validation loss against step
Re-run after new results: python analysis/report_data.py"""
import os as _os; STACK = _os.environ.get("CIS6280_STACK", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "stack"))  # data, checkpoints, runs
import csv, glob, json, os
from pathlib import Path
import numpy as np
S = Path(STACK); O = Path(__file__).resolve().parents[1] / "docs/report_data"; O.mkdir(exist_ok=True)
rng = np.random.default_rng(0); ev, ep, tr, cu, skipped = [], [], [], [], []
def add(src, evaluator, name, cfg, seed, E, extra):
    scene = "scene" if "scene" in E[0] else "scene_seed"
    b = np.array([e["max_placed"] for e in E], float); u, inv = np.unique([e[scene] for e in E], return_inverse=True)
    s = np.bincount(inv, b); n = np.bincount(inv); i = rng.integers(0, len(u), (4000, len(u)))
    lo, hi = np.percentile(s[i].sum(1) / n[i].sum(1), [2.5, 97.5]); m = lambda k: round(float(np.mean([e[k] for e in E])), 3) if k in E[0] and E[0][k] is not None else ""
    ev.append(dict(source=src, evaluator=evaluator, rule=name, sample_seed=seed, episodes=len(E), scene_min=min(u), scene_max=max(u), mean_peak_boxes=round(b.mean(), 4),
                   ci_lo=round(lo, 4), ci_hi=round(hi, 4), **{f"reached_{k}": round(float((b >= k).mean()), 4) for k in (1, 2, 3, 4)}, success=m("success"),
                   mean_steps=m("steps"), plan_s=m("plan_s"), agent_s=m("agent_s"), config=json.dumps(cfg, sort_keys=True), **extra))
    ep.extend(dict(source=src, rule=name, sample_seed=seed, scene=e[scene], max_placed=e["max_placed"], final_count=e.get("final_count"), success=int(bool(e["success"])), steps=e["steps"]) for e in E)
for f in sorted(list((S / "runs").rglob("*.json")) + list(S.glob("c*/*.json"))):
    try: d = json.load(open(f))
    except Exception: skipped.append(str(f)); continue
    if not isinstance(d, dict) or not d.get("episodes") or not isinstance(d["episodes"], list) or not isinstance(d["episodes"][0], dict): continue
    E = d["episodes"]; src = str(f.relative_to(S))
    if "max_placed" not in E[0]: skipped.append(src); continue
    if "config" in d and "scene_seed" in E[0]:
        add(src, "official evaluate.py", Path(d["policy"]).parent.name, d["config"], d["sample_seed"], E, dict(policy=d["policy"], horizon="", test="smoke" in src or len(E) < 10))
    elif "args" in d and "rule" in E[0]:
        a = d["args"]; R = {}
        for r in a.get("rules", []):
            r = json.loads(r) if isinstance(r, str) else r; R[r["name"]] = r
        for name in dict.fromkeys(e["rule"] for e in E):
            X = [e for e in E if e["rule"] == name]; cfg = {**{k: a.get(k) for k in ("candidates", "generate", "n_steps", "tau")}, **R.get(name, {})}
            add(src, "lockstep", name, cfg, a.get("sample_seed"), X, dict(policy=cfg.get("policy") or a.get("policy"), horizon=a.get("horizon"), test="smoke" in src or (a.get("horizon") or 1795) < 1795))
    else: skipped.append(src)
for f in sorted(S.glob("c*/*/train-log.jsonl")):
    L = [json.loads(l) for l in open(f) if l.strip()]; run = str(f.parent.relative_to(S)); rj = f.parent / "run.json"; a = {}
    if rj.exists():
        j = json.load(open(rj)); a = j.get("gc_args") or j.get("info", {}).get("gc_args") or j.get("args", {})
    for l in L:
        if "step" in l: cu.append(dict(run=run, step=l["step"], loss=l.get("loss"), lr=l.get("lr"), steps_per_s=l.get("steps_per_s"), **(l.get("eval") or {})))
    last = next((l for l in reversed(L) if "step" in l), {})
    tr.append(dict(run=run, finished_step=last.get("step"), final_loss=last.get("loss"), **{f"final_{k}": v for k, v in (last.get("eval") or {}).items()}, **{k: v for k, v in a.items()}))
def w(n, R):
    k = list(dict.fromkeys(k for r in R for k in r))
    hide = lambda v: v.replace(_os.path.realpath(STACK), "$CIS6280_STACK") if isinstance(v, str) else v  # no machine paths in the CSVs
    R = [{x: hide(y) for x, y in r.items()} for r in R]
    with open(O / n, "w", newline="") as f: c = csv.DictWriter(f, k); c.writeheader(); c.writerows(R)
    print(n, len(R), "rows")
w("evals.csv", ev); w("episodes.csv", ep); w("trainings.csv", tr); w("curves.csv", cu); print("skipped", len(skipped), skipped[:12])
