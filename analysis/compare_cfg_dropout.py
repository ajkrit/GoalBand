"""C45: guidance (40k) vs the entry, paired peak boxes; 95% CI from a bootstrap over scenes (all seeds of a scene together).
Usage: python analysis/c45_compare.py screen|confirm   (last line: GO / STOP or ADOPT / KEEP)"""
import os as _os; STACK = _os.environ.get("CIS6280_STACK", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "stack"))  # data, checkpoints, runs
import json, sys
import numpy as np
D = STACK + "/runs/official/ls"
def rows(f, rule): return {e["scene"]: e["max_placed"] for e in json.load(open(f))["episodes"] if e["rule"] == rule}
if sys.argv[1] == "screen":
    P = [(rows(f"{D}/c45_screen_s0.json", "c45_guid"), rows(STACK + "/c40/run.json", "c36_N05")),
         (rows(f"{D}/c45_screen_s2.json", "c45_guid"), rows(f"{D}/c43a_s2.json", "c43_B40k"))]; n = 100
else:
    P = [(rows(f"{D}/c45_confirm_s{s}.json", "c45_guid"), rows(f"{D}/c36_confirm_s{s}.json", "c36_N05") if s < 4 else rows(f"{D}/c45_confirm_s{s}.json", "c36_N05"))
         for s in (0, 2, 3, 4, 5)]; n = 200
sc = sorted(P[0][0]); assert len(sc) == n and all(sorted(x) == sc for p in P for x in p)
A = np.array([[p[0][s] for p in P] for s in sc], float); B = np.array([[p[1][s] for p in P] for s in sc], float); d = (A - B).mean(1)
b = d[np.random.default_rng(0).integers(0, n, (10000, n))].mean(1); lo, hi = np.percentile(b, [2.5, 97.5])
print(f"{sys.argv[1]}: pairs {A.size}, guidance {A.mean():.3f}, entry {B.mean():.3f}, diff {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], per seed {(A - B).mean(0).round(3).tolist()}")
print(("GO" if d.mean() >= 0 else "STOP") if sys.argv[1] == "screen" else ("ADOPT" if lo > 0 else "KEEP"))
