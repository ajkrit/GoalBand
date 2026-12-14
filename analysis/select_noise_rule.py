"""C36 pre-registered selection (audit sec. 3). Reads the screen (D/c36_screen.json) and the control row gcB_nosearch
from the C35 screen (D/c35_screen.json); prints a paired table, then the confirmation rule JSON on the last line of
stdout (nothing if no lever reached +0.15). Stall levers: P16, P32; noise levers: N05, N0; E4 is compute-only."""
import json, sys, numpy as np
D, POL = sys.argv[1], sys.argv[2]
ctl = {e["scene"]: e for e in json.load(open(f"{D}/c35_screen.json"))["episodes"] if e["rule"] == "gcB_nosearch"}
by = {}
for e in json.load(open(f"{D}/c36_screen.json"))["episodes"]:
    by.setdefault(e["rule"], {})[e["scene"]] = e
rng = np.random.default_rng(0); gain = {}
for r, d in by.items():
    sc = sorted(set(d) & set(ctl)); x = np.array([d[s]["max_placed"] - ctl[s]["max_placed"] for s in sc], float)
    bs = x[rng.integers(0, len(x), (10000, len(x)))].mean(1); gain[r] = x.mean()
    print(f"{r:4s} n {len(sc)} peak {np.mean([d[s]['max_placed'] for s in sc]):.2f} vs control {np.mean([ctl[s]['max_placed'] for s in sc]):.2f}: "
          f"{x.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]  plan s/ep {np.mean([d[s]['plan_s'] for s in sc]):.2f}", file=sys.stderr)
KEYS = {"P16": {"patience": 16}, "P32": {"patience": 32}, "N05": {"noise": 0.5}, "N0": {"noise": 0.0}}
best = lambda names: max((n for n in names if gain.get(n, -9) >= 0.15), key=lambda n: gain[n], default=None)
s, n = best(["P16", "P32"]), best(["N05", "N0"])
chosen = [c for c in (s, n) if c]
if chosen:
    rule = {"name": "c36_" + "_".join(chosen), "candidates": 1, "generate": 16, "execute": 1, "policy": POL}
    for c in chosen: rule.update(KEYS[c])
    print(json.dumps(rule))
