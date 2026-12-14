"""Gate G1 analysis, as fixed in D85. Paired by scene; bootstrap 95% CI over scenes (2000)."""
import json
import sys

import numpy as np

d = json.load(open(sys.argv[1]))
E = d["episodes"]
rules = list(dict.fromkeys(e["rule"] for e in E))
by = {r: {e["scene"]: e for e in E if e["rule"] == r} for r in rules}
scenes = sorted(set.intersection(*[set(v) for v in by.values()]))
rng = np.random.default_rng(0)
B = rng.integers(0, len(scenes), (2000, len(scenes)))


def arr(r, key):
    return np.array([float(by[r][s][key]) for s in scenes])


print(f"{len(scenes)} scenes paired; timing (s): " + ", ".join(f"{k} {v:.0f}" for k, v in d["timing"].items()))
print(f"{'rule':5s} {'calls':>6s} {'peak':>6s} {'>=2':>5s} {'>=3':>5s} {'final':>6s} {'lost':>5s} {'subgoals':>8s} {'falls':>6s}")
for r in rules:
    pk, fi = arr(r, "max_placed"), arr(r, "placed_final")
    print(f"{r:5s} {arr(r, 'calls').mean():6.1f} {pk.mean():6.3f} {(pk >= 2).mean():5.2f} {(pk >= 3).mean():5.2f} "
          f"{fi.mean():6.3f} {(fi < pk).mean():5.2f} {arr(r, 'goal_index').mean():8.2f} {(arr(r, 'ground_falls') > 0).mean():6.2f}")
print("\npaired differences vs e1 (e1 - rule), mean [95% CI]:")
for key in ("max_placed", "goal_index", "placed_final"):
    for r in rules[1:]:
        dlt = arr("e1", key) - arr(r, key)
        bs = dlt[B].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  {key:12s} e1 - {r}: {dlt.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
pk = arr("e1", "max_placed")
se = pk.std(ddof=1) / np.sqrt(len(pk))
print(f"\nG0: e1 mean peak {pk.mean():.3f} (SE {se:.3f}) vs kit 1.41 -> {'ok' if abs(pk.mean() - 1.41) < 2 * se else 'OFF'}")
dlt = arr("e1", "max_placed") - arr("e4", "max_placed")
lo, hi = np.percentile(dlt[B].mean(1), [2.5, 97.5])
verdict = "PASS (room for a trigger)" if lo > 0 else "NO ROOM" if hi < 0.1 else "UNCLEAR -> extend to 300 scenes"
print(f"G1 (e1 - e4 peak): {dlt.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] -> {verdict}")
