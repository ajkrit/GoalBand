"""Training-track entry for the official run, by the pre-registered confirmations (CI lower bound > 0 vs the band policy
B's C35 confirmation row, scenes 101-300 x seeds 0, 2, 3, paired by (seed, scene)):
  policy: A (C38, all demos) or M (C37, measured distances) if confirmed (the higher mean if both), else B;
  noise : 0.5 if C36 (noise 0.5 on B) is confirmed, else 1.0 (applied to the chosen policy; for A / M that pairing is
          not separately confirmed in lockstep).
Prints a summary to stderr and 'CKPT NOISE' on stdout."""
import os as _os; STACK = _os.environ.get("CIS6280_STACK", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "stack"))  # data, checkpoints, runs
import json, os, sys, numpy as np
D = sys.argv[1]
def rows(prefix, rule):
    out = {}
    for s in (0, 2, 3):
        f = f"{D}/{prefix}_s{s}.json"
        if not os.path.exists(f):
            return None
        for e in json.load(open(f))["episodes"]:
            if e["rule"] == rule:
                out[(s, e["scene"])] = e["max_placed"]
    return out if len(out) == 600 else None
B = rows("c35_confirm", "gcB_nosearch")
rng = np.random.default_rng(0)
def test(x):
    if x is None:
        return None
    k = sorted(set(x) & set(B)); d = np.array([x[i] - B[i] for i in k], float)
    bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
res = {"A": test(rows("c38_confirm", "gcA_nosearch")), "M": test(rows("c37_confirm", "gcM_nosearch")),
       "noise": test(rows("c36_confirm", "c36_N05"))}
for k, v in res.items():
    print(f"{k}: " + ("not run / incomplete" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"), file=sys.stderr)
ok = {k: v for k, v in res.items() if k in ("A", "M") and v is not None and v[1] > 0}
pol = max(ok, key=lambda k: ok[k][0]) if ok else "B"
ck = {"A": STACK + "/c38/A/policy.pt", "M": STACK + "/c37/M/policy.pt",
      "B": STACK + "/c35/B/policy.pt"}[pol]
noise = 0.5 if res["noise"] is not None and res["noise"][1] > 0 else 1.0
print(f"entry: policy {pol}, noise {noise}", file=sys.stderr)
print(ck, noise)
