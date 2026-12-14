"""C44 step 0b (CPU): does policy B react to its goal while stalled? Uses stalls.json (c44_stall_goals.py) and the C37 dump.
States: 2 blocks per stall (1/3 and 2/3 of the way after block 16); normal = 100 random blocks in segments reached in 4-40 blocks.
At each state sample the first block with 16 fixed noise draws (scale 0.5, 10 Euler steps, as the entry) for several goals.
  react  = |mean action(goal A) - mean action(goal B)| / within-goal standard deviation (RMS over the 125 action numbers)
Control: the same ratio between two halves of the draws for the SAME goal (what pure sampling noise gives).
"""
import os as _os; STACK = _os.environ.get("CIS6280_STACK", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "stack"))  # data, checkpoints, runs
import json, sys
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "replan")); sys.path.insert(0, str(R / "cis6280-final-project"))
from gc_policy import load_gc
from steps_to_go import Head
S = STACK + ""; torch.set_num_threads(16)
J = json.load(open(f"{S}/c44/stalls.json")); GG = np.load(f"{S}/c44/stalls_goals.npz"); d = np.load(f"{S}/c37/dump.npz")
off = np.concatenate([[0], np.cumsum(d["lens"])]); row = {s: j for j, s in enumerate(d["scene"].tolist())}
pol, info = load_gc(f"{S}/c35/B/policy.pt", "cpu"); mu, sd = torch.tensor(info["z_mean"]), torch.tensor(info["z_std"])
head = Head([0.] * 192, [1.] * 192); head.load_state_dict(torch.load(f"{S}/heads/tg.pt", map_location="cpu", weights_only=False)["state_dict"]); head.eval()
rng = np.random.default_rng(0)
eps = {e["scene"]: e for e in json.load(open(f"{S}/c37/dump.json"))["episodes"]}
P = []
for s in J["stalls"]:
    hov = s["held"] <= .5 and s["cmax"] == s["count0"] and s["cmin"] >= s["count0"] and s["ground"] == 0
    for t in np.linspace(s["a"] + 16, s["b"] - 1, 4).astype(int)[1:3]:
        P.append(("hover" if hov else "other stall", s["scene"], int(t), s["m"]))
norm = []
for sc, e in eps.items():
    ev = [(t // 5, v) for t, k, v in e["trace"] if k == "g"]
    for (a, m), (b, _) in zip(ev[:-1], ev[1:]):
        if 4 <= b - a <= 40: norm.append(("normal", sc, int(rng.integers(a, b)), m))
P += [norm[i] for i in rng.choice(len(norm), 100, replace=False)]
eps0 = 0.5 * torch.randn(16, 16, 125, generator=torch.Generator().manual_seed(0))
def act(z, g):                                   # [16 draws, 125]; z, g normalised
    x = eps0.clone(); zz = z[None, None].expand(16, 1, -1); gg = None if g is None else g[None].expand(16, -1)
    for s in range(10):
        x = x - 0.1 * pol(zz, x, torch.full((16, 16), 1 - s / 10), gg).float()
    return x[:, 0]
out = []
with torch.no_grad():
    for lab, sc, t, m in P:
        G = torch.from_numpy(GG[str(sc)]); z = torch.from_numpy(d["Z"][off[row[sc]] + t].astype(np.float32))
        h = torch.expm1(head(z[None].expand(len(G), -1), G)).numpy(); c = int(h.argmin())
        zn = (z - mu) / sd; n = lambda g: (g - mu) / sd
        cur = act(zn, n(G[m])); w = cur.std(0).square().mean().sqrt()
        f = lambda a: float((a.mean(0) - cur.mean(0)).square().mean().sqrt() / w)
        zprev = torch.from_numpy(d["Z"][off[row[sc]] + max(t - 4, 0)].astype(np.float32))
        out.append(dict(lab=lab, none=f(act(zn, None)), next=f(act(zn, n(G[m + 1]))) if m + 1 < len(G) else np.nan,
                        prev=f(act(zn, n(G[m - 1]))) if m > 0 else np.nan, near=f(act(zn, n(G[c]))) if c != m else np.nan,
                        noise=float((cur[:8].mean(0) - cur[8:].mean(0)).square().mean().sqrt() / w), std=float(w),
                        h=float(h[m]), c=c - m, move=float((z - zprev).norm()), size=float(cur.mean(0).square().mean().sqrt())))
for lab in ("normal", "hover", "other stall"):
    X = [o for o in out if o["lab"] == lab]; md = lambda k: round(float(np.nanmedian([o[k] for o in X])), 2)
    print(f"{lab:12s} n {len(X):3d} | steps to current goal {md('h')}; nearest is earlier {np.mean([o['c'] < 0 for o in X]):.2f} current {np.mean([o['c'] == 0 for o in X]):.2f} later {np.mean([o['c'] > 0 for o in X]):.2f}"
          f" | action change vs current goal, in draw SDs: no goal {md('none')}, previous {md('prev')}, next {md('next')}, nearest {md('near')} (same goal, two halves {md('noise')})"
          f" | draw SD {md('std')} action size {md('size')} | latent move over 4 blocks {md('move')}")
json.dump(out, open(f"{S}/c44/response.json", "w"))
