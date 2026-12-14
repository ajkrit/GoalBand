"""C37: goal distances the band policy faces in closed loop -> training offset distribution.
For every tick (block) of every episode in a lockstep dump: active subgoal (from the episode trace), steps-to-go head
estimate d = expm1(head(z_t, g_active)) in blocks. Histogram of round(d) on k = 1..K (values above K lumped into K,
below 1 into 1) -> --out (.npy probability vector). Prints a summary, also split by successful / failed episodes.
Usage: python analysis/c37_hist.py --dump D.npz --run R.json --goals goals.npz --world_model wm.pt --head tg.pt
       --rule gcB_nosearch --K 64 --out hist.npy   (GPU for encoding the subgoal pictures; set CUDA_VISIBLE_DEVICES)"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("CIS6280_KIT", str(R / "cis6280-final-project"))); sys.path.insert(0, str(R / "replan"))
from assignment.training.training.jepa import amp_dtype, load_model  # noqa: E402
from steps_to_go import Head  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("dump", "run", "goals", "world_model", "head", "rule", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--K", type=int, required=True)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
d = np.load(a.dump)
eps = {(e["scene"], e["rule"]): e for e in json.load(open(a.run))["episodes"]}
gd = np.load(a.goals); grow = {s: i for i, s in enumerate(gd["seeds"].tolist())}
wm, _ = load_model(a.world_model, dev)
ck = torch.load(a.head, map_location=dev, weights_only=False)
head = Head([0.0] * 192, [1.0] * 192).to(dev); head.load_state_dict(ck["state_dict"]); head.eval()
off = np.concatenate([[0], np.cumsum(d["lens"])])
allk, succ = [], []
with torch.no_grad():
    for j, (scene, rule) in enumerate(zip(d["scene"].tolist(), d["rule"].tolist())):
        if rule != a.rule:
            continue
        e = eps[(scene, rule)]
        i = grow[scene]
        frames = torch.from_numpy(np.ascontiguousarray(gd["sub_frames"][i, : gd["sub_count"][i]])).to(dev)[:, None]
        with torch.autocast(dev, amp_dtype() if dev == "cuda" else torch.bfloat16):
            G = wm.encode(frames)[:, 0].float()
        Z = torch.from_numpy(d["Z"][off[j]:off[j + 1]].astype(np.float32)).to(dev)
        ev = sorted((t, v) for t, k, v in e["trace"] if k == "g")
        steps = np.arange(len(Z)) * 5                     # tick t is processed at control step 5 t
        idx = np.zeros(len(Z), int)
        for t, v in ev:
            idx[steps >= t] = v
        dist = torch.expm1(head(Z, G[torch.from_numpy(idx).to(dev)])).cpu().numpy()
        allk.append(dist); succ.append(np.full(len(dist), bool(e["success"])))
k = np.concatenate(allk); s = np.concatenate(succ)
kr = np.clip(np.rint(k), 1, a.K).astype(int)
p = np.bincount(kr, minlength=a.K + 1)[1:] / len(kr)
np.save(a.out, p)
q = lambda x: np.percentile(x, [10, 25, 50, 75, 90]).round(1).tolist()
print(json.dumps(dict(episodes=len(allk), ticks=len(k), mean=float(k.mean()), quantiles_10_25_50_75_90=q(k),
                      share_below_1=float((k < 0.5).mean()), share_above_24=float((k > 24).mean()),
                      share_above_K=float((k > a.K).mean()), success_ticks_quantiles=q(k[s]) if s.any() else None,
                      failure_ticks_quantiles=q(k[~s]) if (~s).any() else None,
                      hist_mean=float((np.arange(1, a.K + 1) * p).sum()))))
