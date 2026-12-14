"""C44 step 0 (CPU): where is the robot relative to the subgoal sequence while it is stalled?
Input: the C37 dump (policy B, no search, no noise scaling, scenes 1-100 x seed 0; latent at every block).
Stall = active subgoal m unchanged for >= 80 blocks. For each stall, over its blocks after the first 16:
  ratio  = |z - g_m|^2 / gap_m   (the kit moves on when this is < 0.25)
  h(m+j) = steps-to-go head estimate (blocks) to subgoal m+j
Reference: segments where the subgoal was reached normally (4-40 blocks).
Usage: CUDA_VISIBLE_DEVICES= python analysis/c44_stall_goals.py <out.json>"""
import os as _os; STACK = _os.environ.get("CIS6280_STACK", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "stack"))  # data, checkpoints, runs
import json, os, sys
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("CIS6280_KIT", str(R / "cis6280-final-project"))); sys.path.insert(0, str(R / "replan"))
from assignment.training.training.jepa import load_model
from steps_to_go import Head
S = STACK + ""
torch.set_num_threads(8)
d = np.load(f"{S}/c37/dump.npz"); eps = {e["scene"]: e for e in json.load(open(f"{S}/c37/dump.json"))["episodes"]}
gd = np.load(R / "data/dataset/goals/scripted-val300-every80/goals.npz"); grow = {s: i for i, s in enumerate(gd["seeds"].tolist())}
wm, _ = load_model(str(R / "data/checkpoints/jepa/smwm-c3/model.pt"), "cpu")
head = Head([0.] * 192, [1.] * 192); head.load_state_dict(torch.load(f"{S}/heads/tg.pt", map_location="cpu", weights_only=False)["state_dict"]); head.eval()
off = np.concatenate([[0], np.cumsum(d["lens"])]); st, ok, agree = [], [], []
Gs = {}
with torch.no_grad():
    for j, scene in enumerate(d["scene"].tolist()):
        i = grow[scene]; e = eps[scene]
        fr = np.concatenate([gd["init_frames"][i][None], gd["sub_frames"][i, :gd["sub_count"][i]]])
        G = wm.encode(torch.from_numpy(np.ascontiguousarray(fr))[:, None])[:, 0].float()
        gap = (G[1:] - G[:-1]).square().sum(-1); G = G[1:]; Gs[scene] = G.numpy()
        Z = torch.from_numpy(d["Z"][off[j]:off[j + 1]].astype(np.float32)); C = d["C"][off[j]:off[j + 1]]
        idx = np.zeros(len(Z), int)
        for t, k, v in e["trace"]:
            if k == "g": idx[np.arange(len(Z)) * 5 >= t] = v
        D2 = torch.cdist(Z, G).square(); m = 0; chk = []
        for t in range(len(Z)):                           # recompute the kit's rule as a check on latents and goals
            while m < len(G) - 1 and D2[t, m] < 0.25 * gap[m]: m += 1
            chk.append(m)
        agree.append(np.mean(np.array(chk) == idx))
        H = torch.expm1(torch.stack([head(Z, g[None].expand(len(Z), -1)) for g in G], 1)).numpy()
        cuts = [0] + [t for t in range(1, len(Z)) if idx[t] != idx[t - 1]] + [len(Z)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            m = idx[a]; r = (D2[a:b, m] / gap[m]).numpy()
            rec = dict(scene=scene, m=int(m), last=bool(m == len(G) - 1), n=int(b - a), end=bool(b == len(Z)), success=bool(e["success"]))
            if b - a >= 80:
                w = slice(a + 16, b); h = H[w]; med = np.median(h, 0)
                rec.update(rmin=float(r[16:].min()), rmed=float(np.median(r[16:])), hm=float(med[m]), hmin=float(h[:, m].min()),
                           hnext=float(med[m + 1]) if m + 1 < len(G) else None,
                           closest=int(med.argmin() - m), closest_h=float(med.min()),
                           passed=float((h[:, m + 1] < h[:, m]).mean()) if m + 1 < len(G) else None,
                           held=float((C[w, 0] > 0).mean()), ground=int(C[w, 1].max()),
                           count0=int(C[a, 2]), cmin=int(C[a:b, 2].min()), cmax=int(C[a:b, 2].max()), a=int(a), b=int(b))
                st.append(rec)
            elif 4 <= b - a <= 40 and b < len(Z):
                rec.update(r0=float(r[0]), h0=float(H[a, m]), hmin=float(H[a:b, m].min()), rlast=float(r[-1])); ok.append(rec)
print(f"check: recomputed subgoal index equals the logged one in {np.mean(agree):.4f} of blocks")
q = lambda x: np.round(np.percentile(x, [10, 50, 90]), 2).tolist()
print(f"stalls {len(st)} in {len({s['scene'] for s in st})} episodes ({sum(s['last'] for s in st)} on the last subgoal); normal segments {len(ok)}")
print("normal: head at start", q([s["h0"] for s in ok]), " closest head", q([s["hmin"] for s in ok]), " ratio at start", q([s["r0"] for s in ok]))
def show(nm, X):
    if not X: return
    N = [s for s in X if s["hnext"] is not None]
    print(f"{nm}: n {len(X)}, until end {np.mean([s['end'] for s in X]):.2f}\n   ratio min {q([s['rmin'] for s in X])} median {q([s['rmed'] for s in X])} (reached < 0.25)"
          f"\n   near miss (min ratio < 0.35) {np.mean([s['rmin'] < .35 for s in X]):.2f}"
          f"\n   head to current: median {q([s['hm'] for s in X])}, closest {q([s['hmin'] for s in X])}"
          + (f"\n   head to next {q([s['hnext'] for s in N])}; next closer than current for most of the stall {np.mean([s['passed'] > .5 for s in N]):.2f}" if N else "")
          + f"\n   nearest subgoal in the whole sequence (relative index): earlier {np.mean([s['closest'] < 0 for s in X]):.2f}, current {np.mean([s['closest'] == 0 for s in X]):.2f}, later {np.mean([s['closest'] > 0 for s in X]):.2f}; its head distance {q([s['closest_h'] for s in X])}")
fell = [s for s in st if s["cmin"] < s["count0"] or s["ground"] > 0]; rest = [s for s in st if s not in fell]
hov = [s for s in rest if s["held"] <= .5 and s["cmax"] == s["count0"]]
show("all stalls", st); show("tower lost a box / box on the floor", fell); show("hovering (empty hand, count unchanged)", hov)
show("other", [s for s in rest if s not in hov])
json.dump(dict(stalls=st, normal=ok), open(sys.argv[1], "w")); np.savez(sys.argv[1].replace(".json", "_goals.npz"), **{str(k): v for k, v in Gs.items()})
