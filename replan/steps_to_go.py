"""D105: learned steps-to-go head on the frozen course latent, trained on the kit's teacher latents, then the
pre-registered offline tests E0 (teacher val), E1 (real planner trajectories, eval scenes), E2 (imagined latents).

python steps_to_go.py --latents DIR --index FILE --dump cf60.npz --out DIR ...
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))


class Head(nn.Module):
    def __init__(self, mean, std, d=192, h=512):
        super().__init__()
        self.register_buffer("mu", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(std, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(3 * d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(),
                                 nn.Linear(h, 1))

    def forward(self, z, g):                     # returns predicted log(1 + blocks to go)
        z = (z.float() - self.mu) / self.sd
        g = (g.float() - self.mu) / self.sd
        return self.net(torch.cat([z, g, z - g], -1)).squeeze(-1)


def sample(Z, starts, lens, n, gen, kmax):
    ep = torch.multinomial(lens.float(), n, replacement=True, generator=gen)
    L = lens[ep]
    k = torch.exp(torch.rand(n, generator=gen, device=Z.device) * np.log(kmax)).round().long().clamp(min=1)
    k = torch.minimum(k, L - 1)
    t = (torch.rand(n, generator=gen, device=Z.device) * (L - k).float()).long()
    i0 = starts[ep] + t
    return Z[i0], Z[i0 + k], k


def pinball(pred, target, tau):
    d = target - pred
    return torch.maximum(tau * d, (tau - 1) * d).mean()


def blocks_until_reached(Z, goals, gap, tau):
    m, idx = 0, []
    for t in range(len(Z)):
        while m < len(goals) - 1 and ((Z[t] - goals[m]) ** 2).sum() < tau * gap[m]:
            m += 1
        idx.append(m)
    idx = np.array(idx)
    until = np.full(len(Z), -1)
    for t in range(len(Z)):
        later = np.where(idx[t:] > idx[t])[0]
        if len(later):
            until[t] = later[0]
    return idx, until


def main():
    ap = argparse.ArgumentParser()
    for k in ("latents", "index", "dump", "out", "policy", "world_model", "goals"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--kmax", type=int, required=True)
    ap.add_argument("--tau_q", type=float, required=True)
    ap.add_argument("--extra", default="", help="npz dump of planner trajectories to mix into training (D107)")
    ap.add_argument("--extra_frac", type=float, default=0.0)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    meta = json.load(open(Path(a.latents) / "latents.json"))
    eps = json.load(open(a.index))["episodes"]
    Zall = torch.from_numpy(np.array(np.memmap(Path(a.latents) / "latents.f16", np.float16, "r",
                                               shape=(meta["frames"], meta["dim"])))).to(dev)
    split = {s: [e for e in eps if e["split"] == s] for s in ("train", "val")}
    st = {s: torch.tensor([e["start"] for e in v], device=dev) for s, v in split.items()}
    ln = {s: torch.tensor([e["length"] for e in v], device=dev) for s, v in split.items()}
    head = Head(meta["mean"], meta["std"]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    gen = torch.Generator(device=dev).manual_seed(0)
    vgen = torch.Generator(device=dev).manual_seed(1)
    zv, gv, kv = sample(Zall, st["val"], ln["val"], 20000, vgen, a.kmax)
    if a.extra:
        X = np.load(a.extra)
        Zx = torch.from_numpy(X["Z"]).to(dev)
        lx = torch.tensor(X["lens"], device=dev)
        sx = torch.cat([torch.zeros(1, device=dev, dtype=torch.long), torch.cumsum(lx, 0)[:-1]])
        print(f"extra planner data: {len(lx)} episodes, {int(lx.sum())} latents, mixed at {a.extra_frac}", flush=True)
    t0 = time.time()
    for step in range(a.steps + 1):
        if step % 2000 == 0:
            with torch.no_grad():
                pv = head(zv, gv)
                vl = pinball(pv, torch.log1p(kv.float()), a.tau_q).item()
                rho = spearmanr(pv.cpu().numpy(), kv.cpu().numpy()).statistic
                plain = spearmanr(((zv.float() - gv.float()) ** 2).sum(-1).cpu().numpy(), kv.cpu().numpy()).statistic
            print(f"step {step}: val pinball {vl:.4f}, E0 Spearman head {rho:.3f} (plain distance {plain:.3f}), "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
        if step == a.steps:
            break
        nx = int(a.batch * a.extra_frac) if a.extra else 0
        z, g, k = sample(Zall, st["train"], ln["train"], a.batch - nx, gen, a.kmax)
        if nx:
            z2, g2, k2 = sample(Zx, sx, lx, nx, gen, a.kmax)
            z, g, k = torch.cat([z, z2]), torch.cat([g, g2]), torch.cat([k, k2])
        loss = pinball(head(z, g), torch.log1p(k.float()), a.tau_q)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=head.state_dict(), args=vars(a)), Path(a.out) / "head.pt")
    del Zall
    torch.cuda.empty_cache()

    # E1 / E2 on our planner trajectories (eval scenes), subgoal latents re-encoded with the WM
    import lockstep as L
    ra = argparse.Namespace(policy=a.policy, world_model=a.world_model, goals=a.goals, candidates=16, generate=16,
                            n_steps=10, tau=0.25, target_count=4, horizon=1795, resolution=128, threads=1, record=0)
    R = L.Runner(ra)
    D = np.load(a.dump)
    off = np.concatenate([[0], np.cumsum(D["lens"])])
    rows = []
    for i in range(len(D["lens"])):
        s = int(D["scene"][i]); row = R.grow[s]
        goals = R.encode(np.asarray(R.gd["sub_frames"][row, : R.gd["sub_count"][row]])).double().cpu().numpy()
        init = R.encode(np.asarray(R.gd["init_frames"][row])[None]).double().cpu().numpy()
        gap = ((goals - np.concatenate([init, goals[:-1]])) ** 2).sum(-1)
        Z = D["Z"][off[i]:off[i + 1]].astype(np.float64)
        ZH = D["ZH"][off[i]:off[i + 1]].astype(np.float64)
        idx, until = blocks_until_reached(Z, goals, gap, 0.25)
        ok = until >= 0
        G = goals[idx]
        with torch.no_grad():
            hz = head(torch.tensor(Z, device=dev), torch.tensor(G, device=dev)).cpu().numpy()
            hzh = head(torch.tensor(np.nan_to_num(ZH), device=dev), torch.tensor(G, device=dev)).cpu().numpy()
        for t in np.where(ok)[0]:
            im = not np.isnan(ZH[t]).any()
            rows.append((until[t], ((Z[t] - G[t]) ** 2).sum(), hz[t], ((ZH[t] - G[t]) ** 2).sum() if im else np.nan,
                         hzh[t] if im else np.nan))
    r = np.array(rows, dtype=float)
    im = ~np.isnan(r[:, 3])
    res = dict(E1_plain=spearmanr(r[:, 1], r[:, 0]).statistic, E1_head=spearmanr(r[:, 2], r[:, 0]).statistic,
               E2_plain=spearmanr(r[im, 3], r[im, 0]).statistic, E2_head=spearmanr(r[im, 4], r[im, 0]).statistic,
               n_real=int(len(r)), n_imagined=int(im.sum()))
    res = {k: float(v) for k, v in res.items()}
    print(json.dumps(res, indent=1))
    passed = (res["E1_head"] >= 0.55 and res["E2_head"] >= 0.50 and res["E1_head"] >= res["E1_plain"] + 0.15
              and res["E2_head"] >= res["E2_plain"] + 0.15)
    print("PASS -> closed loop" if passed else "FAIL -> stop")
    json.dump(dict(res, passed=passed), open(Path(a.out) / "offline.json", "w"), indent=1)


if __name__ == "__main__":
    main()
