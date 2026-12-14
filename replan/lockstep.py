"""One-process lockstep evaluator for the CIS 6280 stacking task (course kit path in $CIS6280_KIT).

Runs many episodes side by side: every block (5 control steps) all live episodes are rendered and
encoded in one batch, all episodes that need a plan share one batched policy-sampling + world-model
call, and physics runs in a small thread pool inside this process. Per-episode random streams are
the kit's (torch.Generator('cuda') seeded with scene_seed + 1e6 * sample_seed, used only for the
policy's initial noise), so results should match assignment.training.planning.evaluate.

Rules (JSON, one per --rules entry):
  {"name": "e1", "execute": 1}                        fixed interval (kit baseline = execute 1)
  {"name": "trig", "signal": "grad", "thr": 0.3}     reuse the cached 16-block chunk until the
                                                       signal exceeds thr, the subgoal changes, or
                                                       the chunk runs out
  {"name": "nop", "candidates": 1, "execute": 1}      no-planning row (one policy sample)
  {"name": "x", "score": "lookahead", "w": 0.5, ...}   learned scores (--head): head, split (delta), lookahead (w); levers
                                                       (C30, as replan/agents.py): noise, path, consensus, prev, rollout
  {"name": "r", "rewind": true, "kick": 1.0, "stuck": 32}  C41: every 32 calls on one subgoal, rewind to the subgoal after the
                                                       best-matching earlier picture; noise "kick" while stuck (>= 32 calls)
  {"name": "gcF", "policy": "<ckpt>", ...}            C35: sample candidates from another policy checkpoint; a
                                                       goal-conditioned one (replan/gc_policy.py, info gc=True) gets
                                                       the active subgoal's normalised latent
plan_s / enc_s per episode = its chunk's planning / render+encode time over the chunk's episodes: compute ratios between
rules are valid when every chunk holds one rule with equal episode counts (chunk = scenes).
--record: at every tick that reuses a cached chunk, store the trigger signals (size, J_obs, J_pred,
grad, grad_raw, dz, du) for threshold setting, without changing behaviour.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.environ.get("CIS6280_KIT", str(Path(__file__).resolve().parents[1] / "cis6280-final-project")))
from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE  # noqa: E402
from assignment.training.data.signals import hand_point, scene_split  # noqa: E402
from assignment.training.data.task import StackTaskEnv, TaskConfig  # noqa: E402
from assignment.training.training.jepa import amp_dtype, load_model  # noqa: E402
from assignment.training.training.policy import load_policy  # noqa: E402

DEV = "cuda"


class Ep:
    def __init__(self, scene, rule, sample_seed, goals, init_frame, task, res):
        self.scene, self.rule = scene, rule
        self.gen = torch.Generator(DEV).manual_seed(int(scene + 1_000_000 * sample_seed))
        self.env = StackTaskEnv(task, scene)
        self.env.reset(("init", scene))
        self.env.env.resolution = res
        self.goal_frames, self.init_frame = goals, init_frame
        self.frames, self.history, self.executed, self.queue = [], [], [], []
        self.index, self.done, self.steps, self.calls = 0, False, 0, 0
        self.max_placed, self.first_placement, self.ground, self.success, self.info = 0, None, 0, False, {}
        self.plan = None
        self.trace = []                                # C33: (step, "g", subgoal index) / (step, "p", boxes placed) at each change
        self.on_goal, self.flat_run, self.coarse_left, self.coarse_target = 0, 0, 0, None   # C34: two-level planner state
        self.signals = []
        self.reuse_since_plan = 0
        self.dz = self.du = 0.0
        self.cfgen = torch.Generator(DEV).manual_seed(int(scene + 1_000_000 * sample_seed + 500_000))
        self.Z, self.ZH, self.C = [], [], []          # per tick: observed latent, imagined latent, contacts
        self.S, self.F = [], []                        # --states: per block physical state; every 10th block's frame
        self.script, self.takeovers = None, []         # C41: scripted demonstrator in control (privileged ceiling arm)
        self.RZ, self.RA, self.RF = [], [], []         # C42 --rescue: per block latent, raw executed block, demonstrator flag


def check_egl_matches_cuda():
    """EGL device ids do not follow nvidia-smi order on this machine (GPU 3 = EGL 0). Refuse to run
    unless MUJOCO_EGL_DEVICE_ID renders on the physical card named by CUDA_VISIBLE_DEVICES.
    The EGL -> PCI lookup runs in a subprocess without CUDA_VISIBLE_DEVICES (CUDA ordinals otherwise shift)."""
    import os
    import subprocess
    code = (
        "import ctypes,sys\n"
        "from mujoco.egl import egl_ext as E\n"
        "from OpenGL import EGL\n"
        "dev=E.eglQueryDevicesEXT()[int(sys.argv[1])]\n"
        "fn=EGL.eglGetProcAddress(b'eglQueryDeviceAttribEXT')\n"
        "q=ctypes.CFUNCTYPE(ctypes.c_uint,ctypes.c_void_p,ctypes.c_int,ctypes.POINTER(ctypes.c_long))"
        "(ctypes.cast(fn,ctypes.c_void_p).value)\n"
        "v=ctypes.c_long(-1); assert q(ctypes.cast(dev,ctypes.c_void_p).value,0x323A,ctypes.byref(v))\n"
        "cu=ctypes.CDLL('libcuda.so.1'); cu.cuInit(0); h=ctypes.c_int(); b=ctypes.create_string_buffer(32)\n"
        "assert cu.cuDeviceGet(ctypes.byref(h),int(v.value))==0 and cu.cuDeviceGetPCIBusId(b,32,h)==0\n"
        "print(b.value.decode())\n")
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    egl_bus = subprocess.run([sys.executable, "-c", code, os.environ["MUJOCO_EGL_DEVICE_ID"]], env=env,
                             capture_output=True, text=True, check=True).stdout.strip().lower()
    smi_bus = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader", "-i",
                              os.environ["CUDA_VISIBLE_DEVICES"]], capture_output=True, text=True,
                             check=True).stdout.strip().lower()
    if egl_bus[-12:] != smi_bus[-12:]:
        raise SystemExit(f"EGL device renders on {egl_bus}, CUDA device is {smi_bus}: refusing to run")
    print(f"render and compute on {egl_bus}", flush=True)


def scene_list(start, n, split="val"):
    out, s = [], start
    while len(out) < n:
        if scene_split(s) == split:
            out.append(s)
        s += 1
    return out


class Runner:
    def __init__(self, a):
        self.a = a
        self.policy, info = load_policy(a.policy, DEV)
        self.wm, _ = load_model(a.world_model, DEV)
        self.amp = amp_dtype()
        self.z_mean = torch.tensor(info["z_mean"], device=DEV)
        self.z_std = torch.tensor(info["z_std"], device=DEV)
        self.a_mean = np.asarray(info["action_mean"], np.float32)
        self.a_std = np.asarray(info["action_std"], np.float32)
        self.a_mean_t = torch.tensor(self.a_mean, device=DEV)
        self.a_std_t = torch.tensor(self.a_std, device=DEV)
        self.ctx = self.wm.cfg.context
        self.pctx = self.policy.cfg.context
        self.policies = {}                                          # C35: rule key "policy" -> (model, goal-conditioned)
        g = np.load(a.goals)
        self.gd = {k: g[k] for k in g.files}
        self.grow = {s: i for i, s in enumerate(self.gd["seeds"].tolist())}
        self.task = TaskConfig(target_count=a.target_count, horizon=a.horizon, terminate_on_ground=False)
        self.pool = ThreadPoolExecutor(a.threads)
        self.t_plan = self.t_sig = self.t_sim = self.t_enc = self.t_cf = 0.0

    def ac(self):
        return torch.autocast("cuda", self.amp)

    @torch.no_grad()
    def encode(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(DEV)[:, None]
        with self.ac():
            return self.wm.encode(x)[:, 0].float()

    def new_ep(self, scene, rule, sample_seed):
        i = self.grow[scene]
        goals = self.gd["sub_frames"][i, : self.gd["sub_count"][i]]
        e = Ep(scene, rule, sample_seed, goals, self.gd["init_frames"][i], self.task, self.a.resolution)
        e.goals = self.encode(np.asarray(goals))
        prev = torch.cat([self.encode(np.asarray(e.init_frame)[None]), e.goals[:-1]])
        e.gap = (e.goals - prev).square().sum(-1)
        return e

    def goal_index(self, e, z):
        while e.index < len(e.goals) - 1 and (z - e.goals[e.index]).square().sum() < self.a.tau * e.gap[e.index]:
            e.index += 1
        return e.index

    def past_acts(self, e):
        return e.executed[len(e.executed) - len(e.frames) + 1:] if len(e.frames) > 1 else []

    def get_policy(self, path):
        if path is None:                                            # the main policy (--policy)
            return self.policy, False
        if path not in self.policies:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            if ck["info"].get("gc"):
                from gc_policy import load_gc
                pol, info = load_gc(path, DEV)
            else:
                pol, info = load_policy(path, DEV)
            assert pol.cfg.context == self.pctx and pol.cfg.action_dim == self.policy.cfg.action_dim, path
            mine = dict(z_mean=self.z_mean.cpu().numpy(), z_std=self.z_std.cpu().numpy(),
                        action_mean=self.a_mean, action_std=self.a_std)
            for k, v in mine.items():                               # same normalisation as the main policy
                assert np.allclose(np.asarray(info[k], np.float32), v), (path, k)
            self.policies[path] = (pol, bool(info.get("gc")))
        return self.policies[path]

    def goal_target(self, e):
        """Index of the subgoal the planner currently aims at (the coarse target during a C34 coarse phase)."""
        return e.coarse_target if getattr(e, "coarse_left", 0) > 0 else e.index

    # ------------------------------------------------------------------ planning (batched)
    @torch.no_grad()
    def sample_and_rollout(self, eps, gens, track=False):
        """Policy candidates (noise from each episode's generator) and their WM rollouts.
        Returns per-episode blocks [n, gen, A] and predicted latents [n, gen, D] (None if n == 1)."""
        gen = self.a.generate
        zs, xs, ns = [], [], []
        for e, g in zip(eps, gens):
            n = e.rule.get("candidates", self.a.candidates)
            if "stuck_candidates" in e.rule and e.on_goal >= e.rule.get("stuck", 32):   # C41: search only while stuck
                n = int(e.rule["stuck_candidates"])
            pctx = [e.history[0]] * (self.pctx - len(e.history)) + e.history
            zs.append(torch.stack(pctx)[None].expand(n, -1, -1))
            stuck = "kick" in e.rule and e.on_goal >= e.rule.get("stuck", 32)   # C41: full noise while stuck
            xs.append(float(e.rule["kick"] if stuck else e.rule.get("noise", 1.0)) *   # C30: noise lever (1.0 = the kit's draw, exact)
                      torch.randn(n, gen, self.policy.cfg.action_dim, device=DEV, generator=g))
            ns.append(n)
        # policy.sample's Euler loop (lag 0), batched over episodes; noise drawn per episode above.
        # C35: one batch per policy (rule key "policy"); with no such key there is one group = the original batch.
        offset = torch.arange(gen, device=DEV) * 0                  # lag 0, same arithmetic as policy.sample
        # C43: group also by rule keys "guidance" (classifier-free guidance on the goal) and "n_steps" (Euler steps)
        keys = [(e.rule.get("policy"), float(e.rule.get("guidance", 1.0)), int(e.rule.get("n_steps", self.a.n_steps))) for e in eps]
        blocks, x0hs = [None] * len(eps), [None] * len(eps)
        for key in dict.fromkeys(keys):
            idx = [i for i, k in enumerate(keys) if k == key]
            pol, is_gc = self.get_policy(key[0])
            gam, n_steps = key[1], key[2]
            z, x = torch.cat([zs[i] for i in idx]), torch.cat([xs[i] for i in idx])
            gz = None
            if is_gc:
                gz = torch.cat([((eps[i].goals[self.goal_target(eps[i])] - self.z_mean) / self.z_std)[None]
                                .expand(ns[i], -1) for i in idx])
            x0h = []
            for s in range(n_steps):
                t_now = (1 - (s - offset) / n_steps).clamp(0, 1)
                t_next = (1 - (s + 1 - offset) / n_steps).clamp(0, 1)
                tt = t_now.expand(len(z), gen)
                v = (pol(z, x, tt, gz) if is_gc else pol(z, x, tt)).float()
                if is_gc and gam != 1.0:                            # C43: v = v_no-goal + gamma (v_goal - v_no-goal)
                    vu = pol(z, x, tt).float()
                    v = vu + gam * (v - vu)
                if track:                                          # denoising estimate of the first block (DVAC)
                    x0h.append((x - t_now[None, :, None] * v)[:, 0])
                x = x + (t_next - t_now)[None, :, None] * v
            for i, b in zip(idx, torch.split(x, [ns[i] for i in idx])):
                blocks[i] = b
            if track:
                for i, b in zip(idx, torch.split(torch.stack(x0h, 1), [ns[i] for i in idx])):
                    x0hs[i] = b
        self._x0h = x0hs if track else None
        for i, e in enumerate(eps):                                 # C30: prev lever, the shifted previous plan as one more candidate
            if e.rule.get("prev") and getattr(e, "prev_chunk", None) is not None:
                blocks[i] = torch.cat([blocks[i], e.prev_chunk[None].to(blocks[i].dtype)], 0)
                ns[i] += 1
        # world-model scoring, grouped by context length and rollout length (C30: rollout lever)
        groups = {}
        for i, e in enumerate(eps):
            if ns[i] > 1:
                groups.setdefault((len(e.frames), int(e.rule.get("rollout") or gen)), []).append(i)
        preds = [None] * len(eps)
        for (_, k), idx in groups.items():
            ctxs, acts = [], []
            for i in idx:
                e, n = eps[i], ns[i]
                past = self.past_acts(e)
                ac = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks[i]], 1) if past else blocks[i]
                ctxs.append(torch.stack(e.frames)[None].expand(n, -1, -1))
                acts.append(ac)
            with self.ac():
                pred = self.wm.rollout(torch.cat(ctxs), self.wm.action_encoder(torch.cat(acts)), k)
            for k, p in enumerate(torch.split(pred.float(), [ns[i] for i in idx])):
                preds[idx[k]] = p
        return blocks, preds

    @torch.no_grad()
    def select(self, e, pred):
        """The candidate rule; identical to replan.agents.ScoredPlanningAgent._select (check_c30.py).
        plain / head / split (C18) / lookahead (C20), plus the C22-C23 levers path and consensus."""
        ti = self.goal_target(e)                                   # C34: the coarse target while a coarse phase runs
        r, g = e.rule, e.goals[ti]
        zf = pred[:, -1]
        dist = (zf - g).square().sum(-1)
        score = r.get("score", "plain")
        if score == "plain":
            return int(dist.argmin())
        if score == "split":
            h = self.head(zf, g.expand_as(zf))
            return int(torch.where(h <= h.min() + float(r["delta"]), dist, torch.full_like(dist, float("inf"))).argmin())
        assert score in ("head", "lookahead"), score
        if r.get("path"):
            hs = torch.expm1(self.head(pred, g.expand_as(pred)))
            t = torch.arange(1, pred.shape[1] + 1, device=pred.device, dtype=hs.dtype)
            sc = (t + hs).min(1).values
        else:
            sc = torch.expm1(self.head(zf, g.expand_as(zf)))
        c = r.get("coarse")
        if c and "flat" in c and e.coarse_left == 0:          # C34: fine level uninformative = score spread below the head's resolution
            h = self.head(zf, g.expand_as(zf))
            e.flat_run = e.flat_run + 1 if float(h.max() - h.min()) < float(c["flat"]) else 0
        if score == "lookahead" and ti + 1 < len(e.goals):
            sc = sc + float(r["w"]) * torch.expm1(self.head(zf, e.goals[ti + 1].expand_as(zf)))
        K = int(r.get("consensus", 0))
        if K > 1 and len(sc) > 1:
            top = torch.topk(-sc, min(K, len(sc))).indices
            z = zf[top]
            return int(top[(z[:, None] - z[None]).square().sum(-1).sum(1).argmin()])
        return int(sc.argmin())

    def two_level(self, e):
        """C34, once per planning call. patience P: force the next subgoal after P calls on one subgoal (Team 06's rule,
        the control). coarse {stall, skip, hold[, flat, flat_n]}: when the fine level stalls (stall calls on one subgoal,
        or flat_n consecutive calls with candidate score spread < flat), plan toward subgoal index + skip for at most
        hold calls; reaching it (run_chunk) continues from there, expiry moves on one subgoal (target - 1)."""
        r, last = e.rule, len(e.goals) - 1
        e.on_goal += 1
        S = r.get("stuck", 32)
        if r.get("rewind") and e.on_goal % S == 0 and e.index > 0:      # C41: every S calls stuck on one subgoal, look back
            d = (e.goals[:e.index] - e.zprev).square().sum(-1)          # current view vs every earlier subgoal picture
            j = int(d.argmin())
            if j + 1 < e.index:                                        # an earlier picture matches best -> aim at the one after it
                e.index = j + 1; e.on_goal = e.flat_run = 0; e.trace.append((e.steps, "rewind", e.index))
        if r.get("takeover") and e.script is None and e.on_goal >= S:  # C41 ceiling: the kit's scripted demonstrator takes over
            self.start_takeover(e)
        P = r.get("patience")
        if P and e.on_goal > P and e.index < last:
            e.index += 1; e.on_goal = e.flat_run = 0; e.trace.append((e.steps, "force", e.index))
        c = r.get("coarse")
        if not c:
            return
        if e.coarse_left > 0:
            e.coarse_left -= 1
            if e.coarse_left == 0:
                e.index = max(e.index, e.coarse_target - 1); e.on_goal = e.flat_run = 0
                e.trace.append((e.steps, "c_expire", e.index))
        elif e.index < last and (e.on_goal >= c["stall"] or ("flat" in c and e.flat_run >= c["flat_n"])):
            e.coarse_target, e.coarse_left = min(e.index + c["skip"], last), int(c["hold"])
            e.trace.append((e.steps, "c_start", e.coarse_target))

    @torch.no_grad()
    def plan(self, eps):
        t0 = time.time()
        gen = self.a.generate
        blocks, preds = self.sample_and_rollout(eps, [e.gen for e in eps])
        for i, e in enumerate(eps):
            self.two_level(e)
            best, pbest = 0, None
            if preds[i] is not None:
                best = self.select(e, preds[i])
                pbest = preds[i][best]
            b = blocks[i][best]
            ex = e.rule.get("execute", gen)
            if e.rule.get("prev"):                                  # C30: keep the rest of the chosen chunk, last block repeated
                rest = b[ex:]
                e.prev_chunk = torch.cat([rest, rest[-1:].expand(ex, *rest.shape[1:])], 0)
            raw = np.clip(b[:ex].cpu().numpy() * self.a_std + self.a_mean, -1, 1)
            e.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
            e.calls += 1
            e.reuse_since_plan = 0
            e.plan = dict(blocks=b, pred=pbest, frames=list(e.frames), past=self.past_acts(e),
                          index=e.index, goal=e.goals[e.index])
        self.t_plan += time.time() - t0

    @torch.no_grad()
    def counterfactual(self, eps):
        """Ground truth for a trigger: how much better is a fresh plan than continuing the cached one?
        Fresh candidates from a separate per-episode generator (behaviour unchanged); compared with the
        cached suffix at the same absolute time (plan time + generate blocks) and the current subgoal."""
        t0 = time.time()
        gen = self.a.generate
        blocks, preds = self.sample_and_rollout(eps, [e.cfgen for e in eps], track=True)
        out = []
        for i, e in enumerate(eps):
            j = e.reuse_since_plan
            g = e.goals[e.index]
            dn = (preds[i][:, gen - j - 1] - g).square().sum(-1)            # fresh plans at the cached end time
            first = blocks[i][:, 0]                                          # fresh first blocks [n, A]
            nxt = e.plan["blocks"][j]                                        # cached next block [A]
            dist = (first - nxt).norm(dim=-1)
            var = first.var(0)
            ends = preds[i][:, -1]
            out.append(dict(J_new_best=float(dn.min()), J_new_med=float(dn.median()),
                            J_new_full=float((preds[i][:, -1] - g).square().sum(-1).min()),
                            policy_var=float(var.mean()), policy_logdet=float(torch.log(var + 1e-6).sum()),
                            bid_min=float(dist.min()), bid_mean=float(dist.mean()),
                            dvac=float(self._x0h[i].var(1).mean()),
                            end_spread=float(ends.var(0).sum())))
        self.t_cf += time.time() - t0
        return out

    # ------------------------------------------------------------------ trigger signals (batched)
    def _J_and_grad(self, frames, past, prefix, suffix, steps, goal):
        """J = ||final predicted latent - goal||^2 for context frames, past executed blocks, a fixed
        prefix of planned blocks and the suffix (requires grad). Batched over the leading dim."""
        S = suffix.clone().requires_grad_(True)
        acts = torch.cat([t for t in (past, prefix) if t is not None] + [S], 1)
        with self.ac():
            emb = self.wm.action_encoder(acts)
            hist = frames
            for _ in range(steps):
                w = hist[:, -self.ctx:]
                first = hist.size(1) - w.size(1)
                p = self.wm.predict(w, emb[:, first:first + w.size(1)])[:, -1:]
                hist = torch.cat([hist, p], 1)
        J = (hist[:, -1].float() - goal).square().sum(-1)
        (gS,) = torch.autograd.grad(J.sum(), S)
        return J.detach(), gS.float()

    def signals(self, eps, zs):
        """For episodes reusing a cached chunk: size, J_obs, J_pred, projected gradient change."""
        t0 = time.time()
        gen = self.a.generate
        out = [None] * len(eps)
        groups = {}
        for i, e in enumerate(eps):
            j = e.reuse_since_plan          # blocks executed since the plan
            key = (j, len(e.frames), len(e.plan["frames"]), len(self.past_acts(e)), len(e.plan["past"]))
            groups.setdefault(key, []).append(i)
        for (j, nf, npf, npa, nppa), idx in groups.items():
            E = [eps[i] for i in idx]
            suf = torch.stack([e.plan["blocks"][j:] for e in E])
            goal = torch.stack([e.plan["goal"] for e in E])
            # observed branch: current real context, executed blocks, cached suffix
            fo = torch.stack([torch.stack(e.frames) for e in E])
            pa = torch.stack([torch.stack(self.past_acts(e)) for e in E]) if npa else None
            Jo, go = self._J_and_grad(fo, pa, None, suf, gen - j, goal)
            # predicted branch: planning-time context, planned prefix, same suffix (= cached plan)
            fp = torch.stack([torch.stack(e.plan["frames"]) for e in E])
            ppa = torch.stack([torch.stack(e.plan["past"]) for e in E]) if nppa else None
            pre = torch.stack([e.plan["blocks"][:j] for e in E])
            Jp, gp = self._J_and_grad(fp, ppa, pre, suf, gen, goal)
            raw = suf * self.a_std_t + self.a_mean_t
            out_up = ((raw >= 1) & (go < 0)) | ((raw <= -1) & (go > 0))   # descent pushes outward
            diff = go - gp
            gproj = diff.masked_fill(out_up, 0).flatten(1).norm(dim=-1)
            for k, i in enumerate(idx):
                e = E[k]
                zhat = e.plan["pred"][j - 1]
                out[i] = dict(t=e.steps, j=j, size=float((zs[i] - zhat).norm()), J_obs=float(Jo[k]),
                              J_pred=float(Jp[k]), grad=float(gproj[k]), grad_raw=float(diff[k].flatten().norm()),
                              goal_changed=bool(e.index != e.plan["index"]))
        self.t_sig += time.time() - t0
        return out

    # ------------------------------------------------------------------ main loop
    def run_chunk(self, eps):
        live = list(eps)
        while live:
            t0 = time.time()
            frames = np.stack([np.concatenate(list(e.env.env.render()), axis=1) for e in live])
            z = self.encode(frames)
            self.t_enc += time.time() - t0
            if self.a.rescue:                                       # C42: latent of the frame each block starts from
                zc = z.half().cpu().numpy()
                for k, e in enumerate(live):
                    e.RZ.append(zc[k])
            for k, e in enumerate(live):
                e.frames = (e.frames + [z[k]])[-self.ctx:]
                if len(e.executed):
                    e.dz = float((z[k] - e.zprev).norm())
                e.zprev = z[k]
                e.history = (e.history + [(z[k] - self.z_mean) / self.z_std])[-self.pctx:]
                if self.a.states and len(e.S) % 10 == 0:
                    e.F.append((len(e.S), frames[k]))
                gi = e.index
                self.goal_index(e, z[k])
                if e.index != gi:
                    e.trace.append((e.steps, "g", e.index)); e.on_goal = e.flat_run = 0
                if e.coarse_left > 0:                                # C34: coarse target reached -> continue from there
                    t = e.coarse_target
                    if e.index >= t or (z[k] - e.goals[t]).square().sum() < self.a.tau * e.gap[t]:
                        e.index = max(e.index, t); e.coarse_left = 0; e.on_goal = e.flat_run = 0
                        e.trace.append((e.steps, "c_reached", e.index))
            need, reuse, reuse_k = [], [], []
            for k, e in enumerate(live):
                if e.script is not None:
                    continue
                if not e.queue:
                    need.append(e)
                else:
                    reuse.append(e); reuse_k.append(k)
            if self.a.dump:
                for k, e in enumerate(live):
                    e.Z.append(z[k].half().cpu().numpy())
                    zh = e.plan["pred"][e.reuse_since_plan - 1] if (e.queue and e.plan["pred"] is not None) else None
                    e.ZH.append(zh.half().cpu().numpy() if zh is not None else np.full(z.shape[1], np.nan, np.float16))
            trig = [e for e in reuse if "signal" in e.rule]
            if reuse and (self.a.record or trig):
                sig = self.signals(reuse, [z[k] for k in reuse_k])
                POL = ("policy_var", "policy_logdet", "dvac", "bid_min", "bid_mean", "end_spread")
                cfe = [i for i, e in enumerate(reuse) if e.rule.get("cf") or e.rule.get("signal") in POL]
                if cfe:
                    cf = self.counterfactual([reuse[i] for i in cfe])
                    for i, c in zip(cfe, cf):
                        sig[i].update(c)
                for e, s in zip(reuse, sig):
                    s["dz"], s["du"] = e.dz, e.du
                    s["tick"] = len(e.Z) - 1 if self.a.dump else None
                    if self.a.record:
                        e.signals.append(s)
                    r = e.rule
                    if "signal" in r:
                        val = s[r["signal"]] if r["signal"] != "first" else abs(s["J_obs"] - s["J_pred"])
                        if r["signal"] == "adarep":         # AdaReP Alg. 1, window W = 10, constants from the pilot
                            e.hd = (getattr(e, "hd", []) + [s["size"]])[-10:]
                            e.hL = (getattr(e, "hL", []) + [s["dz"] / (s["du"] + 1e-9)])[-10:]
                            val = s["size"] * np.exp(r["ad"] * np.mean(e.hd) + r["aL"] * np.mean(e.hL))
                        if s["goal_changed"] or val > r["thr"]:
                            e.queue = []
                            need.append(e)
            if need:
                self.plan(need)
            t0 = time.time()
            blocks = []
            for e in live:
                if e.script is not None:                            # C41: the script acts step by step in sim_block
                    e.tblock = []; blocks.append(None); continue
                b = e.queue.pop(0)
                e.reuse_since_plan += 1
                nb = (b.reshape(-1) - self.a_mean) / self.a_std
                e.du = float(np.linalg.norm(nb))
                e.executed.append(torch.from_numpy(nb).to(DEV))
                blocks.append(b)
            list(self.pool.map(self.sim_block, live, blocks))
            for e, b in zip(live, blocks):                          # C41: record the script's executed block (normalised)
                if b is None:
                    tb = (e.tblock + [np.zeros(RAW_ACTION_DIM, np.float32)] * STRIDE)[:STRIDE]
                    nb = (np.stack(tb).reshape(-1) - self.a_mean) / self.a_std
                    e.executed.append(torch.from_numpy(nb.astype(np.float32)).to(DEV))
                if self.a.rescue:                                   # C42: raw block as executed; flag = a full block by the demonstrator
                    raw = np.asarray(b, np.float32).reshape(-1) if b is not None else np.stack(tb).reshape(-1).astype(np.float32)
                    e.RA.append(raw)
                    e.RF.append(b is None and e.script is not None and len(e.tblock) == STRIDE)
            self.t_sim += time.time() - t0
            live = [e for e in live if not e.done]

    def start_takeover(self, e):
        """C41: hand control to the kit's ScriptedStackPolicy with recovery, continuing from the current tower
        (same order logic as its recover(): stable boxes first, then the rest not on the ground)."""
        from assignment.training.data.scripted import ScriptedStackPolicy
        env = e.env.env
        sp = ScriptedStackPolicy(env, "nominal", e.scene, recovery=True)
        truth = env.privileged()
        stable = sorted(env.score()["object_indices"], key=lambda i: truth["object_bounds"][i, 1, 2])
        rest = [i for i in sp.order if i not in stable and truth["object_ground_contacts"][i] == 0]
        sp.order = [int(i) for i in stable + rest]; sp.profiles.order = sp.order.copy(); sp.profiles.active_cycle = -1
        sp.cursor, sp.done, sp.phase = len(stable), False, "select"
        e.script = sp; e.queue = []
        e.takeovers.append(dict(start=e.steps, index=e.index, placed=int(e.info.get("placed", 0)), stable=len(stable)))
        e.trace.append((e.steps, "take", e.index))

    def end_takeover(self, e, why):
        t = e.takeovers[-1]; t.update(end=e.steps, why=why, placed_end=int(e.info.get("placed", 0)))
        e.script = None; e.on_goal = e.flat_run = 0; e.queue = []
        e.trace.append((e.steps, "give", why))

    def sim_block(self, e, block):
        for r in range(STRIDE):
            if e.script is not None:
                a, ph = e.script.action(e.env.env, e.env.env.elapsed_steps)
                if a is None:
                    self.end_takeover(e, "script_stopped" if not e.script.done else "script_done")
                    a = np.zeros(RAW_ACTION_DIM, np.float32)
                block_r = a
                e.tblock.append(np.asarray(a, np.float32))
            elif block is None:
                block_r = np.zeros(RAW_ACTION_DIM, np.float32)
            else:
                block_r = block[r]
            _, _, term, trunc, info = e.env.step(block_r)
            e.steps += 1
            e.ground += info["ground"]
            if info["placed"] > e.max_placed and e.first_placement is None:
                e.first_placement = e.steps
            if info["placed"] != e.info.get("placed", 0):
                e.trace.append((e.steps, "p", int(info["placed"])))
            e.max_placed = max(e.max_placed, info["placed"])
            e.info = info
            if r == STRIDE - 1 or term or trunc:
                row = e.env.env.history[-1]
                e.C.append([int(np.asarray(row["object_hand_contacts"]).sum()),
                            int(np.asarray(row["object_ground_contacts"]).sum()), int(info["count"]),
                            int(info["placed"])])
                if self.a.states:
                    b = np.asarray(row["object_bounds"], np.float32)
                    e.S.append(dict(t=e.steps, goal=e.index, placed=int(info["placed"]), count=int(info["count"]),
                                    center=((b[:, 0] + b[:, 1]) / 2).tolist(), top=b[:, 1, 2].tolist(),
                                    hand=hand_point(e.env.env).tolist(),
                                    hand_c=np.asarray(row["object_hand_contacts"]).astype(int).tolist(),
                                    ground_c=np.asarray(row["object_ground_contacts"]).astype(int).tolist()))
            if term or trunc:
                e.success = bool(info["success"])
                e.done = True
                e.env.close()
                return


def main():
    ap = argparse.ArgumentParser()
    for k in ("policy", "world_model", "goals", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--rules", nargs="+", required=True)
    ap.add_argument("--scenes", type=int, required=True)
    ap.add_argument("--scene_list", default=None, help="comma-separated scene seeds (overrides --scenes)")
    ap.add_argument("--start_seed", type=int, required=True)
    ap.add_argument("--sample_seed", type=int, required=True)
    ap.add_argument("--candidates", type=int, required=True)
    ap.add_argument("--generate", type=int, required=True)
    ap.add_argument("--n_steps", type=int, required=True)
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--target_count", type=int, required=True)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--resolution", type=int, required=True)
    ap.add_argument("--chunk", type=int, required=True, help="episodes in lockstep")
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--record", type=int, required=True)
    ap.add_argument("--max_minutes", type=float, required=True)
    ap.add_argument("--head", default="", help="steps-to-go head checkpoint for rules with score=head")
    ap.add_argument("--dump", default="", help="npz path for per-tick latents and contacts (empty = off)")
    ap.add_argument("--rescue", default="", help="C42: npz path; per block latent, raw executed block, demonstrator flag, contacts")
    ap.add_argument("--states", default="", help="path prefix: per-block physical states (json) + every 10th frame (npz); recording only")
    a = ap.parse_args()
    check_egl_matches_cuda()
    torch.backends.cuda.matmul.allow_tf32 = False
    R = Runner(a)
    if a.head:
        from steps_to_go import Head
        ck = torch.load(a.head, map_location=DEV, weights_only=False)
        R.head = Head([0.0] * 192, [1.0] * 192).to(DEV)
        R.head.load_state_dict(ck["state_dict"]); R.head.eval()
    rules = [json.loads(r) for r in a.rules]
    scenes = [int(s) for s in a.scene_list.split(",")] if a.scene_list else scene_list(a.start_seed, a.scenes)
    jobs = [(s, r) for r in rules for s in scenes]
    res, t_start, dumps, resc = [], time.time(), [], []
    for c in range(0, len(jobs), a.chunk):
        if (time.time() - t_start) / 60 > a.max_minutes:
            print(f"stopping at {len(res)} episodes: time cap", flush=True)
            break
        eps = [R.new_ep(s, r, a.sample_seed) for s, r in jobs[c:c + a.chunk]]
        tp, te = R.t_plan, R.t_enc
        R.run_chunk(eps)
        tp, te = (R.t_plan - tp) / len(eps), (R.t_enc - te) / len(eps)
        for e in eps:
            res.append(dict(scene=e.scene, rule=e.rule["name"], success=e.success, steps=e.steps,
                            plan_s=tp, enc_s=te, max_mem_gb=torch.cuda.max_memory_allocated() / 2**30,
                            max_placed=int(e.max_placed), final_count=int(e.info.get("count", 0)),
                            placed_final=int(e.info.get("placed", 0)), ground_falls=int(e.ground),
                            first_placement=e.first_placement, goal_index=e.index, goals=len(e.goals),
                            calls=e.calls, signals=e.signals, trace=e.trace, takeovers=e.takeovers))
        if a.states:
            for e in eps:
                json.dump(dict(scene=e.scene, rule=e.rule["name"], goal_xy=list(map(float, e.env.goal)),
                               half=float(e.env.half), states=e.S), open(f"{a.states}_{e.scene}_{e.rule['name']}.json", "w"))
                np.savez_compressed(f"{a.states}_{e.scene}_{e.rule['name']}.npz", block=np.array([f[0] for f in e.F]),
                                    frames=np.stack([f[1] for f in e.F]))
                e.S = e.F = None
        if a.dump:
            for e in eps:
                dumps.append((e.scene, e.rule["name"], np.stack(e.Z), np.stack(e.ZH), np.asarray(e.C, np.int16)))
            np.savez_compressed(a.dump, scene=np.array([d[0] for d in dumps]), rule=np.array([d[1] for d in dumps]),
                                lens=np.array([len(d[2]) for d in dumps]), Z=np.concatenate([d[2] for d in dumps]),
                                ZH=np.concatenate([d[3] for d in dumps]), C=np.concatenate([d[4] for d in dumps]))
        if a.rescue:
            for e in eps:
                assert len(e.RZ) == len(e.RA) == len(e.RF) == len(e.C), (e.scene, len(e.RZ), len(e.RA), len(e.RF), len(e.C))
                resc.append((e.scene, np.stack(e.RZ), np.stack(e.RA), np.asarray(e.RF, bool), np.asarray(e.C, np.int16)))
                e.RZ = e.RA = e.RF = None
            np.savez(a.rescue, scene=np.array([d[0] for d in resc]), lens=np.array([len(d[1]) for d in resc]),
                     Z=np.concatenate([d[1] for d in resc]), A=np.concatenate([d[2] for d in resc]),
                     flag=np.concatenate([d[3] for d in resc]), C=np.concatenate([d[4] for d in resc]))
        el = time.time() - t_start
        print(f"{len(res)}/{len(jobs)} episodes, {el / 60:.1f} min (plan {R.t_plan:.0f}s, signals {R.t_sig:.0f}s, "
              f"sim {R.t_sim:.0f}s, render+encode {R.t_enc:.0f}s, counterfactual {R.t_cf:.0f}s)", flush=True)
        json.dump(dict(args=vars(a), timing=dict(plan=R.t_plan, signals=R.t_sig, sim=R.t_sim, enc=R.t_enc,
                                                 wall=time.time() - t_start), episodes=res),
                  open(a.out, "w"))
    for name in dict.fromkeys(r["name"] for r in rules):
        E = [r for r in res if r["rule"] == name]
        if E:
            print(f"{name}: n {len(E)}, mean peak {np.mean([r['max_placed'] for r in E]):.3f}, "
                  f"mean final {np.mean([r['placed_final'] for r in E]):.3f}, "
                  f"subgoals {np.mean([r['goal_index'] for r in E]):.2f}, calls {np.mean([r['calls'] for r in E]):.1f}")


if __name__ == "__main__":
    main()
