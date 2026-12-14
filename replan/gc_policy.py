"""C35: goal-conditioned diffusion-forcing policy (Training track).

GCPolicy = the kit's DFPolicy plus a goal adapter: [g, g - z_t] (normalised latents of the goal frame and
the current frame) -> 2-layer MLP -> added to the AdaLN conditioning of every token. The adapter's last
layer starts at zero, so a GCPolicy initialised from the released checkpoint gives exactly the released
policy's output for any goal (checked in analysis/check_c35.py).

GCLatentData = the kit's LatentData sampling (context latents, target blocks, mask) plus a goal latent:
a later frame of the same episode at offset k ~ the arm's distribution, clipped to the episode's last
agent frame (the frame index the kit clips action targets to).
  fixed:<k>        k = const (arm F: fixed:16, the other teams' recipe)
  band:<lo>:<hi>   k ~ uniform integer on [lo, hi] (arm B: band:1:24, the filtered successor measure)
  geom:<gamma>     P(k) = (1 - gamma) gamma^(k - 1), k >= 1 (the plain successor measure; not run, C35 revised)
  hist:<file.npy>  P(k) = p[k - 1], k = 1..len(p) (C37: the goal distances measured in closed loop)
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.training.jepa import amp_dtype, modulate
from assignment.training.training.policy import DFPolicy, PolicyConfig, episode_limits, timestep_embedding


class GCPolicy(DFPolicy):
    def __init__(self, cfg):
        super().__init__(cfg)
        d, L = cfg.dim, cfg.latent_dim
        self.goal_in = nn.Sequential(nn.Linear(2 * L, d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.goal_in[-1].weight)
        nn.init.zeros_(self.goal_in[-1].bias)

    def forward(self, z, x, t, g=None, gmask=None):
        """As DFPolicy.forward; g: (B, latent) normalised goal latent (None = no goal: exactly DFPolicy).
        C43: gmask (B,) in {0, 1} switches the goal adapter off per sample (goal dropout); None = on for all."""
        c, h = z.size(1), x.size(1)
        tokens = torch.cat([self.obs_in(z), self.act_in(x)], 1) + self.pos[:, :c + h]
        cond = torch.cat([self.obs_cond.expand(len(z), c, -1), self.t_embed(timestep_embedding(t, 256))], 1)
        if g is not None:
            a = self.goal_in(torch.cat([g, g - z[:, -1]], -1))
            if gmask is not None:
                a = a * gmask[:, None].to(a.dtype)
            cond = cond + a[:, None]
        mask = self.mask[:c + h, :c + h]
        for block in self.blocks:
            tokens = block(tokens, cond, mask)
        shift, scale = self.out_ada(cond[:, c:]).chunk(2, -1)
        return self.out(modulate(self.norm(tokens[:, c:]), shift, scale))

    def loss(self, z, actions, mask, g=None, generator=None, block_w=None, gmask=None):
        """C43: block_w (horizon,) per-block loss weights (None = equal, the kit's loss); gmask as in forward."""
        t = torch.rand(actions.shape[:2], device=actions.device, generator=generator)
        eps = torch.randn(actions.shape, device=actions.device, generator=generator)
        x = (1 - t[..., None]) * actions + t[..., None] * eps
        err = (self(z, x, t, g, gmask).float() - (eps - actions)).square().mean(-1)
        if block_w is None:
            return (err * mask).sum() / mask.sum().clamp(min=1)
        w = mask * block_w[None]
        return (err * w).sum() / w.sum().clamp(min=1e-8)

    @torch.no_grad()
    def sample(self, z, steps=None, n_steps=10, lag=0, generator=None, g=None, guidance=1.0):
        h = steps or self.cfg.horizon
        x = torch.randn(len(z), h, self.cfg.action_dim, device=z.device, generator=generator)
        offset = torch.arange(h, device=z.device) * lag
        for s in range(n_steps + (h - 1) * lag):
            t_now = (1 - (s - offset) / n_steps).clamp(0, 1)
            t_next = (1 - (s + 1 - offset) / n_steps).clamp(0, 1)
            if not (t_now > t_next).any():
                continue
            v = self(z, x, t_now.expand(len(z), h), g).float()
            if g is not None and guidance != 1.0:                   # C43: classifier-free guidance on the goal
                vu = self(z, x, t_now.expand(len(z), h)).float()
                v = vu + guidance * (v - vu)
            x = x + (t_next - t_now)[None, :, None] * v
        return x


def from_released(path, device):
    """GCPolicy with the released DFPolicy weights (adapter zero) and the released checkpoint's info."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GCPolicy(PolicyConfig(**ckpt['config'])).to(device)
    missing, unexpected = model.load_state_dict(ckpt['state_dict'], strict=False)
    assert not unexpected and all(k.startswith('goal_in.') for k in missing), (missing, unexpected)
    return model, ckpt['info']


def load_gc(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GCPolicy(PolicyConfig(**ckpt['config'])).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval(), ckpt['info']


def offset_sampler(spec):
    """Returns f(n, generator, device) -> int64 offsets >= 1."""
    kind, *p = spec.split(':')
    if kind == 'fixed':
        k = int(p[0])
        return lambda n, gen, dev: torch.full((n,), k, dtype=torch.long, device=dev)
    if kind == 'band':
        lo, hi = int(p[0]), int(p[1])
        return lambda n, gen, dev: torch.randint(lo, hi + 1, (n,), device=dev, generator=gen)
    if kind == 'geom':
        gamma = float(p[0])
        def f(n, gen, dev):          # inverse CDF: k = 1 + floor(log U / log gamma)
            u = torch.rand(n, device=dev, generator=gen).clamp_min(1e-12)
            return 1 + torch.floor(torch.log(u) / math.log(gamma)).long()
        return f
    if kind == 'hist':
        p = torch.as_tensor(np.load(':'.join(p)), dtype=torch.float64)
        assert (p >= 0).all() and abs(float(p.sum()) - 1) < 1e-6, 'hist must be a probability vector over k = 1..K'
        cache = {}
        def f(n, gen, dev):
            if dev not in cache:
                cache[dev] = p.float().to(dev)
            return 1 + torch.multinomial(cache[dev], n, replacement=True, generator=gen)
        return f
    raise ValueError(spec)


class GCLatentData:
    """GPU-resident latents and action blocks, loaded once; anchors per split. Mirrors LatentData exactly
    (same normalisation, context, target and mask construction) and adds the goal latent."""

    def __init__(self, cache, latents, context, horizon, device, max_sigma, min_placed, offsets):
        cache, latents = Path(cache), Path(latents)
        index = json.loads((cache / 'index.json').read_text())
        stats = json.loads((latents / 'latents.json').read_text())
        total, dim = index['frames'], stats['dim']
        self.context, self.horizon, self.device = context, horizon, device
        self.offsets = offset_sampler(offsets)
        self.z_mean = torch.tensor(stats['mean'], dtype=torch.float32, device=device)
        self.z_std = torch.tensor(stats['std'], dtype=torch.float32, device=device)
        self.a_mean = np.tile(np.asarray(index['action_mean'], np.float32), STRIDE)
        self.a_std = np.tile(np.asarray(index['action_std'], np.float32), STRIDE)
        self.z = torch.from_numpy(np.array(np.memmap(latents / 'latents.f16', np.float16, 'r',
                                                     shape=(total, dim)))).to(device)
        actions = np.memmap(cache / 'actions.f32', np.float32, 'r', shape=(total, STRIDE * RAW_ACTION_DIM))
        act = torch.empty((total, STRIDE * RAW_ACTION_DIM), dtype=amp_dtype(), device=device)
        for s in range(0, total, 1 << 20):    # chunked: avoids a second full-size float32 copy in host memory
            act[s:s + (1 << 20)] = torch.from_numpy((np.asarray(actions[s:s + (1 << 20)]) - self.a_mean) / self.a_std).to(device, act.dtype)
        self.actions = act
        first, limit = np.zeros(total, np.int64), np.zeros(total, np.int64)
        anchors = {'train': [], 'val': [], 'test': []}
        self.episodes = {'train': 0, 'val': 0, 'test': 0}
        for e, n in zip(index['episodes'], episode_limits(index)):
            s = e['start']
            first[s:s + e['length']] = s
            limit[s:s + e['length']] = s + n
            if n > 0 and (max_sigma is None or (e['sigma'] or 0.) <= max_sigma) and e['placed'] >= min_placed:
                anchors[e['split']].append(np.arange(s, s + n))
                self.episodes[e['split']] += 1
        self.first = torch.from_numpy(first).to(device)
        self.limit = torch.from_numpy(limit).to(device)
        self.anchors = {k: torch.from_numpy(np.concatenate(v)).to(device) for k, v in anchors.items() if v}

        self.rescue_frac, self.r_anchors = 0., {}

    def add_rescue(self, path, frac, val_frac=0.1):
        """C42: append demonstrator-rescue episodes recorded by lockstep --rescue (closed-loop rollouts of the
        policy; the kit's scripted demonstrator takes over when the policy is stuck). Anchors = full demonstrator
        blocks of segments that raised the placed count; context = the episode's own earlier frames (the policy's
        states); targets and goals stay inside the segment (limit = the frame after its last full block). The last
        val_frac of episodes (by order) are held out. A fraction frac of every train batch is drawn from these anchors."""
        d = np.load(path)
        lens, Z, A, F, P = d['lens'], d['Z'], d['A'], d['flag'], d['C'][:, 3].astype(np.int64)
        base, total = self.z.shape[0], len(Z)
        first, limit = np.zeros(total, np.int64), np.zeros(total, np.int64)
        anchors, s = {'train': [], 'val': []}, 0
        self.rescue_stats = dict(episodes=len(lens), segments=0, kept=0, kept_blocks=0)
        for ei, n in enumerate(lens):
            first[s:s + n], limit[s:s + n] = base + s, base + s      # non-anchor frames: context only
            f, i = F[s:s + n], 0
            while i < n:
                if not f[i]:
                    i += 1; continue
                j = i
                while j < n and f[j]:
                    j += 1
                before, after, end = (P[s + i - 1] if i else 0), P[s + j - 1], min(j, n - 1)
                self.rescue_stats['segments'] += 1
                if after > before and end > i:
                    anchors['val' if ei >= int((1 - val_frac) * len(lens)) else 'train'].append(np.arange(base + s + i, base + s + end))
                    limit[s + i:s + end] = base + s + end
                    self.rescue_stats['kept'] += 1; self.rescue_stats['kept_blocks'] += int(end - i)
                i = j
            s += n
        self.z = torch.cat([self.z, torch.from_numpy(Z.astype(np.float16)).to(self.device)])
        act = torch.from_numpy((A.astype(np.float32) - self.a_mean) / self.a_std).to(self.device, self.actions.dtype)
        self.actions = torch.cat([self.actions, act])
        self.first = torch.cat([self.first, torch.from_numpy(first).to(self.device)])
        self.limit = torch.cat([self.limit, torch.from_numpy(limit).to(self.device)])
        self.r_anchors = {k: torch.from_numpy(np.concatenate(v)).to(self.device) for k, v in anchors.items() if v}
        self.rescue_frac = frac
        return self.rescue_stats

    def normalize(self, z):
        return (z.float() - self.z_mean) / self.z_std

    def sample(self, generator, batch, split='train'):
        a = self.r_anchors['val'] if split == 'rescue_val' else self.anchors[split]
        g = a[torch.randint(len(a), (batch,), device=self.device, generator=generator)]
        if split == 'train' and self.rescue_frac > 0:            # C42: a fixed share of each batch from rescue anchors
            nr, ra = int(round(self.rescue_frac * batch)), self.r_anchors['train']
            g = torch.cat([g[:batch - nr], ra[torch.randint(len(ra), (nr,), device=self.device, generator=generator)]])
        back = torch.arange(self.context - 1, -1, -1, device=self.device)
        ctx = torch.maximum(g[:, None] - back, self.first[g][:, None])
        steps = g[:, None] + torch.arange(self.horizon, device=self.device)
        mask = steps < self.limit[g][:, None]
        steps = torch.minimum(steps, self.limit[g][:, None] - 1)
        k = self.offsets(batch, generator, self.device)
        goal = torch.minimum(g + k, self.limit[g])          # never past the last agent frame, never across episodes
        return self.normalize(self.z[ctx]), self.actions[steps].float(), mask, self.normalize(self.z[goal]), goal - g
