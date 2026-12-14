"""Our planner for the official evaluator (C18): the kit's GoalPlanningAgent with one change, the candidate score.

step() is the kit's step() verbatim except that the line `best = argmin ||z_hat_final - g||^2` is replaced by
self._select(pred, goal). Scores:
  plain : the kit's rule (used to check that this class reproduces GoalPlanningAgent exactly);
  head  : argmin of the learned steps-to-go head h(z_hat_final, g) (predicted log(1 + blocks to go); C12/C16);
  split : near/far split. The head picks the coarse winners S = {n : h_n <= min h + delta} (delta = the head's
          resolution in log(1 + blocks)); among S, the world model's own latent distance (accurate near the subgoal,
          C11) breaks the tie. delta = 0 is `head`; delta = inf is `plain`.
  lookahead : argmin of steps(z_hat, g_m) + w * steps(z_hat, g_{m+1}), steps = exp(h) - 1 (the head predicts
          log(1 + blocks)); at the last subgoal it is `head`. w = 0 is `head`.
Two further options (C22), both compute-neutral:
  noise : scale of the policy's initial flow noise (the kit always uses 1). The same Euler sampler and the same random
          draw, multiplied by `noise`, so proposals stay nearer the policy's most likely actions. Policy weights unchanged.
  path  : for head / lookahead, the current-subgoal term becomes the earliest predicted arrival along the imagined path,
          min_h (h + steps(z_hat_h, g_m)) with h = 1..generate blocks, instead of steps(z_hat_final, g_m).
Levers 4-6 (C23), all off by default:
  consensus : K > 1 -> among the top-K candidates by the score, take the medoid of their imagined end latents (the plan
          the others agree with most); head / lookahead only.
  prev  : add the previous chosen chunk, shifted by the executed blocks (last block repeated), as an extra candidate.
  rollout : imagine only k blocks with the world model; the steps-to-go head covers the rest (near part exact, far part
          learned: the near/far split). Scores then use z_hat_k; the policy still proposes `generate` blocks.
The head is a 3-layer MLP on 3 x 192 inputs: a negligible addition to the planning cost.
"""
import os as _os; STACK = _os.environ.get("CIS6280_STACK", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "stack"))  # data, checkpoints, runs
import numpy as np
import torch

from assignment.training.planning.agent import GoalPlanningAgent, STRIDE, RAW_ACTION_DIM

OUR_KEYS = ("score", "head", "delta", "w", "noise", "path", "consensus", "prev", "rollout")


def load_head(name, device):
    """Heads are referred to by name (the kit builds the report filename from the config, so no paths in it):
    $CIS6280_HEADS/<name>.pt, default $CIS6280_STACK/heads. 'tg' = the C12/C16 steps-to-go head."""
    import os
    import sys
    from pathlib import Path
    path = Path(os.environ.get("CIS6280_HEADS", STACK + "/heads")) / f"{name}.pt"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from steps_to_go import Head
    ck = torch.load(path, map_location=device, weights_only=False)
    h = Head([0.0] * 192, [1.0] * 192).to(device)
    h.load_state_dict(ck["state_dict"]); h.eval()
    return h


class ScoredPlanningAgent(GoalPlanningAgent):
    def __init__(self, policy_path, device='cuda', score='plain', head=None, delta=0.0, w=0.0, noise=1.0, path=False,
                 consensus=0, prev=False, rollout=None, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.consensus, self.prev = int(consensus), bool(prev)
        self.rollout = int(rollout) if rollout else self.generate
        assert 1 <= self.rollout <= self.generate
        assert self.consensus <= 1 or score in ('head', 'lookahead'), "consensus needs a head score"
        self.prev_chunk = None
        assert score in ('plain', 'head', 'split', 'lookahead'), score
        assert not path or score in ('head', 'lookahead'), "path needs the head"
        self.score, self.delta, self.w, self.noise, self.path = score, float(delta), float(w), float(noise), bool(path)
        self.head_net = load_head(head, device) if score != 'plain' else None
        self.n_split_ties = []          # diagnostics: |S| per planning call (split only)

    @torch.no_grad()
    def _sample(self, z, steps, n_steps, lag, generator):
        """DFPolicy.sample with the initial noise scaled by self.noise (noise = 1 calls the kit's sampler itself)."""
        pol = self.policy
        if self.noise == 1.0:
            return pol.sample(z, steps, n_steps, lag, generator)
        h = steps or pol.cfg.horizon
        x = self.noise * torch.randn(len(z), h, pol.cfg.action_dim, device=z.device, generator=generator)
        offset = torch.arange(h, device=z.device)*lag
        for s in range(n_steps+(h-1)*lag):
            t_now = (1-(s-offset)/n_steps).clamp(0, 1)
            t_next = (1-(s+1-offset)/n_steps).clamp(0, 1)
            if not (t_now > t_next).any():
                continue
            v = pol(z, x, t_now.expand(len(z), h)).float()
            x = x+(t_next-t_now)[None, :, None]*v
        return x

    def _current_term(self, pred, zf, goal):
        """Predicted steps to the current subgoal: from the final imagined latent, or (path) the earliest arrival."""
        if not self.path:
            return torch.expm1(self.head_net(zf, goal.expand_as(zf)))
        zs = pred.float()                                                     # (n, G, d)
        hs = torch.expm1(self.head_net(zs, goal.expand_as(zs)))               # (n, G)
        t = torch.arange(1, zs.shape[1] + 1, device=zs.device, dtype=hs.dtype)
        return (t + hs).min(1).values

    @torch.no_grad()
    def _select(self, pred, goal):
        zf = pred[:, -1].float()
        dist = (zf - goal).square().sum(-1)
        self.last_distance = dist
        if self.score == 'plain':
            return int(dist.argmin())
        if self.score in ('head', 'lookahead'):
            sc = self._current_term(pred, zf, goal)
            if self.score == 'lookahead' and self.index + 1 < len(self.goals):
                nxt = self.goals[self.index + 1]
                sc = sc + self.w * torch.expm1(self.head_net(zf, nxt.expand_as(zf)))
            if self.consensus > 1 and len(sc) > 1:
                top = torch.topk(-sc, min(self.consensus, len(sc))).indices
                e = zf[top]
                return int(top[(e[:, None] - e[None]).square().sum(-1).sum(1).argmin()])
            return int(sc.argmin())
        h = self.head_net(zf, goal.expand_as(zf))
        S = h <= h.min() + self.delta
        self.n_split_ties.append(int(S.sum()))
        return int(torch.where(S, dist, torch.full_like(dist, float('inf'))).argmin())

    def reset(self, *args, **kwargs):
        self.prev_chunk = None
        return super().reset(*args, **kwargs)

    def step(self, frame):          # GoalPlanningAgent.step with sampling / candidate set / rollout length / selection replaced
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(z)]
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            n = self.candidates
            blocks = self._sample(torch.stack(pctx)[None].expand(n, -1, -1), self.generate, self.n_steps,
                                  self.lag, self.generator)
            if self.prev and self.prev_chunk is not None:
                blocks = torch.cat([blocks, self.prev_chunk[None].to(blocks.dtype)], 0)
            n = len(blocks)
            best = 0
            if n > 1:
                past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
                acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                with self._autocast():
                    pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                                self.encoder.action_encoder(acts), self.rollout)
                best = self._select(pred, goal)
            if self.prev:
                rest = blocks[best, self.execute:]
                self.prev_chunk = torch.cat([rest, rest[-1:].expand(self.execute, *rest.shape[1:])], 0)
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block


class GCAgent(ScoredPlanningAgent):
    """C35: ScoredPlanningAgent driving a goal-conditioned policy (replan/gc_policy.py). The policy also receives the
    active subgoal's normalised latent (the same input as in lockstep and training). candidates=1 = no search (the
    score is then unused); candidates>1 with a head score = our ranker on top. Everything else is the kit's agent:
    encoding, subgoal advance (tau), execute, the random stream (one randn draw per call, scaled by `noise`).
    The kit's LatentPolicyAgent loads the policy with load_policy (DFPolicy only), so construction swaps in load_gc for
    the duration of __init__ (under a lock: the single-process evaluator builds agents in threads)."""
    import threading as _threading
    _lock = _threading.Lock()

    def __init__(self, policy_path, device='cuda', gc=True, **kwargs):
        import os, sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import assignment.training.planning.agent as A
        from gc_policy import load_gc
        with GCAgent._lock:
            orig = A.load_policy
            A.load_policy = load_gc
            try:
                super().__init__(policy_path, device, **kwargs)
            finally:
                A.load_policy = orig
        assert self.info.get('gc'), f'{policy_path} is not a goal-conditioned checkpoint'

    @torch.no_grad()
    def _sample(self, z, steps, n_steps, lag, generator):
        pol = self.policy
        g = ((self.goals[self.index] - self.z_mean) / self.z_std)[None].expand(len(z), -1)
        h = steps or pol.cfg.horizon
        x = self.noise * torch.randn(len(z), h, pol.cfg.action_dim, device=z.device, generator=generator)
        offset = torch.arange(h, device=z.device)*lag
        for s in range(n_steps+(h-1)*lag):
            t_now = (1-(s-offset)/n_steps).clamp(0, 1)
            t_next = (1-(s+1-offset)/n_steps).clamp(0, 1)
            if not (t_now > t_next).any():
                continue
            v = pol(z, x, t_now.expand(len(z), h), g).float()
            x = x+(t_next-t_now)[None, :, None]*v
        return x
