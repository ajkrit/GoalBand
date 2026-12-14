"""C35: fine-tune the released policy into a goal-conditioned policy (Training track).

A copy of the kit's train_policy.py loop (same optimiser, LR schedule, batch, clipping, EMA, seed), with:
  - init from the released checkpoint (GCPolicy, goal adapter zero -> step 0 = the released policy);
  - GCLatentData: goal latent at offset k ~ --offsets within the same episode;
  - --min_placed: train only on episodes that reached this many boxes (4 = successful demos);
  - kill rules in process (C35 audit sec. 7): non-finite loss, grad norm > 100x running median,
    EMA val loss at --check_step > 1.5x the released policy's, wall clock > --max_minutes.
Exit code 0 = finished, 3 = killed by a rule (reason in train-log.jsonl and stdout).
"""
import argparse
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import sys
import time
import os

import torch

sys.path.insert(0, os.environ.get("CIS6280_KIT", str(Path(__file__).resolve().parents[1] / "cis6280-final-project")))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from assignment.training.training.jepa import amp_dtype, autocast  # noqa: E402
from assignment.training.training.policy import save_policy  # noqa: E402
from gc_policy import GCLatentData, from_released  # noqa: E402


@torch.no_grad()
def evaluate(model, data, generator, batch=4096, split='val'):
    """Val loss and 16-block sample MSE on a fixed val batch (same seed every call)."""
    z, actions, mask, g, _ = data.sample(generator, batch, split)
    with autocast(amp_dtype(training=True)):
        out = dict(val_loss=float(model.loss(z, actions, mask, g, generator)))
        h = model.cfg.horizon
        pred = model.sample(z, h, generator=generator, g=g)
        err = (pred - actions).square().mean(-1)
        out['mse_h16_first'] = float(err[:, 0][mask[:, 0]].mean())
        out['mse_h16_all'] = float((err * mask).sum() / mask.sum())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--latents', type=Path, required=True)
    p.add_argument('--init', type=Path, required=True, help='released policy checkpoint')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--offsets', required=True, help='fixed:16 | band:1:24 | geom:<gamma>')
    p.add_argument('--max_sigma', type=float, required=True)
    p.add_argument('--min_placed', type=int, required=True)
    p.add_argument('--batch', type=int, required=True)
    p.add_argument('--lr', type=float, required=True)
    p.add_argument('--weight_decay', type=float, required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--warmup', type=int, required=True)
    p.add_argument('--ema', type=float, required=True)
    p.add_argument('--eval_every', type=int, required=True)
    p.add_argument('--save_every', type=int, required=True)
    p.add_argument('--check_step', type=int, required=True, help='val-loss kill check at this step')
    p.add_argument('--max_minutes', type=float, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--init_gc', type=Path, default=None, help='C42: start from this goal-conditioned checkpoint instead')
    p.add_argument('--rescue', type=Path, default=None, help='C42: lockstep --rescue npz to mix in')
    p.add_argument('--rescue_frac', type=float, default=0., help='C42: share of each train batch from rescue anchors')
    p.add_argument('--block_weight', type=float, default=0., help='C43: loss weight r^(i-1) on block i, mean 1 (0 = off)')
    p.add_argument('--goal_dropout', type=float, default=0., help='C43: share of samples trained without the goal (0 = off)')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda'
    dtype = amp_dtype(training=True)
    if args.init_gc is not None:                                      # C42: fine-tune an existing GC policy
        from gc_policy import load_gc
        model, rinfo = load_gc(args.init_gc, device)
        model.train()
    else:
        model, rinfo = from_released(args.init, device)
    cfg = model.cfg
    data = GCLatentData(args.cache, args.latents, cfg.context, cfg.horizon, device, args.max_sigma,
                        args.min_placed, args.offsets)
    if args.rescue is not None:
        print(json.dumps(dict(stage='rescue', **data.add_rescue(args.rescue, args.rescue_frac))), flush=True)
    assert torch.allclose(data.z_mean, torch.tensor(rinfo['z_mean'], device=device)), 'latent stats differ from release'
    released = copy.deepcopy(model).eval().requires_grad_(False)      # reference for the val-loss kill rule
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay_params, other_params = [], []
    for name, prm in model.named_parameters():
        (decay_params if prm.ndim >= 2 and name != 'pos' else other_params).append(prm)
    opt = torch.optim.AdamW([dict(params=decay_params, weight_decay=args.weight_decay),
                             dict(params=other_params, weight_decay=0.)],
                            lr=args.lr, betas=(.9, .95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) * .5 * (1 + math.cos(
        math.pi * min(1., s / args.steps))))
    info = dict(rinfo, gc=True, gc_args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                train_anchors=len(data.anchors['train']), val_anchors=len(data.anchors['val']),
                train_episodes=data.episodes['train'], val_episodes=data.episodes['val'],
                parameters=sum(prm.numel() for prm in model.parameters()))
    (args.out / 'run.json').write_text(json.dumps(dict(config=asdict(cfg), **{k: v for k, v in info.items()
                                       if k not in ('z_mean', 'z_std', 'action_mean', 'action_std')}), indent=1))
    log = open(args.out / 'train-log.jsonl', 'a')
    val_gen = torch.Generator(device)
    val_gen.manual_seed(1234)
    ref = evaluate(released, data, val_gen)
    rescue_eval = lambda m: (val_gen.manual_seed(1234), evaluate(m, data, val_gen, split='rescue_val'))[1] if 'val' in data.r_anchors else None
    row = dict(stage='start', released_eval=ref, released_rescue_eval=rescue_eval(released), **{k: info[k] for k in
               ('train_anchors', 'val_anchors', 'train_episodes', 'val_episodes', 'parameters')})
    print(json.dumps(row), flush=True); log.write(json.dumps(row) + '\n'); log.flush()

    def kill(reason, step):
        r = dict(step=step, killed=reason)
        print(json.dumps(r), flush=True); log.write(json.dumps(r) + '\n'); log.flush()
        save_policy(args.out / f'killed-{step:06d}.pt', ema, dict(info, step=step, killed=reason))
        sys.exit(3)

    gen = torch.Generator(device).manual_seed(args.seed)
    block_w = None
    if args.block_weight > 0:                                         # C43: weights r^(i-1), normalised to mean 1
        block_w = args.block_weight ** torch.arange(cfg.horizon, device=device, dtype=torch.float32)
        block_w = block_w / block_w.mean()
    t_start = t0 = time.time()
    running, grads = [], []
    for step in range(1, args.steps + 1):
        z, actions, mask, g, _ = data.sample(gen, args.batch)
        gmask = (torch.rand(len(z), device=device, generator=gen) >= args.goal_dropout).float() if args.goal_dropout > 0 else None
        with autocast(dtype):
            loss = model.loss(z, actions, mask, g, gen, block_w, gmask) if (block_w is not None or gmask is not None) \
                else model.loss(z, actions, mask, g, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        opt.step()
        sched.step()
        with torch.no_grad():
            ema_decay = min(args.ema, (1 + step) / (10 + step))
            for e, m in zip(ema.parameters(), model.parameters()):
                e.lerp_(m, 1 - ema_decay)
        lv = loss.item()
        if not math.isfinite(lv) or not math.isfinite(grad):
            kill(f'non-finite loss {lv} / grad {grad}', step)
        if len(grads) >= 200 and grad > 100 * statistics.median(grads):
            kill(f'grad norm {grad:.3g} > 100x running median {statistics.median(grads):.3g}', step)
        grads = (grads + [grad])[-1000:]
        running.append((lv, grad))
        if step % 100 == 0 or step == args.steps:
            loss_avg, grad_avg = [sum(v) / len(v) for v in zip(*running)]
            row = dict(step=step, loss=loss_avg, grad_norm=grad_avg, lr=sched.get_last_lr()[0],
                       steps_per_s=len(running) / (time.time() - t0))
            running, t0 = [], time.time()
            if step % args.eval_every == 0 or step == args.steps or step == args.check_step:
                val_gen.manual_seed(1234)
                row['eval'] = evaluate(ema, data, val_gen)
                row['rescue_eval'] = rescue_eval(ema)
                print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + '\n'); log.flush()
            if step == args.check_step and row['eval']['val_loss'] > 1.5 * ref['val_loss']:
                kill(f"val loss {row['eval']['val_loss']:.4f} > 1.5x released {ref['val_loss']:.4f}", step)
        if (time.time() - t_start) / 60 > args.max_minutes:
            kill(f'wall clock {args.max_minutes} min', step)
        if step % args.save_every == 0 or step == args.steps:
            save_policy(args.out / f'step-{step:06d}.pt', ema, dict(info, step=step))
    save_policy(args.out / 'policy.pt', ema, dict(info, step=args.steps))
    print(json.dumps(dict(stage='done', minutes=(time.time() - t_start) / 60)), flush=True)


if __name__ == '__main__':
    main()
