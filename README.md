# GoalBand: goal-conditioned box stacking with a frozen world model

Code for our CIS 6280 final project (University of Pennsylvania, December 2026).

A robot hand must stack four boxes from two camera views, following a sequence of subgoal images. The course kit's planner samples action chunks from a frozen policy that **does not see the goal**, imagines each chunk with a frozen JEPA world model, and executes the one that ends closest to the next subgoal. It stacks 1.35 boxes on average.

We ask where the goal should enter: **in the score** that ranks the candidates, or **in the policy** that proposes them.

![Two places for the goal](docs/figures/method.png)

- **Planner (Planning track).** We keep the policy and world model frozen and replace the score with a learned *steps-to-go* estimate. It looks one subgoal ahead and uses reduced sampling noise.
- **GoalBand (Training track, our entry).** We fine-tune the released policy to take the current subgoal as input. Goals are relabelled in hindsight: for a training frame, the goal is the latent $k$ blocks later in the same successful demonstration, with $k \sim \mathcal U\{1,\dots,24\}$. This *band* of distances is what makes it work. A zero-initialised adapter adds the goal to the policy's AdaLN conditioning, so training starts exactly at the released policy. At test time GoalBand draws a single chunk, with no search and no world-model rollouts.

## Results

Official `evaluate.py`, 300 validation scenes × seeds 0, 2, 3 (900 episodes per row). Compute is mean `agent_s` per episode relative to the kit planner on the same GPU. The course limit is 3×.

| Method | Mean boxes | Seeds 0 / 2 / 3 | ≥2 boxes | ≥3 | 4 | Compute |
|---|---|---|---|---|---|---|
| Policy only, no goal (course table) | 1.27 | — | 36% | 9% | 1% | — |
| Kit planner (course table) | 1.41 | — | 41% | 12% | 2% | — |
| Kit planner, our run | 1.354 | 1.357 / 1.360 / 1.347 | 40% | 10% | 1% | 1.00× |
| Planner: lookahead steps-to-go score | 1.649 | 1.653 / 1.627 / 1.667 | 54% | 17% | 3% | 1.00× |
| Planner: lookahead + noise 0.5 | 2.128 | 2.170 / 2.103 / 2.110 | 71% | 42% | 10% | 0.98× |
| **GoalBand** | **3.008** | 3.020 / 2.977 / 3.027 | 89% | 70% | **46%** | **0.41×** |

![Official results](docs/figures/headline.png)

GoalBand stacks $+1.65$ boxes more than the kit planner (95% CI $[+1.56, +1.75]$, 900 paired episodes) and builds the full tower in 46% of episodes instead of 1%. It is also the cheapest configuration, because it draws one chunk and never calls the world model's predictor. The evaluator's own reports for every row are in [`results/official/`](results/official/).

## Main findings

**1. The distance of the training goals decides everything.** The obvious choice is a fixed offset equal to the spacing of the test subgoals ($k=16$, arm F). It collapses to 0.66 boxes, worse than the goal-blind policy. The band 1–24 reaches 2.87 on the same 600 paired episodes: $+2.21$ $[+2.11, +2.32]$. At test time the active subgoal is rarely exactly 16 blocks away (left). The exact shape of the band matters little: sampling $k$ from the measured test distances (arm M) ties.

![Goal distance](docs/figures/goal_distance.png)

**2. The gain comes from the goal, not from extra fine-tuning.** We ran the identical fine-tune with the goal always hidden.

| Policy (noise 0.5, no search) | Mean boxes | Change |
|---|---|---|
| Released policy | 1.86 | — |
| Fine-tuned on successful demos, goal hidden | 2.11 | $+0.25$ $[+0.03, +0.47]$ |
| GoalBand (same fine-tune, goal seen) | 3.06 | $+0.93$ $[+0.77, +1.10]$ over goal hidden |

**3. Once the policy sees the goal, world-model search adds nothing.** Ranking 16 GoalBand samples with the world model and our score changes the result by $-0.12$ $[-0.28, +0.05]$, at about 16× the planning time.

**4. On the frozen policy, the score is the bottleneck.** Each change helps on the official evaluator or on 600 paired episodes:

| Planner change | Change in mean boxes |
|---|---|
| Latent distance → steps-to-go score | $+0.11$ $[+0.03, +0.19]$ |
| + one-subgoal lookahead ($w = 0.5$) | $+0.18$ $[+0.09, +0.28]$ |
| + reduced noise ($\sigma_0 = 0.5$) | $+0.47$ $[+0.35, +0.59]$ |
| Control: kit score vs ours, both at $\sigma_0 = 0.5$ | ours $+0.21$ $[+0.09, +0.33]$ |

More candidates do not help the kit's score, which supports this. With our score, search helps up to about 8 candidates and then flattens:

![Score against compute](docs/figures/compute.png)

**5. What still fails.** Of 100 recorded GoalBand episodes, 41 stall: the hand hovers above the table (55% of stalls) or knocks its own tower over and never rebuilds it (41%). In an earlier recording of stalls, the robot had fallen behind the plan: the active subgoal was a median of 45 blocks away, far outside the training band.

![Stall types](docs/figures/stalls.png)

We also tried many changes that did not help, including trigger-based replanning, consensus and two-level planners, goal dropout with classifier-free guidance, and learning from scripted rescues. Every comparison is in the figure below. The report covers each one.

![All comparisons](docs/figures/forest.png)

The report explains the method, all experiments, and their settings.

## Setup

```bash
bash setup.sh                       # course kit at the pinned commit, .venv with the kit's exact lock, models + subgoals into ./data
.venv/bin/hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir data/dataset \
    --include "derived/*" "goals/*"   # training cache + pre-encoded latents, about 13 GB (only needed for training)
export CIS6280_STACK=$PWD/data      # where scripts read data and checkpoints and write results
```

All scripts use three settings:

| Setting | Meaning | Default |
|---|---|---|
| `CIS6280_STACK` | folder with `checkpoints/`, `dataset/`, and where runs, logs and trained policies go | `<repo>/stack` |
| `CIS6280_PYTHON` | Python of the environment built by `setup.sh` | `<repo>/.venv/bin/python` |
| `GPU` | `nvidia-smi` index of the card to use | per script |

**GPU note.** MuJoCo renders on `MUJOCO_EGL_DEVICE_ID`, which follows EGL order, not `nvidia-smi` order. Several run scripts contain a small table (`declare -A EGL=...`) that maps the two for our machine. Edit it for yours. `replan/lockstep.py` refuses to start unless rendering and compute are on the same physical card.

## Code

| Path | What |
|---|---|
| `replan/gc_policy.py` | Goal-conditioned policy: an adapter on $[\tilde g, \tilde g-\tilde z]$, added to the released policy's AdaLN conditioning, zero-initialised. Goal sampler for hindsight relabelling. |
| `replan/train_gc.py` | Fine-tuning loop (the kit's, initialised from the release), with in-process stop rules. Every argument is explicit. |
| `replan/steps_to_go.py` | Steps-to-go network (quantile regression on $\log(1+k)$) used by the planner's score. |
| `replan/agents.py` | Agents for the kit's `evaluate.py`: steps-to-go and lookahead scores, reduced noise, the goal-conditioned agent. |
| `replan/official_eval.py` | Runs the kit's `evaluate.py` with our agents. `--single-process` runs all episodes in one GPU process. |
| `replan/lockstep.py` | Fast evaluator for screens: many episodes side by side in one process, planning batched across them. With `--chunk 1` it reproduces the kit evaluator bit for bit (`analysis/check_*.py`). |
| `analysis/report_data.py` | Collects every evaluation and training run into `docs/report_data/*.csv`. |
| `analysis/report_figs.py` | Makes the report's figures and its appendix table from those CSVs. |

## Reproducing the report

| Report result | Script |
|---|---|
| Benchmark scores, Table 1 | `runs/eval_goalband.sh` (GoalBand), `runs/eval_lookahead_n05.sh` (lookahead + $\sigma_0=0.5$), `runs/eval_planners.sh` (baseline planner, steps-to-go, lookahead). The evaluator's JSON reports are in `results/official/`. |
| Compute ratios | `runs/timing.sh`; JSON reports in `results/official/timing_*.json` |
| GoalBand (1–24) and Fixed-16 ($k=16$) | `GPU=0 bash runs/train_goalband_and_fixed16.sh train`, then `screen` and `confirm` |
| Empirical-band and All-demos ablations | `runs/ablate_empirical_band.sh`, `runs/ablate_all_demos.sh` |
| Reduced sampling noise ($\sigma_0=0.5$) | `runs/ablate_goalband_noise.sh` (GoalBand), `runs/ablate_planner_noise.sh` (planner) |
| With vs. without world-model ranking (Exp. A) | `runs/train_goalband_and_fixed16.sh confirm`, `runs/ablate_world_model_ranking.sh` |
| Goal dropout and classifier-free guidance | `runs/ablate_goal_dropout_10k.sh`, `runs/ablate_goal_dropout_40k.sh` |
| Goal-hidden fine-tune; baseline score at $\sigma_0=0.5$ | `runs/ablate_nogoal_and_baseline_n05.sh` |
| Score against compute (planner) | `runs/sweep_replan_period.sh`, `runs/ablate_goal_dropout_40k.sh`, `runs/sweep_candidates/` |
| Steps-to-go network | `runs/train_steps_to_go.sh` |
| Stall analysis | `runs/record_stalls.sh`, `analysis/analyze_stalls.py`, `analysis/analyze_stall_distances.py`, `analysis/analyze_goal_response.py` |
| Equivalence checks with baseline | `analysis/check_agent_equivalence.py`, `analysis/check_lockstep_equivalence.py` |
| All figures | `python analysis/report_data.py`, then `python analysis/report_figs.py <report dir>` |

GoalBand's benchmark evaluation run:

```bash
python -m replan.official_eval --single-process $CIS6280_STACK/c35/B/policy.pt \
  --world-model data/checkpoints/jepa/smwm-c3/model.pt --kind goal \
  --goals data/dataset/goals/scripted-val300-every80/goals.npz --split val \
  --start-seed 100000 --target-count 4 --horizon 1795 --resolution 128 \
  --scenes 300 --sample-seeds 0 2 3 --workers 8 --gpus $GPU \
  --configs '{"candidates": 1, "generate": 16, "execute": 1, "tau": 0.25, "score": "plain", "gc": true, "noise": 0.5}'
```

Each script in `runs/` checks that its GPU is free, runs one process at a time, and stops at a GPU-time cap; header comments describe the exact experiment.

**Trained weights.** Download them from this repository's Releases page (release `v1.0`) and place them as follows:

| Release file | Place at | Used by | SHA-256 |
|---|---|---|---|
| `goalband_policy.pt` (152 MB) | `$CIS6280_STACK/c35/B/policy.pt` | Training entry (GoalBand) | `1d7666192cb83ae4029def121e6e4bc0f569607f03cd9e0d9c5989830ca1efca` |
| `steps_to_go.pt` (3.3 MB) | `$CIS6280_STACK/heads/tg.pt` | Planning entry (lookahead score) | `75c1b378bf2eec550561613658e5577c8e194a52db300905b7fd1cd894a0c486` |

Data and run outputs are not in the repo. `results/official/` holds the official evaluator's reports for every score in Table 1. In stored logs and reports, machine paths are written as `$CIS6280_STACK`.


