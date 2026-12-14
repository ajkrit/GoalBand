"""Figures and the full results table of the report, from docs/report_data/*.csv (run analysis/report_data.py first).
Pending runs are picked up automatically once their results exist. Usage: python analysis/report_figs.py <out dir>"""
import os as _os; STACK = _os.environ.get("CIS6280_STACK", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "stack"))  # data, checkpoints, runs
import csv, glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
R = Path(__file__).resolve().parents[1]; O = Path(sys.argv[1]); FG = O / "figs"; FG.mkdir(parents=True, exist_ok=True)
for f in ("cmunrm", "cmunbx", "cmunti"): fm.fontManager.addfont(f"/usr/share/fonts/texlive-cm-unicode/{f}.otf")
plt.rcParams.update({"font.family": "CMU Serif", "axes.unicode_minus": False, "mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": .02})
BLUE, ORANGE, GRAY, LIGHT, INK = "#0072B2", "#D55E00", "#7a7a7a", "#c9c9c9", "#222222"
EP = {}
for r in csv.DictReader(open(R / "docs/report_data/episodes.csv")): EP.setdefault((r["source"], r["rule"]), {})[(int(r["sample_seed"]), int(r["scene"]))] = int(r["max_placed"])
EV = list(csv.DictReader(open(R / "docs/report_data/evals.csv")))
def get(*specs):
    out = {}
    for s, rule in specs:
        if (s, rule) not in EP: return None
        assert not set(out) & set(EP[(s, rule)]), (s, rule); out.update(EP[(s, rule)])
    return out
L = "runs/official/ls/"
def ls(name, rule, seeds=None): return get(*[(f"{L}{name}{s}.json", rule) for s in (seeds if seeds is not None else [""])])
def off(match, seeds=(0, 2, 3)):
    out = {}
    for e in EV:
        if e["evaluator"].startswith("official") and int(e["episodes"]) == 300 and match(json.loads(e["config"])) and int(e["sample_seed"]) in seeds: out.update(EP[(e["source"], e["rule"])])
    return out if len(out) == 300 * len(seeds) else None
def boot(x, n=10000, seed=0): x = np.asarray(x, float); return np.percentile(x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])
def pair(a, b):
    if a is None or b is None: return None
    k = sorted(set(a) & set(b)); d = np.array([a[i] - b[i] for i in k], float); lo, hi = boot(d)
    return len(k), np.mean([a[i] for i in k]), np.mean([b[i] for i in k]), d.mean(), lo, hi
kit = off(lambda c: "score" not in c); look = off(lambda c: c.get("score") == "lookahead" and "noise" not in c); plan = off(lambda c: c.get("score") == "lookahead" and c.get("noise") == .5)
headO = off(lambda c: c.get("score") == "head"); s05 = off(lambda c: c.get("delta") == .05); s10 = off(lambda c: c.get("delta") == .1); entry = off(lambda c: c.get("gc"))
S3 = (0, 2, 3); base = ls("final_s", "base", S3); a0 = ls("screen", "a0"); two = ls("two", "base"); e1 = get(("runs/gate/gate100.json", "e1"))
Bc = ls("c35_confirm_s", "gcB_nosearch", S3); Bs = ls("c35_screen", "gcB_nosearch"); Ec = ls("c36_confirm_s", "c36_N05", S3); Es0 = get(("c40/run.json", "c36_N05"))
Es = get(("c40/run.json", "c36_N05"), (L + "c43a_s2.json", "c43_B40k")); ctrl = ls("c43b_s", "c43_ctrl10k", (0, 2))
def merge(*d): return None if any(x is None for x in d) else {k: v for x in d for k, v in x.items()}
gC = merge(ls("c45_confirm_s", "c45_guid", (0, 2, 3, 4, 5))); gE = merge(Ec, ls("c45_confirm_s", "c36_N05", (4, 5)))
PL = [("Official evaluator, vs kit planner", None, None, None),
      ("steps-to-go score", headO, kit, "C"), ("score split, $\\delta=0.05$", s05, kit, "C"), ("score split, $\\delta=0.1$", s10, kit, "C"), ("lookahead score, $w=0.5$", look, kit, "C"), ("lookahead + noise 0.5", plan, kit, "C"),
      ("Lockstep, vs kit planner", None, None, None),
      ("replan every 2 blocks", get(("runs/gate/gate100.json", "e2")), e1, "S"), ("replan every 4 blocks", get(("runs/gate/gate100.json", "e4")), e1, "S"), ("replan every 8 blocks", get(("runs/gate/gate100.json", "e8")), e1, "S"),
      ("64 candidates", get(("runs/dose/dose100.json", "n64"), ("runs/dose/seed2.json", "n64")), merge(e1, get(("runs/dose/seed2.json", "n16"))), "S"),
      ("Lockstep, vs lookahead planner", None, None, None),
      ("noise 0.5 (confirmation)", ls("c39_s", "noise", S3), base, "C"), ("noise 0.5 + prev + $w$ 1 + 32 cand.", ls("final_s", "final", S3), base, "C"),
      ("Lockstep, vs lookahead + noise 0.5", None, None, None),
      ("kit score instead (noise 0.5)", ls("c46_kitn05_s", "c46_kit_n05", S3), ls("c39_s", "noise", S3), "C"),
      ("noise 0.5 (screen)", ls("screen", "a1"), a0, "S"), ("noise 0.25", ls("screen", "a2"), a0, "S"), ("score along the path", ls("screen", "a3"), a0, "S"), ("consensus of top 4", ls("screen", "a4"), a0, "S"),
      ("keep previous plan as candidate", ls("screen", "a5"), a0, "S"), ("lookahead $w=1$", ls("screen", "a6"), a0, "S"), ("32 candidates", ls("screen", "a7"), a0, "S"), ("4-block rollout, 64 cand.", ls("screen", "a8"), a0, "S"),
      ("patience: skip after 32 calls", ls("two", "patience"), two, "S"), ("coarse target $m{+}2$ when stuck", ls("two", "coarse"), two, "S")]
TR = [("Versus GoalBand at noise 1 (arm B)", None, None, None),
      ("fixed offset 16 (arm F)", ls("c35_confirm_s", "gcF_nosearch", S3), Bc, "C"), ("noise 0.5 (the entry)", Ec, Bc, "C"), ("+ lookahead ranker, 16 cand.", ls("c35_confirm_s", "gcB_rank", S3), Bc, "C"),
      ("offsets from measured distances", ls("c37_screen", "gcM_nosearch"), Bs, "S"), ("train on failed demos too", ls("c38_screen", "gcA_nosearch"), Bs, "S"), ("noise 0", ls("c36_screen", "N0"), Bs, "S"),
      ("execute 4 blocks per plan", ls("c36_screen", "E4"), Bs, "S"), ("patience 16", ls("c36_screen", "P16"), Bs, "S"), ("patience 32", ls("c36_screen", "P32"), Bs, "S"),
      ("Versus the entry (GoalBand, noise 0.5)", None, None, None),
      ("fine-tune without the goal", ls("c46_nogoal_s", "c46_nogoal", (0, 2)), Ec, "C"),
      ("released policy, no fine-tuning", ls("c45_curve_s0", "plan_n1"), Ec, "C"),
      ("+ lookahead ranker, 16 cand.", ls("c43a_s", "c43_Bplan16", (0, 2)), Es, "S"), ("+ lookahead ranker, 4 cand.", ls("c43a_s", "c43_Bplan4", (0, 2)), Es, "S"),
      ("stuck: rewind the subgoal", ls("c41_screen", "c41_rewind"), Es0, "S"), ("stuck: noise 1", ls("c41_screen", "c41_kick"), Es0, "S"), ("stuck: rewind + noise 1", ls("c41_screen", "c41_both"), Es0, "S"),
      ("stuck: noise 1 + 16-cand. search", merge(ls("c41_screen", "c41_search"), ls("c43a_s", "c41_search", (2,))), Es, "S"), ("fine-tune on scripted rescues", ls("c42_screen", "c42_rescue"), Es0, "S"),
      ("goal dropout + guidance 2, 40k steps", ls("c45_screen_s", "c45_guid", (0, 2)), Es, "S"),
      ("stuck: scripted takeover (privileged)", ls("c41_screen", "c41_takeover"), Es0, "P"),
      ("Versus a matched 10k-step control", None, None, None),
      ("goal dropout, guidance 1", ls("c43b_s", "c43_drop_g1", (0, 2)), ctrl, "S"), ("goal dropout, guidance 2", ls("c43b_s", "c43_drop_g2", (0, 2)), ctrl, "S")]
# ---------- forest + table
def forest(ax, rows, title, xlim):
    y = 0; yt, yl = [], []
    for nm, a, b, kind in rows:
        if kind is None:
            y += .45; ax.text(-.03, y, nm, fontsize=8, fontweight="bold", va="center", ha="right", color=INK, transform=ax.get_yaxis_transform()); y += 1; continue
        r = pair(a, b)
        if r is None: print("pending:", nm); continue
        n, ma, mb, d, lo, hi = r; c = {"C": BLUE, "S": GRAY, "P": ORANGE}[kind]
        x0, x1 = max(lo, xlim[0]), min(hi, xlim[1])
        if d < xlim[0]: ax.annotate(f"{d:+.2f}", (xlim[0] + .02, y), xytext=(xlim[0] + .16, y), arrowprops=dict(arrowstyle="->", color=c, lw=1), color=c, fontsize=8, va="center")
        elif d > xlim[1]: ax.annotate(f"{d:+.2f}", (xlim[1] - .02, y), xytext=(xlim[1] - .16, y), arrowprops=dict(arrowstyle="->", color=c, lw=1), color=c, fontsize=8, va="center", ha="right")
        else: ax.plot([x0, x1], [y, y], color=c, lw=1.4); ax.plot(d, y, "o", ms=4.5, color=c, mfc=c if kind != "S" else "white", mew=1.2)
        yt.append(y); yl.append(nm); y += 1
    ax.axvline(0, color=INK, lw=.6); ax.set_yticks(yt, yl, fontsize=8); ax.tick_params(axis="y", length=0); ax.set_ylim(y, -.5); ax.set_xlim(*xlim); ax.set_title(title, loc="left"); ax.set_xlabel("change in mean boxes (paired, 95% CI)"); ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#ececec", lw=.6); ax.set_axisbelow(True)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 4.5)); forest(ax[0], PL, "(a) Planning: frozen policy", (-1.12, 1.0)); forest(ax[1], TR, "(b) Training: GoalBand", (-1.12, 1.0))
h = [plt.Line2D([], [], color=BLUE, marker="o", ms=4.5, lw=1.4), plt.Line2D([], [], color=GRAY, marker="o", mfc="white", ms=4.5, lw=1.4), plt.Line2D([], [], color=ORANGE, marker="o", ms=4.5, lw=1.4)]
fig.legend(h, ["600 or more pairs", "screen, 100-200 pairs", "uses simulator state, not an entry"], ncol=3, loc="lower center", bbox_to_anchor=(.5, -.045), fontsize=8); fig.tight_layout(w_pad=1.5); fig.savefig(FG / "forest.pdf"); plt.close(fig)
with open(O / "all_results.tex", "w") as f:
    for part, rows in (("Planning track", PL), ("Training track", TR)):
        f.write("\\midrule\n\\multicolumn{6}{l}{\\textbf{%s}}\\\\\n" % part)
        for nm, a, b, kind in rows:
            if kind is None: f.write("\\multicolumn{6}{l}{\\emph{%s}}\\\\\n" % nm.replace("1-24", "1--24")); continue
            r = pair(a, b)
            if r is None: f.write(f"\\quad {nm} & \\multicolumn{{5}}{{l}}{{\\pending{{running}}}}\\\\\n"); continue
            n, ma, mb, d, lo, hi = r; f.write(f"\\quad {nm} & {n} & {mb:.3f} & {ma:.3f} & ${d:+.3f}$ & $[{lo:+.2f},\\,{hi:+.2f}]$\\\\\n"); print(f"{part[:8]} {kind} {nm:42s} n {n:4d} ref {mb:.3f} new {ma:.3f} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
# ---------- headline
K = np.arange(1, 5); fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.35), gridspec_kw=dict(width_ratios=[1, 1.15]))
CF = [("kit planner", kit, LIGHT), ("lookahead planner", look, GRAY)] + ([("lookahead + noise 0.5", plan, ORANGE)] if plan else []) + [("GoalBand", entry, BLUE)]
for nm, d, c in CF:
    v = np.array(list(d.values())); ax[1].plot(K, [100 * (v >= k).mean() for k in K], "-o", color=c, lw=1.6, ms=4, label=nm); ax[1].text(4.12, 100 * (v >= 4).mean() + dict(kit=-5, lookahead=4).get(nm.split()[0], 0) + (9 if "noise" in nm else 0), nm.replace(" policy", "\npolicy"), fontsize=8, color=c if c != LIGHT else GRAY, va="center")
ax[1].set_xticks(K, [f"$\\geq${k}" if k < 4 else "4" for k in K]); ax[1].set_xlabel("boxes stacked"); ax[1].set_ylabel("episodes (%)"); ax[1].set_ylim(-6, 104); ax[1].set_xlim(.85, 4.05); ax[1].set_yticks([0, 25, 50, 75, 100]); ax[1].set_title("(b) How high the tower gets", loc="left")
nm = ["policy only*"] + [c[0] for c in CF]; m = [1.27] + [np.mean(list(c[1].values())) for c in CF]; y = np.arange(len(nm))
ax[0].barh(y, m, height=.58, color=["#e3e3e3"] + [c[2] for c in CF])
for i, c in enumerate(CF, 1): lo, hi = boot(list(c[1].values())); ax[0].plot([lo, hi], [i, i], color=INK, lw=1)
for i, v in enumerate(m): ax[0].text(v + .14, i, f"{v:.2f}", va="center", fontsize=8.5)
ax[0].set_yticks(y, nm); ax[0].tick_params(axis="y", length=0); ax[0].invert_yaxis(); ax[0].set_xlim(0, 4); ax[0].set_xlabel("mean boxes (max 4)"); ax[0].set_title("(a) Official score", loc="left"); fig.tight_layout(w_pad=2); fig.savefig(FG / "headline.pdf"); plt.close(fig)
for c in CF: v = np.array(list(c[1].values())); print(c[0], round(v.mean(), 4), [round((v >= k).mean(), 3) for k in K])
# ---------- goal distance
p = np.load(STACK + "/c37/hist.npy"); k = np.arange(1, 65); fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3), gridspec_kw=dict(width_ratios=[1.35, 1]))
ax[0].bar(k, 100 * p, width=1, color=LIGHT, label="met at test time (estimated)"); ax[0].step([.5, .5, 24.5, 24.5], [0, 100 / 24, 100 / 24, 0], color=BLUE, lw=1.6, label="band 1-24 (GoalBand)"); ax[0].axvline(16, color=ORANGE, lw=1.6, label="fixed 16 (F)")
ax[0].set_xlabel("blocks to the goal, $k$"); ax[0].set_ylabel("share (%)"); ax[0].set_xlim(0, 66); ax[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(.42, 1.0)); ax[0].set_xticks([1, 16, 24, 40, 64], ["1", "16", "24", "40", "64+"]); ax[0].set_ylim(0, 6.6); ax[0].set_title("(a) Goal distance: training and test", loc="left")
Q = [("fixed 16 (F)", ls("c35_screen", "gcF_nosearch"), ORANGE), ("band 1-24 (GoalBand)", Bs, BLUE), ("measured (M)", ls("c37_screen", "gcM_nosearch"), GRAY), ("B + failed demos (A)", ls("c38_screen", "gcA_nosearch"), GRAY)]
for i, (n_, d, c) in enumerate(Q):
    v = list(d.values()); lo, hi = boot(v); ax[1].barh(i, np.mean(v), height=.58, color=c, alpha=1 if c != GRAY else .55); ax[1].plot([lo, hi], [i, i], color=INK, lw=1); ax[1].text(hi + .07, i, f"{np.mean(v):.2f}", va="center", fontsize=8.5)
ax[1].set_yticks(range(4), [q[0] for q in Q]); ax[1].tick_params(axis="y", length=0); ax[1].invert_yaxis(); ax[1].set_xlim(0, 4); ax[1].set_xlabel("mean boxes"); ax[1].set_title("(b) Closed loop, 100 episodes", loc="left"); fig.tight_layout(w_pad=1.5); fig.savefig(FG / "goal_distance.pdf"); plt.close(fig)
# ---------- compute curve
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.2)); G = [(358, "e1"), (180, "e2"), (90, "e4"), (45, "e8")]
def curve(a, pts, c, lab):
    X = [x for x, d in pts]; M = [np.mean(list(d.values())) for _, d in pts]; CI = [boot(list(d.values())) for _, d in pts]; a.errorbar(X, M, yerr=[[m - l for m, (l, h_) in zip(M, CI)], [h_ - m for m, (l, h_) in zip(M, CI)]], fmt="-o", color=c, ms=4, lw=1.5, elinewidth=1, label=lab)
curve(ax[0], [(x, get(("runs/gate/gate100.json", r))) for x, r in G], GRAY, "kit planner"); ax[0].set_xscale("log"); ax[0].set_xticks([45, 90, 180, 358], ["45", "90", "180", "358"]); ax[0].minorticks_off(); ax[0].set_xlabel("planning calls per episode"); ax[0].set_ylabel("mean boxes"); ax[0].set_title("(a) How often to replan", loc="left"); ax[0].legend(fontsize=7.5)
curve(ax[1], [(n_, d) for n_, d in ((1, get(("runs/dose/dose100.json", "n1"))), (4, get(("runs/dose/dose100.json", "n4"))), (16, e1), (64, get(("runs/dose/dose100.json", "n64"))))], GRAY, "kit planner (100 episodes)")
cv = [(n_, ls("c45_curve_s0", f"plan_n{n_}")) for n_ in (1, 4, 8, 32)]
if all(d for _, d in cv): curve(ax[1], sorted(cv + [(16, ls("c39_s0", "noise"))]), BLUE, "lookahead + noise 0.5 (200 episodes)")
else: print("pending: planning curve")
ax[1].set_xscale("log", base=2); ax[1].set_xticks([1, 4, 8, 16, 32, 64], ["1", "4", "8", "16", "32", "64"]); ax[1].minorticks_off(); ax[1].set_xlabel("candidates per plan"); ax[1].set_title("(b) How many candidates", loc="left"); ax[1].legend(fontsize=7.5)
for a in ax: a.set_ylim(0, 2.6)
fig.tight_layout(w_pad=2); fig.savefig(FG / "compute.pdf"); plt.close(fig)
# ---------- validation loss
C = list(csv.DictReader(open(R / "docs/report_data/curves.csv"))); fig, ax = plt.subplots(figsize=(3.3, 2.1))
for run, lab, c in (("c35/F", "fixed 16 (F): 0.66 boxes", ORANGE), ("c35/B", "band 1-24 (GoalBand): 2.87 boxes", BLUE)):
    P = [(int(r["step"]) / 1000, float(r["val_loss"])) for r in C if r["run"] == run and r["val_loss"]]; ax.plot(*zip(*P), "-o", color=c, ms=3, lw=1.5, label=lab)
ax.set_xlabel("training step (thousands)"); ax.set_ylabel("validation loss"); ax.set_ylim(.171, .1752); ax.legend(fontsize=8, loc="upper right"); fig.tight_layout(); fig.savefig(FG / "val_loss.pdf"); plt.close(fig)
