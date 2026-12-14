"""C40: what a stall looks like physically. Reads the per-block states written by lockstep --states.
Stall = the active subgoal unchanged for >= 80 blocks (400 steps). For every stall: what the hand holds, where the boxes
are relative to the goal zone and the tower, and whether boxes get placed while the subgoal does not advance.
Usage: python analysis/c40_stalls.py <states prefix dir> <run.json>"""
import glob, json, sys
from collections import Counter
import numpy as np

D, RUN = sys.argv[1], sys.argv[2]
run = {e["scene"]: e for e in json.load(open(RUN))["episodes"]}
rows, cats = [], Counter()
for f in sorted(glob.glob(f"{D}/ep_*.json")):
    ep = json.load(open(f)); S = ep["states"]; gx, gy = ep["goal_xy"]; h = ep["half"]
    g = np.array([s["goal"] for s in S]); n = len(S)
    # runs of constant subgoal
    starts = [0] + [i for i in range(1, n) if g[i] != g[i - 1]]
    ends = starts[1:] + [n]
    for a, b in zip(starts, ends):
        if b - a < 80:
            continue
        W = S[a:b]
        c = np.array([s["center"] for s in W])                       # [T, boxes, 3]
        zone = (np.abs(c[..., 0] - gx) <= h) & (np.abs(c[..., 1] - gy) <= h)
        held = np.array([s["hand_c"] for s in W]) > 0
        ground = np.array([s["ground_c"] for s in W]) > 0
        count = np.array([s["count"] for s in W]); placed = np.array([s["placed"] for s in W])
        hand = np.array([s["hand"] for s in W])
        hand_goal = np.hypot(hand[:, 0] - gx, hand[:, 1] - gy)
        loose_in_zone = ((zone & ~held).sum(1) - count).clip(0)      # boxes in the zone, not held, not in the tower
        # nearest box not in the zone and not on the ground: distance from the hand
        out = ~zone & ~ground
        dist = np.where(out, np.linalg.norm(c - hand[:, None], axis=-1), np.inf).min(1)
        r = dict(scene=ep["scene"], subgoal=int(g[a]), blocks=b - a, until_end=b == n,
                 placed_start=int(placed[0]), placed_end=int(placed[-1]), placed_max=int(placed.max()),
                 placed_min=int(placed.min()),
                 held=float(held.any(1).mean()), loose=float((loose_in_zone > 0).mean()), ground=bool(ground.any()),
                 hand_goal=float(np.median(hand_goal)), near_box=float(np.median(dist[np.isfinite(dist)])) if np.isfinite(dist).any() else None,
                 boxes_left=int(np.median(out.sum(1))))
        # one label per stall, in priority order
        if r["placed_min"] < r["placed_start"] or r["placed_end"] < r["placed_max"]:
            lab = "tower lost boxes during the stall"
        elif r["placed_max"] > r["placed_start"]:
            lab = "boxes placed, but the subgoal picture never matched"
        elif r["ground"]:
            lab = "a box fell off the table"
        elif r["loose"] > 0.5:
            lab = "a box sits loose in the goal zone (not on the tower)"
        elif r["held"] > 0.5:
            lab = "holding a box most of the stall, not placing it"
        else:
            lab = "hand empty, no box moved (hovering / failing to grasp)"
        r["label"] = lab; cats[lab] += 1; rows.append(r)
print(f"episodes {len(run)}, peak {np.mean([e['max_placed'] for e in run.values()]):.2f}; stalls >= 80 blocks: {len(rows)} "
      f"in {len({r['scene'] for r in rows})} episodes; last until the end: {np.mean([r['until_end'] for r in rows]):.2f}")
print("boxes placed at stall start:", dict(Counter(r["placed_start"] for r in rows)))
print("subgoal index at stall:", np.percentile([r["subgoal"] for r in rows], [10, 50, 90]).tolist())
for lab, k in cats.most_common():
    R = [r for r in rows if r["label"] == lab]
    print(f"{k:3d}  {lab:58s} held {np.mean([r['held'] for r in R]):.2f}  hand-goal {np.median([r['hand_goal'] for r in R]):.3f} m  "
          f"nearest free box {np.median([r['near_box'] for r in R if r['near_box'] is not None]):.3f} m  "
          f"until end {np.mean([r['until_end'] for r in R]):.2f}")
json.dump(rows, open(f"{D}/../stalls.json", "w"), indent=0)
