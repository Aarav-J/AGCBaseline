#!/usr/bin/env python3
"""Render a single PNG visualizing an HCRA eval run.

Plots:
  - Ground-truth church + per-robot arrival-radius circles
  - Both robot trajectories from gt_trace.jsonl
  - Every projected detection (color by label, alpha by confidence)
  - VLM verdicts from vlm.jsonl (green ✓ confirmed, red ✗ rejected, blue ⟳ reprojected)

Usage:
  python3 scripts/plot_run.py <eval_dir>           # writes <eval_dir>/plot.png
  python3 scripts/plot_run.py <eval_dir> -o out.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict


def _read_jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def _read_frames(eval_dir: str, agent: str) -> list:
    fdir = os.path.join(eval_dir, agent, "frames")
    if not os.path.isdir(fdir):
        return []
    out = []
    for n in sorted(os.listdir(fdir)):
        if n.endswith(".json"):
            try:
                out.append(json.load(open(os.path.join(fdir, n))))
            except Exception:
                pass
    return out


def _label_color(label: str) -> str:
    palette = {
        "building": "#2ca02c", "church": "#2ca02c", "structure": "#9467bd",
        "tower":    "#17becf", "chapel": "#2ca02c", "cathedral": "#2ca02c",
        "vehicle":  "#ff7f0e", "tree":   "#8c564b", "pole":     "#bcbd22",
        "person":   "#e377c2",
    }
    return palette.get(label.split()[0].lower(), "#7f7f7f")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("eval_dir")
    p.add_argument("-o", "--output", default=None,
                   help="Output PNG path (default: <eval_dir>/plot.png)")
    p.add_argument("--lim", type=float, default=None,
                   help="Half-extent of axes (m). Default: auto.")
    args = p.parse_args()

    d = args.eval_dir
    if not os.path.isdir(d):
        print(f"not a dir: {d}", file=sys.stderr)
        return 2

    # Headless backend, matplotlib only loaded once we know inputs exist
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    summary_path = os.path.join(d, "summary.json")
    if not os.path.exists(summary_path):
        print(f"missing summary.json in {d}", file=sys.stderr)
        return 2
    summary = json.load(open(summary_path))
    cx, cy = summary.get("gt_church", [0.0, 0.0])
    radii  = summary.get("arrival_radius", {"uav": 10.0, "ugv": 5.0})

    # Trajectories
    trace = _read_jsonl(os.path.join(d, "gt_trace.jsonl"))
    paths = {"uav": [], "ugv": []}
    for snap in trace:
        for name in ("uav", "ugv"):
            k = f"{name}_pos"
            if k in snap:
                paths[name].append(snap[k])

    # Detections
    det_points: dict = defaultdict(list)  # label -> [(x, y, conf, robot), ...]
    for agent in ("uav", "ugv"):
        for fr in _read_frames(d, agent):
            for pd in fr.get("projected_detections", []):
                det_points[pd["label"]].append(
                    (pd["x"], pd["y"], pd.get("confidence", 0.0), agent)
                )

    # VLM events
    vlm_marks = []   # list of dicts {x, y, kind: confirm|reject|reproject_old|reproject_new, agent}
    for agent in ("uav", "ugv"):
        rows = _read_jsonl(os.path.join(d, agent, "vlm.jsonl"))
        for r in rows:
            if r.get("kind") != "vlm_cycle":
                continue
            cands = r.get("candidates", []) or []
            verds = r.get("verdicts",   []) or []
            for c, v in zip(cands, verds):
                if v.get("confirmed"):
                    vlm_marks.append({"x": c["x"], "y": c["y"],
                                      "kind": "confirm", "agent": agent})
                else:
                    vlm_marks.append({"x": c["x"], "y": c["y"],
                                      "kind": "reject",  "agent": agent})
            for rp in r.get("reprojections", []) or []:
                ox, oy = rp.get("old", [None, None])
                nx, ny = rp.get("new", [None, None])
                if None not in (ox, oy):
                    vlm_marks.append({"x": ox, "y": oy,
                                      "kind": "reproject_old", "agent": agent})
                if None not in (nx, ny):
                    vlm_marks.append({"x": nx, "y": ny,
                                      "kind": "reproject_new", "agent": agent})

    # ── Figure ───────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_aspect("equal")

    # Detections (drawn first so they sit under trajectories)
    for lbl, pts in det_points.items():
        color = _label_color(lbl)
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        alphas = [max(0.1, min(0.9, p[2])) for p in pts]
        ax.scatter(xs, ys, c=color, s=14, alpha=0.4,
                   edgecolors="none", label=f"{lbl} (n={len(pts)})")

    # GT + arrival circles
    ax.add_patch(mpatches.Circle((cx, cy), radii.get("uav", 10.0),
                                 fill=False, ec="#1f77b4", ls="--", lw=1.2,
                                 label=f"uav radius={radii.get('uav',10.0)}m"))
    ax.add_patch(mpatches.Circle((cx, cy), radii.get("ugv", 5.0),
                                 fill=False, ec="#d62728", ls="--", lw=1.2,
                                 label=f"ugv radius={radii.get('ugv',5.0)}m"))
    ax.plot(cx, cy, marker="*", ms=22, mec="black", mfc="gold",
            mew=1.0, label=f"GT church ({cx:.1f},{cy:.1f})", zorder=6)

    # Trajectories
    if paths["uav"]:
        xs, ys = zip(*paths["uav"])
        ax.plot(xs, ys, color="#1f77b4", lw=1.5, alpha=0.85,
                label=f"UAV path (n={len(xs)})", zorder=4)
        ax.plot(xs[-1], ys[-1], marker="o", ms=8, mec="black",
                mfc="#1f77b4", zorder=5)
    if paths["ugv"]:
        xs, ys = zip(*paths["ugv"])
        ax.plot(xs, ys, color="#d62728", lw=1.5, alpha=0.85,
                label=f"UGV path (n={len(xs)})", zorder=4)
        ax.plot(xs[-1], ys[-1], marker="s", ms=8, mec="black",
                mfc="#d62728", zorder=5)

    # VLM marks
    confirm_pts = [(m["x"], m["y"]) for m in vlm_marks if m["kind"] == "confirm"]
    reject_pts  = [(m["x"], m["y"]) for m in vlm_marks if m["kind"] == "reject"]
    rp_old      = [(m["x"], m["y"]) for m in vlm_marks if m["kind"] == "reproject_old"]
    rp_new      = [(m["x"], m["y"]) for m in vlm_marks if m["kind"] == "reproject_new"]
    if confirm_pts:
        xs, ys = zip(*confirm_pts)
        ax.scatter(xs, ys, marker="P", c="#2ca02c", s=80, edgecolors="black",
                   lw=0.6, zorder=7, label=f"VLM ✓ confirm (n={len(xs)})")
    if reject_pts:
        xs, ys = zip(*reject_pts)
        ax.scatter(xs, ys, marker="X", c="#d62728", s=60, edgecolors="black",
                   lw=0.6, zorder=7, label=f"VLM ✗ reject (n={len(xs)})")
    if rp_old or rp_new:
        # Draw arrows old→new to show the reprojection move
        for old, new in zip(rp_old, rp_new):
            ax.annotate("", xy=new, xytext=old,
                        arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.2),
                        zorder=8)
        if rp_new:
            xs, ys = zip(*rp_new)
            ax.scatter(xs, ys, marker="D", c="#9467bd", s=50, edgecolors="black",
                       lw=0.6, zorder=8, label=f"VLM reprojected (n={len(xs)})")

    # Auto-extent
    if args.lim is None:
        all_x = [cx] + [p[0] for v in paths.values() for p in v] + \
                [p[0] for pts in det_points.values() for p in pts]
        all_y = [cy] + [p[1] for v in paths.values() for p in v] + \
                [p[1] for pts in det_points.values() for p in pts]
        if all_x:
            mn = min(min(all_x), min(all_y)) - 5.0
            mx = max(max(all_x), max(all_y)) + 5.0
            half = max(abs(mn), abs(mx))
            ax.set_xlim(-half, half); ax.set_ylim(-half, half)
    else:
        ax.set_xlim(-args.lim, args.lim); ax.set_ylim(-args.lim, args.lim)

    ax.grid(True, ls=":", alpha=0.4)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    success = summary.get("success")
    reason  = summary.get("reason", "")
    elapsed = summary.get("elapsed_s", 0.0)
    label   = summary.get("label", os.path.basename(d.rstrip("/")))
    closest = summary.get("closest", {})
    title = (f"{label} — {'SUCCESS' if success else 'FAIL'} ({elapsed:.0f}s) — "
             f"closest uav={closest.get('uav', 0):.1f}m ugv={closest.get('ugv', 0):.1f}m")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8,
              framealpha=0.9)

    out_path = args.output or os.path.join(d, "plot.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
