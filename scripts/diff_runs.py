#!/usr/bin/env python3
"""Side-by-side metric diff between two (or more) HCRA eval runs.

Usage:
  python3 scripts/diff_runs.py <runA_dir> <runB_dir> [<runC_dir> ...]

Compares: success, closest distance per robot, frame counts, comms/tool counts,
per-label detection counts + min_err_m + n_within_5m, and VLM aggregates.
Intended to make A/B testing of code changes a one-shot read.
"""

from __future__ import annotations

import json
import os
import sys


def _load(d: str) -> dict:
    p = os.path.join(d, "summary.json")
    if not os.path.exists(p):
        return {"_missing": True, "_label": os.path.basename(d.rstrip("/"))}
    s = json.load(open(p))
    s["_label"] = s.get("label", os.path.basename(d.rstrip("/")))
    return s


def _short_label(s: dict) -> str:
    return s.get("_label", "?")


def _fmt_close(d):
    return f"{d:.2f}m" if isinstance(d, (int, float)) and d != float("inf") else "n/a"


def _row(name: str, vals: list, width: int = 16) -> str:
    return name.ljust(28) + "".join(str(v).ljust(width) for v in vals)


def _print_table(title: str, header: list, rows: list[tuple[str, list]]) -> None:
    print(f"\n## {title}")
    print(_row("", header))
    print("-" * (28 + len(header) * 16))
    for name, vals in rows:
        print(_row(name, vals))


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: diff_runs.py <runA_dir> <runB_dir> [<runC_dir> ...]")
        return 2

    runs = [_load(d) for d in sys.argv[1:]]
    labels = [_short_label(r) for r in runs]

    if any(r.get("_missing") for r in runs):
        print("WARNING: missing summary.json in one or more runs:")
        for r, p in zip(runs, sys.argv[1:]):
            if r.get("_missing"):
                print(f"  {p}")

    print(_row("metric", labels))

    # Outcome
    rows: list = []
    rows.append(("success",       [str(r.get("success")) for r in runs]))
    rows.append(("reason",        [str(r.get("reason", ""))[:14] for r in runs]))
    rows.append(("elapsed_s",     [f"{r.get('elapsed_s', 0):.0f}" for r in runs]))
    _print_table("Outcome", labels, rows)

    # Arrival
    rows = []
    for name in ("uav", "ugv"):
        rows.append((f"closest {name}",
                     [_fmt_close((r.get("closest") or {}).get(name)) for r in runs]))
    _print_table("Arrival", labels, rows)

    # Frame / comms counts
    rows = []
    for k in ("n_uav_frames", "n_ugv_frames", "n_strategize",
              "n_broadcast", "n_report_find", "n_peer_msgs"):
        rows.append((k, [str(r.get(k, 0)) for r in runs]))
    _print_table("Activity counters", labels, rows)

    # VLM
    rows = []
    for who in ("uav", "ugv"):
        key = f"vlm_{who}"
        rows.append((f"{who} cycles attempted",
                     [str((r.get(key) or {}).get("cycles_attempted", 0)) for r in runs]))
        rows.append((f"{who} cycles errored",
                     [str((r.get(key) or {}).get("cycles_errored", 0)) for r in runs]))
        rows.append((f"{who} confirms",
                     [str((r.get(key) or {}).get("confirms", 0)) for r in runs]))
        rows.append((f"{who} rejects",
                     [str((r.get(key) or {}).get("rejects", 0)) for r in runs]))
        rows.append((f"{who} reprojections",
                     [str((r.get(key) or {}).get("reprojections", 0)) for r in runs]))
        mac = [(r.get(key) or {}).get("mean_api_s") for r in runs]
        rows.append((f"{who} mean_api_s",
                     [f"{v:.2f}" if isinstance(v, (int, float)) else "-" for v in mac]))
    _print_table("VLM verifier", labels, rows)

    # Detections per label per agent
    # Union of labels seen
    for agent in ("uav", "ugv"):
        all_lbls = set()
        for r in runs:
            all_lbls.update((r.get(f"det_{agent}") or {}).keys())
        if not all_lbls:
            continue
        rows = []
        for lbl in sorted(all_lbls):
            rows.append((f"{lbl} count",
                         [str(((r.get(f'det_{agent}') or {}).get(lbl) or {}).get("count", 0))
                          for r in runs]))
            rows.append((f"{lbl} min_err_m",
                         [f"{v:.1f}" if isinstance(v := ((r.get(f'det_{agent}') or {})
                                                         .get(lbl) or {}).get("min_err_m"),
                                                    (int, float)) and v != float('inf') else "-"
                          for r in runs]))
            rows.append((f"{lbl} hits ≤5m",
                         [str(((r.get(f'det_{agent}') or {}).get(lbl) or {}).get("n_within_5m", 0))
                          for r in runs]))
        _print_table(f"{agent.upper()} detections", labels, rows)

    return 0


if __name__ == "__main__":
    sys.exit(main())
