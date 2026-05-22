#!/usr/bin/env python3
"""Quick post-run inspector for an HCRA eval temp dir.

Usage: python3 scripts/inspect_eval.py <eval_dir>

Prints:
  - summary.json fields
  - first/last 6 frames' key info (per agent)
  - all strategize/broadcast messages
  - per-agent detection-by-label totals
  - top mission.log warnings/errors
"""

import json
import os
import sys


def _read_jsonl(p):
    if not os.path.exists(p):
        return []
    out = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: inspect_eval.py <eval_dir>")
        return 2
    d = sys.argv[1]
    if not os.path.isdir(d):
        print(f"not a dir: {d}")
        return 2

    summary = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else {}
    print("=== SUMMARY ===")
    for k in ("label", "success", "reason", "elapsed_s",
              "closest", "final_pos", "gt_church", "arrival_radius",
              "n_uav_frames", "n_ugv_frames", "n_strategize",
              "n_broadcast", "n_report_find", "tool_calls",
              "det_uav", "det_ugv"):
        if k in summary:
            print(f"  {k}: {summary[k]}")
    print()

    comms = _read_jsonl(os.path.join(d, "comms.jsonl"))
    print(f"=== COMMS ({len(comms)} events) ===")
    strat = [r for r in comms if r.get("kind") == "tool_call" and r.get("tool") == "strategize"]
    bcast = [r for r in comms if r.get("kind") == "tool_call" and r.get("tool") == "broadcast"]
    rfind = [r for r in comms if r.get("kind") == "tool_call" and r.get("tool") == "report_finding"]
    gate_blocked = [r for r in comms if r.get("kind") == "tool_result"
                     and "GATE BLOCKED" in str(r.get("result", ""))]
    print(f"  strategize calls:  {len(strat)}")
    print(f"  broadcast calls:   {len(bcast)}")
    print(f"  report_finding:    {len(rfind)}")
    print(f"  gate-blocked DONE: {len(gate_blocked)}")
    print()

    print("=== STRATEGY MESSAGES ===")
    for r in strat:
        msg = (r.get("args") or {}).get("message", "")
        print(f"  [{r['agent']} t{r.get('turn','?')}] {msg}")
    print()

    print("=== REPORT_FINDING ===")
    for r in rfind:
        a = r.get("args") or {}
        print(f"  [{r['agent']} t{r.get('turn','?')}] {a.get('label')}@({a.get('x')},{a.get('y')}) conf={a.get('confidence')}")
    print()

    print("=== BROADCASTS ===")
    for r in bcast:
        msg = (r.get("args") or {}).get("message", "")
        print(f"  [{r['agent']} t{r.get('turn','?')}] {msg}")
    print()

    if gate_blocked:
        print("=== GATE-BLOCKED (premature DONE attempts) ===")
        for r in gate_blocked[:8]:
            print(f"  [{r['agent']} t{r.get('turn','?')}] {str(r.get('result',''))[:200]}")
        print()

    # Frame summary per agent
    for agent in ("uav", "ugv"):
        fdir = os.path.join(d, agent, "frames")
        if not os.path.isdir(fdir):
            continue
        files = sorted([f for f in os.listdir(fdir) if f.endswith(".json")])
        print(f"=== {agent.upper()} FRAMES ({len(files)}) ===")
        if not files:
            print("  none")
            continue
        for fn in files[:3] + files[-3:]:
            j = json.load(open(os.path.join(fdir, fn)))
            n_raw = len(j.get("raw_detections", []))
            n_proj = len(j.get("projected_detections", []))
            r = j.get("robot_pos", [0,0])
            print(f"  {fn}: robot=({r[0]:.1f},{r[1]:.1f}) raw={n_raw} proj={n_proj}")
            for d_ in j.get("projected_detections", [])[:3]:
                print(f"      → {d_['label']}@({d_['x']:.1f},{d_['y']:.1f}) conf={d_['confidence']:.2f}")
        print()

    # Tail of mission.log + sim.log
    for log in ("mission.log", "sim.log"):
        path = os.path.join(d, log)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            lines = f.readlines()
        print(f"=== {log} (last 40 lines) ===")
        for ln in lines[-40:]:
            print(f"  {ln.rstrip()}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
