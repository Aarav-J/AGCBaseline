#!/usr/bin/env python3
"""
Closed-loop evaluation harness for HCRA missions.

Launches Isaac Sim (headless) and the mission stack as subprocesses, watches
ground-truth robot positions vs the church position, records all per-frame
perception artifacts and full conversation logs, and produces a structured
report at the end of the run.

Usage:
  python3 eval_runner.py --goal "Go to the church" --model openai
  python3 eval_runner.py --keep                       # keep temp dir after run
  python3 eval_runner.py --label algorithm_v2         # name this run
  python3 eval_runner.py --stack cladera --goal "Go to the church"
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import zmq

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def _load_dotenv(path: str) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ (does not override existing)."""
    if not os.path.isfile(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


# Ground-truth arrival radius per robot (m).  Mission succeeds when BOTH robots
# get within their respective radii of the church simultaneously OR within the
# same evaluation poll cycle.
ARRIVAL_RADIUS = {"uav": 10.0, "ugv": 5.0}

POLL_INTERVAL_S       = 1.0
SIM_BOOT_TIMEOUT_S    = 240    # Isaac Sim cold start can be slow
DEFAULT_TIME_BUDGET_S = 15 * 60


# ── Subprocess helpers ───────────────────────────────────────────────────────

def _term_tree(proc: subprocess.Popen, name: str, soft_wait: float = 5.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    print(f"[eval] Terminating {name}…")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception as e:
        print(f"[eval]   sigterm failed: {e}")
    try:
        proc.wait(timeout=soft_wait)
        return
    except subprocess.TimeoutExpired:
        pass
    print(f"[eval]   {name} did not exit on SIGTERM — sending SIGKILL")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def _kill_stragglers(grace_s: float = 0.5) -> None:
    """Best-effort pkill of any leftover HCRA processes before / after a run.

    Isaac Sim's python.sh wrapper exec's the kit-bundled python — process group
    cleanup is sometimes incomplete, so we also pattern-match by command line.
    """
    patterns = [
        os.path.join(_REPO_ROOT, "sim.py"),
        os.path.join(_REPO_ROOT, "mission_main.py"),
        os.path.join(_REPO_ROOT, "mission_agent.py"),
        os.path.join(_REPO_ROOT, "cladera", "cladera_main.py"),
        os.path.join(_REPO_ROOT, "cladera", "spine_runner.py"),
    ]
    killed_any = False
    for pat in patterns:
        r = subprocess.run(["pkill", "-9", "-f", pat],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode == 0:
            killed_any = True
    # When something WAS killed, give the kernel + GPU driver a moment to free
    # CUDA contexts; Isaac Sim immediately re-launched after a hard-kill of a
    # sibling Kit process is unstable (silent SIGKILL on boot).
    time.sleep(8.0 if killed_any else grace_s)


# ── ZMQ helpers ──────────────────────────────────────────────────────────────

def _new_req(ctx: zmq.Context, host: str, port: int, rcv_ms: int = 3000) -> zmq.Socket:
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, rcv_ms)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(f"tcp://{host}:{port}")
    return sock


def _send_recv(ctx, host, port, cmd: dict, rcv_ms: int = 3000):
    """One-shot request: open socket, send, recv, close. Avoids REQ state issues."""
    sock = _new_req(ctx, host, port, rcv_ms)
    try:
        sock.send_json(cmd)
        return sock.recv_json()
    except zmq.error.Again:
        return None
    finally:
        sock.close()


def wait_for_sim(ctx, host, port, timeout_s, sim_proc) -> bool:
    """Probe the sim's ZMQ port until it responds, sim dies, or timeout."""
    print(f"[eval] Waiting for sim ZMQ on {host}:{port} (up to {timeout_s}s)…")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if sim_proc.poll() is not None:
            print(f"[eval] Sim process died (rc={sim_proc.returncode}) before ZMQ was ready.")
            return False
        r = _send_recv(ctx, host, port, {"cmd": "get_pose", "agent": "uav"}, rcv_ms=1500)
        if r and r.get("ok") and r.get("result"):
            print(f"[eval] Sim ZMQ ready after {int(time.time() - (deadline - timeout_s))}s.")
            return True
        time.sleep(2.0)
    return False


# ── Reporting ────────────────────────────────────────────────────────────────

def _read_comms(eval_dir: str) -> list:
    path = os.path.join(eval_dir, "comms.jsonl")
    if not os.path.exists(path):
        return []
    rows: list = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _read_frames(eval_dir: str, agent_id: str) -> list:
    fdir = os.path.join(eval_dir, agent_id, "frames")
    if not os.path.isdir(fdir):
        return []
    frames: list = []
    for name in sorted(os.listdir(fdir)):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(fdir, name)) as f:
                frames.append(json.load(f))
        except Exception:
            continue
    return frames


def summarize_detections(frames: list, gt_xy: tuple) -> dict:
    """Per-label stats. Computes distance-to-GT for EVERY projected detection,
    not just label=='church' — most detections come in as 'structure'/'vehicle'/
    'tree' etc., so we need to see where each label's projections land regardless
    of name. The key debug metric is n_within_5m: did *anything* localize on the
    GT, under whatever label?"""
    by_label: dict = {}
    cx, cy = gt_xy
    for fr in frames:
        for d in fr.get("projected_detections", []):
            lbl = d["label"]
            entry = by_label.setdefault(lbl, {
                "n": 0, "conf_sum": 0.0,
                "err_sum": 0.0, "min_err": float("inf"),
                "n_within_2m": 0, "n_within_5m": 0, "n_within_10m": 0,
            })
            entry["n"]        += 1
            entry["conf_sum"] += d["confidence"]
            err = ((d["x"] - cx) ** 2 + (d["y"] - cy) ** 2) ** 0.5
            entry["err_sum"] += err
            if err < entry["min_err"]:
                entry["min_err"] = err
            if err <= 2.0:  entry["n_within_2m"]  += 1
            if err <= 5.0:  entry["n_within_5m"]  += 1
            if err <= 10.0: entry["n_within_10m"] += 1
    out = {}
    for lbl, e in by_label.items():
        out[lbl] = {
            "count":        e["n"],
            "mean_conf":    e["conf_sum"] / max(1, e["n"]),
            "mean_err_m":   e["err_sum"]  / max(1, e["n"]),
            "min_err_m":    e["min_err"],
            "n_within_2m":  e["n_within_2m"],
            "n_within_5m":  e["n_within_5m"],
            "n_within_10m": e["n_within_10m"],
        }
    return out


def summarize_vlm(eval_dir: str, agent_id: str) -> dict:
    """Parse <eval_dir>/<agent>/vlm.jsonl into aggregate counters.

    Event kinds emitted by VlmVerifier:
      - vlm_cycle  : completed cycle, carries 'verdicts', 'reprojections', 'api_s'
      - vlm_skip   : cycle had no candidates
      - vlm_error  : Claude/GPT call raised
    """
    path = os.path.join(eval_dir, agent_id, "vlm.jsonl")
    out = {
        "cycles_attempted":      0,  # vlm_cycle events
        "cycles_skipped":        0,  # vlm_skip events
        "cycles_errored":        0,  # vlm_error events
        "total_verdicts":        0,
        "confirms":              0,
        "rejects":               0,
        "reprojections":         0,
        "mean_api_s":            None,
        "mean_reproject_delta_m": None,
        "max_reproject_delta_m":  None,
    }
    if not os.path.exists(path):
        return out
    api_times: list = []
    deltas:    list = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            kind = r.get("kind")
            if kind == "vlm_skip":
                out["cycles_skipped"] += 1
            elif kind == "vlm_error":
                out["cycles_errored"] += 1
            elif kind == "vlm_cycle":
                out["cycles_attempted"] += 1
                a = r.get("api_s")
                if isinstance(a, (int, float)):
                    api_times.append(float(a))
                for v in r.get("verdicts", []) or []:
                    out["total_verdicts"] += 1
                    if v.get("confirmed"):
                        out["confirms"] += 1
                    else:
                        out["rejects"]  += 1
                for rp in r.get("reprojections", []) or []:
                    out["reprojections"] += 1
                    d = rp.get("delta_m")
                    if isinstance(d, (int, float)):
                        deltas.append(float(d))
    if api_times:
        out["mean_api_s"] = sum(api_times) / len(api_times)
    if deltas:
        out["mean_reproject_delta_m"] = sum(deltas) / len(deltas)
        out["max_reproject_delta_m"]  = max(deltas)
    return out


def _count_graph_bus_events(eval_dir: str) -> int:
    path = os.path.join(eval_dir, "graph_bus.jsonl")
    if not os.path.isfile(path):
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def write_report(eval_dir: str, result: dict) -> None:
    rows = _read_comms(eval_dir)
    uav_frames = _read_frames(eval_dir, "uav")
    ugv_frames = _read_frames(eval_dir, "ugv")
    cx, cy, _ = result["gt"]["church"]

    # Strategy / tool call counts
    n_strategize = sum(1 for r in rows if r.get("kind") == "tool_call" and r.get("tool") == "strategize")
    n_broadcast  = sum(1 for r in rows if r.get("kind") == "tool_call" and r.get("tool") == "broadcast")
    n_report_find = sum(1 for r in rows if r.get("kind") == "tool_call" and r.get("tool") == "report_finding")
    n_peer_msgs  = sum(1 for r in rows if r.get("kind") == "peer_in")
    n_cmd_msgs   = sum(1 for r in rows if r.get("kind") == "commander_in")
    by_tool: dict = {}
    for r in rows:
        if r.get("kind") == "tool_call":
            t = r.get("tool", "?")
            by_tool[t] = by_tool.get(t, 0) + 1

    det_uav = summarize_detections(uav_frames, (cx, cy))
    det_ugv = summarize_detections(ugv_frames, (cx, cy))
    vlm_uav = summarize_vlm(eval_dir, "uav")
    vlm_ugv = summarize_vlm(eval_dir, "ugv")

    # Save summary.json
    summary = {
        "label":          result.get("label"),
        "stack":          result.get("stack", "hcra"),
        "success":        result["success"],
        "primary_success": result.get("primary_success", result["success"]),
        "secondary_success": result.get("secondary_success", False),
        "spine_answer":   result.get("spine_answer", False),
        "reason":         result["reason"],
        "elapsed_s":      result["elapsed_s"],
        "gt_church":      [cx, cy],
        "arrival_radius": ARRIVAL_RADIUS,
        "closest":        result["closest"],
        "final_pos":      result["final_pos"],
        "ugv_closest_m":  result["closest"].get("ugv"),
        "uav_closest_m":  result["closest"].get("uav"),
        "graph_sync_events": _count_graph_bus_events(eval_dir),
        "n_uav_frames":   len(uav_frames),
        "n_ugv_frames":   len(ugv_frames),
        "n_strategize":   n_strategize,
        "n_broadcast":    n_broadcast,
        "n_report_find":  n_report_find,
        "n_peer_msgs":    n_peer_msgs,
        "n_cmd_msgs":     n_cmd_msgs,
        "tool_calls":     by_tool,
        "det_uav":        det_uav,
        "det_ugv":        det_ugv,
        "vlm_uav":        vlm_uav,
        "vlm_ugv":        vlm_ugv,
    }
    with open(os.path.join(eval_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Build human-readable report
    lines: list = []
    push = lines.append
    push(f"# HCRA Eval Report — {result.get('label', 'run')}")
    push("")
    push(f"- **Goal:** {result.get('goal')}")
    push(f"- **Model:** {result.get('model')}")
    push(f"- **Stack:** {result.get('stack', 'hcra')}")
    push(f"- **Outcome:** {'SUCCESS' if result['success'] else 'FAILURE'} ({result['reason']})")
    if result.get("stack") == "cladera":
        push(f"- **Primary (UGV+SPINE):** {result.get('primary_success', False)}")
        push(f"- **Secondary (simultaneous):** {result.get('secondary_success', False)}")
    push(f"- **Elapsed:** {result['elapsed_s']:.1f}s")
    push(f"- **Church GT:** ({cx:.2f}, {cy:.2f})")
    push("")
    push("## Arrival")
    for name in ("uav", "ugv"):
        c = result["closest"][name]
        fp = result["final_pos"][name]
        r = ARRIVAL_RADIUS[name]
        push(f"- **{name.upper()}** — closest approach {c:.2f}m "
             f"(radius={r}m, {'✓' if c <= r else '✗'}). "
             f"Final pos: ({fp[0]:.2f}, {fp[1]:.2f})")
    push("")
    push("## Perception")
    push(f"- UAV frames: {len(uav_frames)} | UGV frames: {len(ugv_frames)}")
    push("")
    for who, det in [("UAV", det_uav), ("UGV", det_ugv)]:
        push(f"### {who} detections by label (err = distance from projected pos to GT church)")
        if not det:
            push("- _none_")
        else:
            for lbl, row in sorted(det.items(), key=lambda kv: -kv[1]["count"]):
                push(f"- `{lbl}`: n={row['count']}, conf={row['mean_conf']:.2f}, "
                     f"err min={row['min_err_m']:.1f}m / mean={row['mean_err_m']:.1f}m, "
                     f"hits ≤2m={row['n_within_2m']} ≤5m={row['n_within_5m']} ≤10m={row['n_within_10m']}")
        push("")
    push("## VLM verifier")
    for who, vlm in [("UAV", vlm_uav), ("UGV", vlm_ugv)]:
        push(f"### {who}")
        ms = f"{vlm['mean_api_s']:.2f}s" if vlm["mean_api_s"] is not None else "n/a"
        push(f"- cycles: {vlm['cycles_attempted']} attempted, "
             f"{vlm['cycles_skipped']} skipped, {vlm['cycles_errored']} errored")
        push(f"- verdicts: {vlm['total_verdicts']} total "
             f"({vlm['confirms']} confirm, {vlm['rejects']} reject), "
             f"mean api={ms}")
        if vlm["reprojections"]:
            push(f"- reprojections: n={vlm['reprojections']}, "
                 f"mean Δ={vlm['mean_reproject_delta_m']:.1f}m, "
                 f"max Δ={vlm['max_reproject_delta_m']:.1f}m")
        else:
            push("- reprojections: 0")
    push("")
    push("## Communication")
    push(f"- strategize: {n_strategize}")
    push(f"- broadcast:  {n_broadcast}")
    push(f"- report_finding: {n_report_find}")
    push(f"- peer messages received: {n_peer_msgs}")
    push(f"- commander messages received: {n_cmd_msgs}")
    push("")
    push("## Tool call distribution")
    for t, n in sorted(by_tool.items(), key=lambda kv: -kv[1]):
        push(f"- `{t}`: {n}")
    push("")
    push("## Strategy / broadcast timeline")
    for r in rows:
        k = r.get("kind")
        if k == "tool_call" and r.get("tool") in ("strategize", "broadcast", "report_finding"):
            args = r.get("args") or {}
            txt = args.get("message") or args.get("note") or args.get("description") or ""
            push(f"- [{r.get('agent','?')}] turn {r.get('turn','?')} → "
                 f"{r['tool']}({str(txt)[:300]})")
    push("")
    with open(os.path.join(eval_dir, "report.md"), "w") as f:
        f.write("\n".join(lines))


# ── Monitor loop ─────────────────────────────────────────────────────────────

def monitor_loop(ctx, args, mission_proc, eval_dir):
    closest = {"uav": float("inf"), "ugv": float("inf")}
    final_pos = {"uav": [0.0, 0.0], "ugv": [0.0, 0.0]}
    trace: list = []
    is_cladera = getattr(args, "stack", "hcra") == "cladera"

    # Require both robots within radius SIMULTANEOUSLY in the SAME snapshot,
    # sustained for at least SIMUL_HOLD_S so a fly-through doesn't count.
    SIMUL_HOLD_S = 1.5
    simul_first  = None

    deadline = time.time() + args.time_budget
    start    = time.time()
    success  = False
    primary_success = False
    secondary_success = False
    spine_answer = False
    reason   = ""
    gt_objs  = {}

    while time.time() < deadline:
        if mission_proc.poll() is not None:
            rc = mission_proc.returncode
            spine_answer = rc == 0
            if rc == 0 and gt_objs:
                fr = _send_recv(ctx, args.sim_host, args.sim_port,
                                {"cmd": "get_ground_truth"}, rcv_ms=3000)
                if fr and fr.get("ok") and fr.get("result"):
                    cx0, cy0, _ = fr["result"]["objects"]["church"]
                    fx_uav = float(fr["result"]["robots"]["uav"]["position"][0])
                    fy_uav = float(fr["result"]["robots"]["uav"]["position"][1])
                    fx_ugv = float(fr["result"]["robots"]["ugv"]["position"][0])
                    fy_ugv = float(fr["result"]["robots"]["ugv"]["position"][1])
                    d_uav = ((fx_uav-cx0)**2 + (fy_uav-cy0)**2)**0.5
                    d_ugv = ((fx_ugv-cx0)**2 + (fy_ugv-cy0)**2)**0.5
                    final_pos["uav"] = [fx_uav, fy_uav]
                    final_pos["ugv"] = [fx_ugv, fy_ugv]
                    closest["uav"] = min(closest["uav"], d_uav)
                    closest["ugv"] = min(closest["ugv"], d_ugv)
                    if (d_uav <= ARRIVAL_RADIUS["uav"]
                            and d_ugv <= ARRIVAL_RADIUS["ugv"]):
                        secondary_success = True
                        if is_cladera:
                            reason = (f"secondary: both within radius "
                                      f"(uav={d_uav:.2f}m, ugv={d_ugv:.2f}m)")
                        else:
                            success = True
                            reason  = ("mission self-declared MISSION COMPLETE with "
                                       f"both robots within radius (uav={d_uav:.2f}m, "
                                       f"ugv={d_ugv:.2f}m)")
                            break
                    if is_cladera and spine_answer and d_ugv <= ARRIVAL_RADIUS["ugv"]:
                        primary_success = True
                        success = True
                        reason = (f"SPINE answer with UGV within radius "
                                  f"(ugv={d_ugv:.2f}m)")
                        break
            if not success:
                reason = f"mission process exited (rc={rc})"
            break
        r = _send_recv(ctx, args.sim_host, args.sim_port, {"cmd": "get_ground_truth"}, rcv_ms=4000)
        if not (r and r.get("ok") and r.get("result")):
            time.sleep(POLL_INTERVAL_S); continue
        gt = r["result"]
        gt_objs = gt.get("objects", {})
        if "church" not in gt_objs:
            reason = "no church in ground truth"
            break
        cx, cy, _ = gt_objs["church"]
        snap = {"t": time.time() - start}
        for name in ("uav", "ugv"):
            pos = gt["robots"][name]["position"]
            px, py = float(pos[0]), float(pos[1])
            final_pos[name] = [px, py]
            d = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
            if d < closest[name]:
                closest[name] = d
            snap[f"{name}_pos"]  = [px, py]
            snap[f"{name}_dist"] = d
        trace.append(snap)
        # Simultaneous + sustained gate
        both_in = (snap["uav_dist"] <= ARRIVAL_RADIUS["uav"]
                   and snap["ugv_dist"] <= ARRIVAL_RADIUS["ugv"])
        if both_in:
            if simul_first is None:
                simul_first = time.time()
                print(f"[eval] both within radius at t={snap['t']:.1f}s — holding…")
            elif time.time() - simul_first >= SIMUL_HOLD_S:
                secondary_success = True
                if is_cladera:
                    if not success:
                        reason = (f"secondary hold met (uav={snap['uav_dist']:.2f}m, "
                                  f"ugv={snap['ugv_dist']:.2f}m); "
                                  "primary requires SPINE answer")
                else:
                    success = True
                    reason  = (f"both robots within radius for ≥{SIMUL_HOLD_S}s "
                               f"(uav={snap['uav_dist']:.2f}m, ugv={snap['ugv_dist']:.2f}m)")
                    break
        else:
            if simul_first is not None:
                print(f"[eval] one robot drifted out of radius at t={snap['t']:.1f}s")
            simul_first = None
        time.sleep(POLL_INTERVAL_S)
    else:
        reason = "time budget exhausted"

    # Save ground-truth trace
    with open(os.path.join(eval_dir, "gt_trace.jsonl"), "w") as f:
        for row in trace:
            f.write(json.dumps(row) + "\n")

    return {
        "success":   success,
        "primary_success": primary_success,
        "secondary_success": secondary_success,
        "spine_answer": spine_answer,
        "reason":    reason,
        "elapsed_s": time.time() - start,
        "closest":   closest,
        "final_pos": final_pos,
        "trace_n":   len(trace),
        "gt":        gt_objs,
        "stack":     getattr(args, "stack", "hcra"),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    p = argparse.ArgumentParser(description="HCRA closed-loop evaluation")
    p.add_argument("--stack", choices=("hcra", "cladera"), default="hcra",
                   help="Mission stack: hcra (default) or cladera baseline")
    p.add_argument("--goal",  default="Go to the church")
    p.add_argument("--model", default="claude")
    p.add_argument("--time-budget", type=int, default=DEFAULT_TIME_BUDGET_S,
                   help="Hard wall-clock cap in seconds")
    p.add_argument("--sim-host", default="localhost")
    p.add_argument("--sim-port", type=int, default=5556)
    p.add_argument("--isaacsim-python",
                   default=os.environ.get(
                       "ISAACSIM_PYTHON",
                       "/home/mihir/Data/isaacsim/_build/linux-aarch64/release/python.sh",
                   ))
    p.add_argument("--isaacsim-cwd",
                   default=os.environ.get(
                       "ISAACSIM_CWD",
                       "/home/mihir/Data/isaacsim/_build/linux-aarch64/release",
                   ))
    p.add_argument("--mission-python",
                   default=os.environ.get(
                       "HCRA_PYTHON",
                       sys.executable,
                   ),
                   help="Python interpreter for mission / cladera subprocesses.")
    p.add_argument("--sim-script", default=os.path.join(_REPO_ROOT, "sim.py"))
    p.add_argument("--mission-script", default=os.path.join(_REPO_ROOT, "mission_main.py"))
    p.add_argument("--cladera-script", default=os.path.join(_REPO_ROOT, "cladera", "cladera_main.py"))
    p.add_argument("--no-headless", action="store_true",
                   help="Show the Isaac Sim window (default headless).")
    p.add_argument("--keep", action="store_true",
                   help="Keep the temp dir even on success.")
    p.add_argument("--label", default="run", help="Label embedded in the temp-dir name.")
    p.add_argument("--sog-interval", type=float, default=1.0)
    p.add_argument("--vlm-model", default=None,
                   help="VLM model for the second-opinion verifier "
                        "(e.g. gpt-4o or claude-sonnet-4-6). Defaults to "
                        "whichever API key is set in env.")
    args = p.parse_args()

    # Load API keys from .env if present (no override of inherited env vars).
    _load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

    eval_dir = tempfile.mkdtemp(prefix=f"hcra_eval_{args.label}_")
    print(f"[eval] eval_dir = {eval_dir}")
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")):
        print("[eval] WARNING: neither ANTHROPIC_API_KEY nor OPENAI_API_KEY is set "
              "in env or .env — agents will fail on first LLM call.")

    env = {**os.environ, "HCRA_EVAL_DIR": eval_dir}
    if args.vlm_model:
        env["HCRA_VLM_MODEL"] = args.vlm_model

    # Kill any leftover HCRA processes from a previous failed run so ports free up.
    _kill_stragglers()

    ctx = zmq.Context()
    sim_proc, mission_proc = None, None
    result = {"success": False, "primary_success": False, "secondary_success": False,
              "spine_answer": False, "stack": args.stack,
              "reason": "did not start", "elapsed_s": 0.0,
              "closest": {"uav": float("inf"), "ugv": float("inf")},
              "final_pos": {"uav": [0,0], "ugv": [0,0]}, "gt": {},
              "label": args.label, "goal": args.goal, "model": args.model}
    try:
        sim_log = open(os.path.join(eval_dir, "sim.log"), "w")
        sim_cmd = [args.isaacsim_python, args.sim_script, "--no-demo", "--depth", "--no-viewer"]
        if not args.no_headless:
            sim_cmd.append("--headless")
        print(f"[eval] sim cmd: {' '.join(sim_cmd)}")
        sim_proc = subprocess.Popen(
            sim_cmd, env=env, stdout=sim_log, stderr=subprocess.STDOUT,
            cwd=args.isaacsim_cwd, start_new_session=True,
        )

        if not wait_for_sim(ctx, args.sim_host, args.sim_port, SIM_BOOT_TIMEOUT_S, sim_proc):
            result["reason"] = "sim failed to boot"
            return 2

        # Verify ground truth came through.
        gt = _send_recv(ctx, args.sim_host, args.sim_port, {"cmd": "get_ground_truth"}, rcv_ms=3000)
        if not (gt and gt.get("ok") and gt.get("result")
                and "church" in gt["result"].get("objects", {})):
            result["reason"] = "ground truth unavailable"
            return 3
        print(f"[eval] Ground truth confirmed: church @ {gt['result']['objects']['church']}")

        # Give the robots ~5s to stabilise on the terrain.
        time.sleep(5.0)

        mission_log = open(os.path.join(eval_dir, "mission.log"), "w")
        if args.stack == "cladera":
            mission_cmd = [
                args.mission_python, args.cladera_script,
                "--goal",         args.goal,
                "--sim-host",     args.sim_host,
                "--sim-port",     str(args.sim_port),
                "--output-dir",   eval_dir,
                "--time-budget",  str(args.time_budget),
            ]
        else:
            mission_cmd = [
                args.mission_python, args.mission_script,
                "--goal",         args.goal,
                "--model",        args.model,
                "--sim-host",     args.sim_host,
                "--sim-port",     str(args.sim_port),
                "--output-dir",   os.path.join(eval_dir, "mission_output"),
                "--sog-interval", str(args.sog_interval),
            ]
        print(f"[eval] mission cmd: {' '.join(mission_cmd)}")
        mission_proc = subprocess.Popen(
            mission_cmd, env=env, stdout=mission_log, stderr=subprocess.STDOUT,
            cwd=_REPO_ROOT, start_new_session=True,
        )

        # Stash some metadata before the monitor loop hijacks the trace.
        result.update(monitor_loop(ctx, args, mission_proc, eval_dir))
        return 0 if result["success"] else 1

    except KeyboardInterrupt:
        result["reason"] = "interrupted by user"
        return 130
    finally:
        # Kill mission first so agents stop, then sim.  Then sweep any survivors
        # by command-line pattern so ports are guaranteed freed.
        _term_tree(mission_proc, "mission")
        _term_tree(sim_proc, "sim")
        _kill_stragglers()
        ctx.term()

        # Report
        result.setdefault("label", args.label)
        result.setdefault("goal",  args.goal)
        result.setdefault("model", args.model)
        try:
            write_report(eval_dir, result)
        except Exception as e:
            print(f"[eval] report error: {e}")
        print("\n========== EVAL SUMMARY ==========")
        print(f"label:    {result.get('label')}")
        print(f"success:  {result.get('success')}")
        print(f"reason:   {result.get('reason')}")
        print(f"elapsed:  {result.get('elapsed_s', 0.0):.1f}s")
        c = result.get("closest", {})
        fp = result.get("final_pos", {})
        for n in ("uav", "ugv"):
            print(f"  {n.upper()}: closest={c.get(n, float('inf')):.2f}m  "
                  f"final={tuple(round(v,2) for v in fp.get(n, [0,0]))}  "
                  f"radius={ARRIVAL_RADIUS[n]}m")
        print(f"artifacts: {eval_dir}")
        print("==================================\n")

        if result.get("success") and not args.keep:
            shutil.rmtree(eval_dir, ignore_errors=True)
            print(f"[eval] Cleaned up temp dir (success).")
        else:
            print(f"[eval] Kept temp dir for inspection.")


if __name__ == "__main__":
    sys.exit(main() or 0)
