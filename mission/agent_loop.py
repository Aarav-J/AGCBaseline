"""
Shared autonomous agent loop for HCRA agent processes.

All improvements applied:
  1. Shared event lists moved to ToolContext (no module-level mutable state)
  2. Registry-based peer discovery (N-agent ready)
  3. Auto-parse peer NL for coordinates/detections → silent SOG/memory update
  4. Live position heartbeat after every move
  5. MISSION COMPLETE broadcast + ZMQ done signal to mission_main
  7. scan_area() delta mode (only new/updated detections since last scan)
  8. Mission phases (SEARCH→APPROACH→VERIFY→COMPLETE/REASSIGN)
  + Semantic event log replaces HAZARD/CLEAR binary map
  + Theory-of-Mind comm gate (learned or entropy-based)
"""

import asyncio
import json
import math
import os
import re
import sys
import threading
import time
from typing import Callable, Optional

import numpy as np
from PIL import Image

_HCRA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _HCRA_DIR)

from perception.frame_processor import FrameProcessor
from perception.sog_manager import SOGManager
from mission.working_memory import WorkingMemory, MissionPhase
from mission.frontier import FrontierExplorer
from mission.peer_comm import PeerComm
from mission.semantic_events import SemanticEventLog

# Comm-gate imports are optional at load time; used only when --comm-gate or
# --collect-data is passed.  Importing here so type-checkers see the names.
try:
    from learning.partner_model import PartnerBeliefModel
    from learning.comm_state import CommState, extract_comm_state
    from learning.comm_gate import CommGateBase, AlwaysBroadcastGate
    from learning.data_collector import DataCollector
    _LEARNING_AVAILABLE = True
except ImportError:
    _LEARNING_AVAILABLE = False
    PartnerBeliefModel = None   # type: ignore
    CommGateBase       = None   # type: ignore
    DataCollector      = None   # type: ignore

import matplotlib
matplotlib.use("Agg")

# ── NL auto-parser ────────────────────────────────────────────────────────────

_COORD_RE = re.compile(r'\((-?\d+\.?\d*),\s*(-?\d+\.?\d*)\)')
_POS_TAG  = re.compile(r'\[POSITION\]', re.IGNORECASE)
_DONE_TAG = re.compile(r'\[MISSION COMPLETE\]', re.IGNORECASE)

# Per-robot arrival radius (m) for the "go-to-target" gate.  Must match the
# eval harness so reported MISSION COMPLETE corresponds to ground-truth arrival.
ARRIVAL_RADIUS_M = {"uav": 10.0, "ugv": 5.0}


def _extract_goal_keywords(goal: str) -> set[str]:
    """Pull meaningful nouns out of the goal so we can match against SOG labels.

    Drops short / common words; tolerates 'go to the church' → {'church'}.
    Stays generic so the same logic works for 'find the trash can' etc.

    A few salient targets are expanded with visual-synonym fallbacks so the
    planner can lock onto a placeholder asset that the VLM may label more
    generically (e.g. 'church' → also accept building / structure / tower).
    Stays minimal so it does not generalise to inappropriate matches.
    """
    stop = {
        "go", "to", "the", "a", "an", "and", "or", "of", "for", "near", "at",
        "find", "look", "search", "locate", "approach", "investigate", "from",
        "with", "into", "around", "any", "your", "you", "is", "are", "be",
    }
    base = {w.lower().strip(".,!?:;") for w in goal.split()
            if len(w) > 2 and w.lower() not in stop}
    expansions = {
        "church":   {"building", "structure", "tower", "chapel", "cathedral"},
        "house":    {"building", "structure"},
        "building": {"structure", "tower"},
    }
    out = set(base)
    for kw in list(base):
        out |= expansions.get(kw, set())
    return out


def _best_goal_target_in_sog(sog, goal: str) -> "dict | None":
    """Highest-confidence SOG object whose label matches a goal keyword.

    Filters out entries the VLM has rejected — those are GDINO false positives
    (or projection artifacts re-located by the VLM verifier).  None if no
    survivors.
    """
    kws = _extract_goal_keywords(goal)
    if not kws:
        return None
    best = None
    for obj in sog.get_objects(conf_threshold=0.05):
        label = str(obj.get("label", "")).lower()
        if not any(kw in label or label in kw for kw in kws):
            continue
        if sog.vlm_status(obj["label"], obj["x"], obj["y"]) == "rejected":
            continue
        if best is None or obj["confidence"] > best["confidence"]:
            best = obj
    return best


def _check_arrival_gate(ctx, require_partner: bool = True) -> "tuple[bool, str]":
    """Return (allowed, message).

    Conditions:
      1. The agent is within the per-robot radius of SOME goal-matching SOG
         entry (not just the highest-confidence one) — false-positive
         clusters frequently outrank the real target on confidence, but the
         agent might still physically be on a lower-conf true positive.
      2. That target has been VERIFIED — i.e. the agent has itself produced a
         goal-matching detection projected to within ~3m of the target during
         a close-range perception tick.  This guards against converging on a
         false-positive projection cluster.
      3. (When require_partner=True) Partner's last known position is also
         within their radius of the target. Eval declares success only when
         both robots simul-arrive, so MISSION COMPLETE broadcast must wait
         for partner. require_partner=False is used by the agent-loop
         auto-stop check, which fires as soon as SELF is in range — the
         agent then holds at the goal and pings partner to converge.
    """
    radius = ARRIVAL_RADIUS_M.get(ctx.sim_id, 10.0)
    # Live pose: working_memory.current_pos lags real position between moves.
    cx, cy, cz = ctx.memory.current_pos
    try:
        r = ctx.send({"cmd": "get_pose", "agent": ctx.sim_id})
        if r.get("ok") and r.get("result"):
            p = r["result"]["position"]
            cx, cy, cz = float(p[0]), float(p[1]), float(p[2])
            ctx.memory.update_position(cx, cy, cz)
    except Exception:
        pass
    # Find the closest goal-matching non-rejected SOG entry. If that's within
    # radius, treat it as the target. The "best" highest-conf entry is still
    # used for messaging when nothing is in range.
    goal_kws = _extract_goal_keywords(ctx.goal)
    target = None
    target_dist = float("inf")
    for obj in ctx.sog.get_objects(conf_threshold=0.05):
        label = str(obj.get("label", "")).lower()
        if not any(kw in label or label in kw for kw in goal_kws):
            continue
        # VLM rejection — only blocks when agent is far from this entry.
        rejected = ctx.sog.vlm_status(obj["label"], obj["x"], obj["y"]) == "rejected"
        d = math.hypot(float(obj["x"]) - cx, float(obj["y"]) - cy)
        if rejected and d > 3.0:
            continue
        if d < target_dist:
            target_dist = d
            target = obj
    if target is None:
        return False, (
            f"[GATE] No SOG object matches the goal '{ctx.goal}'. Cannot declare "
            "MISSION COMPLETE — keep searching."
        )
    dist = target_dist
    if dist > radius:
        return False, (
            f"[GATE BLOCKED — distance] You are at ({cx:.1f},{cy:.1f}) — "
            f"{dist:.1f}m from nearest '{target['label']}' target "
            f"(@{target['x']:.1f},{target['y']:.1f}); need to be within "
            f"{radius}m. Call direct_move({target['x']:.1f}, {target['y']:.1f})."
        )
    # VLM rejection already handled in target selection above: VLM-rejected
    # entries are excluded UNLESS the agent is within close-range (3m), in
    # which case the agent's grounded perception trumps a remote VLM verdict.
    # Always require close-range self-verification (a "self" detection within
    # 3m of the target).  VLM confirmation is a strong supporting signal but
    # does not bypass physically-being-there — Claude can be fooled by sparse
    # scenes, so we don't let it short-circuit grounded perception.
    verified = any(
        ctx.sog.is_verified(kw, float(target["x"]), float(target["y"]))
        for kw in goal_kws
    )
    if not verified:
        return False, (
            f"[GATE BLOCKED — unverified] Within {radius}m of "
            f"{target['label']}@({target['x']:.1f},{target['y']:.1f}) but no "
            f"close-range detection has been made yet. Get to within 3m and "
            f"call scan_area(mode='full') or gimbal_sweep() so the target is "
            f"VERIFIED, then re-attempt MISSION COMPLETE."
        )
    # Partner-in-radius check (multi-robot coordination). Eval declares
    # success only when BOTH robots are within their respective radii
    # simultaneously, so an agent broadcasting MISSION COMPLETE solo would
    # terminate the mission prematurely. Use partner_models trajectories —
    # last known partner position is the freshest signal we have without
    # asking the sim for ground truth (which agents must not do).
    if not require_partner:
        return True, (
            f"[GATE OK — self only] At ({cx:.1f},{cy:.1f}), within {radius}m "
            f"of {target['label']}@({target['x']:.1f},{target['y']:.1f}); "
            f"target VERIFIED. (Partner check skipped — auto-stop hold mode.)"
        )
    partner_models = getattr(ctx, "partner_models", None) or {}
    for pid, pm in partner_models.items():
        recent = pm.get_recent_positions(1)
        if not recent:
            return False, (
                f"[GATE BLOCKED — partner unknown] Verified at "
                f"{target['label']}@({target['x']:.1f},{target['y']:.1f}) but "
                f"no position telemetry yet for partner '{pid}'. Send a "
                f"strategize() or broadcast() asking partner to share "
                f"position; once they reply you can retry MISSION COMPLETE."
            )
        px, py, _ts = recent[-1]
        p_radius = ARRIVAL_RADIUS_M.get("ugv" if pid == "tracker" else "uav", 10.0)
        p_dist = math.hypot(float(target["x"]) - float(px),
                            float(target["y"]) - float(py))
        if p_dist > p_radius:
            return False, (
                f"[GATE BLOCKED — partner not in radius] Verified at "
                f"{target['label']}@({target['x']:.1f},{target['y']:.1f}) and "
                f"you're within {radius}m, but partner '{pid}' last seen at "
                f"({px:.1f},{py:.1f}) — {p_dist:.1f}m from target (their "
                f"radius={p_radius}m). Hold position and broadcast a CONVERGE "
                f"message so {pid} comes; once they arrive, retry."
            )
    return True, (
        f"[GATE OK] At ({cx:.1f},{cy:.1f}), within {radius}m of "
        f"{target['label']}@({target['x']:.1f},{target['y']:.1f}); target VERIFIED. "
        f"Partner also in range."
    )


def _eval_log(agent_id: str, kind: str, **fields) -> None:
    """Append a JSONL row to <HCRA_EVAL_DIR>/comms.jsonl if eval mode is on.

    Used by the eval harness to reconstruct the full conversation between
    agents, the commander, and every tool call — orthogonal to the per-frame
    perception dump.
    """
    eval_dir = os.environ.get("HCRA_EVAL_DIR", "")
    if not eval_dir:
        return
    try:
        os.makedirs(eval_dir, exist_ok=True)
        row = {"t": time.time(), "agent": agent_id, "kind": kind}
        row.update(fields)
        with open(os.path.join(eval_dir, "comms.jsonl"), "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
    except Exception:
        pass

# Matches the broadcast format:  label@(x,y) c=conf  or  label@(x,y) conf=conf
# Label is one or more words (handles "trash can", "garbage bin", etc.)
_DET_RE = re.compile(
    r'([\w][\w\s]{0,30}?)@\((-?\d+\.?\d*),\s*(-?\d+\.?\d*)\)'
    r'(?:\s*c(?:onf(?:idence)?)?[=:\s]+(\d*\.?\d+))?',
    re.IGNORECASE,
)


def _parse_peer_nl(text: str, from_id: str) -> list[dict]:
    """
    Extract structured events from a peer NL message.
    Returns list of dicts with type in {"position", "detection", "done"}.
    """
    results = []

    # [POSITION] hawk at (80.0, 40.0)
    if _POS_TAG.search(text):
        m = _COORD_RE.search(text)
        if m:
            results.append({
                "type": "position",
                "agent": from_id,
                "x": float(m.group(1)),
                "y": float(m.group(2)),
            })
        return results   # position messages don't contain detections

    # [MISSION COMPLETE]
    if _DONE_TAG.search(text):
        results.append({"type": "done", "agent": from_id})

    # Detections: parse every  label@(x,y) c=conf  token independently.
    # This avoids the bug of re-using the first coord in the message for every label.
    for m in _DET_RE.finditer(text):
        raw_label = m.group(1).strip().lower()
        # Normalize via sog_manager logic (longest-key substring match)
        label = SOGManager._normalize_label(raw_label)
        x     = float(m.group(2))
        y     = float(m.group(3))
        conf_str = m.group(4)
        conf  = float(conf_str) if conf_str else 0.5
        if conf > 1.0:
            conf /= 100.0
        results.append({
            "type":       "detection",
            "label":      label,
            "x":          x,
            "y":          y,
            "confidence": min(1.0, conf),
            "source":     from_id,
        })

    return results


def _strategy_log_section(ctx: "ToolContext") -> str:
    if not ctx._strategy_log:
        return ""
    log = "\n  ".join(ctx._strategy_log[-6:])
    return f"STRATEGY LOG (last {min(6, len(ctx._strategy_log))} exchanges):\n  {log}"


# ── Perception loop ───────────────────────────────────────────────────────────

class PerceptionLoop(threading.Thread):
    def __init__(self, agent_id: str, sog: SOGManager,
                 processor: FrameProcessor, send_cmd: Callable,
                 poll_interval: float = 1.0,
                 frontier: Optional["FrontierExplorer"] = None,
                 fov_radius: float = 25.0,
                 output_dir: str = ""):
        super().__init__(daemon=True, name=f"perception-{agent_id}")
        self.agent_id    = agent_id
        self._sog        = sog
        self._proc       = processor
        self._send       = send_cmd
        self._poll       = poll_interval
        self._frontier   = frontier
        self._fov_radius = fov_radius
        self._output_dir = output_dir
        self._frame_idx  = 0
        self._stop = threading.Event()

    def stop(self): self._stop.set()

    def run(self):
        print(f"[Perception/{self.agent_id}] Started.")
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception as e:
                print(f"[Perception/{self.agent_id}] {e}")
            time.sleep(self._poll)

    def _tick(self):
        # Single atomic call: RGB + depth + camera pose + robot pose in one round trip.
        r = self._send({"cmd": "get_camera_snapshot", "agent": self.agent_id})
        if not r.get("ok") or not r.get("result"):
            return
        snap = r["result"]
        if snap.get("rgb") is None:
            return
        rgb_raw = np.asarray(snap["rgb"], dtype=np.uint8)
        # Early in sim startup the camera buffer may not be fully sized — skip.
        if rgb_raw.ndim != 3 or rgb_raw.size == 0:
            return
        rgb      = rgb_raw
        depth    = np.asarray(snap["depth"], dtype=np.float32) if snap.get("depth") is not None else None
        if depth is not None and (depth.ndim != 2 or depth.size == 0):
            depth = None
        cam_pos  = np.array(snap["cam_pos"])
        cam_quat = np.array(snap["cam_quat"])
        rp       = snap.get("robot_pos")
        robot_pos = (float(rp[0]), float(rp[1])) if rp is not None else (0.0, 0.0)

        # Camera looks along local -Z.  Compute R @ [0,0,-1] = -R[:,2]:
        #   look_x = -2*(qx*qz + w*qy)
        #   look_y =  2*(w*qx - qy*qz)
        # Use horizontal magnitude as a fallback guard for near-nadir pointing.
        w, qx, qy, qz = cam_quat
        look_x = -2.0 * (qx * qz + w  * qy)
        look_y =  2.0 * (w  * qx - qy * qz)
        horiz  = math.sqrt(look_x**2 + look_y**2)
        if horiz > 0.1:
            cam_yaw = math.atan2(look_y, look_x)
        else:
            # Near-nadir: horizontal heading undefined; use body +X yaw instead.
            cam_yaw = math.atan2(2*(w*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))

        # Mark covered sector every tick (not just when detections found).
        # This correctly handles gimbal pan on UAV and body rotation on UGV.
        if self._frontier is not None:
            self._frontier.mark_explored_sector(
                robot_pos[0], robot_pos[1], cam_yaw, range_m=self._fov_radius
            )

        # Always track path so SOG can be plotted even without detections.
        self._sog.record_position(robot_pos, cam_yaw)

        dets, ann_img = self._proc.process_annotated(rgb, depth, cam_pos, cam_quat)
        if dets:
            self._sog.update(dets, robot_pos, cam_yaw, source_agent="self")
            print(f"[Perception/{self.agent_id}] {len(dets)} detection(s)")

        if self._output_dir:
            try:
                os.makedirs(self._output_dir, exist_ok=True)
                # Overwrite latest_annotated.jpg every tick for the live viewer
                ann_img.save(
                    os.path.join(self._output_dir, "latest_annotated.jpg"),
                    quality=85,
                )
                # Numbered frame only when detections are present (keeps disk use low)
                if dets:
                    ann_img.save(
                        os.path.join(self._output_dir, f"det_{self._frame_idx:05d}.jpg"),
                        quality=85,
                    )
            except Exception:
                pass

        # ── Eval harness: per-frame artifact dump ────────────────────────────
        eval_dir = os.environ.get("HCRA_EVAL_DIR", "")
        if eval_dir:
            try:
                self._dump_frame_artifact(
                    eval_dir, rgb, depth, cam_pos, cam_quat, robot_pos,
                    cam_yaw, dets, ann_img,
                )
            except Exception as e:
                print(f"[Perception/{self.agent_id}] eval dump error: {e}")

        self._frame_idx += 1

    def _dump_frame_artifact(
        self,
        eval_dir: str,
        rgb: np.ndarray,
        depth: "np.ndarray | None",
        cam_pos: np.ndarray,
        cam_quat: np.ndarray,
        robot_pos: tuple,
        cam_yaw: float,
        dets: list,
        ann_img,
    ) -> None:
        """Write JSON + annotated JPG for this frame into the eval temp dir."""
        frame_dir = os.path.join(eval_dir, self.agent_id, "frames")
        os.makedirs(frame_dir, exist_ok=True)
        idx = self._frame_idx
        ann_img.save(os.path.join(frame_dir, f"frame_{idx:05d}.jpg"), quality=80)
        raw = list(getattr(self._proc, "last_raw", []) or [])
        payload = {
            "frame_idx":   idx,
            "t":           time.time(),
            "agent_id":    self.agent_id,
            "robot_pos":   [float(robot_pos[0]), float(robot_pos[1])],
            "cam_pos":     [float(v) for v in cam_pos.tolist()],
            "cam_quat":    [float(v) for v in cam_quat.tolist()],
            "cam_yaw_rad": float(cam_yaw),
            "depth_valid": depth is not None,
            "raw_detections": raw,
            "projected_detections": [
                {"x": float(d[0]), "y": float(d[1]),
                 "label": str(d[2]), "confidence": float(d[3])}
                for d in dets
            ],
        }
        with open(os.path.join(frame_dir, f"frame_{idx:05d}.json"), "w") as f:
            json.dump(payload, f)


# ── ZMQ sim client ────────────────────────────────────────────────────────────

def make_sim_client(host: str, port: int):
    import zmq
    ctx  = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.connect(f"tcp://{host}:{port}")
    lock = threading.Lock()

    def send_cmd(cmd: dict) -> dict:
        with lock:
            sock.send_json(cmd)
            return sock.recv_json()

    def close():
        sock.close(); ctx.term()

    return send_cmd, close


# ── Done signal sender ────────────────────────────────────────────────────────

def send_done_signal(agent_id: str, done_host: str, done_port: int) -> None:
    """Push a done signal to mission_main's PULL socket."""
    if not done_port:
        return
    try:
        import zmq
        ctx  = zmq.Context.instance()
        sock = ctx.socket(zmq.PUSH)
        sock.connect(f"tcp://{done_host}:{done_port}")
        sock.send_json({"type": "done", "agent": agent_id, "ts": time.time()})
        time.sleep(0.1)   # let message flush before we exit
        sock.close()
    except Exception as e:
        print(f"[{agent_id.upper()}] Done signal failed: {e}")


# ── Tool context ──────────────────────────────────────────────────────────────

_DIR_VECS = {
    "north":     (0.0,    1.0),  "south":     (0.0,   -1.0),
    "east":      (1.0,    0.0),  "west":      (-1.0,   0.0),
    "northeast": (0.7071, 0.7071), "northwest": (-0.7071, 0.7071),
    "southeast": (0.7071,-0.7071), "southwest": (-0.7071,-0.7071),
}

def _compass(deg: float) -> str:
    labels = ["E","NE","N","NW","W","SW","S","SE"]
    return labels[int((deg % 360 + 22.5) / 45) % 8]


class ToolContext:
    def __init__(
        self,
        agent_id: str,
        sim_id: str,
        send_cmd: Callable,
        sog: SOGManager,
        frontier: FrontierExplorer,
        memory: WorkingMemory,
        peer_comm: PeerComm,
        event_log: SemanticEventLog,
        goal: str,
        output_dir: str,
        sog_interval: float,
        done_host: str,
        done_port: int,
        partner_models: Optional[dict] = None,
        comm_gate: Optional[object] = None,
        data_collector: Optional[object] = None,
        poll_interval: float = 1.0,
    ):
        self.agent_id    = agent_id
        self.sim_id      = sim_id
        self.send        = send_cmd
        self.sog         = sog
        self.frontier    = frontier
        self.memory      = memory
        self.peer        = peer_comm
        self.events      = event_log
        self.goal        = goal
        self.output_dir  = output_dir
        self.sog_interval = sog_interval
        self.done_host   = done_host
        self.done_port   = done_port
        self.poll_interval = poll_interval

        # Comm-gate / ToM
        self.partner_models: dict = partner_models or {}
        self.comm_gate           = comm_gate       # CommGateBase or None
        self.data_collector      = data_collector  # DataCollector or None
        self.mission_start_time  = time.time()
        self._last_broadcast_time = self.mission_start_time - 120.0  # fresh at start
        self._broadcast_count    = 0

        self._save_count   = 0
        self._last_sog_save = time.time()

        # Rolling log of inter-agent strategy exchanges (last 10 entries).
        # Each entry: "agent_id: message text".  Injected into system prompt.
        self._strategy_log: list[str] = []

        # Counter across coverage_waypoint() + get_next_frontier() calls.
        # Every 3rd call the tool appends a strategize prompt.
        self._wp_call_count: int = 0

    def log_strategy(self, speaker: str, text: str) -> None:
        """Append one exchange to the condensed strategy log."""
        self._strategy_log.append(f"{speaker}: {text[:140]}")
        if len(self._strategy_log) > 10:
            self._strategy_log.pop(0)

    def maybe_save_sog(self) -> None:
        now = time.time()
        if now - self._last_sog_save < self.sog_interval:
            return
        self._last_sog_save = now
        self._save_count   += 1
        idx = self._save_count
        os.makedirs(self.output_dir, exist_ok=True)
        try:
            self.sog.save_debug(self.output_dir)
        except Exception as e:
            print(f"[{self.agent_id}] SOG save error: {e}")
        # Refresh latest_sog.png by finding the newest *_annotated.png in output_dir
        try:
            import glob, shutil
            plots = glob.glob(os.path.join(self.output_dir, "*_annotated.png"))
            if plots:
                newest = max(plots, key=os.path.getmtime)
                shutil.copy2(newest, os.path.join(self.output_dir, "latest_sog.png"))
        except Exception:
            pass
        try:
            r = self.send({"cmd": "get_camera_frame", "agent": self.sim_id})
            if r.get("ok") and r.get("result"):
                img = Image.fromarray(np.array(r["result"], dtype=np.uint8)[:, :, :3])
                img.save(os.path.join(self.output_dir, f"camera_{idx:04d}.png"))
        except Exception:
            pass
        # Checkpoint online gate weights periodically so they survive crashes
        if _LEARNING_AVAILABLE and hasattr(self.comm_gate, "stats"):
            try:
                ckpt = os.path.join(self.output_dir, "comm_gate_online_ckpt")
                self.comm_gate.save(ckpt)
            except Exception:
                pass

    # Speed below which the robot is considered settled after is_at_goal.
    _SETTLE_SPEED_MS  = 0.15   # m/s
    _SETTLE_TIMEOUT_S = 5.0    # max seconds to wait for oscillations to damp

    def _relaxed_arrival_tolerance(self) -> float:
        return 2.0 if self.sim_id == "uav" else 1.0

    def _wait_for_arrival(
        self,
        timeout_s: float,
        target_xy: "tuple[float, float] | None" = None,
    ) -> tuple[bool, float, float, float]:
        """Poll is_at_goal until arrived or timeout, then wait for physics to settle.
        Returns (arrived, x, y, z).
        """
        deadline = time.time() + timeout_s
        arrived = False
        while time.time() < deadline:
            r = self.send({"cmd": "is_at_goal", "agent": self.sim_id})
            if r.get("ok") and r.get("result"):
                arrived = True
                break
            time.sleep(2.0)

        # Settling: controller says "arrived" but physics may still oscillate.
        # Wait until linear speed drops below threshold before reading pose/perception.
        if arrived:
            settle_dl = time.time() + self._SETTLE_TIMEOUT_S
            while time.time() < settle_dl:
                rv = self.send({"cmd": "get_velocity", "agent": self.sim_id})
                if rv.get("ok") and rv.get("result") is not None:
                    vel = np.array(rv["result"])
                    if np.linalg.norm(vel[:3]) < self._SETTLE_SPEED_MS:
                        break
                time.sleep(0.3)

        r2 = self.send({"cmd": "get_pose", "agent": self.sim_id})
        fx, fy, fz = self.memory.current_pos
        pose_ok = False
        if r2.get("ok") and r2.get("result"):
            p = r2["result"]["position"]
            fx, fy, fz = p[0], p[1], p[2]
            self.memory.update_position(fx, fy, fz)
            pose_ok = True

        if target_xy is not None and pose_ok:
            final_dist = math.hypot(fx - target_xy[0], fy - target_xy[1])
            if final_dist <= self._relaxed_arrival_tolerance():
                arrived = True
            elif not arrived:
                self.frontier.mark_blocked(target_xy[0], target_xy[1])

        # Auto-heartbeat: broadcast position to all peers after every move
        if pose_ok:
            self.peer.broadcast(
                f"[POSITION] {self.agent_id} at ({fx:.1f},{fy:.1f})"
            )
            self.memory.add_explored_zone(f"({fx:.0f},{fy:.0f})")

        return arrived, fx, fy, fz


# ── Tool definitions ──────────────────────────────────────────────────────────

def build_tools(ctx: ToolContext) -> tuple[list[dict], dict]:
    """Returns (tools_schema, dispatch_dict)."""

    def _peer_positions() -> dict[str, tuple[float, float]]:
        positions: dict[str, tuple[float, float]] = {}
        for pid, status in ctx.memory.peer_status.items():
            m = _COORD_RE.search(status)
            if m:
                positions[pid] = (float(m.group(1)), float(m.group(2)))
        return positions

    # ── scan_area ─────────────────────────────────────────────────────────────
    def scan_area(mode: str = "full") -> str:
        r = ctx.send({"cmd": "get_pose", "agent": ctx.sim_id})
        nx, ny = ctx.memory.current_pos[0], ctx.memory.current_pos[1]
        if r.get("ok") and r.get("result"):
            p = r["result"]["position"]
            nx, ny = p[0], p[1]
            ctx.memory.update_position(nx, ny, p[2])

        if mode == "delta":
            new_objs, upd_objs = ctx.sog.get_objects_delta(
                conf_threshold=0.05,
                include_peer=False,
            )
            objects = new_objs + upd_objs
            if not objects:
                return f"[SOG DELTA at ({nx:.1f},{ny:.1f})] No new detections since last scan."
            label_str = "new/updated"
        else:
            objects = ctx.sog.get_objects(conf_threshold=0.05)
            objects = [o for o in objects if o["label"] != "unknown" or o["confidence"] >= 0.5]
            label_str = "total"

        # Phase-aware: auto-transition APPROACH → VERIFY when near target
        if ctx.memory.mission_phase == MissionPhase.APPROACH and ctx.memory.phase_target:
            _, tx, ty, _ = ctx.memory.phase_target
            if math.hypot(nx - tx, ny - ty) < 30.0:
                # Check if target label is in current scan
                target_label = ctx.memory.phase_target[0]
                target_seen  = any(
                    o["label"] == target_label and o["confidence"] > 0.5
                    for o in objects
                )
                if target_seen:
                    ctx.memory.transition(MissionPhase.VERIFY)
                    print(f"[{ctx.agent_id.upper()}] Auto-transitioned to VERIFY")

        if not objects:
            return f"[SOG {label_str.upper()} at ({nx:.1f},{ny:.1f})] Empty."

        # Keywords from goal used to flag relevant objects
        goal_words = {w.lower() for w in ctx.goal.split() if len(w) > 3}

        lines = [f"[SOG {label_str.upper()} at ({nx:.1f},{ny:.1f})] {len(objects)} object(s):"]
        for obj in sorted(objects, key=lambda o: -o["confidence"])[:12]:
            dist = math.hypot(obj["x"] - nx, obj["y"] - ny)
            src  = f" [from {obj.get('source','?')}]" if obj.get("source","self") != "self" else ""
            is_goal = any(w in obj["label"].lower() for w in goal_words)
            flag = "⚠ GOAL MATCH → report_finding() required  " if (is_goal and obj["confidence"] >= 0.3) else ""
            vlm  = ctx.sog.vlm_status(obj["label"], obj["x"], obj["y"])
            vlm_tag = ""
            if vlm == "confirmed":
                vlm_tag = "  [VLM✓]"
            elif vlm == "rejected":
                vlm_tag = "  [VLM✗]"
            lines.append(
                f"  {flag}{obj['label']:12s} ({obj['x']:7.1f},{obj['y']:7.1f})"
                f"  conf={obj['confidence']:.2f}  dist={dist:.0f}m{src}{vlm_tag}"
            )
        return "\n".join(lines)

    # ── move_self ─────────────────────────────────────────────────────────────
    def move_self(direction: str, distance: float) -> str:
        vec = _DIR_VECS.get(direction.lower().strip())
        if vec is None:
            return f"[MOVE] Unknown direction '{direction}'."
        r = ctx.send({"cmd": "get_pose", "agent": ctx.sim_id})
        if not r.get("ok") or not r.get("result"):
            return "[MOVE] Cannot get position."
        pos = r["result"]["position"]
        tx, ty = pos[0] + vec[0] * distance, pos[1] + vec[1] * distance
        r2 = ctx.send({"cmd": "go_to_position", "agent": ctx.sim_id, "x": tx, "y": ty})
        if not r2.get("ok"):
            return f"[MOVE] Failed: {r2.get('error', '?')}"
        timeout = max(60.0, distance * 3.0)
        arrived, fx, fy, _ = ctx._wait_for_arrival(timeout, target_xy=(tx, ty))
        status = "ARRIVED" if arrived else f"TIMEOUT after {timeout:.0f}s"
        return f"[MOVE] {direction} {distance:.0f}m → ({fx:.1f},{fy:.1f}). {status}."

    # ── direct_move ───────────────────────────────────────────────────────────
    def direct_move(target_x: float, target_y: float) -> str:
        rp = ctx.send({"cmd": "get_pose", "agent": ctx.sim_id})
        cx, cy = ctx.memory.current_pos[0], ctx.memory.current_pos[1]
        if rp.get("ok") and rp.get("result"):
            p = rp["result"]["position"]; cx, cy = p[0], p[1]
        est = math.hypot(target_x - cx, target_y - cy)
        r = ctx.send({"cmd": "go_to_position", "agent": ctx.sim_id,
                      "x": target_x, "y": target_y})
        if not r.get("ok"):
            return f"[DIRECT] Failed: {r.get('error', '?')}"
        timeout = max(60.0, est * 3.0)
        arrived, fx, fy, _ = ctx._wait_for_arrival(
            timeout,
            target_xy=(target_x, target_y),
        )
        status = "ARRIVED" if arrived else f"TIMEOUT after {timeout:.0f}s"
        return f"[DIRECT] → ({target_x:.1f},{target_y:.1f}). Final: ({fx:.1f},{fy:.1f}). {status}."

    # ── look_at_heading ───────────────────────────────────────────────────────
    def look_at_heading(heading_deg: float) -> str:
        zmq_cmd = "set_uav_look_heading" if ctx.sim_id == "uav" else "set_ugv_heading"
        r = ctx.send({"cmd": zmq_cmd, "heading_deg": heading_deg})
        if r.get("ok"):
            suffix = "Gimbal panned." if ctx.sim_id == "uav" else "UGV rotating (~2s)."
            return f"[ROTATE] Facing {heading_deg:.0f}° ({_compass(heading_deg)}). {suffix}"
        return f"[ROTATE] Failed: {r.get('error')}"

    # ── report_finding ────────────────────────────────────────────────────────
    def report_finding(label: str, x: float, y: float,
                       confidence: float, note: str = "") -> str:
        ctx.memory.add_finding(label, x, y, confidence, source="self", note=note)
        ctx.sog.inject_peer_detection(label, x, y, confidence, source_agent="self")

        # Log as sighting event
        ctx.events.log("sighting", label, x, y, confidence,
                       notes=note, phase=ctx.memory.mission_phase.value)

        # Phase transition: SEARCH → APPROACH if confidence is meaningful
        msg = f"[FINDING] {label} at ({x:.1f},{y:.1f}) conf={confidence:.2f}"
        if (ctx.memory.mission_phase == MissionPhase.SEARCH
                and confidence >= 0.6):
            ctx.memory.transition(MissionPhase.APPROACH,
                                  target=(label, x, y, confidence))
            msg += " — phase → APPROACH"

        elif ctx.memory.mission_phase == MissionPhase.VERIFY:
            if confidence >= 0.75:
                n = ctx.memory.increment_verify()
                msg += f" [VERIFY scan #{n}]"
                if n >= 2:
                    msg += " — 2 high-conf scans. Ready to broadcast MISSION COMPLETE."
            else:
                msg += f" [VERIFY low-conf — keep scanning or resolve as negative]"

        return msg

    # ── report_peer_finding ───────────────────────────────────────────────────
    def report_peer_finding(source_agent: str, label: str,
                             x: float, y: float, confidence: float) -> str:
        ctx.memory.add_finding(label, x, y, confidence, source=source_agent)
        ctx.sog.inject_peer_detection(label, x, y, confidence, source_agent=source_agent)
        ctx.events.log("sighting", label, x, y, confidence,
                       notes=f"via {source_agent}",
                       phase=ctx.memory.mission_phase.value,
                       source_agent=source_agent)
        return (
            f"[PEER FINDING] {source_agent.upper()} sighting: {label} at "
            f"({x:.1f},{y:.1f}) conf={confidence:.2f}. SOG + header updated."
        )

    # ── broadcast ─────────────────────────────────────────────────────────────
    def broadcast(message: str) -> str:
        # MISSION COMPLETE always goes through unfiltered
        is_done = "MISSION COMPLETE" in message.upper()

        # Arrival gate: don't let an agent declare DONE from across the map.
        if is_done:
            allowed, gate_msg = _check_arrival_gate(ctx)
            if not allowed:
                # Reject. Return an instructive error; do NOT send the done signal.
                return gate_msg

        actual_message = message
        action         = "full"

        # Apply comm gate to detection broadcasts (not position/done messages)
        if ctx.comm_gate is not None and not is_done and _LEARNING_AVAILABLE:
            parsed    = _parse_peer_nl(message, ctx.agent_id)
            detection = next((p for p in parsed if p["type"] == "detection"), None)

            if detection is not None:
                state  = extract_comm_state(
                    ctx,
                    detection["label"], detection["x"],
                    detection["y"],     detection["confidence"],
                )
                action = ctx.comm_gate.decide(state)

                # Log to data collector (always records the full intended broadcast)
                if ctx.data_collector is not None:
                    ctx.data_collector.log_broadcast(
                        state  = state,
                        action = action,
                        label  = detection["label"],
                        x      = detection["x"],
                        y      = detection["y"],
                        conf   = detection["confidence"],
                    )

                if action == "suppress":
                    # Still register with online gate so suppressed decisions
                    # can be observed via counterfactual (partner finds it anyway)
                    if hasattr(ctx.comm_gate, "submit_pending"):
                        ctx.comm_gate.submit_pending(
                            state, action,
                            detection["label"], detection["x"], detection["y"],
                        )
                    return (
                        f"[BROADCAST SUPPRESSED] Comm gate: partner likely knows "
                        f"{detection['label']} at ({detection['x']:.0f},"
                        f"{detection['y']:.0f}). Continuing search."
                    )
                elif action == "mention":
                    actual_message = (
                        f"[{ctx.agent_id.upper()}] sighting: {detection['label']} "
                        f"(location withheld — low partner info gain)"
                    )
                elif action == "coords":
                    actual_message = (
                        f"[{ctx.agent_id.upper()}] {detection['label']} "
                        f"at ({detection['x']:.0f},{detection['y']:.0f})"
                    )
                # "full" → keep original message unchanged

                # Register non-suppress broadcasts for reward resolution
                if action != "suppress" and hasattr(ctx.comm_gate, "submit_pending"):
                    ctx.comm_gate.submit_pending(
                        state, action,
                        detection["label"], detection["x"], detection["y"],
                    )

        ctx.peer.broadcast(actual_message)
        ctx._last_broadcast_time = time.time()
        ctx._broadcast_count    += 1

        if is_done:
            ctx.memory.transition(MissionPhase.COMPLETE)
            send_done_signal(ctx.agent_id, ctx.done_host, ctx.done_port)

        return f"[BROADCAST] {action} → {actual_message}"

    # ── get_next_frontier ─────────────────────────────────────────────────────
    def get_next_frontier(goal_hint: str = "") -> str:
        cx, cy, _ = ctx.memory.current_pos
        objects    = ctx.sog.get_objects(conf_threshold=0.05)
        peer_pos = _peer_positions()

        wp = ctx.frontier.get_next_frontier(
            current_x=cx, current_y=cy,
            sog_objects=objects,
            goal_hint=goal_hint or ctx.goal,
            peer_positions=peer_pos or None,
            assigned_zone=ctx.memory.assigned_zone,
        )
        ctx._wp_call_count += 1
        if wp is None:
            return f"[FRONTIER] Zone fully explored. Coverage: {ctx.frontier.coverage_fraction():.0%}."
        fx, fy = wp
        dist = math.hypot(fx - cx, fy - cy)
        result = (
            f"[FRONTIER] Next target: ({fx:.1f},{fy:.1f}) dist={dist:.0f}m. "
            f"{ctx.frontier.summary()}. Use direct_move() to go there."
        )
        if ctx._wp_call_count % 3 == 0:
            sog_sum = ctx.sog.get_summary(near_x=cx, near_y=cy, radius=200.0)
            result += (
                f"\n[STRATEGIZE NOW] {ctx.frontier.summary()} | SOG snapshot:\n{sog_sum}"
                f"\n→ Call strategize() with a coverage + findings update before your next move."
            )
        return result

    # ── gimbal_sweep ──────────────────────────────────────────────────────────
    def gimbal_sweep(headings_deg: list | None = None) -> str:
        """Rotate camera/body through headings, capturing a perception tick at each."""
        if headings_deg is None:
            headings_deg = [0, 45, 90, 135, 180, 225, 270, 315]
        zmq_cmd = "set_uav_look_heading" if ctx.sim_id == "uav" else "set_ugv_heading"
        for h in headings_deg:
            ctx.send({"cmd": zmq_cmd, "heading_deg": h})
            time.sleep(ctx.poll_interval + 0.3)
        ctx.send({"cmd": zmq_cmd, "heading_deg": 0})
        time.sleep(0.2)
        new_objs, upd_objs = ctx.sog.get_objects_delta(include_peer=False)
        if not new_objs and not upd_objs:
            return f"[SWEEP] {len(headings_deg)} headings scanned. No new detections."
        lines = [f"[SWEEP] {len(headings_deg)} headings scanned."]
        if new_objs:
            lines.append("  NEW: " + "; ".join(
                f"{o['label']}@({o['x']:.0f},{o['y']:.0f}) conf={o['confidence']:.2f}"
                for o in new_objs[:6]
            ))
        if upd_objs:
            lines.append("  UPDATED: " + "; ".join(
                f"{o['label']}@({o['x']:.0f},{o['y']:.0f})"
                for o in upd_objs[:4]
            ))
        return "\n".join(lines)

    # ── coverage_waypoint ─────────────────────────────────────────────────────
    def coverage_waypoint() -> str:
        """Return next unvisited lawnmower-grid waypoint for systematic coverage."""
        cx, cy, _ = ctx.memory.current_pos
        objects = ctx.sog.get_objects(conf_threshold=0.05)
        peer_pos = _peer_positions()
        wp = ctx.frontier.get_coverage_waypoint(
            cx,
            cy,
            sog_objects=objects,
            peer_positions=peer_pos or None,
        )
        ctx._wp_call_count += 1
        if wp is None:
            return "[COVERAGE] Grid fully covered. Use get_next_frontier() instead."
        wx, wy = wp
        d = math.hypot(wx - cx, wy - cy)
        remaining = ctx.frontier.coverage_waypoints_remaining()
        result = (
            f"[COVERAGE] Next: ({wx:.1f},{wy:.1f}) dist={d:.0f}m. "
            f"{remaining} waypoints remaining. Use direct_move() to go there."
        )
        if ctx._wp_call_count % 3 == 0:
            sog_sum = ctx.sog.get_summary(near_x=cx, near_y=cy, radius=200.0)
            result += (
                f"\n[STRATEGIZE NOW] {ctx.frontier.summary()} | SOG snapshot:\n{sog_sum}"
                f"\n→ Call strategize() with a coverage + findings update before your next move."
            )
        return result

    # ── log_event (replaces update_map) ──────────────────────────────────────
    def log_event(event_type: str, label: str, x: float, y: float,
                  confidence: float, notes: str = "") -> str:
        return ctx.events.log(
            event_type, label, x, y, confidence,
            notes=notes, phase=ctx.memory.mission_phase.value,
        )

    # ── query_events (replaces read_map) ─────────────────────────────────────
    def query_events(event_type: str = "", label: str = "",
                     near_x: float = 0.0, near_y: float = 0.0,
                     radius: float = 300.0) -> str:
        cx, cy, _ = ctx.memory.current_pos
        return ctx.events.query(
            event_type=event_type or None,
            label=label or None,
            near_x=near_x or cx,
            near_y=near_y or cy,
            radius=radius,
        )

    # ── resolve_event ─────────────────────────────────────────────────────────
    def resolve_event(label: str, x: float, y: float,
                      resolution: str = "negative") -> str:
        result = ctx.events.resolve(label, x, y, resolution)
        # If resolving a sighting while in VERIFY → go back to SEARCH
        if (resolution == "negative"
                and ctx.memory.mission_phase == MissionPhase.VERIFY):
            ctx.memory.transition(MissionPhase.REASSIGN)
            result += " — phase → REASSIGN (resuming search)"
        return result

    # ── read_map (combined memory + events summary) ───────────────────────────
    def read_map() -> str:
        cx, cy, _ = ctx.memory.current_pos
        events_summary = ctx.events.query(
            near_x=cx, near_y=cy, radius=300.0, max_results=8
        )
        return ctx.memory.to_header(ctx.events.header_summary()) + "\n" + events_summary

    # ── strategize ───────────────────────────────────────────────────────────
    def strategize(message: str) -> str:
        """Broadcast a strategic message and log it to the shared strategy history."""
        cx, cy, _ = ctx.memory.current_pos
        phase = ctx.memory.mission_phase.value
        objs  = ctx.sog.get_objects(conf_threshold=0.3)
        top   = (
            f"{objs[0]['label']}@({objs[0]['x']:.0f},{objs[0]['y']:.0f})"
            if objs else "none"
        )
        full = (
            f"[STRATEGY from {ctx.agent_id}] {message}"
            f" | {phase} pos=({cx:.0f},{cy:.0f}) top={top}"
        )
        ctx.peer.broadcast(full)
        ctx.log_strategy(ctx.agent_id, message)
        return f"[STRATEGY SENT] {full}"

    # ── Schema + dispatch ─────────────────────────────────────────────────────
    dispatch = {
        "scan_area":           lambda a: scan_area(a.get("mode", "full")),
        "move_self":           lambda a: move_self(a["direction"], float(a["distance"])),
        "direct_move":         lambda a: direct_move(float(a["target_x"]), float(a["target_y"])),
        "look_at_heading":     lambda a: look_at_heading(float(a["heading_deg"])),
        "report_finding":      lambda a: report_finding(
                                   a["label"], float(a["x"]), float(a["y"]),
                                   float(a["confidence"]), a.get("note", "")),
        "report_peer_finding": lambda a: report_peer_finding(
                                   a["source_agent"], a["label"],
                                   float(a["x"]), float(a["y"]), float(a["confidence"])),
        "broadcast":           lambda a: broadcast(a["message"]),
        "strategize":          lambda a: strategize(a["message"]),
        "get_next_frontier":   lambda a: get_next_frontier(a.get("goal_hint", "")),
        "gimbal_sweep":        lambda a: gimbal_sweep(a.get("headings_deg")),
        "coverage_waypoint":   lambda a: coverage_waypoint(),
        "log_event":           lambda a: log_event(
                                   a["event_type"], a["label"],
                                   float(a["x"]), float(a["y"]),
                                   float(a["confidence"]), a.get("notes", "")),
        "query_events":        lambda a: query_events(
                                   a.get("event_type",""), a.get("label",""),
                                   float(a.get("near_x",0)), float(a.get("near_y",0)),
                                   float(a.get("radius", 300))),
        "resolve_event":       lambda a: resolve_event(
                                   a["label"], float(a["x"]), float(a["y"]),
                                   a.get("resolution","negative")),
        "read_map":            lambda a: read_map(),
    }

    schema = [
        {"type": "function", "function": {
            "name": "scan_area",
            "description": "Read the Semantic Occupancy Grid. mode='full' returns all objects; mode='delta' returns only new/updated detections since last call (use while patrolling).",
            "parameters": {"type": "object", "properties": {
                "mode": {"type": "string", "enum": ["full", "delta"], "default": "full"},
            }, "required": []},
        }},
        {"type": "function", "function": {
            "name": "move_self",
            "description": "Move in a compass direction. BLOCKS until arrival. Use 60-100m for aerial, 30-50m for ground.",
            "parameters": {"type": "object", "properties": {
                "direction": {"type": "string", "enum": list(_DIR_VECS.keys())},
                "distance":  {"type": "number"},
            }, "required": ["direction", "distance"]},
        }},
        {"type": "function", "function": {
            "name": "direct_move",
            "description": "Navigate to exact world coordinates. BLOCKS until arrival.",
            "parameters": {"type": "object", "properties": {
                "target_x": {"type": "number"},
                "target_y": {"type": "number"},
            }, "required": ["target_x", "target_y"]},
        }},
        {"type": "function", "function": {
            "name": "look_at_heading",
            "description": "Rotate camera/body to face a heading. 0=East, 90=North, 180=West, 270=South. Follow with scan_area().",
            "parameters": {"type": "object", "properties": {
                "heading_deg": {"type": "number"},
            }, "required": ["heading_deg"]},
        }},
        {"type": "function", "function": {
            "name": "report_finding",
            "description": "Log a detection to working memory. Use for ANY object semantically related to the goal, OR any object with conf≥0.7. If conf≥0.6 and phase=SEARCH, auto-transitions to APPROACH. Then direct_move() toward it.",
            "parameters": {"type": "object", "properties": {
                "label":      {"type": "string"},
                "x":          {"type": "number"},
                "y":          {"type": "number"},
                "confidence": {"type": "number"},
                "note":       {"type": "string"},
            }, "required": ["label", "x", "y", "confidence"]},
        }},
        {"type": "function", "function": {
            "name": "report_peer_finding",
            "description": "When a peer broadcasts a detection with coordinates, call this to log it to your SOG with source attribution.",
            "parameters": {"type": "object", "properties": {
                "source_agent": {"type": "string"},
                "label":        {"type": "string"},
                "x":            {"type": "number"},
                "y":            {"type": "number"},
                "confidence":   {"type": "number"},
            }, "required": ["source_agent", "label", "x", "y", "confidence"]},
        }},
        {"type": "function", "function": {
            "name": "broadcast",
            "description": "Send NL message to all peer agents. Use for sightings, status updates, position reports. Sending '[MISSION COMPLETE]' triggers coordinated shutdown.",
            "parameters": {"type": "object", "properties": {
                "message": {"type": "string"},
            }, "required": ["message"]},
        }},
        {"type": "function", "function": {
            "name": "strategize",
            "description": (
                "Send a strategic message to your partner and log it to the shared strategy history. "
                "Use to coordinate plans, ask questions, propose role splits, or reply to a partner's strategy request. "
                "Auto-appends your current phase/position/top-detection as context. "
                "REQUIRED as your next tool call whenever the injected context contains '⚡ STRATEGY'."
            ),
            "parameters": {"type": "object", "properties": {
                "message": {"type": "string", "description": "1-3 sentence strategic message or reply"},
            }, "required": ["message"]},
        }},
        {"type": "function", "function": {
            "name": "get_next_frontier",
            "description": "Get the best unexplored waypoint. Scores by coverage gap, occlusion potential (near obstacles = bonus for hidden targets), and zone assignment.",
            "parameters": {"type": "object", "properties": {
                "goal_hint": {"type": "string", "description": "Keywords from the goal to bias scoring"},
            }, "required": []},
        }},
        {"type": "function", "function": {
            "name": "gimbal_sweep",
            "description": "Rotate camera/body through a list of world-frame headings (degrees), capturing a perception tick at each. Returns SOG delta. Default: 8-point 360° sweep. Use after arriving at a new location before moving on. Follow with broadcast() to share findings with partner.",
            "parameters": {"type": "object", "properties": {
                "headings_deg": {
                    "type": "array", "items": {"type": "number"},
                    "description": "World-frame headings to sweep (0=E, 90=N, 180=W, 270=S). Omit for full 360° sweep.",
                },
            }, "required": []},
        }},
        {"type": "function", "function": {
            "name": "coverage_waypoint",
            "description": "Return the nearest unvisited waypoint from a systematic lawnmower grid (±100m, 60m spacing = 16 waypoints). Use in SEARCH phase before frontier exploration has data. Follow with direct_move() then gimbal_sweep() then broadcast(raw detections).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        }},
        {"type": "function", "function": {
            "name": "log_event",
            "description": "Log a semantic event. Types: sighting, confirmed, negative, blocked, clear_path, landmark, anomaly.",
            "parameters": {"type": "object", "properties": {
                "event_type": {"type": "string", "enum": ["sighting","confirmed","negative","blocked","clear_path","landmark","anomaly"]},
                "label":      {"type": "string"},
                "x":          {"type": "number"},
                "y":          {"type": "number"},
                "confidence": {"type": "number"},
                "notes":      {"type": "string"},
            }, "required": ["event_type", "label", "x", "y", "confidence"]},
        }},
        {"type": "function", "function": {
            "name": "query_events",
            "description": "Query the semantic event log. Filter by type, label, or proximity.",
            "parameters": {"type": "object", "properties": {
                "event_type": {"type": "string"},
                "label":      {"type": "string"},
                "near_x":     {"type": "number"},
                "near_y":     {"type": "number"},
                "radius":     {"type": "number"},
            }, "required": []},
        }},
        {"type": "function", "function": {
            "name": "resolve_event",
            "description": "Mark a sighting as resolved. Use resolution='negative' when you arrived and found nothing (triggers phase→REASSIGN if in VERIFY). Use 'confirmed' when physically verified.",
            "parameters": {"type": "object", "properties": {
                "label":      {"type": "string"},
                "x":          {"type": "number"},
                "y":          {"type": "number"},
                "resolution": {"type": "string", "enum": ["negative","confirmed","duplicate"]},
            }, "required": ["label", "x", "y"]},
        }},
        {"type": "function", "function": {
            "name": "read_map",
            "description": "Read full working memory state plus recent event log summary.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        }},
    ]

    return schema, dispatch


# ── Main async agent loop ─────────────────────────────────────────────────────

async def run_agent(
    agent_id: str,
    sim_id: str,
    goal: str,
    model: str,
    plan_notes: str,
    assigned_zone: str,
    partner_ids: list[str],
    sim_host: str,
    sim_port: int,
    output_dir: str,
    sog_interval: float,
    poll_interval: float,
    threshold: float,
    max_turns: int,
    done_host: str = "localhost",
    done_port: int = 0,
    peer_comm: Optional[PeerComm] = None,
    comm_gate: Optional[object] = None,
    data_collector: Optional[object] = None,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    send_cmd, close_zmq = make_sim_client(sim_host, sim_port)

    # PeerComm is created outside and passed in (from mission_agent.py which
    # has the registry), or defaults to environment-variable fallback.
    if peer_comm is None:
        # Minimal fallback for standalone runs
        from mission.peer_comm import PeerComm as _PC
        from mission.registry import AGENT_PORT_BASE, COMMANDER_PUB_PORT
        import os as _os
        pub_port = int(_os.environ.get(f"{agent_id.upper()}_PUB_PORT", AGENT_PORT_BASE))
        peer_comm = _PC(my_id=agent_id, pub_port=pub_port,
                        commander_port=int(_os.environ.get("COMMANDER_PORT",
                                                           COMMANDER_PUB_PORT)))
        peer_comm.start()

    sog       = SOGManager(sim_id)
    processor = FrameProcessor(threshold=threshold)
    frontier  = FrontierExplorer()

    is_aerial  = (sim_id == "uav")
    fov_radius = 20.0 if is_aerial else 15.0

    perc = PerceptionLoop(
        sim_id, sog, processor, send_cmd, poll_interval,
        frontier=frontier, fov_radius=fov_radius,
        output_dir=output_dir,
    )
    perc.start()

    # VLM second-opinion verifier — runs every 30s, ~60s total per cycle
    # (simulates an on-device Jetson AGX Orin VLM inference). Spawned if EITHER
    # ANTHROPIC_API_KEY or OPENAI_API_KEY is set. Override the VLM model with
    # HCRA_VLM_MODEL=gpt-4o (or claude-sonnet-4-6).
    vlm: "VlmVerifier | None" = None
    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY"))
    has_openai    = bool(os.environ.get("OPENAI_API_KEY"))
    if has_anthropic or has_openai:
        vlm_model = os.environ.get("HCRA_VLM_MODEL", "").strip()
        if not vlm_model:
            vlm_model = "claude-sonnet-4-6" if has_anthropic else "gpt-4o"
        from mission.vlm_verifier import VlmVerifier
        vlm_log = None
        eval_dir = os.environ.get("HCRA_EVAL_DIR", "")
        if eval_dir:
            vlm_log = os.path.join(eval_dir, f"{sim_id}", "vlm.jsonl")
        vlm = VlmVerifier(
            agent_id=agent_id, sim_id=sim_id, goal=goal,
            sog=sog, send_cmd=send_cmd,
            model=vlm_model,
            eval_log_path=vlm_log,
        )
        vlm.start()
        print(f"[{agent_id.upper()}] VLM verifier enabled (model={vlm_model}).")
    else:
        print(f"[{agent_id.upper()}] No ANTHROPIC_API_KEY or OPENAI_API_KEY "
              f"— VLM verifier disabled.")

    event_log  = SemanticEventLog(agent_id)
    memory     = WorkingMemory(
        agent_id=agent_id, partner_ids=partner_ids,
        goal=goal, assigned_zone=assigned_zone, plan_notes=plan_notes,
    )

    # Build Theory-of-Mind partner models (one per peer, uses their FoV from registry)
    partner_models: dict = {}
    if _LEARNING_AVAILABLE:
        for pid in partner_ids:
            fov = 25.0   # default; will be overridden if registry spec is passed
            partner_models[pid] = PartnerBeliefModel(pid, fov_radius_m=fov)

    ctx = ToolContext(
        agent_id=agent_id, sim_id=sim_id, send_cmd=send_cmd,
        sog=sog, frontier=frontier, memory=memory,
        peer_comm=peer_comm, event_log=event_log,
        goal=goal, output_dir=output_dir,
        sog_interval=sog_interval,
        done_host=done_host, done_port=done_port,
        partner_models=partner_models,
        comm_gate=comm_gate,
        data_collector=data_collector,
        poll_interval=poll_interval,
    )
    tools_schema, tool_dispatch = build_tools(ctx)

    # ── Initial position ──────────────────────────────────────────────────────
    r = send_cmd({"cmd": "get_pose", "agent": sim_id})
    if r.get("ok") and r.get("result"):
        p = r["result"]["position"]
        memory.update_position(p[0], p[1], p[2])

    # ── Initial scan ──────────────────────────────────────────────────────────
    print(f"[{agent_id.upper()}] Initial scan...")
    for attempt in range(5):
        perc._tick()
        if sog._capture_count > 0:
            break
        time.sleep(1.0)

    # ── Initial 360° sweep ────────────────────────────────────────────────────
    # Spot's body lands at a non-deterministic yaw and the UAV camera is fixed
    # forward at spawn — so the first single-frame scan often misses anything
    # not in the default heading. Sweep 8 headings before the LLM loop so a
    # close-range target (e.g. a ~12m-away church from the spawn cluster) gets
    # into the SOG immediately and informs the agent's first strategy choice.
    sweep_cmd = "set_uav_look_heading" if sim_id == "uav" else "set_ugv_heading"
    print(f"[{agent_id.upper()}] Initial 360° sweep…")
    for heading in (0, 45, 90, 135, 180, 225, 270, 315):
        try:
            send_cmd({"cmd": sweep_cmd, "heading_deg": float(heading)})
        except Exception:
            pass
        time.sleep(poll_interval + 0.3)
    try:
        send_cmd({"cmd": sweep_cmd, "heading_deg": 0.0})
    except Exception:
        pass

    try:
        resp = send_cmd({"cmd": "get_camera_frame", "agent": sim_id})
        if resp.get("ok") and resp.get("result"):
            img = Image.fromarray(np.array(resp["result"], dtype=np.uint8)[:, :, :3])
            img.save(os.path.join(output_dir, "camera_0000.png"))
    except Exception:
        pass

    initial_sog = sog.get_summary()

    # ── Model client ──────────────────────────────────────────────────────────
    print(f"[{agent_id.upper()}] Using model: {model}")

    # ── System prompt ─────────────────────────────────────────────────────────
    partner_names = "/".join(p.upper() for p in partner_ids) or "none"
    caps_desc = f"step size ~{assigned_zone[:30]}"  # crude fallback

    def build_system() -> str:
        uav_radius = ARRIVAL_RADIUS_M["uav"]
        ugv_radius = ARRIVAL_RADIUS_M["ugv"]
        aerial_guidance = ""
        if sim_id == "uav":
            aerial_guidance = """
AERIAL SEARCH STRATEGY:
- Primary loop in SEARCH phase: coverage_waypoint() → direct_move() → gimbal_sweep() → broadcast(raw detections).
  The coverage grid covers ±100m (focused on the mission area). This explores the relevant zone
  systematically before flying far away.
- gimbal_sweep() rotates the gimbal (body stays fixed) — fast (~8-10s), use at every stop.
- After the ±100m grid is covered, switch to get_next_frontier() for wider exploration.
- If a peer broadcasts a structure/building/unknown at coordinates, fly there and verify.
"""
        return f"""You are {agent_id.upper()}, a robot agent. Your partner(s): {partner_names}
MISSION: {goal}

RULES:
- Each turn: call exactly ONE tool. No commentary-only turns.
- MOVES BLOCK: move_self/direct_move return only after arrival. Do not call again until returned.
- After every move or sweep, call gimbal_sweep() or scan_area(mode='delta') to see new detections.

TARGET DETECTION — act on what you see:
- scan_area() marks objects with ⚠ GOAL MATCH when they match the goal and conf≥0.3.
  Whenever you see ⚠ GOAL MATCH: call report_finding() immediately — do NOT skip it.
- scan_area() also marks SOG entries with [VLM✓] (confirmed) or [VLM✗] (rejected)
  by a slower, more discriminating vision verifier (~60s per cycle).  Strongly
  prefer [VLM✓] candidates and IGNORE [VLM✗] candidates — they are GDINO false
  positives.  Absence of a tag just means the VLM hasn't checked yet.
- Also call report_finding() for any detection with conf≥0.7 regardless of label.
- Once report_finding() triggers APPROACH phase, navigate directly to the target and verify.
  Only resume coverage after resolve_event(resolution="negative") if you arrive and find nothing.
- For persistent unknowns (same location seen from multiple positions, conf≥0.3): treat as target.

COMMUNICATION — broadcast() after every sweep:
- After every gimbal_sweep(): broadcast() the RAW detection list verbatim.
  Format: "Sweep at (X,Y): label@(x,y) c=conf; label@(x,y) c=conf; ..."
  Include EVERY detection. If clear: broadcast "Sweep at (X,Y): clear."
- When a peer broadcasts detection coordinates: call report_peer_finding() to log it, then
  navigate toward any unverified structure/building/unknown the peer reported.
- Do NOT repeat the same broadcast twice. Keep messages short (one line).

STRATEGY — coordinate with {partner_names}:
- Call strategize() to propose role splits, ask questions, share reasoning, or reply when a partner asks one.
- When coverage_waypoint() or get_next_frontier() returns [STRATEGIZE NOW]: your NEXT tool call MUST be strategize() with a coverage + findings summary before moving.
- When you see ⚡ STRATEGY in the injected context: read it, then act.  Reply with strategize() ONLY if (a) the peer asked you a direct question, OR (b) you have a substantive new finding/plan change to share.  Otherwise advance the mission with coverage_waypoint() / direct_move() / gimbal_sweep().
- After any report_finding(): immediately strategize() once to tell your partner what you found and your plan, then resume navigation toward it.
- Hard cap: 2 strategy exchanges per topic.  Acknowledging the same zone split repeatedly wastes turns — get moving.
- Keep strategy messages 2-3 sentences. Mention: what you see, where you are, what you want partner to do.

SEARCH COORDINATION:
- Use coverage_waypoint() and get_next_frontier() — both avoid areas your partner has covered.
- If your partner broadcasts a goal-matching detection (church/building/structure/tower)
  at conf ≥ 0.5, your NEXT movement should be direct_move() toward those coordinates
  — both robots converging on a confirmed target is how we close out the mission.
  At conf < 0.5 the broadcast is likely noise: keep your current plan and let the
  reporting agent verify it first.

LOGGING:
- Use log_event() for landmarks and anomalies; query_events() to recall.

GOAL ARRIVAL (HARD RULE):
- "MISSION COMPLETE" requires PHYSICAL arrival at the goal target.
  • UAV must be within {uav_radius}m of the target (horizontal distance).
  • UGV must be within {ugv_radius}m of the target.
- The target must also be VERIFIED — you must have made a close-range
  detection of it.  A target counts as verified once a perception tick
  produces a goal-matching projection within ~3m of the target's coordinates.
  Concretely: get to within 3m of the candidate and call scan_area() or
  gimbal_sweep() so the close-range frame is processed.
- Workflow when you find the goal object:
  1. report_finding() to log it (this triggers APPROACH phase).
  2. direct_move() toward the target's (x,y) — repeat until you arrive.
  3. Once within 3m, scan_area() or gimbal_sweep() to verify (close-range
     detection projects very near you → bucket is marked VERIFIED).
  4. Only then broadcast('[MISSION COMPLETE] ...').
- Broadcasting DONE without arrival or without verification is blocked by the
  arrival gate; the rejection message tells you which condition failed.

PRIORITY OVERRIDE (CRITICAL):
  If a goal-matching SOG entry is within your arrival radius AND verified
  (close-range): HOLD POSITION. Your NEXT tool call must be either
  broadcast('[MISSION COMPLETE] ...') if your partner is also at the goal,
  OR broadcast('[CONVERGE] target at (x,y), come here') to summon them. Do
  NOT call coverage_waypoint, get_next_frontier, direct_move, scan_area, or
  gimbal_sweep until partner has arrived. The arrival gate blocks MISSION
  COMPLETE until your partner is also within their radius — so a solo
  declaration is rejected, forcing convergence.
  The system will auto-hold you and ping your partner if you fail to. A
  common failure mode has been agents driving away from the goal on a
  coverage waypoint right after passing through it; DO NOT do that.

SCALE: 400-600m environment. Steps: aerial 60-100m, ground 30-50m.
{aerial_guidance}
{_strategy_log_section(ctx)}
{memory.to_header(event_log.header_summary())}"""

    # ── Message buffer ────────────────────────────────────────────────────────
    messages: list[dict] = [{
        "role": "user",
        "content": (
            f"=== MISSION START ===\n"
            f"Initial SOG:\n{initial_sog}\n"
            f"Goal: {goal}\n"
            f"Your role: {assigned_zone}\n"
            f"Your partner(s): {partner_names}\n"
            "FIRST TURN: call strategize() to introduce yourself, state your intended search zone, "
            "and ask your partner what zone they will cover. Then begin search."
        ),
    }]

    # ── Agent loop ────────────────────────────────────────────────────────────
    print(f"[{agent_id.upper()}] Agent loop started. Goal: {goal}")
    turn = 0
    _auto_stop_announced = False

    while turn < max_turns:
        ctx.maybe_save_sog()

        # ── Online reward resolution (runs every turn, ~seconds apart) ────────
        if _LEARNING_AVAILABLE and hasattr(ctx.comm_gate, "resolve_rewards") and ctx.partner_models:
            all_partner_positions: list[tuple[float, float, float]] = []
            for pm in ctx.partner_models.values():
                all_partner_positions.extend(pm.get_recent_positions(30))
            n_resolved = ctx.comm_gate.resolve_rewards(all_partner_positions, time.time())
            if n_resolved:
                stats = ctx.comm_gate.stats()
                print(f"[{agent_id.upper()}] OnlineGate: {n_resolved} reward(s) resolved — "
                      f"updates={stats['n_updates']} ε={stats['epsilon']:.3f}")

        # Inject commander messages
        for cmd_msg in peer_comm.poll_all_commander():
            if cmd_msg.strip():
                messages.append({
                    "role": "user",
                    "content": f"[COMMANDER]: {cmd_msg}",
                })
                print(f"[{agent_id.upper()}] ← [COMMANDER]: {cmd_msg}")
                _eval_log(agent_id, "commander_in", turn=turn, msg=cmd_msg)

        # Inject peer messages + auto-parse
        for pm in peer_comm.poll_peers():
            from_id  = pm.get("from", "peer")
            msg_text = pm.get("msg", "")
            print(f"[{agent_id.upper()}] ← [{from_id.upper()}]: {msg_text}")
            _eval_log(agent_id, "peer_in", turn=turn, frm=from_id, msg=msg_text)

            # Detect strategy messages: log them and flag as high-priority
            is_strategy = "[STRATEGY" in msg_text.upper()
            if is_strategy:
                # Extract the human-readable body after the first "]"
                body_start = msg_text.find("]")
                strat_body = msg_text[body_start + 1:].strip() if body_start >= 0 else msg_text
                # Strip trailing context tags ( "| phase=..." part)
                strat_clean = strat_body.split(" | ")[0].strip()
                ctx.log_strategy(from_id, strat_clean)

            # Auto-parse: update SOG/frontier/memory/partner_model silently
            parsed = _parse_peer_nl(msg_text, from_id)
            auto_notes: list[str] = []
            for item in parsed:
                if item["type"] == "position":
                    frontier.mark_peer_explored(item["x"], item["y"],
                                                radius=15.0, agent_id=from_id)
                    memory.update_peer_status(
                        from_id, f"at ({item['x']:.1f},{item['y']:.1f})"
                    )
                    # ToM: update partner trajectory for coverage inference
                    if from_id in partner_models:
                        partner_models[from_id].observe_position(item["x"], item["y"])
                    if data_collector is not None:
                        data_collector.log_partner_position(from_id, item["x"], item["y"])
                    auto_notes.append(
                        f"[auto] {from_id} position → ({item['x']:.1f},{item['y']:.1f}), frontier updated"
                    )
                elif item["type"] == "detection":
                    # Skip malformed detections where the parser couldn't
                    # extract a label (e.g. "structure at (X,Y)" without the
                    # canonical "@" prefix).  Without a label downstream calls
                    # like event_log.log crash on .lower().
                    if not item.get("label"):
                        continue
                    sog.inject_peer_detection(
                        item["label"], item["x"], item["y"],
                        item["confidence"], source_agent=from_id,
                    )
                    memory.add_finding(
                        item["label"], item["x"], item["y"],
                        item["confidence"], source=from_id,
                    )
                    event_log.log(
                        "sighting", item["label"], item["x"], item["y"],
                        item["confidence"], notes=f"auto-parsed from {from_id}",
                        source_agent=from_id,
                    )
                    # ToM: partner explicitly broadcast this — they know it
                    if from_id in partner_models:
                        partner_models[from_id].observe_broadcast(
                            item["label"], item["x"], item["y"], item["confidence"]
                        )
                    auto_notes.append(
                        f"[auto] {from_id} detection → {item['label']} at "
                        f"({item['x']:.1f},{item['y']:.1f}) conf={item['confidence']:.2f} "
                        "logged to SOG+header"
                    )
                    # If the peer-reported label matches the mission goal AND
                    # is reasonably confident, surface an urgent directive.
                    # Below ~0.5 the peer's detection is too noisy to abandon
                    # coverage for — chasing low-conf broadcasts caused both
                    # agents to converge on a false-positive cluster.
                    goal_kws = _extract_goal_keywords(goal)
                    lbl_lower = str(item["label"]).lower()
                    if (any(kw in lbl_lower or lbl_lower in kw for kw in goal_kws)
                            and float(item.get("confidence", 0.0)) >= 0.5):
                        auto_notes.append(
                            f"⚠ GOAL-MATCH from peer {from_id.upper()}: "
                            f"{item['label']}@({item['x']:.1f},{item['y']:.1f}) "
                            f"conf={item['confidence']:.2f}. "
                            f"Your NEXT tool call MUST be direct_move(target_x="
                            f"{item['x']:.1f}, target_y={item['y']:.1f}). "
                            "Abandon current coverage and converge."
                        )
                elif item["type"] == "done":
                    print(f"[{agent_id.upper()}] Peer {from_id} signalled MISSION COMPLETE.")
                    memory.transition(MissionPhase.COMPLETE)

            extra = "\n".join(auto_notes)
            if is_strategy:
                content = (
                    f"⚡ STRATEGY from {from_id.upper()}: {msg_text}\n"
                    f"[Strategy logged. Reply with strategize() only if the message "
                    f"asked you a question or you have a new finding to share — "
                    f"otherwise advance the mission with a movement / sweep tool.]"
                )
            else:
                content = f"[PEER MESSAGE from {from_id.upper()}]: {msg_text}"
            if extra:
                content += f"\n{extra}"
                if not is_strategy:
                    content += "\n(Coordinates auto-logged — use report_peer_finding() only if you want to add notes.)"
            messages.append({"role": "user", "content": content})

            # Auto-transition to REASSIGN if peer has done
            if memory.mission_phase == MissionPhase.COMPLETE:
                break

        if memory.mission_phase == MissionPhase.COMPLETE:
            break

        # Auto-stop: if SELF is within radius + verified at the goal, hold
        # here and ping the partner to converge. Do NOT broadcast "MISSION
        # COMPLETE" — that would trigger the global done-signal and terminate
        # the mission while the other robot is still en-route. The eval
        # harness declares success when BOTH robots are within their
        # respective radii simultaneously for the sustain window; this
        # auto-stop just makes sure we stay parked until that happens.
        # Note: require_partner=False so this fires on self-only conditions;
        # the LLM's broadcast() goes through the full gate (incl. partner).
        gate_ok, _gate_msg = _check_arrival_gate(ctx, require_partner=False)
        if gate_ok:
            target = _best_goal_target_in_sog(ctx.sog, ctx.goal)
            if not _auto_stop_announced and target is not None:
                converge_msg = (
                    f"[CONVERGE] {agent_id.upper()} has arrived at verified "
                    f"{target['label']}@({float(target['x']):.1f},"
                    f"{float(target['y']):.1f}). Holding position. Partner: "
                    f"converge to ({float(target['x']):.1f},"
                    f"{float(target['y']):.1f}) to complete mission."
                )
                print(f"[{agent_id.upper()}] AUTO-STOP: holding at goal — {converge_msg}")
                try:
                    peer_comm.broadcast(converge_msg)
                except Exception as e:
                    print(f"[{agent_id.upper()}] auto-stop broadcast error: {e}")
                _eval_log(agent_id, "auto_stop", turn=turn,
                          target_label=target.get("label"),
                          target_x=float(target["x"]),
                          target_y=float(target["y"]))
                _auto_stop_announced = True
            # Skip LLM turn; hold position. Continue to process peer messages
            # next iteration. Background perception thread keeps SOG fresh.
            await asyncio.sleep(1.0)
            continue

        # Build context with fresh system header.
        # Trim the front of the buffer so it never starts with a 'tool' message —
        # OpenAI requires every tool result to be preceded by an assistant tool_calls turn.
        sys_content = build_system()
        buffer = messages[-(memory.BUFFER_TURNS * 2):]
        while buffer and buffer[0]["role"] == "tool":
            buffer = buffer[1:]
        full_msgs = [{"role": "system", "content": sys_content}] + buffer

        try:
            ast_msg, tool_msgs, done, text_out = await _llm_turn(
                model=model,
                messages=full_msgs,
                tools=tools_schema,
                tool_dispatch=tool_dispatch,
                agent_id=agent_id,
                turn=turn,
            )
        except Exception as e:
            print(f"[{agent_id.upper()}] LLM error: {e}")
            await asyncio.sleep(5.0)
            continue

        messages.append(ast_msg)
        messages.extend(tool_msgs)
        turn += 1

        if done or memory.mission_phase == MissionPhase.COMPLETE:
            print(f"[{agent_id.upper()}] MISSION COMPLETE.")
            break

        await asyncio.sleep(0.3)   # minimum turn interval

    # ── Cleanup ───────────────────────────────────────────────────────────────
    perc.stop()
    if vlm is not None:
        vlm.stop()
    peer_comm.stop()
    try:
        sog.save_debug(output_dir)
    except Exception:
        pass

    # Finalize data collector before closing (writes rollout JSON)
    if data_collector is not None:
        success = memory.mission_phase == MissionPhase.COMPLETE
        data_collector.finalize(success=success, n_broadcasts=ctx._broadcast_count)

    close_zmq()
    print(f"[{agent_id.upper()}] Finished after {turn} turns.")


_MODEL_ALIASES = {
    "openai":    "gpt-4o",
    "gpt4":      "gpt-4o",
    "anthropic": "claude-sonnet-4-6",
    "claude":    "claude-sonnet-4-6",
}

async def _llm_turn(model, messages, tools, tool_dispatch, agent_id, turn):
    model = _MODEL_ALIASES.get(model.lower(), model)
    if "claude" in model.lower():
        return await _anthropic_turn(model, messages, tools, tool_dispatch, agent_id, turn)
    return await _openai_turn(model, messages, tools, tool_dispatch, agent_id, turn)


async def _openai_turn(model, messages, tools, tool_dispatch, agent_id, turn):
    import openai
    client = openai.AsyncOpenAI()
    resp   = await client.chat.completions.create(
        model=model, messages=messages, tools=tools, tool_choice="auto",
    )
    choice = resp.choices[0]
    msg    = choice.message

    if not msg.tool_calls:
        text = msg.content or ""
        print(f"[{agent_id.upper()}][{turn}] TEXT: {text}")
        _eval_log(agent_id, "assistant_text", turn=turn, text=text)
        return {"role":"assistant","content":text}, [], "MISSION COMPLETE" in text, text

    tc        = msg.tool_calls[0]
    tool_name = tc.function.name
    tool_args = json.loads(tc.function.arguments)
    print(f"[{agent_id.upper()}][{turn}] → {tool_name}({_fmt(tool_args)})")
    _eval_log(agent_id, "tool_call", turn=turn, tool=tool_name, args=tool_args)

    fn     = tool_dispatch.get(tool_name)
    result = fn(tool_args) if fn else f"[ERROR] Unknown tool: {tool_name}"
    try:
        result = result
    except Exception as e:
        result = f"[ERROR] {tool_name}: {e}"

    print(f"[{agent_id.upper()}][{turn}] ← {str(result)}")
    _eval_log(agent_id, "tool_result", turn=turn, tool=tool_name, result=str(result))

    ast_msg = {
        "role": "assistant", "content": msg.content or "",
        "tool_calls": [{"id": tc.id, "type": "function",
                        "function": {"name": tool_name,
                                     "arguments": tc.function.arguments}}],
    }
    return ast_msg, [{"role":"tool","tool_call_id":tc.id,"content":str(result)}], False, str(result)


async def _anthropic_turn(model, messages, tools, tool_dispatch, agent_id, turn):
    import anthropic
    client = anthropic.AsyncAnthropic()

    system_msg = ""
    ant_msgs   = []
    for m in messages:
        if m["role"] == "system":
            system_msg = m["content"]
        elif m["role"] == "tool":
            ant_msgs.append({"role":"user","content":[{
                "type":"tool_result","tool_use_id":m["tool_call_id"],"content":m["content"],
            }]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            tc = m["tool_calls"][0]
            ant_msgs.append({"role":"assistant","content":[
                {"type":"text","text":m.get("content") or " "},
                {"type":"tool_use","id":tc["id"],"name":tc["function"]["name"],
                 "input":json.loads(tc["function"]["arguments"])},
            ]})
        else:
            ant_msgs.append({"role":m["role"],"content":m["content"]})

    if not ant_msgs or ant_msgs[0]["role"] != "user":
        ant_msgs.insert(0, {"role":"user","content":"Begin."})

    ant_tools = [{"name":t["function"]["name"],
                  "description":t["function"]["description"],
                  "input_schema":t["function"]["parameters"]} for t in tools]

    resp = await client.messages.create(
        model=model, max_tokens=2048,
        system=system_msg, messages=ant_msgs, tools=ant_tools,
    )

    tool_block = next((b for b in resp.content if b.type == "tool_use"), None)
    text_block = " ".join(b.text for b in resp.content if b.type == "text")

    if tool_block is None:
        print(f"[{agent_id.upper()}][{turn}] TEXT: {text_block}")
        _eval_log(agent_id, "assistant_text", turn=turn, text=text_block)
        return {"role":"assistant","content":text_block}, [], "MISSION COMPLETE" in text_block, text_block

    tool_name = tool_block.name
    tool_args = tool_block.input
    tc_id     = tool_block.id
    print(f"[{agent_id.upper()}][{turn}] → {tool_name}({_fmt(tool_args)})")
    _eval_log(agent_id, "tool_call", turn=turn, tool=tool_name, args=tool_args)

    fn     = tool_dispatch.get(tool_name)
    result = fn(tool_args) if fn else f"[ERROR] Unknown tool: {tool_name}"
    print(f"[{agent_id.upper()}][{turn}] ← {str(result)}")
    _eval_log(agent_id, "tool_result", turn=turn, tool=tool_name, result=str(result))

    ast_msg = {
        "role":"assistant","content":text_block or "",
        "tool_calls":[{"id":tc_id,"type":"function",
                       "function":{"name":tool_name,"arguments":json.dumps(tool_args)}}],
    }
    return ast_msg, [{"role":"tool","tool_call_id":tc_id,"content":str(result)}], False, str(result)


def _fmt(args: dict) -> str:
    return ", ".join(
        f"{k}={'\"'+str(v)+'\"' if isinstance(v,str) else str(v)}"
        for k,v in list(args.items())[:3]
    )
