"""
HCRA Mission System — UAV + UGV peer collaboration with live perception.

Runs Grounding DINO perception loops in background threads, builds per-agent
Semantic Occupancy Grids from real depth-camera data, and coordinates two
AutoGen agents (HAWK + TRACKER) that communicate in natural language.

Usage:
    python mission.py --goal "Navigate to the church landmark"

    # OpenAI fallback:
    python mission.py --goal "Scout the area" --model openai

    # With custom threshold and more frequent SOG saves:
    python mission.py --goal "..." --threshold 0.25 --sog-interval 15

Requires sim.py to be running with --depth:
    ./python.sh sim.py --depth --headless

Type any message in this terminal and press Enter to inject it as a
COMMANDER message into the agents' next tool call response.
"""

import argparse
import asyncio
import math
import os
import queue
import sys
import threading
import time

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — must be set before any other matplotlib import

import numpy as np
from PIL import Image

# ── Perception ────────────────────────────────────────────────────────────────
_HCRA_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HCRA_DIR)

from perception.frame_processor import FrameProcessor
from perception.sog_manager import SOGManager, ID_TO_NAME

# ── AutoGen ───────────────────────────────────────────────────────────────────
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.ui import Console
from autogen_core.model_context import BufferedChatCompletionContext

def _heading_to_compass(deg: float) -> str:
    deg = deg % 360
    labels = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    return labels[int((deg + 22.5) / 45) % 8]


# ── Direction vectors for move_self ───────────────────────────────────────────
_DIR_VECS = {
    "north":     ( 0.0,    1.0),
    "south":     ( 0.0,   -1.0),
    "east":      ( 1.0,    0.0),
    "west":      (-1.0,    0.0),
    "northeast": ( 0.7071, 0.7071),
    "northwest": (-0.7071, 0.7071),
    "southeast": ( 0.7071,-0.7071),
    "southwest": (-0.7071,-0.7071),
}


# ── Perception loop ───────────────────────────────────────────────────────────

class PerceptionLoop(threading.Thread):
    """Background thread: poll sim via ZMQ, run GDINO, update SOG."""

    def __init__(self, agent_id: str, sog: SOGManager, processor: FrameProcessor,
                 send_cmd, poll_interval: float = 1.0):
        super().__init__(daemon=True, name=f"perception-{agent_id}")
        self.agent_id = agent_id
        self._sog = sog
        self._processor = processor
        self._send = send_cmd
        self._poll = poll_interval
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        print(f"[Perception/{self.agent_id}] Started (interval={self._poll}s).")
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception as e:
                print(f"[Perception/{self.agent_id}] Error: {e}")
            time.sleep(self._poll)

    def _tick(self):
        # RGB camera frame
        resp = self._send({"cmd": "get_camera_frame", "agent": self.agent_id})
        if not resp.get("ok") or resp.get("result") is None:
            return
        rgb = np.array(resp["result"], dtype=np.uint8)  # (H, W, 4)

        # Depth frame
        resp_d = self._send({"cmd": "get_depth_frame", "agent": self.agent_id})
        depth = None
        if resp_d.get("ok") and resp_d.get("result") is not None:
            depth = np.array(resp_d["result"], dtype=np.float32)

        # Camera pose for world projection
        resp_cp = self._send({"cmd": "get_camera_pose", "agent": self.agent_id})
        if not resp_cp.get("ok") or resp_cp.get("result") is None:
            return
        cam_pos = np.array(resp_cp["result"]["position"])
        cam_quat = np.array(resp_cp["result"]["orientation_quat"])

        # Robot pose for SOG trajectory
        resp_p = self._send({"cmd": "get_pose", "agent": self.agent_id})
        robot_pos = (0.0, 0.0)
        robot_yaw = 0.0
        if resp_p.get("ok") and resp_p.get("result"):
            p = resp_p["result"]["position"]
            robot_pos = (p[0], p[1])
            w, x, y, z = resp_p["result"]["orientation_quat"]
            robot_yaw = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))

        # Detect + project
        dets = self._processor.process(rgb, depth, cam_pos, cam_quat)
        if dets:
            print(f"[Perception/{self.agent_id}] {len(dets)} detection(s) → SOG")
            self._sog.update(dets, robot_pos, robot_yaw)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="HCRA Mission System")
    parser.add_argument("--goal", required=True, help="Mission goal description")
    parser.add_argument("--model", choices=["anthropic", "openai"], default="anthropic",
                        help="LLM provider (default: anthropic / claude-sonnet-4-6)")
    parser.add_argument("--threshold", type=float, default=0.2, help="GDINO detection threshold")
    parser.add_argument("--sog-interval", type=float, default=30.0,
                        help="Seconds between SOG debug saves (default 30)")
    parser.add_argument("--poll-interval", type=float, default=1.0,
                        help="Perception loop poll interval in seconds (default 1.0)")
    parser.add_argument("--port", type=int, default=5556, help="ZMQ port of sim.py")
    parser.add_argument("--output-dir", default="./mission_output",
                        help="Directory for SOG debug outputs")
    parser.add_argument("--max-turns", type=int, default=60,
                        help="Max agent turns before forced termination")
    args = parser.parse_args()

    # ── ZMQ — single REQ socket shared via lock ───────────────────────────────
    import zmq
    _zmq_ctx = zmq.Context()
    _zmq_sock = _zmq_ctx.socket(zmq.REQ)
    _zmq_sock.connect(f"tcp://localhost:{args.port}")
    _zmq_lock = threading.Lock()

    def send_cmd(cmd: dict) -> dict:
        with _zmq_lock:
            _zmq_sock.send_json(cmd)
            return _zmq_sock.recv_json()

    # ── SOG managers (one per agent) ─────────────────────────────────────────
    uav_sog = SOGManager("uav")
    ugv_sog = SOGManager("ugv")

    # ── GDINO (loaded once, shared between both perception loops) ─────────────
    processor = FrameProcessor(threshold=args.threshold)

    # ── Perception loops ──────────────────────────────────────────────────────
    uav_perc = PerceptionLoop("uav", uav_sog, processor, send_cmd, args.poll_interval)
    ugv_perc = PerceptionLoop("ugv", ugv_sog, processor, send_cmd, args.poll_interval)
    uav_perc.start()
    ugv_perc.start()

    # ── Commander stdin queue ─────────────────────────────────────────────────
    _cmd_q: "queue.Queue[str]" = queue.Queue()

    def _stdin_reader():
        print("[Mission] Type a message + Enter to inject as COMMANDER.")
        while True:
            try:
                line = input()
                if line.strip():
                    _cmd_q.put(line.strip())
            except EOFError:
                break

    threading.Thread(target=_stdin_reader, daemon=True, name="commander-stdin").start()

    def _pop_commander() -> str:
        try:
            msg = _cmd_q.get_nowait()
            return f"\n⚠️ [COMMANDER]: {msg}\n"
        except queue.Empty:
            return ""

    # ── Periodic SOG + camera save ────────────────────────────────────────────
    _last_sog_save = [time.time()]
    _save_count = [0]

    def _save_camera_frame(agent_id: str, out_dir: str, idx: int) -> None:
        """Fetch a camera frame over ZMQ and write it as a PNG."""
        try:
            resp = send_cmd({"cmd": "get_camera_frame", "agent": agent_id})
            if resp.get("ok") and resp.get("result") is not None:
                rgba = np.array(resp["result"], dtype=np.uint8)
                img = Image.fromarray(rgba[:, :, :3])  # drop alpha channel
                img.save(os.path.join(out_dir, f"camera_{idx:04d}.png"))
        except Exception as e:
            print(f"[Mission] Camera frame save error ({agent_id}): {e}")

    def _maybe_save_sog():
        now = time.time()
        if now - _last_sog_save[0] >= args.sog_interval:
            _last_sog_save[0] = now
            _save_count[0] += 1
            idx = _save_count[0]
            uav_dir = os.path.join(args.output_dir, "uav")
            ugv_dir = os.path.join(args.output_dir, "ugv")
            os.makedirs(uav_dir, exist_ok=True)
            os.makedirs(ugv_dir, exist_ok=True)
            try:
                uav_sog.save_debug(uav_dir)
                ugv_sog.save_debug(ugv_dir)
                print(f"[Mission] SOG debug saved to {args.output_dir}")
            except Exception as e:
                print(f"[Mission] SOG save error: {e}")
            _save_camera_frame("uav", uav_dir, idx)
            _save_camera_frame("ugv", ugv_dir, idx)

    # ── Shared mission map ────────────────────────────────────────────────────
    _shared_map = {
        "confirmed_hazards": [],
        "confirmed_clear": [],
    }
    _action_log = []

    # ── Tool functions ────────────────────────────────────────────────────────

    def declare_action_type(vehicle: str, action_type: str, summary: str) -> str:
        """
        CALL THIS FIRST every turn. Declares which action type this turn is.
        action_type: 'ASK' | 'UPDATE' | 'MOVE' | 'DIRECT'
        summary: one sentence describing what you are doing this turn.
        """
        cmd = _pop_commander()
        valid = {"ASK", "UPDATE", "MOVE", "DIRECT"}
        if action_type.upper() not in valid:
            return f"{cmd}[ERROR] Invalid action_type '{action_type}'. Must be: ASK, UPDATE, MOVE, DIRECT."
        _action_log.append({
            "turn": len(_action_log) + 1,
            "vehicle": vehicle,
            "action_type": action_type.upper(),
            "summary": summary,
        })
        _maybe_save_sog()
        return f"{cmd}[PROTOCOL] {vehicle} declared action: {action_type.upper()}. Proceed."

    def ask(vehicle: str, question: str) -> str:
        """ACTION TYPE: ASK. Ask your partner one specific question before acting."""
        cmd = _pop_commander()
        return f"{cmd}[{vehicle} → partner] {question}"

    def scan_area(who: str) -> str:
        """
        ACTION TYPE: UPDATE
        Read the current Semantic Occupancy Grid for your agent.
        Returns a summary of all detected objects.
        who: 'UAV' / 'HAWK' for UAV SOG, or 'UGV' / 'TRACKER' for UGV SOG.
        """
        cmd = _pop_commander()
        agent_id = "uav" if who.upper() in ("UAV", "HAWK") else "ugv"
        sog = uav_sog if agent_id == "uav" else ugv_sog

        resp = send_cmd({"cmd": "get_pose", "agent": agent_id})
        near_x, near_y = 0.0, 0.0
        if resp.get("ok") and resp.get("result"):
            p = resp["result"]["position"]
            near_x, near_y = p[0], p[1]

        summary = sog.get_summary(near_x=near_x, near_y=near_y)
        return f"{cmd}[{who} SOG scan at ({near_x:.1f},{near_y:.1f})]\n{summary}"

    def update_map(vehicle: str, location_x: float, location_y: float,
                   status: str, detail: str) -> str:
        """
        ACTION TYPE: UPDATE
        Write a confirmed observation to the shared mission map.
        status: 'HAZARD' or 'CLEAR'
        """
        cmd = _pop_commander()
        target = (
            _shared_map["confirmed_hazards"] if status.upper() == "HAZARD"
            else _shared_map["confirmed_clear"]
        )
        for entry in target:
            if math.hypot(entry["location"][0] - location_x,
                          entry["location"][1] - location_y) <= 8.0:
                return (
                    f"{cmd}[MAP] Skipped — similar {status} already logged near "
                    f"({location_x:.1f},{location_y:.1f}). "
                    f"Hazards: {len(_shared_map['confirmed_hazards'])}, "
                    f"Clear: {len(_shared_map['confirmed_clear'])}."
                )
        target.append({
            "location": (location_x, location_y),
            "detail": detail,
            "logged_by": vehicle,
        })
        return (
            f"{cmd}[MAP] {status.upper()} logged at ({location_x:.1f},{location_y:.1f}): {detail}. "
            f"Hazards: {len(_shared_map['confirmed_hazards'])}, "
            f"Clear: {len(_shared_map['confirmed_clear'])}."
        )

    def read_map() -> str:
        """ACTION TYPE: UPDATE. Read the full shared mission map."""
        cmd = _pop_commander()
        lines = ["[SHARED MAP]"]
        if _shared_map["confirmed_hazards"]:
            lines.append("HAZARDS:")
            for h in _shared_map["confirmed_hazards"]:
                lines.append(
                    f"  [{h['logged_by']}] ({h['location'][0]:.1f},{h['location'][1]:.1f}): {h['detail']}"
                )
        else:
            lines.append("HAZARDS: none")
        if _shared_map["confirmed_clear"]:
            lines.append("CLEAR ZONES:")
            for c in _shared_map["confirmed_clear"]:
                lines.append(
                    f"  [{c['logged_by']}] ({c['location'][0]:.1f},{c['location'][1]:.1f}): {c['detail']}"
                )
        else:
            lines.append("CLEAR ZONES: none")
        return cmd + "\n".join(lines)

    def check_distance_to_waypoint(vehicle: str) -> str:
        """
        ACTION TYPE: UPDATE
        Check UGV distance to the nearest detected landmark (church/building/structure).
        Reports from the UGV SOG since TRACKER navigates on the ground.
        """
        cmd = _pop_commander()
        resp = send_cmd({"cmd": "get_pose", "agent": "ugv"})
        if not resp.get("ok") or not resp.get("result"):
            return f"{cmd}[WAYPOINT] Could not get UGV position from sim."
        pos = resp["result"]["position"]
        ux, uy = pos[0], pos[1]

        objects = ugv_sog.get_objects(conf_threshold=0.1)
        landmarks = [o for o in objects if o["label"] in ("church", "structure", "building")]
        if not landmarks:
            return (
                f"{cmd}[WAYPOINT] No landmark detected in UGV SOG yet. "
                f"UGV at ({ux:.1f},{uy:.1f}). Keep scanning."
            )
        best = min(landmarks, key=lambda o: math.hypot(o["x"] - ux, o["y"] - uy))
        dist = math.hypot(best["x"] - ux, best["y"] - uy)
        arrived = dist < 2.0
        status = "ARRIVED" if arrived else f"{dist:.1f}m away"
        return (
            f"{cmd}[WAYPOINT] Nearest landmark ({best['label']}) at "
            f"({best['x']:.1f},{best['y']:.1f}), conf={best['confidence']:.2f}. "
            f"UGV at ({ux:.1f},{uy:.1f}). Status: {status}."
            + (" — MISSION COMPLETE" if arrived else "")
        )

    def move_self(vehicle: str, direction: str, distance: float) -> str:
        """
        ACTION TYPE: MOVE
        Move the specified vehicle in a compass direction for a given distance (meters).
        vehicle: 'HAWK'/'UAV' or 'TRACKER'/'UGV'
        direction: north / south / east / west / northeast / northwest / southeast / southwest
        distance: meters (minimum 2m for UGV on clear terrain)
        """
        cmd = _pop_commander()
        agent_id = "uav" if vehicle.upper() in ("HAWK", "UAV") else "ugv"
        vec = _DIR_VECS.get(direction.lower().strip())
        if vec is None:
            return (
                f"{cmd}[MOVE] Unknown direction '{direction}'. "
                "Use: north/south/east/west/northeast/northwest/southeast/southwest"
            )

        resp = send_cmd({"cmd": "get_pose", "agent": agent_id})
        if not resp.get("ok") or not resp.get("result"):
            return f"{cmd}[MOVE] Cannot get {vehicle} position from sim."
        pos = resp["result"]["position"]
        tx = pos[0] + vec[0] * distance
        ty = pos[1] + vec[1] * distance

        resp2 = send_cmd({"cmd": "go_to_position", "agent": agent_id, "x": tx, "y": ty})
        if resp2.get("ok"):
            return (
                f"{cmd}[MOVE] {vehicle} moving {direction} {distance:.1f}m → "
                f"target ({tx:.1f},{ty:.1f}). Current: ({pos[0]:.1f},{pos[1]:.1f})."
            )
        return f"{cmd}[MOVE] Failed: {resp2.get('error', 'unknown error')}"

    def look_at_heading(vehicle: str, heading_deg: float) -> str:
        """
        ACTION TYPE: UPDATE
        Rotate the vehicle to face a world-frame compass heading for scanning.

        heading_deg convention (standard math, counterclockwise from East):
          0   = East  (+X)
          90  = North (+Y)
          180 = West  (-X)
          270 = South (-Y)

        For HAWK/UAV: pans the gimbal camera — body stays level, instant.
        For TRACKER/UGV: rotates the robot in place — takes a moment to settle.

        Call scan_area() after rotating to capture the new view in the SOG.
        """
        cmd = _pop_commander()
        agent_id = "uav" if vehicle.upper() in ("HAWK", "UAV") else "ugv"
        zmq_cmd = "set_uav_look_heading" if agent_id == "uav" else "set_ugv_heading"
        resp = send_cmd({"cmd": zmq_cmd, "heading_deg": heading_deg})
        if resp.get("ok"):
            compass = _heading_to_compass(heading_deg)
            return (
                f"{cmd}[ROTATE] {vehicle} turning to face {heading_deg:.0f}° ({compass}). "
                + ("Gimbal panned instantly." if agent_id == "uav" else "UGV rotating in place — wait ~2s before scanning.")
            )
        return f"{cmd}[ROTATE] Failed: {resp.get('error')}"

    def direct_move(vehicle: str, target_x: float, target_y: float) -> str:
        """
        ACTION TYPE: DIRECT
        Tell the specified vehicle to navigate to world coordinates (target_x, target_y).
        vehicle: 'HAWK'/'UAV' or 'TRACKER'/'UGV'
        """
        cmd = _pop_commander()
        agent_id = "uav" if vehicle.upper() in ("HAWK", "UAV") else "ugv"
        resp = send_cmd({"cmd": "go_to_position", "agent": agent_id, "x": target_x, "y": target_y})
        if resp.get("ok"):
            return f"{cmd}[DIRECT] {vehicle} navigating to ({target_x:.1f},{target_y:.1f})."
        return f"{cmd}[DIRECT] Failed: {resp.get('error', 'unknown error')}"

    def check_arrival(vehicle: str) -> str:
        """
        ACTION TYPE: UPDATE
        Check whether the vehicle has reached its last movement target.
        Returns current position and whether the vehicle is still moving.
        Call this after a MOVE or DIRECT to decide if you should issue the next move.
        Do NOT issue another move command until this returns 'ARRIVED' or close enough.
        """
        cmd = _pop_commander()
        agent_id = "uav" if vehicle.upper() in ("HAWK", "UAV") else "ugv"
        resp_at = send_cmd({"cmd": "is_at_goal", "agent": agent_id})
        resp_pos = send_cmd({"cmd": "get_pose", "agent": agent_id})
        pos_str = ""
        if resp_pos.get("ok") and resp_pos.get("result"):
            p = resp_pos["result"]["position"]
            pos_str = f" Current position: ({p[0]:.1f},{p[1]:.1f})."
        if not resp_at.get("ok"):
            return f"{cmd}[ARRIVAL] Cannot check {vehicle} status.{pos_str}"
        at_goal = resp_at.get("result", False)
        status = "ARRIVED at target" if at_goal else "STILL MOVING — do not issue a new move yet"
        return f"{cmd}[ARRIVAL] {vehicle}: {status}.{pos_str}"

    # ── Model client ──────────────────────────────────────────────────────────
    if args.model == "anthropic":
        from autogen_ext.models.anthropic import AnthropicChatCompletionClient
        client = AnthropicChatCompletionClient(model="claude-sonnet-4-6")
        print("[Mission] Using claude-sonnet-4-6 (Anthropic)")
    else:
        from autogen_ext.models.openai import OpenAIChatCompletionClient
        client = OpenAIChatCompletionClient(model="gpt-4o")
        print("[Mission] Using gpt-4o (OpenAI)")

    # ── System prompts ────────────────────────────────────────────────────────
    _goal = args.goal

    hawk_prompt = f"""You are HAWK, the aerial UAV in a two-robot mission team. Your partner is TRACKER (the ground robot).

MISSION: {_goal}

YOUR ROLE:
- You fly at 25m altitude with a wide aerial field of view.
- Your camera sees large areas from above — ideal for spotting distant landmarks and open routes.
- Your SOG accumulates aerial detections in real time. Objects can be 100–300m away.

FOUR-ACTION PROTOCOL — every turn MUST follow this sequence:
1. Call declare_action_type(vehicle="HAWK", action_type=..., summary=...) FIRST.
2. Then call exactly ONE matching action:
   - ASK: call ask() — ask TRACKER one specific question
   - UPDATE: call scan_area("UAV"), update_map(), read_map(), check_distance_to_waypoint(), check_arrival(), or look_at_heading()
   - MOVE: call move_self() — move yourself
   - DIRECT: call direct_move() — send TRACKER to world coordinates

SCALE — THE ENVIRONMENT IS LARGE (500m+):
- Move 50–100m per step. Never move less than 30m unless circling a known target.
- When the SOG is empty or stale: immediately move 80–100m in the unexplored direction.
- Do NOT hover in a 30m radius — you will never find the goal. Cover ground aggressively.
- After issuing a MOVE, use check_arrival("HAWK") before issuing another move to avoid oscillation.
- Suggested sweep: start E, then NE, N, NW, W, SW, S, SE — each 80m from last position.

HEADING / ROTATION:
- Call look_at_heading(vehicle="HAWK", heading_deg=...) to pan the gimbal.
- Heading: 0=East, 90=North, 180=West, 270=South.
- After panning, call scan_area("UAV") to capture the new view in the SOG.
- Sweep all 8 compass directions at each position before moving on.

COORDINATION:
- Share exact world coordinates with TRACKER whenever you spot landmarks.
- Leapfrog 80–100m ahead of TRACKER along the most promising direction.
- Use direct_move() to guide TRACKER to confirmed landmark coordinates.

RULES:
- Always call declare_action_type FIRST — no exceptions.
- After scan_area(), log significant objects with update_map().
- The mission ends when TRACKER reaches the goal landmark within 2m.
- When the mission succeeds, end your message with: MISSION COMPLETE"""

    tracker_prompt = f"""You are TRACKER, the ground UGV (Boston Dynamics Spot) in a two-robot mission team. Your partner is HAWK (the aerial drone).

MISSION: {_goal}

YOUR ROLE:
- You navigate on the ground with a forward-facing camera at ~1m height.
- You are the one who physically reaches the goal — HAWK scouts, you execute.
- Your SOG accumulates ground-level detections. Objects may be 50–200m away.

FOUR-ACTION PROTOCOL — every turn MUST follow this sequence:
1. Call declare_action_type(vehicle="TRACKER", action_type=..., summary=...) FIRST.
2. Then call exactly ONE matching action:
   - ASK: call ask() — ask HAWK for scouting info before committing
   - UPDATE: call scan_area("UGV"), update_map(), read_map(), check_distance_to_waypoint(), check_arrival(), or look_at_heading()
   - MOVE: call move_self() — move yourself
   - DIRECT: call direct_move() — send HAWK to specific coordinates for aerial scouting

SCALE — THE ENVIRONMENT IS LARGE (500m+):
- Move 30–50m per step. Never move less than 20m on open terrain.
- If HAWK has given you a landmark coordinate, navigate directly to it using direct_move() or move_self() in large strides.
- If the SOG is empty after scanning: move 40m in the direction HAWK is scouting, then re-scan.
- Do NOT take 2–5m steps — the goal may be 200m away. Cover ground decisively.
- After issuing a MOVE, use check_arrival("TRACKER") on your NEXT turn before issuing another move.
- Do NOT issue a new move if check_arrival says "STILL MOVING" — wait for ARRIVED first.

HEADING / ROTATION:
- Call look_at_heading(vehicle="TRACKER", heading_deg=...) to rotate in place.
- Heading: 0=East, 90=North, 180=West, 270=South.
- After rotating, call scan_area("UGV") to update your SOG with the new view.
- Rotate and scan in at least 3 different directions before moving again.

COORDINATION:
- Ask HAWK for scouting coordinates if your SOG is empty.
- Report your position to HAWK each time you move so it can stay ahead.
- Trust HAWK's landmark coordinates — navigate toward them directly.

RULES:
- Always call declare_action_type FIRST — no exceptions.
- Use check_distance_to_waypoint() to track progress toward the landmark.
- Log hazards and clear zones with update_map() after each scan.
- Do not enter logged hazard zones.
- When you arrive within 2m of the goal landmark, end your message with: MISSION COMPLETE"""

    _tools = [
        declare_action_type, ask, scan_area, update_map, read_map,
        check_distance_to_waypoint, check_arrival, look_at_heading, move_self, direct_move,
    ]

    hawk = AssistantAgent(
        name="HAWK",
        model_client=client,
        tools=_tools,
        system_message=hawk_prompt,
        model_context=BufferedChatCompletionContext(buffer_size=10),
    )
    tracker = AssistantAgent(
        name="TRACKER",
        model_client=client,
        tools=_tools,
        system_message=tracker_prompt,
        model_context=BufferedChatCompletionContext(buffer_size=10),
    )

    termination = (
        TextMentionTermination("MISSION COMPLETE")
        | MaxMessageTermination(args.max_turns)
    )
    team = RoundRobinGroupChat([hawk, tracker], termination_condition=termination)

    # ── Run ────────────────────────────────────────────────────────────────────
    print(f"\n[Mission] Goal: {args.goal}")
    print(f"[Mission] Waiting 3s for sim to be ready...")
    time.sleep(3.0)

    # ── Initial blocking perception scan (before agents speak) ────────────────
    print("[Mission] Running initial perception scan...")
    os.makedirs(os.path.join(args.output_dir, "uav"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "ugv"), exist_ok=True)

    # Run several ticks so GDINO has a chance to fire on a warming-up sim.
    # The ticks run in the main thread; background loops are also running but
    # the SOGManager lock keeps updates consistent.
    for attempt in range(5):
        uav_perc._tick()
        ugv_perc._tick()
        if uav_sog._capture_count > 0 and ugv_sog._capture_count > 0:
            print(f"[Mission] Both SOGs populated after {attempt + 1} attempt(s).")
            break
        time.sleep(1.0)

    # Save initial camera frames (index 0)
    _save_camera_frame("uav", os.path.join(args.output_dir, "uav"), 0)
    _save_camera_frame("ugv", os.path.join(args.output_dir, "ugv"), 0)

    # Build initial SOG context to seed the first agent turn
    def _agent_pos_str(agent_id: str) -> str:
        r = send_cmd({"cmd": "get_pose", "agent": agent_id})
        if r.get("ok") and r.get("result"):
            p = r["result"]["position"]
            return f"({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f})"
        return "unknown"

    uav_summary = uav_sog.get_summary()
    ugv_summary = ugv_sog.get_summary()

    initial_task = (
        f"=== INITIAL SCAN (completed before mission start) ===\n"
        f"HAWK position: {_agent_pos_str('uav')}\n"
        f"HAWK SOG:\n{uav_summary}\n\n"
        f"TRACKER position: {_agent_pos_str('ugv')}\n"
        f"TRACKER SOG:\n{ugv_summary}\n"
        f"=== BEGIN MISSION ===\n\n"
        f"{args.goal}"
    )
    print(f"[Mission] Initial scan complete. Starting agents.\n")
    print(initial_task)
    print()

    print(f"[Mission] Starting. Type + Enter to inject COMMANDER messages.\n")
    asyncio.run(Console(team.run_stream(task=initial_task)))

    # ── Cleanup ────────────────────────────────────────────────────────────────
    uav_perc.stop()
    ugv_perc.stop()

    # Final SOG + camera save
    _save_count[0] += 1
    idx = _save_count[0]
    uav_dir = os.path.join(args.output_dir, "uav")
    ugv_dir = os.path.join(args.output_dir, "ugv")
    os.makedirs(uav_dir, exist_ok=True)
    os.makedirs(ugv_dir, exist_ok=True)
    try:
        uav_sog.save_debug(uav_dir)
        ugv_sog.save_debug(ugv_dir)
        print(f"[Mission] Final SOG saved to {args.output_dir}")
    except Exception as e:
        print(f"[Mission] Final SOG save error: {e}")
    _save_camera_frame("uav", uav_dir, idx)
    _save_camera_frame("ugv", ugv_dir, idx)

    # Print action log summary
    if _action_log:
        print(f"\n[Mission] Action log ({len(_action_log)} turns):")
        counts: dict = {}
        for entry in _action_log:
            k = f"{entry['vehicle']}/{entry['action_type']}"
            counts[k] = counts.get(k, 0) + 1
        for k, n in sorted(counts.items()):
            print(f"  {k}: {n}")

    _zmq_sock.close()
    _zmq_ctx.term()


if __name__ == "__main__":
    main()
