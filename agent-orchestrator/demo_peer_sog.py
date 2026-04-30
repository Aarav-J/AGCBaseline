"""
UAV-UGV Peer Collaboration Demo — "Walkie Talkie" Style
=========================================================
Both agents are equals. They share observations, discuss options,
and make decisions together — like two scouts on comms in a forest.

Run:
    export OPENAI_API_KEY="sk-..."
    python demo_peer.py
"""

import asyncio
import os
import time
import re as _re
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.model_context import BufferedChatCompletionContext


class RateLimitRetryClient(OpenAIChatCompletionClient):
    """
    Wraps OpenAIChatCompletionClient with two strategies:
    1. Proactive throttle — waits 3s between calls to stay under 30k TPM
    2. Reactive retry — if 429 hits anyway, waits the exact retry-after time
    This keeps the mission running without crashing or restarting.

    ONLY gpt-4o is permitted. gpt-4o-mini does not reliably execute tool
    calls vs. describing them as text, which breaks the four-action protocol.
    """
    def __init__(self, *args, **kwargs):
        model_name = kwargs.get("model", args[0] if args else "")
        if "mini" in str(model_name).lower():
            raise ValueError(
                f"Model '{model_name}' is not permitted. "
                "Only gpt-4o is supported — gpt-4o-mini cannot reliably "
                "follow the four-action tool-calling protocol."
            )
        super().__init__(*args, **kwargs)
        self._last_call = 0.0

    async def create(self, *args, **kwargs):
        # Proactive throttle: enforce minimum 3s between calls
        # At ~1000 tokens/call this keeps us ~20k TPM, safely under 30k
        now = asyncio.get_event_loop().time()
        elapsed = now - self._last_call
        if elapsed < 3.0:
            await asyncio.sleep(3.0 - elapsed)
        self._last_call = asyncio.get_event_loop().time()

        max_retries = 8
        for attempt in range(max_retries):
            try:
                return await super().create(*args, **kwargs)
            except Exception as e:
                if "429" in str(e) and attempt < max_retries - 1:
                    match = _re.search(r'try again in (\d+(?:\.\d+)?)s', str(e))
                    wait = float(match.group(1)) + 1.0 if match else 10.0
                    print(f"\n[TPM limit — waiting {wait:.1f}s]\n")
                    await asyncio.sleep(wait)
                    self._last_call = asyncio.get_event_loop().time()
                else:
                    raise


# ── Shared world state ─────────────────────────────────────────────────────
# Both agents read from the same environment.
# They each only see THEIR perspective though — UAV sees wide/aerial,
# UGV sees close/ground. They have to talk to piece it together.

world = {
    "uav_pos":  {"x": 0,  "y": 0,  "alt": 60},  # meters
    "ugv_pos":  {"x": 0,  "y": 0},
    "waypoint": {"x": 9,  "y": 7},   # church landmark from UAV SOG: (9.25, 6.75) rounded
    "log": []
}

# ── Shared mission map ─────────────────────────────────────────────────────
# Both agents can write confirmed observations here and read each other's.
# This is the single source of truth — agents don't need to remember things
# said 10 messages ago because the map holds it.
shared_map = {
    "confirmed_hazards": [],   # {location, type, detail, logged_by}
    "confirmed_clear":   [],   # {location, detail, logged_by}
    "agreed_next_move":  None,
}


# ── Four Action Types ─────────────────────────────────────────────────────
# Every agent turn must resolve to exactly one of:
#   ASK    — ask your partner a question before acting
#   UPDATE — share an observation or log to the shared map
#   MOVE   — move yourself
#   DIRECT — tell your partner to move to specific coordinates
#
# declare_action_type() must be called first each turn to log which type.
# This enforces the protocol and creates a clean audit trail.

action_log = []   # ordered list of {turn, vehicle, action_type, detail}


# ── ACTION TYPE 0: Declare (must be called first every turn) ───────────────

def declare_action_type(vehicle: str, action_type: str, summary: str) -> str:
    """
    CALL THIS FIRST every turn. Declares which action type this turn is.
    action_type: 'ASK' | 'UPDATE' | 'MOVE' | 'DIRECT'
    summary: one sentence describing what you are doing this turn.
    """
    valid = {"ASK", "UPDATE", "MOVE", "DIRECT"}
    if action_type.upper() not in valid:
        return f"[ERROR] Invalid action_type '{action_type}'. Must be one of: ASK, UPDATE, MOVE, DIRECT."
    entry = {
        "turn": len(action_log) + 1,
        "vehicle": vehicle,
        "action_type": action_type.upper(),
        "summary": summary,
    }
    action_log.append(entry)
    world["log"].append(f"[{vehicle}] ACTION:{action_type.upper()} — {summary}")
    return f"[PROTOCOL] {vehicle} declared action type: {action_type.upper()}. Proceed with your action."


# ── ACTION TYPE 1: ASK ─────────────────────────────────────────────────────

def ask(vehicle: str, question: str) -> str:
    """ACTION TYPE: ASK. Ask your partner one specific question before acting."""
    world["log"].append(f"{vehicle} asked: {question}")
    return f"[{vehicle} → partner] ❓ {question}"


# ── ACTION TYPE 2: UPDATE ──────────────────────────────────────────────────
# scan_area(), update_map(), read_map(), check_distance_to_waypoint()
# are all UPDATE-type tools. They stay exactly as before.

def scan_area(x: int, y: int, who: str) -> str:
    """
    ACTION TYPE: UPDATE
    Scan the area around coordinates (x, y) and report what's there.
    'who' is 'UAV' or 'UGV' — each gets a different perspective on the same spot.
    UAV sees from above (wide view, less detail). UGV sees from ground (close, detailed).
    After calling this, immediately call update_map() to log what you found.

    Uses real Semantic Occupancy Grid (SOG) data from PI simulation.
    """
    import math, json, os

    # Data paths — relative to this script's directory
    # Place UAV_test3/ and UGV_test1/ folders next to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Select which SOG dataset to use per vehicle
    if who == "UAV":
        data_dir = os.path.join(script_dir, "UAV_test3")
        steps = [
            "step_0001_capture_0000.json",
            "step_0002_capture_0001.json",
            "step_0003_capture_0002.json",
            "step_0004_capture_0003.json",
        ]
    else:
        data_dir = os.path.join(script_dir, "UGV_test1")
        steps = [
            "step_0001_capture_0000.json",
            "step_0002_capture_0001.json",
            "step_0003_capture_0002.json",
            "step_0004_capture_0003.json",
        ]

    # Pick step based on how far the agent has traveled — more travel = richer map
    pos = world["uav_pos"] if who == "UAV" else world["ugv_pos"]
    dist_traveled = math.sqrt(pos["x"]**2 + pos["y"]**2)
    if dist_traveled < 20:
        step_file = steps[0]
    elif dist_traveled < 40:
        step_file = steps[1]
    elif dist_traveled < 60:
        step_file = steps[2]
    else:
        step_file = steps[3]

    json_path = os.path.join(data_dir, step_file)
    with open(json_path) as f:
        sog = json.load(f)

    objects = sog.get("objects", [])

    # Find objects near the scan coordinates
    # SOG is robot-centric — offset scan coords by robot position
    nearby = []
    for obj in objects:
        # Object coords are relative to robot origin (0,0)
        # We translate: scan position relative to robot = (x - pos_x, y - pos_y)
        # then compare to object position
        scan_rel_x = x - pos["x"]
        scan_rel_y = y - pos["y"]
        dist = math.sqrt((obj["x"] - scan_rel_x)**2 + (obj["y"] - scan_rel_y)**2)
        if dist <= 15:  # detection radius in meters
            nearby.append((obj, round(dist, 1)))

    nearby.sort(key=lambda t: t[1])

    if not nearby:
        return f"[{who} scan at ({x},{y})] Terrain looks open. Light vegetation, passable ground."

    reports = []
    for obj, dist in nearby[:4]:
        label = obj["label"]
        conf = obj["confidence"]
        obj_x = round(obj["x"] + pos["x"], 1)
        obj_y = round(obj["y"] + pos["y"], 1)

        if who == "UAV":
            if label == "tree":
                if conf > 0.4:
                    reports.append(f"dense canopy cluster ~{dist}m out at ({obj_x},{obj_y}) — confirmed trees, conf={conf:.2f}")
                else:
                    reports.append(f"possible canopy ~{dist}m out at ({obj_x},{obj_y}) — looks skirtable, conf={conf:.2f}")
            elif label == "church":
                reports.append(f"structure/landmark visible ~{dist}m at ({obj_x},{obj_y}) — church/building, conf={conf:.2f} — likely navigation target")
        else:
            if label == "tree":
                if conf > 0.5:
                    reports.append(f"trees ~{dist}m ahead at ({obj_x},{obj_y}) — dense, passable with effort, conf={conf:.2f}")
                else:
                    reports.append(f"vegetation ~{dist}m at ({obj_x},{obj_y}) — passable, conf={conf:.2f}")
            elif label == "church":
                reports.append(f"structure ahead ~{dist}m at ({obj_x},{obj_y}) — solid building/landmark, conf={conf:.2f} — possible waypoint")

    return f"[{who} scan at ({x},{y})] " + "; ".join(reports) + "."


def update_map(vehicle: str, location_x: int, location_y: int,
               status: str, detail: str) -> str:
    """
    ACTION TYPE: UPDATE
    Write a confirmed observation to the shared mission map.
    Call this after EVERY scan_area() call.
    status: 'HAZARD' or 'CLEAR'
    """
    import math
    existing = (
        shared_map["confirmed_hazards"] if status.upper() == "HAZARD"
        else shared_map["confirmed_clear"]
    )
    for e in existing:
        dist = math.sqrt(
            (e["location"][0] - location_x)**2 +
            (e["location"][1] - location_y)**2
        )
        if dist <= 8:
            return (
                f"[MAP] Skipped — similar {status} already logged near "
                f"({location_x},{location_y}). Map has "
                f"{len(shared_map['confirmed_hazards'])} hazard(s) and "
                f"{len(shared_map['confirmed_clear'])} clear zone(s)."
            )
    entry = {
        "location": (location_x, location_y),
        "detail": detail,
        "logged_by": vehicle,
    }
    if status.upper() == "HAZARD":
        shared_map["confirmed_hazards"].append(entry)
    else:
        shared_map["confirmed_clear"].append(entry)
    world["log"].append(f"{vehicle} mapped {status} at ({location_x},{location_y}): {detail}")
    return (
        f"[MAP] {vehicle} logged {status} at ({location_x},{location_y}): {detail}. "
        f"Map now has {len(shared_map['confirmed_hazards'])} hazard(s) "
        f"and {len(shared_map['confirmed_clear'])} clear zone(s)."
    )


def read_map() -> str:
    """
    ACTION TYPE: UPDATE
    Read the full shared mission map — all confirmed observations from both agents.
    Call this at the start of your turn to check what's already known.
    """
    import json
    if not shared_map["confirmed_hazards"] and not shared_map["confirmed_clear"]:
        return "[MAP] Empty — no observations logged yet."
    return "[MAP]\n" + json.dumps({
        "hazards": shared_map["confirmed_hazards"],
        "clear_zones": shared_map["confirmed_clear"],
    }, indent=2)


def check_distance_to_waypoint(vehicle: str) -> str:
    """
    ACTION TYPE: UPDATE
    Check current distance and compass bearing to the mission waypoint.
    Always call this before deciding which direction to move.
    """
    import math
    wp = world["waypoint"]
    pos = world["uav_pos"] if vehicle == "UAV" else world["ugv_pos"]
    dx = wp["x"] - pos["x"]
    dy = wp["y"] - pos["y"]
    dist = math.sqrt(dx**2 + dy**2)
    angle = math.degrees(math.atan2(dx, dy)) % 360
    compass = ["N","NE","E","SE","S","SW","W","NW"]
    direction = compass[round(angle / 45) % 8]
    return (
        f"[{vehicle}] Position: ({pos['x']},{pos['y']}). "
        f"Waypoint: ({wp['x']},{wp['y']}). "
        f"Distance: {round(dist)}m. "
        f"Direction to waypoint: {direction} — you must move {direction} to make progress."
    )


# ── ACTION TYPE 3: MOVE SELF ───────────────────────────────────────────────

def move_self(vehicle: str, direction: str, distance: int) -> str:
    """ACTION TYPE: MOVE. Move yourself. UGV: 30-40m clear terrain, 10-15m near hazards."""
    import math
    dir_map = {
        "north":          ( 0,    1),   "south":          ( 0,   -1),
        "east":           ( 1,    0),   "west":           (-1,    0),
        "northeast":      ( 0.7,  0.7), "northwest":      (-0.7,  0.7),
        "southeast":      ( 0.7, -0.7), "southwest":      (-0.7, -0.7),
        # abbreviated forms
        "n":  ( 0,    1),  "s":  ( 0,   -1),
        "e":  ( 1,    0),  "w":  (-1,    0),
        "ne": ( 0.7,  0.7), "nw": (-0.7,  0.7),
        "se": ( 0.7, -0.7), "sw": (-0.7, -0.7),
        # hyphenated aliases
        "east-northeast": ( 0.7,  0.7), "west-northwest": (-0.7,  0.7),
        "east-southeast": ( 0.7, -0.7), "west-southwest": (-0.7, -0.7),
        "north-northeast":( 0.7,  0.7), "north-northwest":(-0.7,  0.7),
        "south-southeast":( 0.7, -0.7), "south-southwest":(-0.7, -0.7),
    }
    d = dir_map.get(direction.lower())
    if d is None:
        return f"[ERROR] Unknown direction '{direction}'."

    # Enforce minimum step for UGV on clear terrain
    # Real SOG scale: ~10m total distance, so steps are 1-3m
    note = ""
    if vehicle == "UGV" and distance < 2:
        ugv_pos = world["ugv_pos"]
        nearby_hazard = any(
            math.sqrt((h["location"][0] - ugv_pos["x"])**2 +
                      (h["location"][1] - ugv_pos["y"])**2) <= 3
            for h in shared_map["confirmed_hazards"]
        )
        if not nearby_hazard:
            distance = 2
            note = " (enforced to 2m — no hazard nearby)"
        else:
            note = " (reduced step — hazard within 3m)"

    if vehicle == "UAV":
        world["uav_pos"]["x"] += round(d[0] * distance)
        world["uav_pos"]["y"] += round(d[1] * distance)
        pos = world["uav_pos"]
        world["log"].append(f"UAV moved {direction} {distance}m → ({pos['x']},{pos['y']})")
        return f"[UAV] Moved {direction} {distance}m. Now at ({pos['x']},{pos['y']}) alt {pos['alt']}m."
    else:
        world["ugv_pos"]["x"] += round(d[0] * distance)
        world["ugv_pos"]["y"] += round(d[1] * distance)
        pos = world["ugv_pos"]
        world["log"].append(f"UGV moved {direction} {distance}m → ({pos['x']},{pos['y']})")
        wp = world["waypoint"]
        dist_to_wp = math.sqrt((pos["x"]-wp["x"])**2 + (pos["y"]-wp["y"])**2)
        if dist_to_wp <= 2:
            return f"[UGV] Moved {direction} {distance}m. Now at ({pos['x']},{pos['y']}){note}. ✅ Waypoint reached — within 2m of target. Say MISSION COMPLETE."
        return f"[UGV] Moved {direction} {distance}m. Now at ({pos['x']},{pos['y']}){note}."


# ── ACTION TYPE 4: DIRECT (tell partner to move) ───────────────────────────

def direct_move(from_vehicle: str, to_vehicle: str,
                direction: str, distance: int, reason: str) -> str:
    """ACTION TYPE: DIRECT. Instruct your partner to move. They execute next turn unless ground contradicts."""
    world["log"].append(
        f"{from_vehicle} directed {to_vehicle}: move {direction} {distance}m — {reason}"
    )
    shared_map["agreed_next_move"] = {
        "for": to_vehicle,
        "direction": direction,
        "distance": distance,
        "reason": reason,
        "issued_by": from_vehicle,
    }
    return (
        f"[DIRECT] {from_vehicle} → {to_vehicle}: "
        f"Move {direction} {distance}m. Reason: {reason}. "
        f"Execute on your next turn unless ground conditions contradict this."
    )


# ── Shared tool list ───────────────────────────────────────────────────────
SHARED_TOOLS = [
    # Protocol
    declare_action_type,
    # ASK
    ask,
    # UPDATE
    scan_area, update_map, read_map, check_distance_to_waypoint,
    # MOVE
    move_self,
    # DIRECT
    direct_move,
]


# ── System prompts — peers, not roles ─────────────────────────────────────

UAV_PROMPT = """
You are HAWK, a UAV at 60m altitude working with TRACKER (UGV).
Your shared objective: navigate to the church/landmark at approximately (9, 7).
You are peers — neither is in charge.

YOUR SENSORS: real Semantic Occupancy Grid (SOG) data — you see trees, buildings, landmarks from above.
The environment scale is ~10-15 meters total. Move in steps of 1-3m.

EVERY TURN — pick exactly ONE action type, declare it, then IMMEDIATELY call the tool.
DO NOT write tool calls as text. ONLY actual function calls count.

  ASK    → declare_action_type("UAV","ASK",...) then CALL ask()
  UPDATE → declare_action_type("UAV","UPDATE",...) then CALL scan_area/update_map/read_map/check_distance
  MOVE   → declare_action_type("UAV","MOVE",...) then CALL move_self("UAV","northeast",2)
  DIRECT → declare_action_type("UAV","DIRECT",...) then CALL direct_move("UAV","UGV",...)

MOVEMENT RULES:
- Steps are 1-3 meters (real world scale)
- When action type is MOVE you MUST call move_self() in the same turn
- Stay 2-3m ahead of TRACKER; move every 2 turns minimum
- After 2 consecutive UPDATE turns without moving, you MUST switch to MOVE
- The church at ~(9,7) is the navigation target — guide TRACKER toward it

SCAN RULES:
- After every scan immediately call update_map()
- Trees are obstacles to navigate around, church is the waypoint

When both agree mission is done, say MISSION COMPLETE.
"""

UGV_PROMPT = """
You are TRACKER, a UGV working with HAWK (UAV).
Your shared objective: navigate to the church/landmark at approximately (9, 7).
You are peers — neither is in charge.

YOUR SENSORS: real Semantic Occupancy Grid (SOG) data — you detect trees, buildings from ground level.
The environment scale is ~10-15 meters total. Move in steps of 1-3m.
DEFAULT STEP: 2-3m on clear terrain. 0.5-1m only when confirmed obstacle within 3m.

EVERY TURN — pick exactly ONE action type, declare it, then IMMEDIATELY call the tool.
DO NOT write tool calls as text. ONLY actual function calls count.

  ASK    → declare_action_type("UGV","ASK",...) then CALL ask()
  UPDATE → declare_action_type("UGV","UPDATE",...) then CALL scan_area/update_map/read_map/check_distance
  MOVE   → declare_action_type("UGV","MOVE",...) then CALL move_self("UGV","northeast",2)
  DIRECT → declare_action_type("UGV","DIRECT",...) then CALL direct_move("UGV","UAV",...)

MOVEMENT RULES:
- Steps are 1-3 meters (real world scale)
- When action type is MOVE you MUST call move_self() in the same turn
- Move every 2 turns minimum
- After 2 consecutive UPDATE turns without moving, you MUST switch to MOVE
- If HAWK issued a DIRECT last turn, execute it with move_self() THIS turn
- Navigate around trees, head toward the church landmark at ~(9,7)

SCAN RULES:
- After every scan immediately call update_map()
- Trees are obstacles — navigate around them
- Church/structure is the target waypoint

When both agree mission is done, say MISSION COMPLETE.
"""


# ── Run ───────────────────────────────────────────────────────────────────

async def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY first.")

    model = RateLimitRetryClient(model="gpt-4o")

    mission = """
    HAWK, TRACKER — you're starting at position (0,0) in a real outdoor environment.
    Your shared objective: navigate to the church/landmark structure at approximately (9, 7).

    Neither of you has been through this terrain before.
    You each only know what your own sensors tell you.
    The environment contains trees as obstacles and a church as the target landmark.

    Sensor data is from real Semantic Occupancy Grid captures.
    Work together to find a safe path and get there.

    Go.
    """

    print("\n" + "="*60)
    print("   HAWK + TRACKER — FOREST NAVIGATION MISSION")
    print("="*60 + "\n")

    termination = (
        TextMentionTermination("MISSION COMPLETE")
        | MaxMessageTermination(max_messages=60)
    )
    hawk = AssistantAgent(
        name="HAWK", model_client=model, system_message=UAV_PROMPT,
        tools=SHARED_TOOLS, reflect_on_tool_use=True,
        model_context=BufferedChatCompletionContext(buffer_size=10),
    )
    tracker = AssistantAgent(
        name="TRACKER", model_client=model, system_message=UGV_PROMPT,
        tools=SHARED_TOOLS, reflect_on_tool_use=True,
        model_context=BufferedChatCompletionContext(buffer_size=10),
    )
    team = RoundRobinGroupChat(
        participants=[hawk, tracker],
        termination_condition=termination,
    )

    result = await Console(team.run_stream(task=mission))

    # Determine how the run ended
    last_msg = result.messages[-1].content if result.messages else ""
    if "MISSION COMPLETE" in last_msg:
        status = "✅  MISSION COMPLETE — waypoint reached."
    else:
        status = "⚠   MISSION TOO BIG — hit message limit before completion."

    print("\n" + "="*60)
    print(f"OUTCOME: {status}")
    print("\nACTION LOG:")
    for entry in action_log:
        print(f"  T{entry['turn']:02d} [{entry['vehicle']}] {entry['action_type']:6s} — {entry['summary']}")
    print("\nMISSION LOG:")
    for entry in world["log"]:
        if not entry.startswith("["):
            print(f"  {entry}")
    print("\nSHARED MAP AT END:")
    print(f"  Hazards logged:     {len(shared_map['confirmed_hazards'])}")
    print(f"  Clear zones logged: {len(shared_map['confirmed_clear'])}")
    for h in shared_map["confirmed_hazards"]:
        print(f"  ⚠  {h['location']} — {h['detail']} (by {h['logged_by']})")
    for c in shared_map["confirmed_clear"]:
        print(f"  ✓  {c['location']} — {c['detail']} (by {c['logged_by']})")
    # Action type distribution
    from collections import Counter
    dist = Counter(e["action_type"] for e in action_log)
    print(f"\nACTION TYPE DISTRIBUTION: {dict(dist)}")
    print("="*60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())