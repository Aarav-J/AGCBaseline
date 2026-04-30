# UAV-UGV Peer Collaboration Demo
**IDEAS Lab — Purdue University**

A multi-LLM autonomous collaboration system where a UAV (HAWK) and UGV (TRACKER) work together as peers to navigate an outdoor environment using real Semantic Occupancy Grid (SOG) sensor data.

---

## Overview

Two GPT-4o agents communicate in natural language, share sensor observations, and coordinate movement decisions to navigate toward a target landmark. Each agent has asymmetric perception — the UAV sees from above, the UGV sees from ground level — and they must collaborate to build a complete picture of the environment.

The system is built on [AutoGen](https://github.com/microsoft/autogen) and uses real SOG data captured from the PI's UAV/UGV simulation hardware.

---

## Files

```
demo_peer.py          — Forest simulation (hardcoded terrain, waypoint at (90,70))
demo_peer_sog.py      — Real SOG data integration (waypoint at church landmark ~(9,7))
UAV_test3/            — UAV Semantic Occupancy Grid captures (4 JSON step files)
UGV_test1/            — UGV Semantic Occupancy Grid captures (4 JSON step files)
```

---

## Requirements

```bash
pip install autogen-agentchat autogen-ext[openai]
```

Python 3.10+ required.

---

## Setup

**1. Set your OpenAI API key:**
```bash
export OPENAI_API_KEY="sk-..."
```

**2. Place the SOG data folders next to the script:**
```
Addison-files/
├── demo_peer_sog.py
├── UAV_test3/
│   ├── step_0001_capture_0000.json
│   ├── step_0002_capture_0001.json
│   ├── step_0003_capture_0002.json
│   └── step_0004_capture_0003.json
└── UGV_test1/
    ├── step_0001_capture_0000.json
    ├── step_0002_capture_0001.json
    ├── step_0003_capture_0002.json
    └── step_0004_capture_0003.json
```

**3. Run:**
```bash
python demo_peer_sog.py   # Real SOG data
python demo_peer.py       # Forest simulation
```

---

## Architecture

### Four-Action Protocol

Every agent turn must declare exactly one of four action types before acting. This enforces structured communication and creates a clean audit trail.

| Action | Description | Tools |
|--------|-------------|-------|
| `ASK` | Ask partner a question before acting | `ask()` |
| `UPDATE` | Gather or record information | `scan_area()`, `update_map()`, `read_map()`, `check_distance_to_waypoint()` |
| `MOVE` | Move yourself | `move_self()` |
| `DIRECT` | Tell partner to move | `direct_move()` |

### Asymmetric Perception

Both agents read from the same SOG JSON files but receive different natural language descriptions:

- **HAWK (UAV):** `"dense canopy cluster ~1.3m out at (1.2,-0.2) — confirmed trees, conf=0.51"`
- **TRACKER (UGV):** `"trees ~1.3m ahead at (1.2,-0.2) — dense, passable with effort, conf=0.51"`

### Shared Mission Map

A shared Python dictionary holds confirmed hazards and clear zones logged by either agent. This is the single source of truth — agents don't need to remember observations from earlier in the conversation because the map holds it.

### SOG Integration

`scan_area()` reads real JSON files from the PI's simulation. It selects which of the 4 step files to load based on how far the agent has traveled — earlier steps have sparser maps, later steps have richer maps (up to 69 objects). Object coordinates, semantic labels (tree/church), and confidence scores are all read directly from the SOG data.

The church landmark detected at UAV coordinates (9.25, 6.75) with conf=0.48 is used as the navigation waypoint.

---

## Key Design Decisions

**Only gpt-4o is supported.** gpt-4o-mini was tested and cannot reliably execute tool calls vs. describing them as text, which breaks the four-action protocol. The `RateLimitRetryClient` wrapper hard-blocks mini and raises immediately if attempted.

**Rate limit handling.** A proactive 3-second minimum gap between API calls keeps token usage under the 30k TPM limit at OpenAI Tier 1. If a 429 error still occurs, the client extracts the retry-after time from the error message and waits exactly that long before retrying. Missions never crash or restart.

**Step enforcement.** UGV moves are enforced to a minimum of 2m on clear terrain. If a confirmed hazard is within 3m, reduced steps are allowed. The waypoint completion trigger fires when TRACKER comes within 2m of the target.

**Buffer size.** Each agent sees only the last 10 messages. This keeps token usage manageable but means agents can forget early observations — the shared map compensates for this.

---

## Output

Each run prints a full mission summary:

```
ACTION LOG:       Ordered list of every declared action with vehicle, type, and summary
MISSION LOG:      Every move and map update with coordinates
SHARED MAP:       All hazards and clear zones logged during the run
ACTION TYPE DISTRIBUTION:  Count of ASK / UPDATE / MOVE / DIRECT across the run
```

---

## Known Limitations

- **Narrated tool calls:** gpt-4o occasionally writes tool calls as text instead of executing them (e.g. `move_self("UAV","northeast",2)` in a message). A hardcoded intercept fix is planned.
- **Step selection:** SOG step files are selected based on distance traveled, not actual timestamps. Turn-based or pose-based selection is the planned improvement when trajectory data is available.
- **No hard obstacle avoidance:** `move_self()` does not block movement into logged hazards — avoidance depends on the LLM deciding to navigate around them.
- **Sparse map updates:** Agents do not always call `update_map()` after every scan, so the shared map may not reflect all perceived observations.

---

## Roadmap

- [ ] Hardcoded intercept for narrated tool calls
- [ ] Turn-based SOG step selection
- [ ] Hard obstacle avoidance enforcement in `move_self()`
- [ ] ROS2 integration — real-time sensor topic bridge
- [ ] Pose-based SOG matching for trajectory data
- [ ] A* baseline comparison on same SOG coordinate data
- [ ] Gazebo simulation integration
- [ ] VLM selection — GPT-4o (connected), Molmo (offline), fine-tuned UAV model (publication)

---

## Research Context

This system is part of ongoing research at IDEAS Lab, Purdue University into autonomous UAV-UGV collaboration. The key contribution is the structured four-action protocol layered over a peer LLM architecture, which enables explainable, auditable multi-agent coordination without a centralized planner.

The perception layer (SOG integration) is fully decoupled from the collaboration layer (AutoGen agents + protocol). Swapping in ROS2 sensor topics requires changes only to `scan_area()` — the agent reasoning layer is unchanged.
