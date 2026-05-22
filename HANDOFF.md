# HCRA Mission Eval — Handoff

This document is a condensed handoff for another agent or developer picking up where the previous session left off. It covers the project state, every component, how to run the closed-loop eval, what works, what's still broken, and the specific things to try next.

---

## 1. What the project is

HCRA is a **distributed, multi-process multi-robot search mission** in Isaac Sim:

- A UAV ("hawk") + a Spot UGV ("tracker") cooperatively search a grid world for a goal object (currently "the church").
- Each robot runs its own LLM-driven agent (Claude Sonnet 4.6 via Anthropic API). Agents communicate over ZMQ peer broadcasts.
- Perception is **GroundingDINO** (open-vocab object detection) + a per-agent **Semantic Occupancy Grid (SOG)**.
- A **VLM second-opinion verifier** (Claude vision) runs in a background thread every 30s and filters GDINO false positives. Designed to simulate a Jetson AGX Orin (~60s per inference) running on-device alongside GDINO.
- A closed-loop **eval harness** (`eval_runner.py`) launches the sim + mission, polls ground truth, and scores whether the robots actually reach the church.

The mission goal is: `"Go to the church"` — and the harness scores success as **both robots within their per-robot arrival radius of the actual church position (10, 10) simultaneously for ≥1.5s**.

---

## 2. Architecture & process tree

```
┌─────────────────────────────────────────────────────────────────────┐
│ eval_runner.py                                                       │
│  ├─ spawns: sim.py (Isaac kit python, headless)                      │
│  │     └─ binds ZMQ REP on :5556 (command_server.py)                 │
│  └─ spawns: mission_main.py (.venv/bin/python)                       │
│        ├─ binds commander PUB :5559, done PULL :5560                 │
│        └─ spawns mission_agent.py × N (one per registry entry)       │
│              ├─ PerceptionLoop thread       (GDINO every poll_int)   │
│              ├─ VlmVerifier thread          (Claude every 30s, ~60s) │
│              ├─ async LLM agent loop        (1 tool/turn)            │
│              └─ writes per-frame JSON + JPGs to HCRA_EVAL_DIR        │
└─────────────────────────────────────────────────────────────────────┘
```

Key principle: **`HCRA_EVAL_DIR` is the env-var contract.** Set by `eval_runner.py`, inherited by `mission_main.py` and propagated to every `mission_agent.py`. When set, agents dump per-frame artifacts and the VLM verifier writes JSONL logs there.

---

## 3. Files & roles

### Core sim
- `sim.py` — Isaac entrypoint. Spawns UAV, UGV, procedural church (cuboid nave + steeple) at world `(10, 10, 0)`, dome + distant-sun lighting, sets up ground plane. Renders every step (even headless) so cameras refresh. Calls `command_server.register_ground_truth("church", …)` so eval has truth.
- `command_server.py` — ZMQ command surface. Adds `get_ground_truth` and the existing `get_pose`, `go_to_position`, `is_at_goal`, `get_camera_snapshot`, `set_uav_look_heading`, `set_ugv_heading`, etc.
- `robots/uav.py` — Quadcopter. Gimbal looks 60° below horizontal (`_GIMBAL_TILT_RAD = -120°`). PD control, settle gate, etc. Already working.
- `robots/ugv.py` — Spot. **Critical earlier fix:** the camera was nadir-looking and image-axes-rolled-90°. Now forward-facing with 15° down-tilt, image axes are: right = body -Y, down = world down (rotated by tilt), into = -look. Construction:
  ```python
  _LOOK_BODY = (cos(15°), 0, -sin(15°))
  _RIGHT_BODY = (0, -1, 0)
  _DOWN_BODY  = cross(_LOOK_BODY, _RIGHT_BODY)
  _R_ALIGN    = column_stack([_RIGHT_BODY, _DOWN_BODY, -_LOOK_BODY])
  ```

### Mission & agents
- `mission_main.py` — launcher. Spawns 2 agents per default registry. Honors `HCRA_EVAL_DIR` (skips matplotlib viewer in eval mode).
- `mission/agent_loop.py` — the big file. Key sites:
  - `_extract_goal_keywords(goal)` — pulls salient nouns ("church"), expands to synonyms (`building, structure, tower, chapel, cathedral`).
  - `_best_goal_target_in_sog(sog, goal)` — highest-conf SOG entry whose label matches goal keywords; **filters out `[VLM✗]`-rejected entries**.
  - `_check_arrival_gate(ctx)` — two-stage gate for `MISSION COMPLETE`:
    1. Distance ≤ per-robot radius (`{'uav': 10.0, 'ugv': 5.0}`).
    2. Target VLM-rejected → fail. Else, close-range self-verified (3m) → ok.
  - `PerceptionLoop._tick()` — every poll, captures atomic snapshot (RGB+depth+cam pose+robot pose in one ZMQ call), runs GDINO via `frame_processor.process_annotated`, projects detections, updates SOG.
  - `run_agent()` — spawns PerceptionLoop, **VlmVerifier**, does an explicit initial 360° sweep, then enters the async LLM loop. Cleanup stops both threads.
- `mission/vlm_verifier.py` (new) — see §4.
- `mission/peer_comm.py` — ZMQ pub/sub for inter-agent NL.
- `mission/registry.py`, `mission/working_memory.py`, `mission/frontier.py`, `mission/semantic_events.py` — supporting infrastructure (unchanged).

### Perception
- `perception/frame_processor.py` — GDINO wrapper. Projects 2D bbox → world via depth median over bbox center + drop to ground plane. **Critical fix made earlier:** `Y_cam = (cv - cy)/fy * d` (no negation; Isaac convention has +Y image-down = +Y camera = world-down for upright cams). The earlier `-((v-cy)/fy*d)` was producing systematic Y bias.
- `perception/sog_manager.py` — thread-safe SOG. Adds:
  - `_verified: set` — close-range self-verified buckets
  - `_vlm_confirmed: dict`, `_vlm_rejected: dict` — VLM verdicts
  - `vlm_confirm()`, `vlm_reject()`, `vlm_status()`, `is_verified()`
  - `get_summary()` shows `[VLM✓]` / `[VLM✗]` tags

### Eval harness
- `eval_runner.py` — orchestrator. Args: `--label`, `--time-budget`, `--keep`, `--no-headless`, etc. Defaults to `--model claude` and headless. Loads `.env`, kills stragglers (`pkill -9 -f sim.py` etc.) before launch, waits 8s after a kill before relaunch (kit cleanup time), polls GT every 1s, requires both within radius simultaneously for `SIMUL_HOLD_S = 1.5s`. Also accepts mission rc=0 + both close as a separate success path.
- `scripts/inspect_eval.py` — post-run report dumper.
- `scripts/church_probe.py` — flies UAV around the church for visual debugging.

---

## 4. The VLM second-opinion verifier — `mission/vlm_verifier.py`

Designed to mirror an on-device Jetson AGX Orin (~60s VLM inference). Each cycle:

1. **Pick candidates.** Two passes:
   - Untagged goal-matching SOG entries, sorted by conf.
   - If room left, untagged high-conf entries with ANY label (so a GDINO-mislabeled church gets seen).
2. **Capture.** For each, rotate camera toward `(x, y)`, wait 1.5s, grab full snapshot (rgb + depth + cam_pos + cam_quat).
3. **Send to Claude.** Multi-image API call (Sonnet 4.6, max 400 output tokens). Strict prompt: default REJECT, only confirm if there's clear building/church geometry. Asks for `confirmed`, `reason`, `region` (left/center/right of frame), and `distance_m` (rough perspective estimate).
4. **Apply verdict.**
   - Rejected → `sog.vlm_reject(label, x, y, reason)`
   - Confirmed → **re-project** the image-center pixel using `distance_m` and `region`:
     - ROI: vertical band [5%, 85%] of image, horizontal third per `region`.
     - Depth threshold: `vlm_distance * 1.3` if available, else `p25(valid_d) * 1.2`.
     - Centroid of pixels at or below threshold within ROI.
     - Backproject `(cu, cv)` at `vlm_distance` (or depth median) → world 3D → drop to ground.
     - If new (x, y) differs from candidate's (x, y) by **>5m**, mark old bucket VLM-rejected and inject a new SOG entry at the corrected position (also confirmed).
   - If GDINO label is non-goal-matching (e.g. "vehicle"), additionally **inject a `"structure"` entry** at the final coords so the planner's goal-match logic picks it up.
5. **Simulated Jetson latency.** Sleep the remainder of `simulated_latency=60s` so the verdict is "visible" to planning only after 60s wall-clock.

**Logs per cycle:** `<eval_dir>/<agent>/vlm.jsonl` (candidates, verdicts, reprojections, timing) plus JPEG frames under `<eval_dir>/<agent>/vlm_cycle_NNN/`.

**Arrival gate uses VLM tags:**
- VLM-rejected target → MISSION COMPLETE blocked
- VLM-confirmed target → does NOT bypass the close-range 3m verification (Claude can be fooled; trust + verify)

**Stitching:** No, not stitched. 1–3 separate images per Claude call, each captured after rotating toward a different candidate. Multi-image messages are part of one API request.

---

## 5. How to run the closed-loop eval

### Environment setup
- Python deps live in `/home/mihir/Data/hcra/.venv` (torch, transformers, openai, anthropic, pyzmq, PIL, numpy).
- Isaac Sim launcher: `/home/mihir/Data/isaacsim/_build/linux-aarch64/release/python.sh` (aarch64 build).
- `.env` at `/home/mihir/Data/hcra/.env` holds `ANTHROPIC_API_KEY=sk-…`. Loaded automatically by `eval_runner.py`. **Has been chmod 600 + added to .gitignore.**

### Single run
```bash
cd /home/mihir/Data/hcra
python3 eval_runner.py --label myrun --time-budget 900 --keep
```

Flags:
- `--label X` — embedded in temp-dir name (`/tmp/hcra_eval_X_<random>`).
- `--time-budget 900` — 15-min hard cap (seconds).
- `--keep` — keep the temp dir on success (always kept on failure).
- `--no-headless` — show the Isaac window.
- `--goal "Find the bench"` — override goal.
- `--model openai` (default: `claude`).

### Inspect a run
```bash
ls /tmp/hcra_eval_<label>_*/                # top-level: summary.json, report.md, gt_trace.jsonl, comms.jsonl, sim.log, mission.log, mission_output/
cat /tmp/hcra_eval_<label>_*/summary.json   # metrics
cat /tmp/hcra_eval_<label>_*/report.md      # human-readable
ls /tmp/hcra_eval_<label>_*/uav/frames/     # per-frame JPGs + JSONs
ls /tmp/hcra_eval_<label>_*/uav/vlm_cycle_001/  # frames sent to VLM that cycle
cat /tmp/hcra_eval_<label>_*/uav/vlm.jsonl  # VLM verdicts + reprojections
python3 scripts/inspect_eval.py /tmp/hcra_eval_<label>_*  # condensed report
```

### Iteration loop
The eval is idempotent — kill any stale processes, then re-run:
```bash
pkill -9 -f "eval_runner\|sim.py\|mission_main\|mission_agent" 2>/dev/null
sleep 2
python3 eval_runner.py --label runN --time-budget 900 --keep
```

`eval_runner.py` also calls `_kill_stragglers()` itself before launch, with an 8s settle if anything was killed (kit cleanup is slow).

### Per-frame artifact format

Each `<eval_dir>/<agent>/frames/frame_NNNNN.json`:
```json
{
  "frame_idx": 7,
  "t": 1779419711.6,
  "agent_id": "uav",
  "robot_pos": [0.0, 5.0],
  "cam_pos": [0.15, 5.00, 10.74],
  "cam_quat": [w, x, y, z],
  "cam_yaw_rad": 0.0,
  "depth_valid": true,
  "raw_detections": [{"bbox":[x0,y0,x1,y1], "label":"structure", "score":0.61}],
  "projected_detections": [{"x":10.6, "y":11.0, "label":"structure", "confidence":0.61}]
}
```

VLM JSONL row:
```json
{
  "t": ..., "agent": "hawk", "kind": "vlm_cycle", "cycle": 2,
  "wall_s": 12.9, "api_s": 2.6,
  "candidates": [{"label":"structure","x":-3.75,"y":-2.75,"conf":0.5}],
  "verdicts":   [{"confirmed":true,"reason":"…","region":"right","distance_m":12.0}],
  "reprojections": [{"label":"structure","old":[-3.75,-2.75],"new":[9.8,10.2],"delta_m":13.6}]
}
```

`comms.jsonl` — chronological event log of every broadcast, tool call, tool result, commander msg.

---

## 6. Run history summary

| run | success | UAV closest | UGV closest | notes |
|-----|---------|-------------|-------------|-------|
| 11  | ✅ | 6.69m | 4.11m | First clean simul-arrival (held 3s) — pre-VLM. |
| 19  | ✅ | 0.59m | 0.10m | UGV detected church at (10,11), broadcast, HAWK redirected, both at target. |
| 23  | ✗ | 0.84m | 12.4m | VLM correctly rejected 4 false-positive SW clusters; one robot got close, the other didn't. |
| 24  | ✗ | 1.70m | 1.09m | HAWK declared MISSION COMPLETE on a VLM-confirmed entry that had wrong coords `(-3.8,-1.8)` — projection bug. Led to re-projection redesign. |
| 28  | ✗ | 0.19m | 12.9m | Mislabel pickup wired in. UAV passed right through church. |

Two confirmed legitimate successes (runs 11 + 19). Subsequent runs added the VLM verifier and re-projection but haven't yet hit 2-consecutive due to the projection error from the VLM frame still being imperfect.

---

## 7. The pending failure mode (read this first)

Even with VLM filtering working perfectly, **the SOG entry coordinates can be wrong by 8–14m** because GDINO's bbox-depth pipeline misprojects. The VLM re-projection (in `_reproject_center`) is an improvement but isn't yet pinpoint:

- `Y_cam` sign flip in `frame_processor.py` was a real bug, fixed.
- UGV camera roll bug was a real bug, fixed (camera was rolled 90°).
- Depth-based bbox-median projection works ~5m accurate when the bbox is tight on the building.
- VLM-driven re-projection uses Claude's `distance_m` estimate + ROI based on `region` (left/center/right). Still sometimes wrong because:
  - The 25th-percentile depth in the ROI picks up foreground floor pixels rather than the building.
  - Claude's distance estimate is a rough perspective heuristic, not metric.

**Empirically:** runs where the agents pass *through* (10, 10) en route to a coverage waypoint succeed by coincidence. Runs where they commit to a VLM-confirmed (but misprojected) SOG entry fail because they navigate to wrong coords.

---

## 8. What to try next

In rough priority order:

### A. Improve VLM-driven re-projection
- **Have Claude return a normalized bbox** (`{"u":0..1,"v":0..1,"w":0..1,"h":0..1}`) for the building it sees. Then sample depth inside that bbox, not heuristically. Much more reliable than `region` + heuristics.
- Alternatively: re-run GDINO on the captured frame at confirm time to get a fresh bbox of any "building/structure/church/tower" in the frame; use its bbox-center+depth.
- Add a sanity check: if re-projected position is more than 50m from the agent, reject the re-projection and keep the old coords (avoids wild backprojection from sky pixels).

### B. Broadcast on VLM confirm (partially started)
- Make the VLM verifier post a peer-broadcast like `[VLM] structure@(10.1,10.0) c=0.99 VERIFIED` when it confirms. The existing peer-message parser then injects + triggers the goal-match peer-redirect rule on the other agent.
- Started: the `VlmVerifier.__init__` now accepts `peer_comm=None`. Need to plumb it from `run_agent` and call `self.peer_comm.broadcast(...)` from `_run_one_cycle` after a confirmation. **This change was begun but is unfinished.**

### C. Suppress robot self-body false positives
- Many cycles waste budget on the UGV's own body parts visible in the lower-left of the UGV image. A heuristic: if a detection has its projected (x, y) within 1.5m of the camera's own position, drop it before SOG insertion. Add to `frame_processor._project()`.

### D. Stop the agents on simul-arrival
- Once both robots have a VLM-confirmed goal-matching SOG entry and are within radius, freeze further movement until one of them broadcasts MISSION COMPLETE. Currently agents wander away while the other is verifying.

### E. Tighten the system prompt
- The agent prompt mentions `[VLM✓]` / `[VLM✗]` already. But agents still sometimes chase low-conf untagged structures. Could explicitly say: "Prefer VLM-confirmed targets even if a higher-conf candidate exists nearby."

### F. Per-second decay on SOG
- Stale GDINO entries should decay if not re-detected. Currently the SOG never forgets — old false positives accumulate.

### G. Run twice consecutively to confirm
- Once any of the above lands a success, **must** run twice in a row to call the 2-consecutive criterion met. Current best evidence is single successes per code change.

---

## 9. Key constants & where to tune them

| Constant | File | Default | Purpose |
|----------|------|---------|---------|
| `ARRIVAL_RADIUS_M` | `mission/agent_loop.py` | `{'uav':10.0, 'ugv':5.0}` | Gate distance |
| `SIMUL_HOLD_S` | `eval_runner.py` | `1.5` | Eval success: how long simul-in-radius must hold |
| `VLM_INTERVAL_S` | `mission/vlm_verifier.py` | `30.0` | VLM cycle period |
| `VLM_LATENCY_S` | `mission/vlm_verifier.py` | `60.0` | Simulated Jetson latency |
| `VLM_CAND_MAX` | `mission/vlm_verifier.py` | `3` | Max candidates per cycle |
| `VERIFY_RADIUS_M` | `perception/sog_manager.py` | `3.0` (literal in `update`) | Close-range self-verification distance |
| `_DEPTH_BBOX_INSET_FRAC` (removed) | — | — | Historical |
| GDINO threshold | `mission_main.py` arg `--threshold` | `0.2` | min detection conf |

Cost: each VLM cycle ≈ $0.02 (1–3 images, Sonnet 4.6, ~5k input tokens). Two agents at 30s interval ≈ $1.50 per 15-min eval.

---

## 10. Common gotchas

- **`pkill -9 -f sim.py` doesn't always kill the kit process** because the Isaac wrapper runs `python.sh` (bash) which execs the actual kit python. `eval_runner._kill_stragglers()` handles patterns for both. After a kill, **wait 8s** before relaunching (CUDA context cleanup) or the next sim dies with rc=-9 silently.
- **Headless Isaac still must render.** `sim.py` calls `world.step(render=True)` always — the previous `render=not args.headless` made cameras return None silently.
- **ZMQ ports 5556 / 5559 / 5560 / 5561 / 5562** must be free. `eval_runner.py` clears them, but if a hard kill leaks, `ss -tlnp | grep 555` to find PIDs.
- **`mission_main.py` requires the venv python** (`/home/mihir/Data/hcra/.venv/bin/python`) because the system python has no torch/anthropic. Sim uses the kit python.
- **VLM verdict is "trust but verify".** Confirm doesn't bypass close-range verification — agents still need to physically arrive and re-detect within 3m.

---

## 11. File tree (relative to `/home/mihir/Data/hcra/`)

```
eval_runner.py                # eval harness
sim.py                        # Isaac entrypoint
command_server.py             # ZMQ commands + ground-truth registry
mission_main.py               # spawns N agents
mission_agent.py              # single-agent CLI wrapper
mission_viewer.py             # matplotlib live dashboard (skipped in eval)
robots/uav.py
robots/ugv.py
api.py                        # OrchestratorAPI (shared by sim + command_server)
perception/
  frame_processor.py          # GDINO + projection
  sog_manager.py              # SOG + VLM tags + self-verification
mission/
  agent_loop.py               # the LLM agent loop, gate, tools, prompt
  vlm_verifier.py             # NEW — VLM second-opinion verifier
  peer_comm.py
  registry.py
  working_memory.py
  frontier.py
  semantic_events.py
scripts/
  inspect_eval.py             # post-run report
  church_probe.py             # debug: fly UAV around church
.env                          # ANTHROPIC_API_KEY (chmod 600, gitignored)
HANDOFF.md                    # this file
```

---

## 12. Quick health-check commands

```bash
# Are any HCRA processes still alive?
pgrep -fa "sim.py\|mission_main\|mission_agent\|eval_runner"

# Are ZMQ ports occupied?
ss -tlnp 2>/dev/null | grep -E ":555[6-9]|:556[0-2]"

# Last successful eval (clean)?
ls -dt /tmp/hcra_eval_run19_* 2>/dev/null | head -1
cat $(ls -dt /tmp/hcra_eval_run19_* | head -1)/summary.json | python3 -m json.tool

# How many cycles did VLM do in the most recent run?
ls -dt /tmp/hcra_eval_*/ 2>/dev/null | head -1 | xargs -I{} wc -l {}uav/vlm.jsonl {}ugv/vlm.jsonl

# Visualize the church as the agents see it
ls -dt /tmp/hcra_eval_*/ 2>/dev/null | head -1 | xargs -I{} ls {}uav/vlm_cycle_*/cand1_*.jpg | tail -3
```

---

## 13. One-line summary

The eval harness, perception, and VLM verifier are all functional and have produced legitimate successes. The remaining work is **closing the projection accuracy gap** so that VLM-confirmed candidates land within 1–2m of the actual world position, after which the existing close-range verification gate will reliably produce 2-consecutive successes.
