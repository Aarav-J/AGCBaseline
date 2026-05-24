# Cladera Baseline (Isaac Sim)

This directory implements a **Cladera et al.–inspired** air–ground baseline inside the HCRA Isaac Sim stack. It ports the *methodology* of [Air-Ground Collaboration for Language-Specified Missions in Unknown Environments](https://tfr-air-ground.fcladera.com/) (UPenn / Kumar Robotics) — not a byte-for-byte reproduction of their ROS field system.

The baseline runs **alongside** the existing HCRA mission agents. Same sim, same eval harness, different planning and perception architecture.

---

## The Cladera paper (what it proposes)

**Paper:** Cladera, Fernando, et al. *Air-Ground Collaboration for Language-Specified Missions in Unknown Environments.* IEEE Transactions on Field Robotics (T-RO), 2025.  
**Project:** https://tfr-air-ground.fcladera.com/  
**Code:** [`Air-GroundColab/`](../Air-GroundColab/) submodule ([KumarRobotics/lang-air-ground-teaming](https://github.com/KumarRobotics/lang-air-ground-teaming))

### Problem

Deploy a **heterogeneous UAV + UGV team** in **unknown outdoor environments** (urban and rural, up to km scale) to execute missions given in **natural language** — including underspecified goals like *“check the bridge”* or *“find the red house”* — without a pre-loaded map of every object. The system must **actively explore**, **build semantic understanding online**, and **adapt** when perception or navigation fails.

### Core idea

Split roles by altitude and compute:

| Robot | Role |
|-------|------|
| **UAV (aerial)** | Fast coverage; **Symbiote** builds a coarse **semantic–topological graph** (roads as regions, objects as nodes) from **Grounded SAM 2** |
| **UGV (ground)** | **SPINE** LLM planner; local GDINO + optional VLM; executes graph navigation; **corrects** aerial map errors |
| **Communication** | **MOCHA** — opportunistic sync when radios link (UAV sometimes acts as **data mule** flying to the UGV) |

The shared representation is a **semantic graph** (not a dense occupancy grid): region nodes (roads, traversable areas), object nodes (barrels, buildings), and edges for connectivity. SPINE plans over this graph with actions like `goto`, `explore_region`, `inspect`, and `answer`.

### End-to-end field pipeline

```text
Human NL task  →  SPINE (UGV)
                      │
                      ├─ tasks UAV with label list ("road . barrel . bridge .")
                      ├─ plans goto / explore / inspect on shared graph
                      └─ graph_nav + Move Base executes motion

UAV (Symbiote)  →  Grounded SAM2  →  JSON graph  →  MOCHA  →  SPINE ingest

UGV perception  →  GDINO tracks  →  merge/correct graph  →  SPINE replan
```

### Key components (paper + repo)

| Name | What it stands for / means |
|------|---------------------------|
| **SPINE** | **S**emantic **P**lanning for missions with **I**ncomplete **N**atural-language specs in unstructured **E**nvironments — GPT-4o planner on the UGV (`Air-GroundColab/ground/SPINE/`) |
| **Symbiote** | Aerial perception stack: GSAM → region/object graph in UTM/world frame (`air/symbiote-ag/`) |
| **MOCHA** | Opportunistic multi-robot comm: store-and-forward graph/topics when link quality allows (`MOCHA/`) |
| **air_router** | UAV mission logic: balance **area coverage** vs **fly to UGV to sync** (`air/air_router/`) |
| **Graph navigation** | Low-level go-to on graph nodes; **map correction** removes bad edges when `goto` fails |

### What they evaluate in the field

Seven natural-language missions at real outdoor sites (Pennovation urban, rural ranges). Success is demonstrated case-by-case: finding objects, answering spatial questions, retasking mid-mission via operator. They optionally bootstrap from **satellite-derived prior graphs**; the system is also designed for **human-in-the-loop** clarification and retasking.

### What this baseline keeps vs omits

| Paper element | In this repo (Stages 1–4) |
|---------------|---------------------------|
| SPINE + semantic graph | Yes |
| UAV GSAM / Symbiote-style mapping | Yes (sim depth projection) |
| UGV GDINO graph refinement | Yes |
| Graph merge + replan loop | Yes |
| MOCHA opportunistic comm | **No** — always-on graph bus (Stage 5) |
| air_router coverage/sync | **No** — simple patrol (Stage 6) |
| Field hardware, GNSS, ROS nav | **No** — Isaac ZMQ API |
| Satellite prior graphs | **No** — explore from scratch |
| Operator mid-mission retask | **No** — closed-loop eval only |

---

## What this does

Given a natural-language goal (e.g. *"Go to the church"*), the Cladera stack:

1. Runs **SPINE** — a single UGV-centric LLM planner (GPT-4o) over a **semantic graph**
2. Has the **UAV** build an aerial semantic graph via **Grounded SAM 2** (GDINO fallback)
3. Has the **UGV** refine the graph with **Grounding DINO** detections from its camera
4. Shares graph updates over a lightweight **ZMQ graph bus** (always-on; MOCHA-style opportunistic sync is Stage 5+)
5. Drives both robots through the existing Isaac **`command_server`** on port `:5556`

Success is scored by [`eval_runner.py`](../eval_runner.py) using the same church ground truth as HCRA, with **two metrics** for the Cladera stack:

| Metric | Definition |
|--------|------------|
| **Primary** | SPINE emits `answer` and UGV is within 5 m of church GT |
| **Secondary** | Both UAV (10 m) and UGV (5 m) are within radius simultaneously |

---

## Methodology (Cladera paper → this port)

Cladera’s field system (`Air-GroundColab/` submodule) is built around:

| Paper component | Field implementation | This baseline |
|-----------------|---------------------|---------------|
| **SPINE** | UGV LLM planner over semantic graph | Vendored from `Air-GroundColab/ground/SPINE/src` |
| **Symbiote** | Aerial Grounded SAM2 → region/object graph | `uav_mapper.py` + `grounded_sam_runner.py` |
| **UGV perception** | GDINO + tracks on Jackal | `ugv_perception.py` + HCRA `FrameProcessor` |
| **MOCHA** | Opportunistic Rajant radio sync | `graph_bus.py` (always-on ZMQ precursor) |
| **air_router** | QGC coverage + fly-to-UGV sync | Simple patrol waypoints in `uav_mapper.py` |
| **Graph navigation** | ROS `graph_nav_node` / Move Base | `graph_nav.py` → `go_to_position` in sim |
| **Localization** | GNSS + GTSAM + LiDAR SLAM | Perfect sim poses via `get_pose` |

**Implemented (Stages 1–4):** Isaac bridge, semantic graph contract, SPINE execution loop, UAV GSAM mapping, UGV GDINO merge, graph bus, eval integration.

See **[Implementation roadmap](#implementation-roadmap)** below for what Stages 5–7 will add.

---

## How this differs from HCRA (your system)

| | **HCRA** (`mission/`) | **Cladera baseline** (`cladera/`) |
|--|----------------------|-----------------------------------|
| Planners | Two distributed LLM tool agents (hawk + tracker) | **One SPINE** planner on UGV |
| World model | Per-agent **SOG** grids | Shared **semantic graph** JSON |
| Communication | Natural-language peer ZMQ broadcasts | **Graph JSON** on graph bus |
| UAV role | Peer agent with its own LLM loop | **Mapper + patrol** (scripted motion) |
| UGV perception | SOG + optional VLM verifier | GDINO → graph nodes |
| VLM | `VlmVerifier` second-opinion thread | Not used in baseline |
| Eval default | Simultaneous arrival | Primary = UGV + SPINE `answer`; secondary = simultaneous |

Use HCRA as the **proposed system** and `--stack cladera` as the **architectural baseline** on identical sim scenes and GT metrics.

---

## How this differs from the original Cladera repo

We **do not** run `Air-GroundColab` as ROS inside Isaac. The submodule is used as a **reference and library source** (SPINE Python, GSAM runner). Skipped entirely:

- Jackal Docker, Move Base, Faster-LIO
- PX4 / QGroundControl, GTSAM aerial localization
- Rajant radios, full MOCHA distributed DB
- km-scale outdoor field deployments

Sim-specific simplifications (document these in papers):

- World-frame `(x, y)` graphs — no UTM/GNSS transforms
- Direct `go_to_position` instead of costmap navigation
- Graph bus is always-on, not opportunistic
- Church scenario is sparse vs their road-centric field missions

---

## Architecture

```
eval_runner.py --stack cladera
├── sim.py                          Isaac Sim + ZMQ :5556 (unchanged)
└── cladera_main.py
    ├── spine_runner.py             SPINE loop + graph merge + UGV nav
    ├── uav_mapper.py               Grounded SAM2 aerial graph builder
    └── ugv_perception.py           GDINO ground graph updates

Graph bus (ZMQ):
  5570  overhead_graph   UAV → SPINE
  5571  uav_labels       SPINE → UAV
  5572  ground_graph     UGV perception → SPINE
  5573  done_signal      SPINE → UAV (patrol hook)
  5560  done             SPINE → cladera_main (mission complete)
```

All Cladera processes run in the **project Python venv** (torch, transformers, openai). Only `sim.py` runs inside Isaac kit Python.

---

## Implementation roadmap

### Stages 1–4 (implemented)

| Stage | Focus | Key modules | Status |
|-------|--------|-------------|--------|
| **1** | Isaac bridge + graph contract | `isaac_bridge.py`, `semantic_graph.py`, `graphs/*.json` | Done |
| **2** | SPINE execution in sim | `spine_runner.py`, `graph_nav.py`, `cladera_main.py`, `eval_runner --stack cladera` | Done |
| **3** | UAV Grounded SAM2 mapper + label tasking | `grounded_sam_runner.py`, `mask_projector.py`, `graph_bus.py`, `uav_mapper.py` | Done |
| **4** | UGV GDINO merge + dual eval metrics | `ugv_perception.py`, aerial/ground merge in `spine_runner.py`, UAV patrol hook | Done |

**Stage 1** wires the sim ZMQ API and defines Cladera-compatible graph JSON (regions, objects, edges) in sim world coordinates — no UTM/GNSS.

**Stage 2** ports SPINE’s receding-horizon loop: LLM proposes `goto` / `explore_region` / `inspect` / `answer`; `graph_nav.py` walks the graph via `go_to_position`; failed edges are removed (map correction). `GraphSim` can reveal hidden nodes from `church_full.json` when exploration actions run.

**Stage 3** adds the aerial mapper: SPINE publishes **label lists** (`uav_labels`); UAV runs GSAM (or GDINO fallback), projects detections to world coords, publishes **`overhead_graph`** JSON. UAV follows a simple patrol rectangle (not full air_router).

**Stage 4** adds ground refinement: UGV GDINO publishes **`ground_graph`** deltas; merge logic gives UGV priority within 3 m. Eval reports **primary** (SPINE answer + UGV at church) and **secondary** (simultaneous UAV+UGV arrival).

---

### Stage 5 — MOCHA-lite (opportunistic communication)

**Paper motivation:** Cladera does not assume continuous high-bandwidth links. **MOCHA** stores prioritized topics (maps, paths) and exchanges them when UAV and UGV are **physically close** or when Rajant radio RSSI is good — the UAV acts as a **data mule** carrying the aerial graph to the ground robot.

**Current gap:** `graph_bus.py` delivers every graph update **immediately** to SPINE. That overstates comm quality and skips the “fly to sync” behavior.

**Planned work:**

| Item | Description |
|------|-------------|
| `mocha_lite.py` | Replace or wrap graph bus with **buffered** graph store + delivery policy |
| **Opportunistic mode** | Deliver `overhead_graph` only when `‖UAV − UGV‖ < R_sync` or UAV is in explicit SYNC state |
| **Always-on debug mode** | Keep today’s behavior for development |
| **Metrics** | Log bytes synced, drops, latency, time-to-first-graph — comparable columns in `summary.json` |
| **SPINE behavior** | Planner must operate on partial graphs until sync; replan when batch arrives |

**Reference code:** `Air-GroundColab/MOCHA/mocha_core/` (`database.py`, `zmq_comm_node.py`, `topic_configs.yaml`).

**Estimated effort:** ~3–7 days.

---

### Stage 6 — air_router-lite (UAV coverage + sync scheduling)

**Paper motivation:** The UAV must **explore** the environment to build the aerial graph, but also **return to the UGV** periodically so MOCHA can hand off map updates. **air_router** reads a QGroundControl-style mission, visits coverage waypoints, and inserts **sync legs** toward known UGV positions.

**Current gap:** `uav_mapper.py` uses a fixed rectangular patrol and a naive “fly toward church when detections are close” hook.

**Planned work:**

| Item | Description |
|------|-------------|
| `air_router_lite.py` | State machine: `EXPLORE` → `SYNC` → `RESUME` |
| **Mission file** | YAML waypoint list over sim map bounds (replaces hardcoded `_PATROL`) |
| **SYNC triggers** | Timer (`T_sync`), SPINE request, or MOCHA buffer full + UGV pose available |
| **Integration** | `uav_mapper` runs perception at each waypoint stop; router owns motion |
| **Coupling with Stage 5** | SYNC state = fly to UGV xy at altitude, hold until graph ACK or timeout |

**Reference code:** `Air-GroundColab/air/air_router/scripts/route_planner.py`.

**Estimated effort:** ~1 week.

---

### Stage 7 — Scene enrichment + multi-mission eval

**Paper motivation:** Cladera missions involve **roads, buildings, barrels, bridges** — region topology matters for SPINE’s `explore_region` and negative objects. Field eval uses **seven diverse language tasks**, not a single landmark.

**Current gap:** Flat plane + one procedural church; one default goal string; success tied to church GT only.

**Planned work:**

| Item | Description |
|------|-------------|
| **Isaac scene** | Painted road strips, extra semantic props (building, barrel, car), optional second landmark |
| **Mission suite** | 3–7 NL goals with registered GT names/positions in `command_server` |
| **`cladera_eval_runner` extensions** | Per-mission `summary.json`, graph snapshots at success/failure |
| **SPINE prompts** | Missions that require `inspect` / `answer` without pure `goto(structure_0)` |
| **Road regions** | Optional port of `road_graph()` from Symbiote for SAM “road” masks |

**Estimated effort:** ~2–4 weeks (environment art dominates).

---

### Stage 8+ (optional fidelity)

Not required for a fair architectural baseline, but possible extensions:

| Focus | Description |
|-------|-------------|
| **`extend_map` + occupancy** | Port SPINE frontier logic (`frontiers.py`) with 2D occupancy from depth/LiDAR |
| **Full Grounded SAM2 roads** | Region skeleton graph like field Symbiote / Segrapher |
| **LLaVA on UGV** | `inspect` / `map_region` enrichment (matches Jackal stack) |
| **Intermittent comm stress tests** | Drop graph messages, measure SPINE recovery |
| **Multi-UGV** | Cladera runs many UGVs without inter-UGV coordination; HCRA could contrast here |

---

### Roadmap summary

```text
Stage 1–4  [██████████]  SPINE + graph nav + GSAM + UGV merge + eval     ← you are here
Stage 5    [░░░░░░░░░░]  MOCHA-lite opportunistic graph delivery
Stage 6    [░░░░░░░░░░]  air_router EXPLORE / SYNC / RESUME
Stage 7    [░░░░░░░░░░]  Multi-mission scene + eval suite
Stage 8+   [░░░░░░░░░░]  extend_map, full road graph, optional VLM
```

---

## Setup

### 1. Submodule

Ensure the Cladera upstream repo is initialized:

```bash
git submodule update --init --recursive Air-GroundColab
```

### 2. Python environment

Use the same venv as HCRA (needs `numpy`, `networkx`, `pyzmq`, `torch`, `transformers`, `openai`):

```bash
pip install numpy networkx pyzmq torch transformers openai opencv-python
```

For **Grounded SAM 2** on the UAV (optional but recommended):

```bash
pip install sam2 supervision pycocotools
```

If SAM2 is missing or weights are not found, the UAV **falls back to GDINO-only** automatically.

### 3. API keys

SPINE calls **OpenAI GPT-4o** (hardcoded in upstream `spine.py`):

```bash
export OPENAI_API_KEY=sk-...
```

Or add to a repo-root `.env` file (loaded by `eval_runner.py`).

### 4. SAM2 weights (optional)

Download [SAM 2.1 Hiera Large](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) and place at:

```bash
mkdir -p ~/models
# sam2.1_hiera_large.pt → ~/models/
export HCRA_MODELS=~/models   # optional override
```

Config YAML config paths are resolved in [`config/grounding_sam.yaml`](config/grounding_sam.yaml).

### 5. Isaac Sim paths

`eval_runner.py` defaults to repo-relative `sim.py`. Override if needed:

```bash
export ISAACSIM_PYTHON=/path/to/isaacsim/.../python.sh
export ISAACSIM_CWD=/path/to/isaacsim/.../release
export HCRA_PYTHON=/path/to/.venv/bin/python
```

---

## How to run

### Full closed-loop eval (recommended)

```bash
python eval_runner.py --stack cladera --goal "Go to the church"
```

Artifacts land in a temp dir (`HCRA_EVAL_DIR`): `spine.jsonl`, `graph_bus.jsonl`, `uav/frames/`, `ugv/frames/`, `summary.json`, `report.md`.

Use `--keep` to retain the temp directory after a successful run.

### Launcher only (sim already running)

```bash
python cladera/cladera_main.py \
  --goal "Go to the church" \
  --output-dir ./cladera_output
```

### SPINE only (Stage 2 debug, no perception processes)

```bash
python cladera/cladera_main.py \
  --no-uav --no-ugv-perception \
  --goal "Go to the church" \
  --output-dir ./cladera_output
```

### Offline SPINE smoke test (no sim, needs `OPENAI_API_KEY`)

```bash
PYTHONPATH=Air-GroundColab/ground/SPINE/src \
  python cladera/test_spine_offline.py \
  --task "Go to the church" \
  --graph cladera/graphs/church_full.json \
  --init-node ground_1
```

### Compare stacks on the same scene

```bash
python eval_runner.py --stack hcra    --goal "Go to the church" --label hcra_run
python eval_runner.py --stack cladera --goal "Go to the church" --label cladera_run
```

---

## File reference

| File | Role |
|------|------|
| [`cladera_main.py`](cladera_main.py) | Process launcher: spawns spine + uav + ugv; listens for done on `:5560` |
| [`spine_runner.py`](spine_runner.py) | Main UGV brain: SPINE receding-horizon loop, graph merge, action execution |
| [`graph_nav.py`](graph_nav.py) | Graph path following → `go_to_position`; map correction on nav failure |
| [`isaac_bridge.py`](isaac_bridge.py) | Thread-safe ZMQ client for sim commands (`go_to`, snapshots, poses) |
| [`semantic_graph.py`](semantic_graph.py) | Graph JSON schema, detection→node conversion, aerial/ground merge |
| [`graph_bus.py`](graph_bus.py) | ZMQ pub/sub topics for graph JSON and label tasking |
| [`grounded_sam_runner.py`](grounded_sam_runner.py) | Wraps vendored `GroundedSam2Runner`; GDINO fallback |
| [`mask_projector.py`](mask_projector.py) | Projects GSAM/GDINO masks to world `(x, y)` via depth |
| [`uav_mapper.py`](uav_mapper.py) | UAV loop: GSAM → graph publish → patrol waypoints |
| [`ugv_perception.py`](ugv_perception.py) | UGV loop: GDINO → ground graph publish |
| [`test_spine_offline.py`](test_spine_offline.py) | Offline SPINE plan test without sim |
| [`config/grounding_sam.yaml`](config/grounding_sam.yaml) | SAM2 checkpoint paths, GDINO model id, default labels |
| [`graphs/empty.json`](graphs/empty.json) | Minimal graph: single `ground_1` region |
| [`graphs/church_init.json`](graphs/church_init.json) | UGV start graph — **no church node** (live perception required) |
| [`graphs/church_full.json`](graphs/church_full.json) | Oracle full graph for `GraphSim.explore()` fallback (includes `structure_0` at church) |

Upstream code (read-only, do not edit):

- `Air-GroundColab/ground/SPINE/src/spine/` — SPINE planner, `GraphHandler`, `GraphSim`
- `Air-GroundColab/air/symbiote-ag/symbiote_ag/segrapher/grounded_sam2.py` — GSAM inference

Modified repo file:

- [`../eval_runner.py`](../eval_runner.py) — `--stack cladera`, dual success metrics, spawns `cladera_main`

---

## Bootstrap graphs

SPINE expects **region + object** nodes connected by edges. For the church scenario:

- **`church_init.json`** — UGV starts at `ground_1` near `(0, 2)`. No target object; the planner must receive live detections from UAV/UGV.
- **`church_full.json`** — Hidden oracle used by `GraphSim` so `explore_region` can reveal `ground_2` → `ground_3` → `structure_0` at `(10, 10)` when live perception is slow or disabled.

`cladera_main.py` passes `--graph church_init.json` and `--full-graph church_full.json` by default.

---

## Logging and debugging

| Artifact | Contents |
|----------|----------|
| `spine.jsonl` | SPINE plans, actions, merge events |
| `graph_bus.jsonl` | Graph publish timestamps and byte counts |
| `uav/frames/frame_*.json` | Aerial detections per tick |
| `ugv/frames/frame_*.json` | Ground detections per tick |
| `summary.json` | `primary_success`, `secondary_success`, `graph_sync_events`, closest distances |
| `mission.log` / `sim.log` | Subprocess stdout from eval harness |

---

## Known limitations

- **Road-centric graphs:** The paper’s missions assume visible roads; the flat church sim may produce weak `road_*` regions until Stage 7 scene work.
- **Always-on graph bus:** Stage 5 will add MOCHA-faithful opportunistic sync; until then comm is idealized.
- **No air_router:** Stage 6 will replace the rectangular patrol with coverage/sync scheduling.
- **Single-scene eval:** Stage 7 will add a multi-mission suite; until then only church GT is registered.
- **GPT-4o cost/latency:** Every SPINE replan hits the OpenAI API.
- **Secondary metric:** UAV patrol hook helps simultaneous arrival; full air_router + MOCHA (Stages 5–6) should improve secondary success rates.

---

## Citation

If comparing against this baseline, cite the original Cladera work and note this is an **Isaac Sim architectural analogue** (Stages 1–4), not a reproduction of their field experiments:

> Cladera, F., Ravichandran, Z., Hughes, J., et al. *Air-Ground Collaboration for Language-Specified Missions in Unknown Environments.* IEEE Transactions on Field Robotics, 2025.

Related SPINE reference: Ravichandran, Z., et al. *Online Semantic Planning for Missions with Incomplete Natural Language Specifications in Unstructured Environments.* ([arXiv:2410.03035](https://arxiv.org/abs/2410.03035))

Project page: https://tfr-air-ground.fcladera.com/
