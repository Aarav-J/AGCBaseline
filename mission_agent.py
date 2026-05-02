"""
Generic HCRA agent entry point — registry-aware.

Usage (spawned by mission_main.py):
    python mission_agent.py \\
        --agent-id hawk \\
        --goal "Find the person near the building" \\
        --registry /tmp/hcra_registry_1234.json \\
        --plan    /tmp/hcra_plan_1234.json

Usage (standalone, no registry):
    python mission_agent.py \\
        --agent-id hawk \\
        --goal "Find the person near the building" \\
        [--sim-host localhost] [--sim-port 5556]

Without --registry:
  - PeerComm falls back to minimal single-agent mode (no peer subscriptions).
  - Use mission_hawk.py / mission_tracker.py for the two-agent env-var workflow.

With --registry:
  - Loads AgentSpec (sim_id, output_dir, pub_port) from the registry file.
  - Creates PeerComm with full PUB/SUB topology to all peers.
  - Registers done signal with mission_main's PULL socket.
"""

import argparse
import asyncio
import os
import sys

_HCRA_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HCRA_DIR)

from mission.planner import load_plan, plan_notes_for_agent
from mission.agent_loop import run_agent


def main():
    parser = argparse.ArgumentParser(description="Generic HCRA agent process")
    parser.add_argument("--agent-id",     required=True,
                        help="Logical agent name (must match registry entry if --registry given)")
    parser.add_argument("--goal",         required=True)
    parser.add_argument("--registry",     default=None,
                        help="Path to AgentRegistry JSON (created by mission_main.py)")
    parser.add_argument("--plan",         default=None,
                        help="Path to plan JSON (created by mission_main.py)")
    parser.add_argument("--model",        default="gpt-4o")
    parser.add_argument("--sim-host",     default=os.environ.get("SIM_HOST", "localhost"))
    parser.add_argument("--sim-port",     type=int,
                        default=int(os.environ.get("SIM_PORT", "5556")))
    parser.add_argument("--threshold",    type=float, default=0.2,
                        help="Object detection confidence threshold")
    parser.add_argument("--poll",         type=float, default=1.0,
                        help="Perception loop interval (seconds)")
    parser.add_argument("--sog-interval", type=float, default=30.0,
                        help="SOG debug-save interval (seconds, 0 = off)")
    parser.add_argument("--output-dir",   default=None,
                        help="Override output directory (defaults to registry spec or ./mission_output/<agent-id>)")
    parser.add_argument("--max-turns",    type=int, default=80)
    parser.add_argument("--comm-gate",    default=None,
                        help="Path to trained comm gate weights (.npz). "
                             "If omitted, agents broadcast freely.")
    parser.add_argument("--collect-data", action="store_true",
                        help="Log broadcast decisions for comm-gate training. "
                             "Writes rollout JSON to <output-dir>/rollouts/.")
    parser.add_argument("--rollout-id",     default=None,
                        help="Optional rollout identifier for data collection filenames.")
    parser.add_argument("--online-learning", action="store_true",
                        help="Enable online RL: gate adapts weights during the mission "
                             "using delayed reward signals from partner trajectory.")
    parser.add_argument("--save-gate",      default=None,
                        help="Path to save updated gate weights at mission end "
                             "(for continual learning across missions).")
    args = parser.parse_args()

    agent_id  = args.agent_id
    sim_id    = agent_id        # fallback: same as agent_id
    partner_ids: list[str] = []
    done_host = "localhost"
    done_port = 0
    peer_comm = None
    output_dir = args.output_dir or f"./mission_output/{agent_id}"

    # ── Registry-based setup ──────────────────────────────────────────────────
    if args.registry and os.path.exists(args.registry):
        from mission.registry import AgentRegistry
        from mission.peer_comm import PeerComm

        registry = AgentRegistry.load(args.registry)
        spec = registry.get(agent_id)
        if spec is None:
            known = [a.id for a in registry.agents]
            print(f"[{agent_id.upper()}] ERROR: '{agent_id}' not in registry. Known: {known}")
            sys.exit(1)

        sim_id      = spec.sim_id
        output_dir  = args.output_dir or spec.output_dir
        partner_ids = [p.id for p in registry.peers_of(agent_id)]
        done_host   = spec.host          # done signal goes back to the coordinator
        done_port   = registry.done_port

        peer_comm = PeerComm.from_registry(registry, agent_id)
        peer_comm.start()

        print(f"[{agent_id.upper()}] Registry loaded — sim_id={sim_id}  "
              f"peers={partner_ids}  done_port={done_port}")
    else:
        print(f"[{agent_id.upper()}] No registry — peer comms disabled.")

    # ── Plan loading ──────────────────────────────────────────────────────────
    plan_notes    = ""
    assigned_zone = "full area"

    if args.plan and os.path.exists(args.plan):
        try:
            plan = load_plan(args.plan)
            plan_notes    = plan_notes_for_agent(plan, agent_id)
            assigned_zone = plan.get(agent_id, {}).get("zone", assigned_zone)
            print(f"[{agent_id.upper()}] Plan loaded — zone: {assigned_zone}")
        except Exception as e:
            print(f"[{agent_id.upper()}] Plan load failed: {e}. Proceeding without plan.")

    # ── Comm gate loading ─────────────────────────────────────────────────────
    comm_gate      = None
    data_collector = None

    try:
        from learning.comm_gate import MLPCommGate, AlwaysBroadcastGate, OnlineCommGate
        from learning.data_collector import DataCollector

        gate_path = args.comm_gate
        gate_exists = gate_path and os.path.exists(
            gate_path if gate_path.endswith(".npz") else gate_path + ".npz"
        )

        if args.online_learning:
            # Online gate: load pretrained weights if available, else start fresh
            if gate_exists:
                # Promote static MLPCommGate weights into OnlineCommGate
                static = MLPCommGate.load(gate_path)
                online = OnlineCommGate(
                    state_dim=static.w1.shape[0], hidden=static.w1.shape[1]
                )
                online.w1, online.b1 = static.w1, static.b1
                online.w2, online.b2 = static.w2, static.b2
                online.w3, online.b3 = static.w3, static.b3
                comm_gate = online
                print(f"[{agent_id.upper()}] OnlineCommGate loaded from {gate_path}")
            else:
                comm_gate = OnlineCommGate()
                print(f"[{agent_id.upper()}] OnlineCommGate initialised (random weights — "
                      f"no pretrained gate found).")
        elif gate_exists:
            comm_gate = MLPCommGate.load(gate_path)
            print(f"[{agent_id.upper()}] Comm gate loaded from {gate_path}")
        elif args.collect_data:
            # During data collection use AlwaysBroadcast so all decisions are logged
            comm_gate = AlwaysBroadcastGate()
            print(f"[{agent_id.upper()}] Data collection mode — AlwaysBroadcastGate active.")

        if args.collect_data:
            import time as _time
            rollout_id = args.rollout_id or f"{agent_id}_{int(_time.time())}"
            rollout_dir = os.path.join(output_dir, "rollouts")
            rollout_path = os.path.join(rollout_dir, f"{rollout_id}.json")
            data_collector = DataCollector(
                rollout_id   = rollout_id,
                agent_id     = agent_id,
                output_path  = rollout_path,
            )
            print(f"[{agent_id.upper()}] DataCollector → {rollout_path}")
    except ImportError as e:
        print(f"[{agent_id.upper()}] learning/ not available ({e}). Gate disabled.")

    # ── Run ───────────────────────────────────────────────────────────────────
    asyncio.run(run_agent(
        agent_id       = agent_id,
        sim_id         = sim_id,
        goal           = args.goal,
        model          = args.model,
        plan_notes     = plan_notes,
        assigned_zone  = assigned_zone,
        partner_ids    = partner_ids,
        sim_host       = args.sim_host,
        sim_port       = args.sim_port,
        output_dir     = output_dir,
        sog_interval   = args.sog_interval,
        poll_interval  = args.poll,
        threshold      = args.threshold,
        max_turns      = args.max_turns,
        done_host      = done_host,
        done_port      = done_port,
        peer_comm      = peer_comm,
        comm_gate      = comm_gate,
        data_collector = data_collector,
    ))

    # ── Post-mission: save updated gate weights ───────────────────────────────
    save_path = args.save_gate or (args.comm_gate if args.online_learning else None)
    if save_path and comm_gate is not None and hasattr(comm_gate, "stats"):
        try:
            comm_gate.save(save_path)
            stats = comm_gate.stats()
            print(f"[{agent_id.upper()}] Online gate saved → {save_path}.npz  "
                  f"({stats['n_updates']} update(s), ε={stats['epsilon']:.3f})")
        except Exception as e:
            print(f"[{agent_id.upper()}] Gate save failed: {e}")


if __name__ == "__main__":
    main()
