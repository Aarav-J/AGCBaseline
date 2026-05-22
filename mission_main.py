"""
HCRA Mission Launcher — registry-based, N-agent.

Workflow:
  1. Create (or load) an AgentRegistry and write it to /tmp.
  2. Bind commander PUB (port 5559) and done PULL (port 5560).
  3. Spawn one mission_agent.py process per registry entry.
  4. Forward stdin lines to all agents via commander PUB.
  5. Terminate all agents when any one sends a done signal.

Usage (sim, default two agents):
    python mission_main.py --goal "Find the person near the building"

With custom hosts (real hardware, two machines):
    python mission_main.py --goal "..." \\
        --hawk-host 192.168.1.40 \\
        --tracker-host 192.168.1.50

With existing registry (add agents, custom fleet):
    python mission_main.py --goal "..." --registry /tmp/hcra_registry_1234.json

For real hardware: run this script on the coordination machine.
Agents connect to the sim's ZMQ server from their own machines.
"""

import argparse
import os
import subprocess
import sys
import threading
import time

_HCRA_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HCRA_DIR)


# ── Process streaming ──────────────────────────────────────────────────────────

def _stream_process(proc: subprocess.Popen, label: str) -> None:
    def _reader(stream, lbl):
        for line in iter(stream.readline, b""):
            sys.stdout.write(f"[{lbl}] {line.decode(errors='replace')}")
            sys.stdout.flush()

    threading.Thread(target=_reader, args=(proc.stdout, label), daemon=True).start()
    threading.Thread(target=_reader, args=(proc.stderr, label), daemon=True).start()


# ── Commander broadcaster ──────────────────────────────────────────────────────

def _commander_thread(pub_sock, stop_event: threading.Event) -> None:
    """Forward stdin lines as commander messages to all agents via ZMQ PUB."""
    print("[Main] Commander ready — type messages to broadcast to all agents.")
    try:
        for line in sys.stdin:
            if stop_event.is_set():
                break
            text = line.strip()
            if text:
                pub_sock.send_json({"msg": text, "ts": time.time()})
                print(f"[Main/CMD] → {text}")
    except EOFError:
        pass   # stdin closed (non-interactive / piped)


# ── Done monitor ───────────────────────────────────────────────────────────────

def _done_monitor(done_pull_sock, stop_event: threading.Event, procs: dict) -> None:
    """Listen for PUSH done signals from agents; terminate all on first."""
    import zmq
    poller = zmq.Poller()
    poller.register(done_pull_sock, zmq.POLLIN)

    while not stop_event.is_set():
        events = dict(poller.poll(timeout=500))
        if done_pull_sock in events:
            try:
                msg    = done_pull_sock.recv_json(flags=zmq.NOBLOCK)
                agent  = msg.get("agent", "unknown")
                print(f"\n[Main] DONE signal from {agent.upper()}. "
                      f"Terminating all agents…")
                stop_event.set()
                for pid, proc in procs.items():
                    if proc.poll() is None:
                        proc.terminate()
            except Exception as e:
                if not stop_event.is_set():
                    print(f"[Main] Done monitor error: {e}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="HCRA Mission Launcher")
    parser.add_argument("--goal",         required=True)
    parser.add_argument("--model",        default="gpt-4o")
    parser.add_argument("--sim-host",     default=os.environ.get("SIM_HOST", "localhost"))
    parser.add_argument("--sim-port",     type=int,
                        default=int(os.environ.get("SIM_PORT", "5556")))
    parser.add_argument("--threshold",    type=float, default=0.2)
    parser.add_argument("--poll",         type=float, default=1.0)
    parser.add_argument("--sog-interval", type=float, default=30.0)
    parser.add_argument("--output-dir",   default="./mission_output")
    parser.add_argument("--max-turns",    type=int,   default=80)
    parser.add_argument("--registry",     default=None,
                        help="Load existing registry JSON instead of creating default two-agent one")
    parser.add_argument("--hawk-host",    default="localhost",
                        help="Hawk machine hostname/IP (for real hardware)")
    parser.add_argument("--tracker-host", default="localhost",
                        help="Tracker machine hostname/IP (for real hardware)")
    args = parser.parse_args()

    # ── Registry ──────────────────────────────────────────────────────────────
    from mission.registry import AgentRegistry

    if args.registry and os.path.exists(args.registry):
        registry = AgentRegistry.load(args.registry)
        registry_path = args.registry
        print(f"[Main] Loaded registry:\n{registry.summary()}")
    else:
        registry = AgentRegistry.default_two_agent(
            output_dir=args.output_dir,
            hawk_host=args.hawk_host,
            tracker_host=args.tracker_host,
        )
        ts = int(time.time())
        registry_path = f"/tmp/hcra_registry_{ts}.json"
        registry.save(registry_path)
        print(f"[Main] Registry created:\n{registry.summary()}")
        print(f"[Main] Registry saved → {registry_path}")

    # ── ZMQ control sockets ───────────────────────────────────────────────────
    import zmq as _zmq
    zmq_ctx  = _zmq.Context()

    cmd_pub  = zmq_ctx.socket(_zmq.PUB)
    cmd_pub.bind(f"tcp://*:{registry.commander_port}")
    print(f"[Main] Commander PUB bound on :{registry.commander_port}")

    done_pull = zmq_ctx.socket(_zmq.PULL)
    done_pull.bind(f"tcp://*:{registry.done_port}")
    print(f"[Main] Done PULL bound on      :{registry.done_port}")

    time.sleep(0.5)   # let sockets settle before agents connect

    # ── Spawn agent processes ─────────────────────────────────────────────────
    mission_agent_py = os.path.join(_HCRA_DIR, "mission_agent.py")
    procs: dict[str, subprocess.Popen] = {}

    for a in registry.agents:
        agent_cmd = [
            sys.executable, mission_agent_py,
            f"--agent-id={a.id}",
            f"--goal={args.goal}",
            f"--registry={registry_path}",
            f"--model={args.model}",
            f"--sim-host={args.sim_host}",
            f"--sim-port={args.sim_port}",
            f"--threshold={args.threshold}",
            f"--poll={args.poll}",
            f"--sog-interval={args.sog_interval}",
            f"--max-turns={args.max_turns}",
        ]

        print(f"[Main] Spawning {a.id.upper()}…")
        proc = subprocess.Popen(
            agent_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        _stream_process(proc, a.id.upper())
        procs[a.id] = proc

    n = len(procs)
    print(f"\n[Main] {n} agent(s) running. Type messages to broadcast. Ctrl+C to stop.\n")

    # ── Background threads ────────────────────────────────────────────────────
    stop_event = threading.Event()

    threading.Thread(
        target=_commander_thread,
        args=(cmd_pub, stop_event),
        daemon=True,
        name="commander",
    ).start()

    threading.Thread(
        target=_done_monitor,
        args=(done_pull, stop_event, procs),
        daemon=True,
        name="done-monitor",
    ).start()

    # ── Live viewer (blocks in main thread until done/closed) ─────────────────
    uav_dir = next(
        (a.output_dir for a in registry.agents if a.sim_id == "uav"),
        os.path.join(args.output_dir, "uav"),
    )
    ugv_dir = next(
        (a.output_dir for a in registry.agents if a.sim_id == "ugv"),
        os.path.join(args.output_dir, "ugv"),
    )

    # Eval / headless mode: skip the matplotlib dashboard entirely.
    in_eval = bool(os.environ.get("HCRA_EVAL_DIR"))
    try:
        if in_eval:
            raise RuntimeError("eval mode — skipping live viewer")
        from mission_viewer import run_viewer_loop
        run_viewer_loop(
            uav_dir=uav_dir,
            ugv_dir=ugv_dir,
            stop_event=stop_event,
            procs=procs,
        )
    except KeyboardInterrupt:
        print("\n[Main] Interrupted.")
    except Exception as e:
        print(f"[Main] Viewer unavailable ({e}). Waiting for agents…")
        try:
            while not stop_event.is_set():
                if all(p.poll() is not None for p in procs.values()):
                    print("\n[Main] All agent processes exited.")
                    break
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\n[Main] Interrupted.")
    finally:
        stop_event.set()
        for agent_id, proc in procs.items():
            if proc.poll() is None:
                proc.terminate()
        for agent_id, proc in procs.items():
            proc.wait()
            print(f"[Main] {agent_id.upper()} exited (code {proc.returncode}).")

        cmd_pub.close()
        done_pull.close()
        zmq_ctx.term()


if __name__ == "__main__":
    main()
