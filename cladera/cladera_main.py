#!/usr/bin/env python3
"""Launcher for Cladera baseline processes."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

_CLADERA = Path(__file__).resolve().parent
_REPO = _CLADERA.parent


def _stream(proc: subprocess.Popen, label: str) -> None:
    def _reader(stream, lbl):
        for line in iter(stream.readline, b""):
            sys.stdout.write(f"[{lbl}] {line.decode(errors='replace')}")
            sys.stdout.flush()

    threading.Thread(target=_reader, args=(proc.stdout, label), daemon=True).start()
    threading.Thread(target=_reader, args=(proc.stderr, label), daemon=True).start()


def _done_monitor(pull_sock, stop_event: threading.Event, procs: dict) -> None:
    import zmq

    poller = zmq.Poller()
    poller.register(pull_sock, zmq.POLLIN)
    while not stop_event.is_set():
        events = dict(poller.poll(timeout=500))
        if pull_sock in events:
            try:
                msg = pull_sock.recv_json(flags=zmq.NOBLOCK)
                print(f"\n[CladeraMain] DONE from {msg.get('agent', '?')}")
                stop_event.set()
                for proc in procs.values():
                    if proc.poll() is None:
                        proc.terminate()
            except Exception:
                pass


def main() -> int:
    p = argparse.ArgumentParser(description="Cladera baseline launcher")
    p.add_argument("--goal", required=True)
    p.add_argument("--sim-host", default="localhost")
    p.add_argument("--sim-port", type=int, default=5556)
    p.add_argument("--output-dir", default="./cladera_output")
    p.add_argument("--time-budget", type=float, default=900.0)
    p.add_argument("--graph", default=str(_CLADERA / "graphs" / "church_init.json"))
    p.add_argument("--full-graph", default=str(_CLADERA / "graphs" / "church_full.json"))
    p.add_argument("--init-node", default="ground_1")
    p.add_argument("--no-uav", action="store_true", help="Stage 2 only: spine runner")
    p.add_argument("--no-ugv-perception", action="store_true")
    p.add_argument("--done-port", type=int, default=5560)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    import zmq

    ctx = zmq.Context()
    done_pull = ctx.socket(zmq.PULL)
    done_pull.bind(f"tcp://*:{args.done_port}")
    time.sleep(0.3)

    py = sys.executable
    common = [
        "--goal", args.goal,
        "--sim-host", args.sim_host,
        "--sim-port", str(args.sim_port),
        "--output-dir", args.output_dir,
    ]
    procs: dict[str, subprocess.Popen] = {}

    spine_cmd = [
        py, str(_CLADERA / "spine_runner.py"),
        *common,
        "--graph", args.graph,
        "--full-graph", args.full_graph,
        "--init-node", args.init_node,
        "--time-budget", str(args.time_budget),
        "--done-port", str(args.done_port),
    ]
    print(f"[CladeraMain] spine: {' '.join(spine_cmd)}")
    procs["spine"] = subprocess.Popen(
        spine_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, "PYTHONUNBUFFERED": "1"}, cwd=str(_REPO),
    )
    _stream(procs["spine"], "SPINE")

    if not args.no_uav:
        uav_cmd = [
            py, str(_CLADERA / "uav_mapper.py"),
            *common,
            "--time-budget", str(args.time_budget),
            "--goal", args.goal,
        ]
        print(f"[CladeraMain] uav: {' '.join(uav_cmd)}")
        procs["uav"] = subprocess.Popen(
            uav_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env={**os.environ, "PYTHONUNBUFFERED": "1"}, cwd=str(_REPO),
        )
        _stream(procs["uav"], "UAV")

    if not args.no_ugv_perception:
        ugv_cmd = [
            py, str(_CLADERA / "ugv_perception.py"),
            *common,
            "--goal", args.goal,
        ]
        print(f"[CladeraMain] ugv-perception: {' '.join(ugv_cmd)}")
        procs["ugv"] = subprocess.Popen(
            ugv_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env={**os.environ, "PYTHONUNBUFFERED": "1"}, cwd=str(_REPO),
        )
        _stream(procs["ugv"], "UGV-PER")

    stop_event = threading.Event()
    threading.Thread(
        target=_done_monitor, args=(done_pull, stop_event, procs), daemon=True
    ).start()

    deadline = time.time() + args.time_budget
    rc = 1
    try:
        while time.time() < deadline and not stop_event.is_set():
            if procs["spine"].poll() is not None:
                rc = procs["spine"].returncode or 0
                stop_event.set()
                break
            time.sleep(0.5)
        else:
            if stop_event.is_set() and procs["spine"].poll() is None:
                rc = 0
            else:
                rc = 1
    except KeyboardInterrupt:
        stop_event.set()
    finally:
        for name, proc in procs.items():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        done_pull.close()
        ctx.term()

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
