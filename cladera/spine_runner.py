#!/usr/bin/env python3
"""SPINE planner loop for Cladera baseline (UGV-centric, no ROS)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "Air-GroundColab" / "ground" / "SPINE" / "src"))

from cladera.graph_bus import GraphBusPublisher, GraphBusSubscriber, graph_bus_log_path
from cladera.graph_nav import GraphNavigator
from cladera.isaac_bridge import IsaacBridge
from cladera.semantic_graph import (
    goal_to_label_string,
    merge_aerial_into_handler,
    merge_ground_into_handler,
)

from spine.mapping.graph_sim import GraphSim
from spine.mapping.graph_util import GraphHandler
from spine.spine import SPINE
from spine.spine_util import UpdatePromptFormer


def send_done_signal(done_port: int = 5560) -> None:
    try:
        import zmq

        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.PUSH)
        sock.connect(f"tcp://127.0.0.1:{done_port}")
        sock.send_json({"type": "done", "agent": "spine", "ts": time.time()})
        time.sleep(0.1)
        sock.close()
    except Exception as e:
        print(f"[SPINE] done signal failed: {e}")


def _log_spine(output_dir: str, record: dict) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "spine.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")


def _parse_explore_arg(arg: str) -> tuple[str, float]:
    arg = arg.strip().strip("[]")
    parts = [p.strip().strip("'\"") for p in arg.split(",")]
    if len(parts) >= 2:
        try:
            return parts[0], float(parts[1])
        except ValueError:
            pass
    return parts[0], 5.0


class SpineRunner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.bridge = IsaacBridge(args.sim_host, args.sim_port)
        self.graph = GraphHandler(graph_path=args.graph_path, init_node=args.init_node)
        self.prompt_former = UpdatePromptFormer()
        self.nav = GraphNavigator(self.bridge, self.graph, self.prompt_former)
        self.planner = SPINE(graph=self.graph)
        self.perception: Optional[GraphSim] = None
        if args.full_graph:
            self.perception = GraphSim(
                full_graph=args.full_graph,
                init_graph=args.graph_path,
                init_node=args.init_node,
            )
            self.graph = self.perception.working_graph
            self.planner = SPINE(graph=self.graph)

        out = args.output_dir
        self._label_pub = GraphBusPublisher("uav_labels", graph_bus_log_path(out))
        self._aerial_sub = GraphBusSubscriber("overhead_graph")
        self._ground_sub = GraphBusSubscriber("ground_graph")
        self._done_pub = GraphBusPublisher("done_signal", graph_bus_log_path(out))
        self._done = False
        self._spine_answer = False

    def poll_graph_updates(self) -> None:
        aerial = self._aerial_sub.recv(timeout_ms=50)
        if aerial:
            merge_aerial_into_handler(aerial, self.graph, self.prompt_former)
            _log_spine(self.args.output_dir, {"kind": "aerial_merge", "ts": time.time()})

        ground = self._ground_sub.recv(timeout_ms=50)
        if ground:
            merge_ground_into_handler(ground, self.graph, self.prompt_former)
            _log_spine(self.args.output_dir, {"kind": "ground_merge", "ts": time.time()})

    def execute_plan_sequence(self, plan: list) -> tuple[bool, bool]:
        should_end = False
        should_break = False

        for action, arg in plan:
            arg = str(arg).strip().strip("'\"")
            _log_spine(
                self.args.output_dir,
                {"kind": "action", "action": action, "arg": arg, "ts": time.time()},
            )
            self.poll_graph_updates()

            if action == "goto":
                ok = self.nav.navigate_to(arg)
                if not ok:
                    should_break = True
                    break

            elif action == "map_region":
                ok = self.nav.navigate_to(arg)
                if not ok:
                    should_break = True
                    break
                if self.perception:
                    new_nodes, new_edges = self.perception.explore(arg)
                    for nid, attrs in new_nodes.items():
                        self.graph.update_with_node(node=nid, edges=[], attrs=attrs)
                        self.prompt_former.update(new_nodes=[{"name": nid, **attrs}])
                    for edge, attrs in new_edges.items():
                        self.graph.update_with_edge(edge, attrs)
                        self.prompt_former.update(new_connections=[list(edge)])
                should_break = True

            elif action == "explore_region":
                region, _radius = _parse_explore_arg(arg)
                ok = self.nav.navigate_to(region)
                if not ok:
                    should_break = True
                    break
                if self.perception:
                    new_nodes, new_edges = self.perception.explore(region)
                    for nid, attrs in new_nodes.items():
                        self.graph.update_with_node(node=nid, edges=[], attrs=attrs)
                        self.prompt_former.update(new_nodes=[{"name": nid, **attrs}])
                    for edge, attrs in new_edges.items():
                        self.graph.update_with_edge(edge, attrs)
                        self.prompt_former.update(new_connections=[list(edge)])
                should_break = True

            elif action == "inspect":
                ok = self.nav.navigate_to_object(arg)
                if not ok:
                    should_break = True
                    break
                xy = self.nav._node_xy(arg)
                if xy:
                    self.nav.heading_toward(xy[0], xy[1])
                try:
                    self.bridge.get_snapshot("ugv")
                except Exception:
                    pass
                should_break = True

            elif action == "answer":
                should_end = True
                self._spine_answer = True
                self._done = True
                break

            elif action == "clarify":
                print(f"[SPINE] clarify({arg})")
                should_break = True

            elif action == "extend_map":
                print(f"[SPINE] extend_map stub ({arg})")
                should_break = True

            elif action == "replan":
                should_break = True

            else:
                print(f"[SPINE] unknown action {action}({arg})")
                should_break = True

        return should_end, should_break

    def publish_uav_labels(self) -> None:
        labels = goal_to_label_string(self.args.goal)
        self._label_pub.publish({"labels": labels, "goal": self.args.goal})

    def run(self) -> int:
        deadline = time.time() + self.args.time_budget
        self.publish_uav_labels()

        resp, success, logs = self.planner.request(f"task: {self.args.goal}")
        _log_spine(
            self.args.output_dir,
            {"kind": "plan", "success": success, "plan": resp.get("plan"), "logs": logs},
        )
        if not success:
            print(f"[SPINE] initial plan failed: {logs}")
            return 1

        while time.time() < deadline and not self._done:
            self.poll_graph_updates()
            plan = resp.get("plan") or []
            should_end, should_break = self.execute_plan_sequence(plan)

            if should_end:
                self._done_pub.publish({"agent": "spine", "ts": time.time()})
                send_done_signal(self.args.done_port)
                _log_spine(self.args.output_dir, {"kind": "answer", "ts": time.time()})
                return 0

            update = self.prompt_former.form_updates()
            if update:
                self.planner.update(update)
            elif should_break:
                self.planner.update(
                    f"Completed actions. Current location: {self.graph.current_location}."
                )

            self.publish_uav_labels()
            resp, success, logs = self.planner.resume_request()
            _log_spine(
                self.args.output_dir,
                {
                    "kind": "replan",
                    "success": success,
                    "plan": resp.get("plan"),
                    "location": self.graph.current_location,
                },
            )
            if not success:
                print(f"[SPINE] replan failed: {logs}")
                break

        return 0 if self._spine_answer else 1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--goal", required=True)
    p.add_argument("--graph", dest="graph_path", required=True)
    p.add_argument("--full-graph", default=None)
    p.add_argument("--init-node", default="ground_1")
    p.add_argument("--sim-host", default="localhost")
    p.add_argument("--sim-port", type=int, default=5556)
    p.add_argument("--time-budget", type=float, default=900.0)
    p.add_argument("--output-dir", default="./cladera_output")
    p.add_argument("--done-port", type=int, default=5560)
    args = p.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("[SPINE] WARNING: OPENAI_API_KEY not set (SPINE uses GPT-4o).")

    runner = SpineRunner(args)
    try:
        return runner.run()
    finally:
        runner.bridge.close()
        runner._label_pub.close()
        runner._aerial_sub.close()
        runner._ground_sub.close()
        runner._done_pub.close()


if __name__ == "__main__":
    raise SystemExit(main())
