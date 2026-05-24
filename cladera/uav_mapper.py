#!/usr/bin/env python3
"""UAV aerial semantic mapper (Grounded SAM2 + graph publish)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from cladera.graph_bus import GraphBusPublisher, GraphBusSubscriber, graph_bus_log_path
from cladera.grounded_sam_runner import PerceptionRunner
from cladera.isaac_bridge import IsaacBridge
from cladera.mask_projector import gsam_result_to_detections
from cladera.semantic_graph import detections_to_graph_payload, goal_to_label_string


# Simple patrol over the church scenario (world xy, meters).
_PATROL = [(0.0, 5.0), (30.0, 5.0), (30.0, 30.0), (0.0, 30.0), (10.0, 10.0)]
_CHURCH_XY = (10.0, 10.0)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--goal", default="Go to the church")
    p.add_argument("--sim-host", default="localhost")
    p.add_argument("--sim-port", type=int, default=5556)
    p.add_argument("--output-dir", default="./cladera_output")
    p.add_argument("--time-budget", type=float, default=900.0)
    p.add_argument("--interval", type=float, default=2.0)
    args = p.parse_args()

    os.makedirs(os.path.join(args.output_dir, "uav", "frames"), exist_ok=True)
    bridge = IsaacBridge(args.sim_host, args.sim_port)
    labels_default = goal_to_label_string(args.goal)
    runner = PerceptionRunner(default_text=labels_default)
    graph_pub = GraphBusPublisher("overhead_graph", graph_bus_log_path(args.output_dir))
    label_sub = GraphBusSubscriber("uav_labels")
    done_sub = GraphBusSubscriber("done_signal")

    deadline = time.time() + args.time_budget
    wp_idx = 0
    ugv_done = False
    frame_n = 0

    try:
        while time.time() < deadline and not ugv_done:
            msg = label_sub.recv(timeout_ms=50)
            label_text = msg.get("labels", labels_default) if msg else labels_default

            snap = bridge.get_snapshot("uav")
            rgb = snap.get("rgb")
            if rgb is None:
                time.sleep(args.interval)
                continue

            ret = runner.run(rgb, text=label_text)
            dets = gsam_result_to_detections(
                ret,
                snap.get("depth"),
                snap["cam_pos"],
                snap["cam_quat"],
            )
            graph = detections_to_graph_payload(dets)
            graph_pub.publish(graph)

            frame_n += 1
            meta = {
                "frame": frame_n,
                "ts": time.time(),
                "labels": label_text,
                "detections": [{"x": d[0], "y": d[1], "label": d[2], "conf": d[3]} for d in dets],
            }
            with open(
                os.path.join(args.output_dir, "uav", "frames", f"frame_{frame_n:04d}.json"),
                "w",
            ) as f:
                json.dump(meta, f, indent=2)

            # Patrol + move toward church when detections near target
            target_wp = _PATROL[wp_idx % len(_PATROL)]
            if any(((d[0] - _CHURCH_XY[0]) ** 2 + (d[1] - _CHURCH_XY[1]) ** 2) ** 0.5 < 25 for d in dets):
                target_wp = _CHURCH_XY
            bridge.go_to("uav", target_wp[0], target_wp[1])
            wp_idx += 1

            if done_sub.recv(timeout_ms=10):
                ugv_done = True
                bridge.go_to("uav", _CHURCH_XY[0], _CHURCH_XY[1])
                bridge.wait_at_goal("uav", timeout_s=60.0, target_xy=_CHURCH_XY, tol_m=12.0)

            time.sleep(args.interval)
    finally:
        bridge.close()
        graph_pub.close()
        label_sub.close()
        done_sub.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
