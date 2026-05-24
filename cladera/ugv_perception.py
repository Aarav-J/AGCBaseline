#!/usr/bin/env python3
"""UGV ground perception → semantic graph updates."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from cladera.graph_bus import GraphBusPublisher, graph_bus_log_path
from cladera.isaac_bridge import IsaacBridge
from cladera.mask_projector import frame_processor_to_detections
from cladera.semantic_graph import detections_to_graph_payload, goal_to_label_string
from perception.frame_processor import FrameProcessor


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--goal", default="Go to the church")
    p.add_argument("--sim-host", default="localhost")
    p.add_argument("--sim-port", type=int, default=5556)
    p.add_argument("--output-dir", default="./cladera_output")
    p.add_argument("--poll-interval", type=float, default=1.0)
    p.add_argument("--time-budget", type=float, default=900.0)
    args = p.parse_args()

    os.makedirs(os.path.join(args.output_dir, "ugv", "frames"), exist_ok=True)
    bridge = IsaacBridge(args.sim_host, args.sim_port)
    labels = goal_to_label_string(args.goal)
    processor = FrameProcessor(labels=labels)
    pub = GraphBusPublisher("ground_graph", graph_bus_log_path(args.output_dir))

    deadline = time.time() + args.time_budget
    frame_n = 0

    try:
        while time.time() < deadline:
            snap = bridge.get_snapshot("ugv")
            rgb = snap.get("rgb")
            if rgb is None:
                time.sleep(args.poll_interval)
                continue

            dets = frame_processor_to_detections(
                processor,
                rgb,
                snap.get("depth"),
                snap["cam_pos"],
                snap["cam_quat"],
            )
            graph = detections_to_graph_payload(dets)
            pub.publish(graph)

            frame_n += 1
            with open(
                os.path.join(args.output_dir, "ugv", "frames", f"frame_{frame_n:04d}.json"),
                "w",
            ) as f:
                json.dump(
                    {
                        "frame": frame_n,
                        "detections": [
                            {"x": d[0], "y": d[1], "label": d[2], "conf": d[3]} for d in dets
                        ],
                    },
                    f,
                    indent=2,
                )
            time.sleep(args.poll_interval)
    finally:
        bridge.close()
        pub.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
