#!/usr/bin/env python3
"""Connect to a running HCRA sim, fly the UAV directly above the church,
look down, and dump the camera frame. Useful for verifying the asset renders.

Usage:
  /home/mihir/Data/hcra/.venv/bin/python scripts/church_probe.py [out_dir]
"""

import json
import os
import sys
import time
import numpy as np
import zmq
from PIL import Image


def req(sock, cmd):
    sock.send_json(cmd)
    return sock.recv_json()


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/church_probe"
    os.makedirs(out_dir, exist_ok=True)

    ctx = zmq.Context()
    s = ctx.socket(zmq.REQ); s.setsockopt(zmq.RCVTIMEO, 30000); s.connect("tcp://localhost:5556")

    # 1. Confirm ground truth
    gt = req(s, {"cmd": "get_ground_truth"})["result"]
    cx, cy, _ = gt["objects"]["church"]
    print(f"Church @ ({cx},{cy})")

    # 2. Sweep through several viewpoints and dump
    viewpoints = [
        (cx,      cy,      "above"),       # directly above, looking down
        (cx-15,   cy,      "west"),        # 15m west, looking east
        (cx+15,   cy,      "east"),        # 15m east, looking west
        (cx,      cy-15,   "south"),
        (cx,      cy+15,   "north"),
        (cx-10,   cy-10,   "sw"),
    ]
    headings = {"above": 0, "west": 0, "east": 180, "south": 90, "north": 270, "sw": 45}

    for vx, vy, name in viewpoints:
        print(f"--- viewpoint: {name} at ({vx},{vy}) ---")
        req(s, {"cmd": "go_to_position", "agent": "uav", "x": vx, "y": vy})
        # Wait for arrival
        for _ in range(120):
            r = req(s, {"cmd": "is_at_goal", "agent": "uav"})
            if r.get("result"):
                break
            time.sleep(0.5)
        else:
            print(f"  did not arrive at {name}")
            continue
        # Set look heading
        req(s, {"cmd": "set_uav_look_heading", "heading_deg": float(headings[name])})
        time.sleep(2.5)  # let camera settle

        # Capture
        snap = req(s, {"cmd": "get_camera_snapshot", "agent": "uav"})
        if not snap.get("ok") or not snap.get("result"):
            print(f"  snap failed: {snap}")
            continue
        rgb = snap["result"].get("rgb")
        if not rgb:
            print(f"  no rgb")
            continue
        arr = np.asarray(rgb, dtype=np.uint8)[:, :, :3]
        Image.fromarray(arr).save(os.path.join(out_dir, f"{name}.jpg"), quality=90)
        cam_pos = snap["result"]["cam_pos"]
        cam_quat = snap["result"]["cam_quat"]
        print(f"  cam_pos={cam_pos}  cam_quat={cam_quat}")

    print(f"\nFrames in {out_dir}")


if __name__ == "__main__":
    main()
