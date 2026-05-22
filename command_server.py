"""
ZMQ command server for HCRA.

Runs in a background thread inside sim.py. Exposes OrchestratorAPI over
a REQ/REP ZMQ socket so any external process can drive the simulation.

Default port: 5556

Commands (JSON):
    {"cmd": "go_to_position", "agent": "uav", "x": 50.0, "y": 0.0}
    {"cmd": "go_to_position", "agent": "ugv", "x": 10.0, "y": 5.0}
    {"cmd": "is_at_goal",     "agent": "uav"}
    {"cmd": "is_at_goal",     "agent": "ugv"}
    {"cmd": "get_pose",       "agent": "uav"}
    {"cmd": "get_pose",       "agent": "ugv"}
    {"cmd": "get_velocity",   "agent": "uav"}
    {"cmd": "get_velocity",   "agent": "ugv"}
    {"cmd": "get_status"}
    {"cmd": "set_obstacles",  "obstacles": [[[x,y,z], radius], ...]}
    {"cmd": "stop",           "agent": "uav"}
    {"cmd": "stop",           "agent": "ugv"}

All responses: {"ok": true, "result": ...} or {"ok": false, "error": "..."}

Example client (from any Python process):
    import zmq, json
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.connect("tcp://localhost:5556")
    sock.send_json({"cmd": "go_to_position", "agent": "uav", "x": 50.0, "y": 0.0})
    print(sock.recv_json())
"""

import json
import threading
import numpy as np


# Ground-truth registry: maps a logical name (e.g. "church") to a fixed
# world-frame (x, y, z) tuple captured by sim.py at scene-construction time.
# Used by the eval harness to score perception+planning against truth.
_GROUND_TRUTH: dict[str, tuple[float, float, float]] = {}


def register_ground_truth(name: str, position) -> None:
    """Called once from sim.py to register the world position of a known prim."""
    p = position.tolist() if isinstance(position, np.ndarray) else list(position)
    _GROUND_TRUTH[name] = (float(p[0]), float(p[1]), float(p[2]))
    print(f"[HCRA server] Ground truth registered: {name} → ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})")


def start(api, port: int = 5556) -> threading.Thread:
    """
    Start the command server in a daemon thread.
    Returns the thread (already started).
    """
    try:
        import zmq
    except ImportError:
        print(f"[HCRA server] zmq not available. Install with: pip install pyzmq")
        return None

    def _serve():
        ctx = zmq.Context()
        sock = ctx.socket(zmq.REP)
        sock.bind(f"tcp://*:{port}")
        print(f"[HCRA server] Listening on tcp://localhost:{port}")

        while True:
            try:
                msg = sock.recv_json()
                result = _dispatch(api, msg)
                sock.send_json({"ok": True, "result": result})
            except Exception as e:
                try:
                    sock.send_json({"ok": False, "error": str(e)})
                except Exception:
                    pass

    t = threading.Thread(target=_serve, daemon=True, name="hcra-cmd-server")
    t.start()
    return t


def _dispatch(api, msg: dict):
    cmd = msg.get("cmd")

    if cmd == "go_to_position":
        api.go_to_position(msg["agent"], float(msg["x"]), float(msg["y"]))
        return None

    if cmd == "is_at_goal":
        return api.is_at_goal(msg["agent"])

    if cmd == "get_pose":
        pos, quat = api.get_pose(msg["agent"])
        return {"position": pos.tolist(), "orientation_quat": quat.tolist()}

    if cmd == "get_velocity":
        return api.get_velocity(msg["agent"]).tolist()

    if cmd == "get_status":
        return api.get_status()

    if cmd == "set_obstacles":
        obs = [(_ensure_list(o[0]), float(o[1])) for o in msg["obstacles"]]
        api.set_obstacles(obs)
        return None

    if cmd == "stop":
        if msg["agent"] == "uav":
            api._uav.stop()
        elif msg["agent"] == "ugv":
            api._ugv.stop()
        return None

    if cmd == "set_gimbal":
        api.set_uav_gimbal(
            pan_deg=float(msg.get("pan", 0.0)),
            tilt_deg=float(msg.get("tilt", 0.0)),
            roll_deg=float(msg.get("roll", 0.0)),
        )
        return None

    if cmd == "get_gimbal":
        return api.get_uav_gimbal()

    if cmd == "get_camera_frame":
        frame = api.get_camera_frame(msg["agent"])
        if frame is None:
            return None
        return frame.tolist()  # (H, W, 4) uint8 → nested list; large but JSON-safe

    if cmd == "get_lidar_frame":
        frame = api.get_lidar_frame(msg["agent"])
        return _to_json(frame)

    if cmd == "get_depth_frame":
        frame = api.get_depth_frame(msg["agent"])
        if frame is None:
            return None
        return frame.tolist()  # float32 (H, W) → nested list

    if cmd == "get_camera_pose":
        pos, quat = api.get_camera_pose(msg["agent"])
        return {"position": pos.tolist(), "orientation_quat": quat.tolist()}

    if cmd == "get_camera_snapshot":
        # Atomic read: all sensor data captured in one handler call to minimise
        # inter-read time while physics runs in a separate thread.
        agent     = msg["agent"]
        frame     = api.get_camera_frame(agent)
        depth     = api.get_depth_frame(agent)
        cam_pos, cam_quat   = api.get_camera_pose(agent)
        robot_pos, _robot_q = api.get_pose(agent)
        return {
            "rgb":       frame.tolist()     if frame     is not None else None,
            "depth":     depth.tolist()     if depth     is not None else None,
            "cam_pos":   cam_pos.tolist(),
            "cam_quat":  cam_quat.tolist(),
            "robot_pos": robot_pos.tolist(),
        }

    if cmd == "get_ground_truth":
        uav_pos, uav_q = api.get_pose("uav")
        ugv_pos, ugv_q = api.get_pose("ugv")
        return {
            "objects": {k: list(v) for k, v in _GROUND_TRUTH.items()},
            "robots": {
                "uav": {"position": uav_pos.tolist(), "orientation_quat": uav_q.tolist()},
                "ugv": {"position": ugv_pos.tolist(), "orientation_quat": ugv_q.tolist()},
            },
        }

    if cmd == "set_ugv_heading":
        api.set_ugv_heading(float(msg["heading_deg"]))
        return None

    if cmd == "set_uav_look_heading":
        api.set_uav_look_heading(float(msg["heading_deg"]))
        return None

    raise ValueError(f"Unknown command: {cmd!r}")


def _ensure_list(v):
    return list(v) if not isinstance(v, np.ndarray) else v.tolist()


def _to_json(obj):
    """Recursively convert numpy arrays to lists for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json(x) for x in obj]
    return obj
