"""ZMQ client for Isaac Sim command_server (:5556)."""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Optional

import numpy as np


class IsaacBridge:
    """Thread-safe REQ/REP client mirroring mission/agent_loop.make_sim_client."""

    def __init__(self, host: str = "localhost", port: int = 5556, rcv_ms: int = 120_000):
        import zmq

        self._host = host
        self._port = port
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.REQ)
        self._sock.setsockopt(zmq.RCVTIMEO, rcv_ms)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(f"tcp://{host}:{port}")
        self._lock = threading.Lock()

    def close(self) -> None:
        try:
            self._sock.close()
            self._ctx.term()
        except Exception:
            pass

    def send(self, cmd: dict) -> dict:
        with self._lock:
            self._sock.send_json(cmd)
            return self._sock.recv_json()

    def _ok(self, resp: dict) -> Any:
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "sim command failed"))
        return resp.get("result")

    def go_to(self, agent: str, x: float, y: float) -> None:
        self._ok(self.send({"cmd": "go_to_position", "agent": agent, "x": x, "y": y}))

    def is_at_goal(self, agent: str) -> bool:
        return bool(self._ok(self.send({"cmd": "is_at_goal", "agent": agent})))

    def get_pose(self, agent: str) -> tuple[float, float, float]:
        r = self._ok(self.send({"cmd": "get_pose", "agent": agent}))
        p = r["position"]
        return float(p[0]), float(p[1]), float(p[2])

    def distance_to(self, agent: str, x: float, y: float) -> float:
        px, py, _ = self.get_pose(agent)
        return math.hypot(px - x, py - y)

    def wait_at_goal(
        self,
        agent: str,
        timeout_s: float = 90.0,
        poll_s: float = 0.5,
        tol_m: Optional[float] = None,
        target_xy: Optional[tuple[float, float]] = None,
    ) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.is_at_goal(agent):
                return True
            if tol_m is not None and target_xy is not None:
                if self.distance_to(agent, target_xy[0], target_xy[1]) <= tol_m:
                    return True
            time.sleep(poll_s)
        return False

    def get_snapshot(self, agent: str) -> dict:
        r = self._ok(self.send({"cmd": "get_camera_snapshot", "agent": agent}))
        out: dict[str, Any] = {}
        if r.get("rgb") is not None:
            out["rgb"] = np.array(r["rgb"], dtype=np.uint8)
        if r.get("depth") is not None:
            out["depth"] = np.array(r["depth"], dtype=np.float32)
        out["cam_pos"] = np.array(r["cam_pos"], dtype=np.float64)
        out["cam_quat"] = np.array(r["cam_quat"], dtype=np.float64)
        out["robot_pos"] = np.array(r["robot_pos"], dtype=np.float64)
        return out

    def set_heading(self, agent: str, heading_deg: float) -> None:
        if agent == "ugv":
            self._ok(self.send({"cmd": "set_ugv_heading", "heading_deg": heading_deg}))
        elif agent == "uav":
            self._ok(self.send({"cmd": "set_uav_look_heading", "heading_deg": heading_deg}))
        else:
            raise ValueError(f"unknown agent {agent!r}")

    def get_ground_truth(self) -> dict:
        return self._ok(self.send({"cmd": "get_ground_truth"}))
