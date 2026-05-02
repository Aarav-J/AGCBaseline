"""
OrchestratorAPI — the interface your orchestration layer calls.

Import and use after sim.py has set up the world:

    from api import OrchestratorAPI
    api = OrchestratorAPI(uav, ugv)

    # Command robots
    api.go_to_position("uav", x=50.0, y=30.0)
    api.go_to_position("ugv", x=10.0, y=5.0)

    # Set known obstacles (shared between both controllers)
    api.set_obstacles([([5.0, 5.0, 0.0], 1.0), ([20.0, 10.0, 0.0], 2.0)])

    # Read sensors
    frame = api.get_camera_frame("uav")  # numpy RGBA (H,W,4)
    pose  = api.get_pose("ugv")          # (position[3], quat[4])

    # Per-step update (called inside the physics callback in sim.py)
    api.step(dt)

    # Status dict for monitoring
    status = api.get_status()
"""

import math

import numpy as np

from robots.uav import UAV
from robots.ugv import UGV
from controllers.uav_controller import EGOPlannerLite
from controllers.ugv_controller import CBFSafeController, go_to_position_cmd


class OrchestratorAPI:
    """
    Single interface between your orchestrator layer and the simulation.

    Two agents:
      "uav"  — quadcopter at TARGET_HEIGHT (25 m), gradient trajectory planner
      "ugv"  — Spot on the ground, CBF-filtered velocity commands

    All go_to_position calls are non-blocking: they set a goal and the
    controllers drive toward it every step. Poll is_at_goal() to check arrival.
    """

    def __init__(
        self,
        uav: UAV,
        ugv: UGV,
        uav_n_waypoints: int = 8,
        uav_planner_dt: float = 0.2,
        ugv_safety_radius: float = 1.5,
    ):
        self._uav = uav
        self._ugv = ugv

        # Per-agent controllers
        self._uav_planner = EGOPlannerLite(
            n_waypoints=uav_n_waypoints,
            dt=uav_planner_dt,
            target_height=UAV.TARGET_HEIGHT,
        )
        self._ugv_cbf = CBFSafeController(safety_radius=ugv_safety_radius)

        self._obstacles: list[tuple] = []  # [(center_xyz, radius), ...]
        self._ugv_goal: np.ndarray | None = None
        self._uav_goal: np.ndarray | None = None

    # ── Primary orchestrator endpoints ───────────────────────────────────────────

    def go_to_position(self, agent: str, x: float, y: float) -> None:
        """
        Command an agent to navigate to (x, y).
        UAV: Z is fixed at TARGET_HEIGHT (25 m).
        UGV: Z is ground-constrained (policy handles leg motion).

        Args:
            agent: "uav" or "ugv"
            x, y: world-frame target coordinates in meters
        """
        if agent == "uav":
            current_pos = self._uav.get_position()
            goal = np.array([x, y, UAV.TARGET_HEIGHT])
            self._uav_goal = goal
            self._uav_planner.plan(current_pos, goal)

        elif agent == "ugv":
            self._ugv_goal = np.array([x, y], dtype=float)

        else:
            raise ValueError(f"Unknown agent: {agent!r}. Use 'uav' or 'ugv'.")

    def is_at_goal(self, agent: str, tol: float | None = None) -> bool:
        """
        Returns True when the agent is within tolerance of its goal.

        Default tolerances: UAV 1.0 m (XY), UGV 0.15 m.
        """
        if agent == "uav":
            if self._uav_goal is None:
                return False
            t = tol if tol is not None else 1.0
            return self._uav_planner.is_complete(self._uav.get_position(), tol=t)

        elif agent == "ugv":
            if self._ugv_goal is None:
                return False
            t = tol if tol is not None else 0.15
            pos = self._ugv.get_position()
            return float(np.linalg.norm(pos[:2] - self._ugv_goal)) < t

        raise ValueError(f"Unknown agent: {agent!r}")

    def set_obstacles(self, obstacles: list[tuple]) -> None:
        """
        Provide known obstacles to both controllers.

        Args:
            obstacles: list of (center, radius) where center is [x, y, z] or [x, y].
                       Radius is the physical radius; safety margin is added internally.

        Example:
            api.set_obstacles([
                ([5.0, 5.0, 0.0], 1.0),   # tree at (5,5), 1m radius
                ([20.0, 10.0, 0.0], 2.0),  # building at (20,10), 2m radius
            ])
        """
        self._obstacles = obstacles
        self._uav_planner.set_obstacles(obstacles)
        self._ugv_cbf.set_obstacles(obstacles)

    # ── Sensor access ─────────────────────────────────────────────────────────────

    def get_camera_frame(self, agent: str) -> np.ndarray | None:
        """
        Returns the current forward-camera frame as RGBA uint8 (H, W, 4).
        Returns None if the camera hasn't produced a frame yet.
        """
        if agent == "uav":
            return self._uav.get_camera_frame()
        elif agent == "ugv":
            return self._ugv.get_camera_frame()
        raise ValueError(f"Unknown agent: {agent!r}")

    def get_depth_frame(self, agent: str) -> "np.ndarray | None":
        """
        Returns float32 (H, W) depth array in meters, or None if depth is
        not enabled (sim started without --depth) or not yet ready.
        """
        if agent == "uav":
            return self._uav.get_depth_frame()
        elif agent == "ugv":
            return self._ugv.get_depth_frame()
        raise ValueError(f"Unknown agent: {agent!r}")

    def get_camera_pose(self, agent: str) -> "tuple[np.ndarray, np.ndarray]":
        """Returns (position [3], quaternion [4]) of the agent's camera in world frame."""
        if agent == "uav":
            return self._uav.get_camera_pose()
        elif agent == "ugv":
            return self._ugv.get_camera_pose()
        raise ValueError(f"Unknown agent: {agent!r}")

    def get_lidar_frame(self, agent: str) -> "dict | None":
        """
        Returns the current LiDAR point cloud frame dict, or None if lidar is
        not enabled (sim started without --lidar) or not yet ready.
        """
        if agent == "uav":
            return self._uav.get_lidar_frame()
        elif agent == "ugv":
            return self._ugv.get_lidar_frame()
        raise ValueError(f"Unknown agent: {agent!r}")

    def get_pose(self, agent: str) -> tuple[np.ndarray, np.ndarray]:
        """Returns (position [3], quaternion [4]) in world frame."""
        if agent == "uav":
            return self._uav.get_pose()
        elif agent == "ugv":
            return self._ugv.get_pose()
        raise ValueError(f"Unknown agent: {agent!r}")

    def get_position(self, agent: str) -> np.ndarray:
        if agent == "uav":
            return self._uav.get_position()
        elif agent == "ugv":
            return self._ugv.get_position()
        raise ValueError(f"Unknown agent: {agent!r}")

    def get_velocity(self, agent: str) -> np.ndarray:
        """Linear velocity in world frame [vx, vy, vz]."""
        if agent == "uav":
            return self._uav.get_linear_velocity()
        elif agent == "ugv":
            return self._ugv.get_linear_velocity()
        raise ValueError(f"Unknown agent: {agent!r}")

    def get_status(self) -> dict:
        """Full status dict for both agents — useful for monitoring/logging."""
        return {
            "uav": self._uav.get_status(),
            "ugv": self._ugv.get_status(),
            "uav_at_goal": self.is_at_goal("uav"),
            "ugv_at_goal": self.is_at_goal("ugv"),
            "uav_has_goal": self._uav_goal is not None,
            "ugv_has_goal": self._ugv_goal is not None,
            "n_obstacles": len(self._obstacles),
        }

    # ── Low-level overrides (for custom orchestrator logic) ───────────────────────

    def set_ugv_heading(self, heading_deg: float) -> None:
        """Rotate UGV in place to face a world-frame heading (degrees). 0=east, 90=north."""
        self._ugv.set_heading_target(math.radians(heading_deg))

    def set_uav_look_heading(self, heading_deg: float) -> None:
        """Pan the UAV gimbal so the camera faces a world-frame heading (degrees)."""
        from isaacsim.core.utils.rotations import quat_to_rot_matrix
        _, quat = self._uav.get_pose()
        R = quat_to_rot_matrix(quat)
        uav_yaw_deg = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        pan_deg = heading_deg - uav_yaw_deg
        self._uav.set_gimbal(pan_deg=pan_deg)

    def set_uav_gimbal(self, pan_deg: float = 0.0, tilt_deg: float = 0.0, roll_deg: float = 0.0) -> None:
        """
        Set the UAV gimbal angles relative to the horizon.

        The gimbal compensates UAV pitch/roll so the camera stays level,
        while tracking UAV yaw. All angles are in degrees.

        Args:
            pan_deg:  Yaw offset.  + = left,          - = right.
            tilt_deg: Pitch offset. + = down (nadir),  - = up (zenith).
            roll_deg: Roll offset.  + = clockwise from behind.
        """
        self._uav.set_gimbal(pan_deg, tilt_deg, roll_deg)

    def get_uav_gimbal(self) -> dict:
        """Returns current gimbal angles in degrees: {pan_deg, tilt_deg, roll_deg}."""
        return self._uav.get_gimbal()

    def set_uav_target(self, pos: np.ndarray) -> None:
        """
        Set UAV position setpoint directly (bypasses planner).
        Useful when orchestrator wants to stream waypoints from its own planner.
        """
        self._uav.set_target_position_array(pos)

    def set_ugv_velocity(self, vx: float, vy: float, wz: float) -> None:
        """
        Set UGV body-frame velocity command directly (bypasses CBF).
        Use this if your orchestrator implements its own safety layer.
        """
        self._ugv.set_velocity_command(vx, vy, wz)

    def set_ugv_velocity_safe(self, vx: float, vy: float, wz: float) -> None:
        """
        Set UGV velocity command, filtered through the CBF safety layer.
        """
        desired = np.array([vx, vy, wz])
        pos = self._ugv.get_position()
        heading = self._ugv.get_heading()
        safe = self._cbf_filter_ugv(desired, pos, heading)
        self._ugv.set_velocity_command_array(safe)

    # ── Per-step update (called by sim.py physics callback) ───────────────────────

    def step(self, dt: float) -> None:
        """
        Must be called every physics step (from the sim.py physics callback).
        Runs trajectory tracking for UAV and velocity commands for UGV.
        """
        self._step_uav(dt)
        self._step_ugv(dt)

    # ── Internal step logic ────────────────────────────────────────────────────────

    def _step_uav(self, dt: float) -> None:
        uav_pos = self._uav.get_position()

        if self._uav_goal is not None:
            # Get next setpoint from trajectory planner
            setpoint = self._uav_planner.get_next_setpoint(uav_pos)
            self._uav.set_target_position_array(setpoint)

            # Feed-forward velocity: direction toward next setpoint
            delta = setpoint - uav_pos
            dist = float(np.linalg.norm(delta))
            if dist > 0.1:
                self._uav.set_target_velocity(delta / dist * min(dist, 3.0))
            else:
                self._uav.set_target_velocity(np.zeros(3))

        self._uav.step(dt)

    def _step_ugv(self, dt: float) -> None:
        if self._ugv_goal is not None:
            pos = self._ugv.get_position()
            heading = self._ugv.get_heading()

            # Pure-pursuit command toward goal
            desired_cmd, reached = go_to_position_cmd(pos, self._ugv_goal, heading)

            if reached:
                self._ugv.stop()
            else:
                # Filter through CBF for obstacle safety
                safe_cmd = self._ugv_cbf.filter_body_frame(desired_cmd, pos, heading)
                self._ugv.set_velocity_command_array(safe_cmd)

        self._ugv.step(dt)

    def _cbf_filter_ugv(
        self, desired_cmd: np.ndarray, pos: np.ndarray, heading: float
    ) -> np.ndarray:
        return self._ugv_cbf.filter_body_frame(desired_cmd, pos, heading)
