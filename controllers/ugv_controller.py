"""
CBF-based safety filter for UGV velocity commands.

Inspired by: tkkim-robot/safe_control
  - Control Barrier Function (CBF) with a single-integrator safety model
  - For each obstacle, enforces: dot(h) + alpha(h) >= 0
    where h(x) = ||x - obs||^2 - r^2
  - Solved via gradient projection (no QP solver dependency)

Interface for orchestrator:
    cbf = CBFSafeController(safety_radius=1.5, alpha=1.0)
    cbf.set_obstacles([(center_xy, radius), ...])
    safe_vel = cbf.filter(desired_vel_xy, current_pos_xy)
"""

import numpy as np


class CBFSafeController:
    """
    Safety filter that projects a desired 2D velocity into the safe set
    defined by Control Barrier Functions for circular obstacles.

    For ground robots, operates in the XY plane only.
    The UGV locomotion policy handles Z (stays on ground).

    CBF: h_i(x) = ||x - p_i||^2 - r_i^2  >= 0
    Safety constraint: dot(h_i) + alpha * h_i >= 0
    For single integrator x_dot = u:
        dot(h_i) = 2(x - p_i)^T u
    Constraint: 2(x - p_i)^T u + alpha * h_i >= 0

    If desired u violates any constraint, project onto the intersection
    of safe half-planes using iterative gradient projection.
    """

    def __init__(self, safety_radius: float = 1.5, alpha: float = 1.0, max_speed: float = 1.5):
        """
        Args:
            safety_radius: Default safety radius added on top of obstacle radius.
            alpha:         CBF class-K function gain. Higher = more conservative.
            max_speed:     Clip output velocity magnitude to this limit.
        """
        self.safety_radius = safety_radius
        self.alpha = alpha
        self.max_speed = max_speed
        self._obstacles: list[tuple[np.ndarray, float]] = []  # (center_xy, total_radius)

    # ── Public API ──────────────────────────────────────────────────────────────

    def set_obstacles(self, obstacles: list[tuple]) -> None:
        """
        obstacles: list of (center, radius).
        center can be 2D [x,y] or 3D [x,y,z] (Z ignored).
        """
        self._obstacles = [
            (np.asarray(c, dtype=float)[:2], float(r) + self.safety_radius)
            for c, r in obstacles
        ]

    def filter(self, desired_vel: np.ndarray, current_pos: np.ndarray) -> np.ndarray:
        """
        Filter desired_vel to satisfy all CBF constraints.

        Args:
            desired_vel:  2D desired velocity [vx, vy] in world frame.
            current_pos:  2D or 3D current position (Z ignored).
        Returns:
            safe_vel: 2D velocity [vx, vy] that is safe w.r.t. all obstacles.
        """
        u = np.asarray(desired_vel, dtype=float)[:2].copy()
        x = np.asarray(current_pos, dtype=float)[:2]

        # Iterative projection: one pass per obstacle
        for obs_center, r in self._obstacles:
            u = self._project_single(u, x, obs_center, r)

        # Clip magnitude
        speed = np.linalg.norm(u)
        if speed > self.max_speed:
            u = u * self.max_speed / speed

        return u

    def filter_body_frame(
        self, desired_cmd: np.ndarray, current_pos: np.ndarray, heading: float
    ) -> np.ndarray:
        """
        Variant that takes body-frame commands [vx_body, vy_body, wz]
        and returns safe body-frame commands.

        Args:
            desired_cmd: [vx_body, vy_body, wz] in body frame.
            current_pos: 2D or 3D world position.
            heading:     Robot yaw in radians.
        Returns:
            safe_cmd: [vx_body, vy_body, wz] (wz is unchanged).
        """
        c, s = np.cos(heading), np.sin(heading)
        R = np.array([[c, -s], [s, c]])

        # Transform to world frame
        vel_world = R @ desired_cmd[:2]
        safe_world = self.filter(vel_world, current_pos)

        # Transform back to body frame
        safe_body = R.T @ safe_world
        return np.array([safe_body[0], safe_body[1], desired_cmd[2]])

    def compute_cbf_values(self, current_pos: np.ndarray) -> list[float]:
        """Return h_i(x) for each obstacle. Negative means in unsafe region."""
        x = np.asarray(current_pos, dtype=float)[:2]
        return [float(np.linalg.norm(x - obs) ** 2 - r ** 2) for obs, r in self._obstacles]

    # ── Internal ─────────────────────────────────────────────────────────────────

    def _project_single(
        self,
        u: np.ndarray,
        x: np.ndarray,
        obs_center: np.ndarray,
        r: float,
    ) -> np.ndarray:
        """
        Project u onto the CBF constraint half-plane for one obstacle:
            2(x - obs)^T u + alpha * h >= 0
        where h = ||x - obs||^2 - r^2.

        If the constraint is satisfied, u is returned unchanged.
        Otherwise, u is projected onto the constraint boundary.
        """
        diff = x - obs_center  # (2,)
        h = float(np.dot(diff, diff) - r ** 2)
        grad_h = 2.0 * diff  # gradient of h w.r.t. x, which equals cbf normal for u constraint

        lhs = float(np.dot(grad_h, u)) + self.alpha * h

        if lhs >= 0:
            return u  # constraint satisfied

        # Project: u_safe = u - (lhs / ||grad_h||^2) * grad_h
        norm_sq = float(np.dot(grad_h, grad_h))
        if norm_sq < 1e-9:
            return u

        u_safe = u - (lhs / norm_sq) * grad_h
        return u_safe


def go_to_position_cmd(
    current_pos: np.ndarray,
    target_xy: np.ndarray,
    heading: float,
    max_speed: float = 1.5,
    arrival_radius: float = 0.15,
) -> tuple[np.ndarray, bool]:
    """
    Pure-pursuit velocity command to drive UGV toward target_xy.

    Returns:
        (body_frame_cmd [vx, vy, wz], reached: bool)
    """
    delta = target_xy - np.asarray(current_pos, dtype=float)[:2]
    dist = float(np.linalg.norm(delta))

    if dist < arrival_radius:
        return np.zeros(3), True

    goal_angle = np.arctan2(delta[1], delta[0])
    angle_err = goal_angle - heading
    angle_err = (angle_err + np.pi) % (2 * np.pi) - np.pi  # wrap to [-pi, pi]

    vx = float(np.clip(dist, 0.0, max_speed))
    wz = float(np.clip(angle_err * 2.0, -2.0, 2.0))

    return np.array([vx, 0.0, wz]), False
