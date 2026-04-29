"""
EGO-Planner-style gradient-based trajectory optimizer for UAV.

Inspired by: ZJU-FAST-Lab/ego-planner
  - Represents trajectory as a sequence of N intermediate waypoints
  - Optimizes jointly over smoothness cost, obstacle repulsion cost, and goal attraction
  - Uses fixed-step gradient descent (Adam-like momentum for stability)

Interface for orchestrator:
    planner = EGOPlannerLite(n_waypoints=8, dt=0.2)
    planner.set_obstacles([(center_xyz, radius), ...])
    planner.plan(start_xyz, goal_xyz)        # call once per new goal
    setpoint = planner.get_next_setpoint(current_pos)  # call every control step
"""

import numpy as np


class EGOPlannerLite:
    """
    Gradient-based trajectory optimizer.

    Trajectory = list of 3D waypoints [w0, w1, ..., wN] where w0=start, wN=goal.
    Only the N-1 interior waypoints are optimized; endpoints are fixed.

    Cost:
        J = w_smooth * J_smooth + w_obs * J_obs + w_goal * J_goal

    J_smooth  = sum of squared second differences (acceleration proxy)
    J_obs     = sum of max(0, r_i - dist(w_j, obs_i))^3 repulsion from obstacles
    J_goal    = ||w_N-1 - goal||^2  (pulls last waypoint toward goal)
    """

    def __init__(
        self,
        n_waypoints: int = 8,
        dt: float = 0.2,
        w_smooth: float = 1.0,
        w_obs: float = 5.0,
        w_goal: float = 2.0,
        opt_iters: int = 100,
        lr: float = 0.05,
        target_height: float = 25.0,
    ):
        self.n_waypoints = n_waypoints  # includes start and goal
        self.dt = dt
        self.w_smooth = w_smooth
        self.w_obs = w_obs
        self.w_goal = w_goal
        self.opt_iters = opt_iters
        self.lr = lr
        self.target_height = target_height

        self._waypoints: np.ndarray | None = None  # shape (n_waypoints, 3)
        self._obstacles: list[tuple[np.ndarray, float]] = []  # (center, radius)
        self._cursor: int = 0  # which waypoint we're tracking toward

    # ── Public API ──────────────────────────────────────────────────────────────

    def set_obstacles(self, obstacles: list[tuple]) -> None:
        """
        obstacles: list of (center, radius) where center is array-like [x,y,z].
        """
        self._obstacles = [(np.asarray(c, dtype=float), float(r)) for c, r in obstacles]

    def plan(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """
        Compute optimized trajectory from start to goal.
        Goal Z is overridden to target_height.
        Returns waypoints array (n_waypoints, 3).
        """
        start = np.asarray(start, dtype=float).copy()
        goal = np.asarray(goal, dtype=float).copy()
        goal[2] = self.target_height
        start[2] = self.target_height

        # Initialize with linear interpolation
        self._waypoints = np.linspace(start, goal, self.n_waypoints)

        # Optimize interior waypoints (indices 1 .. n-2)
        interior = self._waypoints[1:-1].copy()  # (n-2, 3)

        # Adam optimizer state
        m = np.zeros_like(interior)
        v = np.zeros_like(interior)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for t in range(1, self.opt_iters + 1):
            grad = self._gradient(interior, start, goal)
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * grad ** 2
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            interior -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
            # Lock Z to target height (UAV stays at constant altitude)
            interior[:, 2] = self.target_height

        self._waypoints[1:-1] = interior
        self._cursor = 1  # start tracking from first interior point
        return self._waypoints.copy()

    def get_next_setpoint(self, current_pos: np.ndarray, lookahead: float = 2.0) -> np.ndarray:
        """
        Given current UAV position, return the next setpoint to track.
        Advances cursor when within lookahead radius of current waypoint.
        Returns (x, y, z) setpoint.
        """
        if self._waypoints is None:
            return np.array([current_pos[0], current_pos[1], self.target_height])

        # Advance cursor
        while self._cursor < self.n_waypoints - 1:
            wp = self._waypoints[self._cursor]
            if np.linalg.norm(current_pos - wp) < lookahead:
                self._cursor += 1
            else:
                break

        return self._waypoints[min(self._cursor, self.n_waypoints - 1)].copy()

    def is_complete(self, current_pos: np.ndarray, tol: float = 1.0) -> bool:
        if self._waypoints is None:
            return False
        goal = self._waypoints[-1]
        return float(np.linalg.norm(current_pos[:2] - goal[:2])) < tol

    # ── Gradient computation ─────────────────────────────────────────────────────

    def _gradient(self, interior: np.ndarray, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Compute gradient of cost w.r.t. interior waypoints."""
        n = len(interior)  # n_waypoints - 2
        grad = np.zeros_like(interior)

        # Full waypoint sequence for computing differences
        wps = np.vstack([start[None], interior, goal[None]])  # (n+2, 3)

        # Smoothness: minimize sum ||w_{i+1} - 2*w_i + w_{i-1}||^2
        # Gradient w.r.t. interior[i] (= wps[i+1]):
        for i in range(n):
            j = i + 1  # index in wps
            acc = wps[j + 1] - 2 * wps[j] + wps[j - 1]
            # d/dw_j [ ||acc_j||^2 + ||acc_{j+1}||^2 + ... ]
            # Contribution from acc_j = wps[j+1] - 2wps[j] + wps[j-1]: d/dw_j = -2*acc_j
            # Contribution from acc_{j+1} = wps[j+2] - 2wps[j+1] + wps[j]: d/dw_j = acc_{j+1} (if j+1 is interior)
            # Contribution from acc_{j-1} = wps[j] - 2wps[j-1] + wps[j-2]: d/dw_j = acc_{j-1} (if j-1 is interior)
            grad_smooth = -2.0 * acc
            if j + 1 <= n:  # acc_{j+1} exists as interior
                grad_smooth += wps[j + 2] - 2 * wps[j + 1] + wps[j]
            if j - 1 >= 1:  # acc_{j-1}
                grad_smooth += wps[j] - 2 * wps[j - 1] + wps[j - 2]
            grad[i] += self.w_smooth * 2.0 * grad_smooth

        # Obstacle repulsion
        for obs_center, obs_r in self._obstacles:
            inflate = obs_r * 1.5  # safety margin
            for i in range(n):
                diff = interior[i] - obs_center
                dist = np.linalg.norm(diff)
                if dist < inflate and dist > 1e-6:
                    pen = inflate - dist
                    # d/dw (pen^3) = 3*pen^2 * (-diff/dist)
                    grad[i] += self.w_obs * 3 * pen ** 2 * (-diff / dist)

        # Goal attraction: pull last interior waypoint toward goal
        grad[-1] += self.w_goal * 2.0 * (interior[-1] - goal)

        return grad
