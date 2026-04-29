"""
UGV (Spot) wrapper for HCRA.

Loads Boston Dynamics Spot via SpotFlatTerrainPolicy, attaches a forward-facing
camera and a 3D rotating LiDAR, and exposes the interface expected by OrchestratorAPI.

Camera and LiDAR are world-level prims whose poses are updated each step to follow
the robot's body pose (avoids USD hierarchy ambiguity with Spot's internal joint tree).
LiDAR is 6 cm lateral from the camera for spatial correlation.
"""

import numpy as np
import isaacsim.core.utils.numpy.rotations as rot_utils
from isaacsim.core.utils.rotations import quat_to_rot_matrix
from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy
from isaacsim.sensors.camera import Camera
from isaacsim.sensors.rtx import LidarRtx


# Local offsets from robot body center (body frame, +X forward)
_CAM_OFFSET_BODY   = np.array([0.40, 0.00, 0.10])  # 40cm forward, 10cm up
_LIDAR_OFFSET_BODY = np.array([0.40, 0.06, 0.10])  # same, 6cm lateral from camera

# Camera looks forward along body +X.
# Isaac Sim cameras look along local -Z; rotate Y by -90° so local -Z → body +X.
_CAM_ORIENTATION = rot_utils.euler_angles_to_quats(np.array([0.0, -90.0, 0.0]), degrees=True)


class UGV:
    """Boston Dynamics Spot UGV with forward-facing camera."""

    SPAWN_HEIGHT = 5.0  # spawn high so physics drops onto uneven terrain

    def __init__(
        self,
        prim_path: str = "/World/Spot",
        name: str = "spot",
        position: np.ndarray | None = None,
        camera_resolution: tuple[int, int] = (640, 480),
        camera_freq: int = 30,
    ):
        self.name = name
        self.prim_path = prim_path

        spawn_pos = position if position is not None else np.array([0.0, 0.0, self.SPAWN_HEIGHT])

        self._policy = SpotFlatTerrainPolicy(
            prim_path=prim_path,
            name=name,
            position=spawn_pos,
        )

        # Camera prim lives at world level; pose updated each step
        self._cam_prim_path = f"/World/_camera_{name}"
        self._camera = Camera(
            prim_path=self._cam_prim_path,
            position=spawn_pos + _CAM_OFFSET_BODY,
            frequency=camera_freq,
            resolution=camera_resolution,
            orientation=_CAM_ORIENTATION,
        )

        # LiDAR prim lives at world level; pose updated each step
        self._lidar_prim_path = f"/World/_lidar_{name}"
        self._lidar = LidarRtx(
            prim_path=self._lidar_prim_path,
            name=f"{name}_lidar",
            position=spawn_pos + _LIDAR_OFFSET_BODY,
            config_file_name="Example_Rotary",
        )

        self._velocity_cmd = np.zeros(3)  # [vx, vy, wz] in body frame
        self._initialized = False
        self._settle_steps = 0  # count steps before camera is initialized

    # ── Lifecycle ────────────────────────────────────────────────────────────────

    def initialize(self) -> None:
        """Call once after world.reset() before the first step."""
        self._policy.initialize()
        self._camera.initialize()
        self._camera.set_focal_length(0.8)  # 8 mm
        self._lidar.initialize()
        self._lidar.attach_annotator("IsaacExtractRTXSensorPointCloudNoAccumulator")
        self._initialized = True
        self._settle_steps = 0

    def step(self, dt: float) -> None:
        """Advance one physics step: run policy and update camera pose."""
        if not self._initialized:
            return
        self._policy.forward(dt, self._velocity_cmd)
        # Wait a few steps for physics to drop the robot onto terrain before
        # snapping the camera to its body pose (avoids camera stuck underground)
        self._settle_steps += 1
        if self._settle_steps > 5:
            self._update_camera_pose()

    # ── Commands ─────────────────────────────────────────────────────────────────

    def set_velocity_command(self, vx: float, vy: float, wz: float) -> None:
        """
        Direct velocity command in body frame.
        vx: forward speed (m/s), vy: lateral speed (m/s), wz: yaw rate (rad/s).
        Called by orchestrator or controller each step.
        """
        self._velocity_cmd = np.array([vx, vy, wz])

    def set_velocity_command_array(self, cmd: np.ndarray) -> None:
        self._velocity_cmd = np.asarray(cmd, dtype=float)[:3]

    def stop(self) -> None:
        self._velocity_cmd = np.zeros(3)

    # ── State queries ─────────────────────────────────────────────────────────────

    def get_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns (position [3], quaternion [4]) in world frame."""
        return self._policy.robot.get_world_pose()

    def get_position(self) -> np.ndarray:
        return self._policy.robot.get_world_pose()[0]

    def get_heading(self) -> float:
        """Yaw angle in radians (world frame)."""
        _, quat = self._policy.robot.get_world_pose()
        R = quat_to_rot_matrix(quat)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def get_linear_velocity(self) -> np.ndarray:
        return self._policy.robot.get_linear_velocity()

    def get_angular_velocity(self) -> np.ndarray:
        return self._policy.robot.get_angular_velocity()

    def get_camera_frame(self) -> np.ndarray | None:
        """Returns RGBA uint8 array (H, W, 4), or None if not ready."""
        if self._camera is None:
            return None
        try:
            return self._camera.get_rgba()
        except Exception:
            return None

    def get_lidar_frame(self) -> dict | None:
        """Returns point cloud dict from the RTX LiDAR, or None if not ready."""
        try:
            return self._lidar.get_current_frame()
        except Exception:
            return None

    def get_status(self) -> dict:
        pos, quat = self.get_pose()
        return {
            "name": self.name,
            "type": "ugv",
            "position": pos.tolist(),
            "orientation_quat": quat.tolist(),
            "heading_rad": self.get_heading(),
            "velocity_cmd": self._velocity_cmd.tolist(),
        }

    # ── Internal ─────────────────────────────────────────────────────────────────

    def _update_camera_pose(self) -> None:
        """Move camera and LiDAR prims to track the robot's body pose."""
        pos, quat = self._policy.robot.get_world_pose()
        R = quat_to_rot_matrix(quat)
        cam_pos = pos + R @ _CAM_OFFSET_BODY
        lidar_pos = pos + R @ _LIDAR_OFFSET_BODY
        self._camera.set_world_pose(position=cam_pos, orientation=quat)
        self._lidar.set_world_pose(position=lidar_pos, orientation=quat)
