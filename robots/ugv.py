"""
UGV (Spot) wrapper for HCRA.

Loads Boston Dynamics Spot via SpotFlatTerrainPolicy, attaches a forward-facing
camera and a 3D rotating LiDAR, and exposes the interface expected by OrchestratorAPI.

Camera and LiDAR are world-level prims whose poses are updated each step to follow
the robot's body pose (avoids USD hierarchy ambiguity with Spot's internal joint tree).
LiDAR is 6 cm lateral from the camera for spatial correlation.
"""

import math

import numpy as np
import isaacsim.core.utils.numpy.rotations as rot_utils
from isaacsim.core.utils.rotations import quat_to_rot_matrix, rot_matrix_to_quat
from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy
from isaacsim.sensors.camera import Camera
from isaacsim.sensors.rtx import LidarRtx


# Local offsets from robot body center (body frame, +X forward)
_CAM_OFFSET_BODY   = np.array([0.40, 0.00, 0.10])  # 40cm forward, 10cm up
_LIDAR_OFFSET_BODY = np.array([0.40, 0.06, 0.10])  # same, 6cm lateral from camera

# Camera looks forward (body +X), tilted down ~15° so the nave + nearby ground
# both fit in the view.  Constructed so the IMAGE has standard orientation:
#   image right  = body -Y (right when facing forward)
#   image down   = world down (negative Z) rotated by the tilt
#   image into   = -look (camera +Z_local in world)
# Without this explicit construction the camera ended up rolled 90° and the
# pixel→world projection picked up a systematic Y bias.
_CAM_TILT_DEG = 15.0
_CAM_ORIENTATION = rot_utils.euler_angles_to_quats(
    np.array([0.0, -90.0 + _CAM_TILT_DEG, 0.0]), degrees=True
)

_t = np.deg2rad(_CAM_TILT_DEG)
_ct, _st = np.cos(_t), np.sin(_t)
# Look direction in body frame (forward, tilted down by _t):
_LOOK_BODY = np.array([_ct, 0.0, -_st])
_RIGHT_BODY = np.array([0.0, -1.0, 0.0])
_DOWN_BODY  = np.cross(_LOOK_BODY, _RIGHT_BODY)
# Columns of R_ALIGN are (image_right, image_down, -look) — matches Isaac
# camera convention where the camera looks along its local -Z, image x grows
# right, image y grows down.
_R_ALIGN = np.column_stack([_RIGHT_BODY, _DOWN_BODY, -_LOOK_BODY])


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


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
        enable_lidar: bool = False,
        enable_depth: bool = False,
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

        # LiDAR — world-level prim next to camera, created only when enabled
        self._lidar = None
        if enable_lidar:
            self._lidar_prim_path = f"/World/_lidar_{name}"
            self._lidar = LidarRtx(
                prim_path=self._lidar_prim_path,
                name=f"{name}_lidar",
                position=spawn_pos + _LIDAR_OFFSET_BODY,
                config_file_name="Example_Rotary",
            )

        self._enable_depth = enable_depth

        # Cached camera world pose (updated each step after settle)
        self._cam_world_pos: np.ndarray = spawn_pos + _CAM_OFFSET_BODY
        R_body = np.eye(3)
        self._cam_world_quat: np.ndarray = rot_matrix_to_quat(R_body @ _R_ALIGN)

        self._velocity_cmd = np.zeros(3)  # [vx, vy, wz] in body frame
        self._target_heading: float | None = None  # world-frame yaw target (rad)

        self._initialized = False
        self._settle_steps = 0      # count steps before camera is initialized
        self._recovery_cooldown = 0  # steps to suppress fall detection after recovery

    # ── Lifecycle ────────────────────────────────────────────────────────────────

    def initialize(self) -> None:
        """Call once after world.reset() before the first step."""
        self._policy.initialize()
        self._camera.initialize()
        self._camera.set_focal_length(0.8)  # 8 mm
        if self._enable_depth:
            self._camera.add_distance_to_image_plane_to_frame()
        if self._lidar is not None:
            self._lidar.initialize()
            self._lidar.attach_annotator("IsaacExtractRTXSensorPointCloudNoAccumulator")
        self._initialized = True
        self._settle_steps = 0

    def set_heading_target(self, heading_rad: float) -> None:
        """Rotate in place to face a world-frame yaw angle (radians). Clears on arrival."""
        self._target_heading = heading_rad

    def step(self, dt: float) -> None:
        """Advance one physics step: run policy and update camera pose."""
        if not self._initialized:
            return

        if self._recovery_cooldown > 0:
            self._recovery_cooldown -= 1
        elif self._settle_steps > 30 and self._is_fallen():
            self._recover_from_fall()

        cmd = self._velocity_cmd.copy()
        if self._target_heading is not None:
            err = _wrap_angle(self._target_heading - self.get_heading())
            if abs(err) < 0.05:  # ~3° dead-band
                self._target_heading = None
            else:
                cmd[2] = float(np.clip(1.5 * err, -0.8, 0.8))
        self._policy.forward(dt, cmd)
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

    def get_depth_frame(self) -> np.ndarray | None:
        """Returns float32 (H, W) depth in meters, or None if depth not enabled."""
        if not self._enable_depth:
            return None
        try:
            frame = self._camera.get_current_frame()
            if frame and "distance_to_image_plane" in frame:
                return frame["distance_to_image_plane"]
            return None
        except Exception:
            return None

    def get_camera_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns (position [3], quaternion [4]) of the camera in world frame."""
        return self._cam_world_pos.copy(), self._cam_world_quat.copy()

    def get_lidar_frame(self) -> dict | None:
        """Returns the LiDAR point cloud frame dict, or None if lidar not enabled."""
        if self._lidar is None:
            return None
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

    def _is_fallen(self) -> bool:
        """True when the robot has tipped over (body z-axis tilted >60° from world up)."""
        _, quat = self._policy.robot.get_world_pose()
        R = quat_to_rot_matrix(quat)
        # R[:,2] is the body z-axis in world frame; its world-z component should be ~1 when upright
        return bool(R[2, 2] < 0.5)

    def _recover_from_fall(self) -> None:
        """Teleport robot back to a standing pose above its current XY position."""
        pos, quat = self._policy.robot.get_world_pose()
        # Preserve current yaw, reset pitch and roll
        R = quat_to_rot_matrix(quat)
        yaw = math.atan2(R[1, 0], R[0, 0])
        cy, sy = math.cos(yaw), math.sin(yaw)
        R_upright = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        upright_quat = rot_matrix_to_quat(R_upright)
        recovery_pos = np.array([float(pos[0]), float(pos[1]), float(max(pos[2], 0.0)) + 2.0])
        self._policy.robot.set_world_pose(position=recovery_pos, orientation=upright_quat)
        # Reset joint positions and velocities to default standing pose
        try:
            n = len(self._policy.default_pos)
            self._policy.robot.set_joint_positions(self._policy.default_pos)
            self._policy.robot.set_joint_velocities(np.zeros(n))
            self._policy.robot.set_linear_velocity(np.zeros(3))
            self._policy.robot.set_angular_velocity(np.zeros(3))
        except Exception:
            pass
        # Reset RL policy internal state so it restarts cleanly
        self._policy._previous_action = np.zeros(12)
        self._policy._policy_counter = 0
        self._velocity_cmd = np.zeros(3)
        self._target_heading = None
        self._recovery_cooldown = 150  # ~0.75 s at 200 Hz — let robot stabilize before re-checking
        print(f"[UGV] Fall detected — recovering at ({pos[0]:.1f}, {pos[1]:.1f})")

    def _update_camera_pose(self) -> None:
        """Move camera (and lidar if enabled) prim to track the robot's body pose."""
        pos, quat = self._policy.robot.get_world_pose()
        R = quat_to_rot_matrix(quat)
        cam_pos = pos + R @ _CAM_OFFSET_BODY
        cam_quat = rot_matrix_to_quat(R @ _R_ALIGN)
        self._cam_world_pos = cam_pos
        self._cam_world_quat = cam_quat
        self._camera.set_world_pose(position=cam_pos, orientation=cam_quat)
        if self._lidar is not None:
            lidar_pos = pos + R @ _LIDAR_OFFSET_BODY
            self._lidar.set_world_pose(position=lidar_pos, orientation=quat)
