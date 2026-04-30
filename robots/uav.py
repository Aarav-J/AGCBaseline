"""
UAV (Quadcopter) wrapper for HCRA.

Loads the Isaac Sim generic quadcopter USD, attaches a forward-facing camera
and a 3D rotating LiDAR, and runs a cascaded PD position+attitude controller
that applies world-frame forces and body-frame torques via the PhysX DC interface.

Controller design (standard cascaded UAV):
  Outer loop:  position error → desired thrust vector
               F_des = m * (Kp_pos*(p_des-p) + Kd_pos*(v_des-v)) + m*g*z_hat
  Inner loop:  derive desired attitude from thrust vector, compute attitude error,
               apply corrective torques
  Both applied as a single Force + Torque call each physics step.

Camera + LiDAR:
  Both are world-level prims updated each step to track the UAV's pose.
  Camera faces forward along the UAV's +X body axis (gimbal-stabilized).
  LiDAR is 6 cm lateral from the camera for spatial correlation.
"""

import numpy as np
import isaacsim.core.utils.numpy.rotations as rot_utils
from isaacsim.core.utils.rotations import quat_to_rot_matrix
from isaacsim.core.utils.prims import define_prim
from isaacsim.sensors.camera import Camera
from isaacsim.sensors.rtx import LidarRtx
from isaacsim.storage.native import get_assets_root_path

# Camera looks forward: Isaac Sim cameras look along local -Z;
# rotate Y by -90° so local -Z aligns with body +X.
_CAM_ORIENTATION   = rot_utils.euler_angles_to_quats(np.array([0.0, -90.0, 0.0]), degrees=True)
_CAM_OFFSET_BODY   = np.array([0.15, 0.00, 0.0])  # 15cm forward from body center
_LIDAR_OFFSET_BODY = np.array([0.15, 0.06, 0.0])  # same X, 6cm lateral from camera

# Physical parameters — tune to match quadcopter.usd mass
_MASS_KG = 1.5
_GRAVITY = 9.81

# Position PD gains
_KP_POS = np.array([2.0, 2.0, 3.0])   # [x, y, z]
_KD_POS = np.array([1.2, 1.2, 1.5])

# Attitude PD gains (roll, pitch, yaw)
_KP_ATT = np.array([8.0, 8.0, 4.0])
_KD_ATT = np.array([2.0, 2.0, 1.0])

# Limits
_MAX_TILT_RAD = np.deg2rad(30.0)   # max roll/pitch
_MAX_THRUST = _MASS_KG * _GRAVITY * 2.5
_MAX_TORQUE = 5.0  # Nm per axis


class UAV:
    """Generic quadcopter UAV with cascaded PD control and forward camera."""

    TARGET_HEIGHT = 25.0  # meters — fixed cruise altitude

    def __init__(
        self,
        prim_path: str = "/World/UAV",
        name: str = "uav",
        position: np.ndarray | None = None,
        camera_resolution: tuple[int, int] = (640, 480),
        camera_freq: int = 30,
        enable_lidar: bool = False,
        enable_depth: bool = False,
    ):
        self.name = name
        self.prim_path = prim_path

        spawn_pos = position if position is not None else np.array([0.0, 5.0, self.TARGET_HEIGHT])

        # Load quadcopter USD into the stage
        assets_root = get_assets_root_path()
        usd_path = assets_root + "/Isaac/Robots/IsaacSim/Quadcopter/quadcopter.usd"
        prim = define_prim(prim_path, "Xform")
        prim.GetReferences().AddReference(usd_path)

        # Set initial position via USD transform
        from pxr import UsdGeom, Gf
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(*spawn_pos.tolist()))

        # RigidPrim view for state queries and force application.
        # Wraps a single prim; state methods return (N,3)/(N,4) — we index [0].
        from isaacsim.core.prims import RigidPrim
        self._rigid = RigidPrim(prim_paths_expr=prim_path, name=name)

        # Camera — world-level prim updated each step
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

        # Controller state
        self._target_pos = spawn_pos.copy()
        self._target_pos[2] = self.TARGET_HEIGHT
        self._target_vel = np.zeros(3)

        # Gimbal state (angles in radians, relative to horizon)
        self._gimbal_pan = 0.0   # yaw offset  (+ = left)
        self._gimbal_tilt = -90.0  # pitch offset (+ = down)
        self._gimbal_roll = 0.0  # roll offset  (+ = clockwise from behind)

        # Cached camera world pose (updated each step after settle)
        self._cam_world_pos: np.ndarray = spawn_pos + _CAM_OFFSET_BODY
        self._cam_world_quat: np.ndarray = _CAM_ORIENTATION.copy()

        self._initialized = False
        self._settle_steps = 0

    # ── Lifecycle ────────────────────────────────────────────────────────────────

    def initialize(self) -> None:
        """Call once after world.reset()."""
        self._rigid.initialize()  # initializes the physics tensor view
        self._camera.initialize()
        self._camera.set_focal_length(0.8)  # 8 mm
        if self._enable_depth:
            self._camera.add_distance_to_image_plane_to_frame()
        if self._lidar is not None:
            self._lidar.initialize()
            self._lidar.attach_annotator("IsaacExtractRTXSensorPointCloudNoAccumulator")
        self._initialized = True
        self._settle_steps = 0

    def step(self, dt: float) -> None:
        """Apply control forces and update camera each physics step."""
        if not self._initialized:
            return
        self._apply_control()
        self._settle_steps += 1
        if self._settle_steps > 5:
            self._update_camera_pose()

    # ── Commands ─────────────────────────────────────────────────────────────────

    def set_target_position(self, x: float, y: float, z: float | None = None) -> None:
        """
        Set the UAV's position setpoint.
        Z defaults to TARGET_HEIGHT if not specified.
        Called by EGOPlannerLite.get_next_setpoint() or orchestrator directly.
        """
        self._target_pos[0] = x
        self._target_pos[1] = y
        self._target_pos[2] = z if z is not None else self.TARGET_HEIGHT

    def set_target_position_array(self, pos: np.ndarray) -> None:
        self._target_pos = np.asarray(pos, dtype=float).copy()
        self._target_pos[2] = self.TARGET_HEIGHT  # enforce altitude

    def set_target_velocity(self, vel: np.ndarray) -> None:
        """Feed-forward velocity for smoother trajectory tracking."""
        self._target_vel = np.asarray(vel, dtype=float)[:3].copy()

    def stop(self) -> None:
        """Hold current position."""
        pos = self.get_position()
        self.set_target_position(pos[0], pos[1])
        self._target_vel = np.zeros(3)

    def set_gimbal(self, pan_deg: float = 0.0, tilt_deg: float = 0.0, roll_deg: float = 0.0) -> None:
        """
        Set gimbal camera angles relative to the horizon.

        The gimbal compensates for UAV pitch/roll so the camera stays level,
        while tracking UAV yaw. Offsets are applied on top of that stable base.

        Args:
            pan_deg:  Yaw offset in degrees.  + = pan left,  - = pan right.
            tilt_deg: Pitch offset in degrees. + = tilt down, - = tilt up.
            roll_deg: Roll offset in degrees.  + = clockwise (from behind).
        """
        self._gimbal_pan = np.deg2rad(pan_deg)
        self._gimbal_tilt = np.deg2rad(tilt_deg)
        self._gimbal_roll = np.deg2rad(roll_deg)

    def get_gimbal(self) -> dict:
        return {
            "pan_deg": float(np.rad2deg(self._gimbal_pan)),
            "tilt_deg": float(np.rad2deg(self._gimbal_tilt)),
            "roll_deg": float(np.rad2deg(self._gimbal_roll)),
        }

    # ── State queries ─────────────────────────────────────────────────────────────

    def get_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns (position [3], quaternion [4]) in world frame."""
        positions, orientations = self._rigid.get_world_poses()
        return positions[0], orientations[0]

    def get_position(self) -> np.ndarray:
        return self._rigid.get_world_poses()[0][0]

    def get_linear_velocity(self) -> np.ndarray:
        return self._rigid.get_linear_velocities()[0]

    def get_angular_velocity(self) -> np.ndarray:
        return self._rigid.get_angular_velocities()[0]

    def get_camera_frame(self) -> np.ndarray | None:
        """Returns RGBA uint8 array (H, W, 4), or None if not ready."""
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
        pos, quat = self.get_pose()  # uses corrected plural API internally
        return {
            "name": self.name,
            "type": "uav",
            "position": pos.tolist(),
            "orientation_quat": quat.tolist(),
            "target_position": self._target_pos.tolist(),
            "altitude_error": float(pos[2] - self.TARGET_HEIGHT),
        }

    # ── Control ──────────────────────────────────────────────────────────────────

    def _apply_control(self) -> None:
        """Cascaded PD: compute and apply force + torque to the rigid body."""
        positions, orientations = self._rigid.get_world_poses()
        pos, quat = positions[0], orientations[0]
        vel = self._rigid.get_linear_velocities()[0]
        ang_vel = self._rigid.get_angular_velocities()[0]
        R = quat_to_rot_matrix(quat)

        # ── Outer loop: position → desired thrust vector ──────────────────────
        pos_err = self._target_pos - pos
        vel_err = self._target_vel - vel

        # Desired acceleration in world frame
        a_des = _KP_POS * pos_err + _KD_POS * vel_err
        # Add gravity compensation → total force
        F_des = _MASS_KG * (a_des + np.array([0.0, 0.0, _GRAVITY]))

        # Clip total thrust magnitude
        thrust_mag = float(np.linalg.norm(F_des))
        if thrust_mag > _MAX_THRUST:
            F_des = F_des * (_MAX_THRUST / thrust_mag)

        # ── Inner loop: attitude → corrective torques ─────────────────────────
        # Desired z-axis of body frame = direction of desired thrust
        z_des = F_des / (np.linalg.norm(F_des) + 1e-8)
        z_cur = R[:, 2]

        # Attitude error: cross product gives rotation axis, dot gives cos(angle)
        att_err_axis = np.cross(z_cur, z_des)
        # att_err_axis is in world frame; convert to body frame for torque
        att_err_body = R.T @ att_err_axis

        # Yaw: keep current yaw (no yaw command)
        ang_vel_body = R.T @ ang_vel
        torque = _KP_ATT * att_err_body - _KD_ATT * ang_vel_body
        torque = np.clip(torque, -_MAX_TORQUE, _MAX_TORQUE)
        torque_world = R @ torque

        # ── Apply via RigidPrim ───────────────────────────────────────────────
        # apply_forces_and_torques_at_pos expects shape (1, 3)
        self._rigid.apply_forces_and_torques_at_pos(
            forces=F_des[None],        # (1, 3)
            torques=torque_world[None],  # (1, 3)
            is_global=True,
        )

    def _update_camera_pose(self) -> None:
        """Move camera (and lidar if enabled) to UAV body position with gimbal orientation."""
        pos, quat = self.get_pose()
        R = quat_to_rot_matrix(quat)
        cam_pos = pos + R @ _CAM_OFFSET_BODY
        cam_quat = self._gimbal_orientation(quat)
        self._cam_world_pos = cam_pos
        self._cam_world_quat = cam_quat
        self._camera.set_world_pose(position=cam_pos, orientation=cam_quat)
        if self._lidar is not None:
            lidar_pos = pos + R @ _LIDAR_OFFSET_BODY
            self._lidar.set_world_pose(position=lidar_pos, orientation=cam_quat)

    def _gimbal_orientation(self, uav_quat: np.ndarray) -> np.ndarray:
        """
        Compute the world-frame camera quaternion for a stabilized gimbal.

        Steps:
          1. Extract only the UAV yaw (ignore pitch/roll — those are compensated).
          2. Add pan offset to get total camera yaw.
          3. Apply tilt (Ry) and roll (Rx) offsets.
          4. Multiply by R_align (Ry(-90°)) so the camera looks along body +X
             by default (Isaac Sim cameras look along local -Z).
        """
        from isaacsim.core.utils.rotations import rot_matrix_to_quat

        R_uav = quat_to_rot_matrix(uav_quat)
        uav_yaw = np.arctan2(R_uav[1, 0], R_uav[0, 0])

        yaw = uav_yaw + self._gimbal_pan
        cy, sy = np.cos(yaw), np.sin(yaw)

        # tilt > 0 = nose down: negate to get rotation angle for Ry
        t = -self._gimbal_tilt
        ct, st = np.cos(t), np.sin(t)

        r = self._gimbal_roll
        cr, sr = np.cos(r), np.sin(r)

        Rz = np.array([[cy, -sy, 0.0], [sy,  cy, 0.0], [0.0, 0.0, 1.0]])
        Ry = np.array([[ct,  0.0,  st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr,  cr]])

        # Ry(-90°): maps camera local -Z → world +X (forward-facing)
        R_align = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])

        R_cam = Rz @ Ry @ Rx @ R_align
        return rot_matrix_to_quat(R_cam)
