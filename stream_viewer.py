"""
stream_viewer.py — Live camera + LiDAR viewer for HCRA.

Four panels in one window:
    [UAV Camera]   [UGV Camera]
    [UAV LiDAR]    [UGV LiDAR]

LiDAR requires sim to be started with --lidar flag:
    ./python.sh /home/mihir/Data/hcra/sim.py --lidar

Points are accumulated across ~250 ms (2-3 full rotations at 10 Hz) then the
complete 360° scan is drawn and the buffer resets.

Run while sim.py is active:
    python3 /home/mihir/Data/hcra/stream_viewer.py

Dependencies:
    sudo apt install python3-zmq python3-numpy python3-matplotlib
"""

import sys
import time

try:
    import zmq
except ImportError:
    sys.exit("pyzmq missing: sudo apt install python3-zmq")

try:
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
except ImportError as e:
    sys.exit(f"Missing dependency: {e}\nRun: sudo apt install python3-numpy python3-matplotlib")

# ── Config ────────────────────────────────────────────────────────────────────
PORT           = 5556
ZMQ_TIMEOUT_MS = 1500

LIDAR_KEY = "IsaacExtractRTXSensorPointCloudNoAccumulator"

ACCUMULATE_SECS = 0.25   # collect sectors for ~250 ms, then redraw full 360°
MAX_BUFFER_PTS  = 80_000  # safety cap per agent

Z_MIN, Z_MAX  = -5.0, 30.0   # colormap depth range (metres)
LIDAR_RANGE   = 50.0          # scatter axis ±range (metres)

CAM_INTERVAL   = 0.2    # seconds between camera fetches
LIDAR_INTERVAL = 0.02   # seconds between lidar fetches (~50 Hz)

# ── ZMQ ───────────────────────────────────────────────────────────────────────
ctx  = zmq.Context()
sock = ctx.socket(zmq.REQ)
sock.setsockopt(zmq.RCVTIMEO, ZMQ_TIMEOUT_MS)
sock.connect(f"tcp://localhost:{PORT}")
print(f"[viewer] Connected to sim on tcp://localhost:{PORT}")


def request(cmd_dict: dict):
    try:
        sock.send_json(cmd_dict)
        resp = sock.recv_json()
        if resp.get("ok"):
            return resp["result"]
        print(f"[viewer] Server error: {resp.get('error')}")
    except zmq.ZMQError as e:
        print(f"[viewer] ZMQ: {e}")
    return None


# ── LiDAR accumulation buffers ────────────────────────────────────────────────
_bufs = {
    "uav": {"pts": np.empty((0, 3), dtype=np.float32), "start": 0.0},
    "ugv": {"pts": np.empty((0, 3), dtype=np.float32), "start": 0.0},
}


def accumulate(agent: str, new_pts: np.ndarray) -> "np.ndarray | None":
    """Append new_pts; return full buffer when ACCUMULATE_SECS has elapsed."""
    buf = _bufs[agent]
    now = time.monotonic()
    if buf["pts"].shape[0] == 0:
        buf["start"] = now
    buf["pts"] = np.concatenate([buf["pts"], new_pts], axis=0)
    if buf["pts"].shape[0] > MAX_BUFFER_PTS:
        buf["pts"] = buf["pts"][-MAX_BUFFER_PTS:]
    if (now - buf["start"]) >= ACCUMULATE_SECS:
        result = buf["pts"].copy()
        buf["pts"] = np.empty((0, 3), dtype=np.float32)
        buf["start"] = now
        return result
    return None


# ── Figure ────────────────────────────────────────────────────────────────────
_blank = np.zeros((480, 640, 3), dtype=np.uint8)

fig = plt.figure(figsize=(14, 9))
fig.suptitle("HCRA Live Stream", fontsize=12, fontweight="bold")

ax_uav_cam   = fig.add_subplot(2, 2, 1)
ax_ugv_cam   = fig.add_subplot(2, 2, 2)
ax_uav_lidar = fig.add_subplot(2, 2, 3)
ax_ugv_lidar = fig.add_subplot(2, 2, 4)

for ax in (ax_uav_cam, ax_ugv_cam):
    ax.axis("off")

img_uav = ax_uav_cam.imshow(_blank, aspect="auto")
img_ugv = ax_ugv_cam.imshow(_blank, aspect="auto")
ax_uav_cam.set_title("UAV Camera  (waiting…)")
ax_ugv_cam.set_title("UGV Camera  (waiting…)")

_norm = mcolors.Normalize(vmin=Z_MIN, vmax=Z_MAX)
_cmap = plt.cm.viridis

for ax, title in [(ax_uav_lidar, "UAV LiDAR  (collecting…)"),
                  (ax_ugv_lidar, "UGV LiDAR  (collecting…)")]:
    ax.set_title(title)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_xlim(-LIDAR_RANGE, LIDAR_RANGE)
    ax.set_ylim(-LIDAR_RANGE, LIDAR_RANGE)
    ax.set_aspect("equal")
    ax.set_facecolor("#111111")
    ax.grid(True, linewidth=0.4, alpha=0.4)

sm = plt.cm.ScalarMappable(cmap=_cmap, norm=_norm)
sm.set_array([])
fig.colorbar(sm, ax=[ax_uav_lidar, ax_ugv_lidar], shrink=0.8, label="Z height (m)")

plt.tight_layout()
plt.ion()
plt.show()


# ── Helpers ───────────────────────────────────────────────────────────────────
_key_warned = False


def _extract_points(pts_raw) -> "np.ndarray | None":
    global _key_warned
    if isinstance(pts_raw, dict):
        for key in ("data", "points", "point_cloud"):
            if key in pts_raw:
                pts_raw = pts_raw[key]
                break
        else:
            if not _key_warned:
                print(f"[viewer] Unknown annotator dict keys: {list(pts_raw.keys())}")
                _key_warned = True
            return None
    if not pts_raw:
        return None
    pts = np.array(pts_raw, dtype=np.float32)
    if pts.ndim == 1:
        if pts.size % 3 != 0:
            return None
        pts = pts.reshape(-1, 3)
    if pts.ndim != 2 or pts.shape[1] < 3:
        return None
    return pts[:, :3]


def update_camera(img_obj, ax, data, label: str) -> None:
    if data is None:
        return
    arr = np.array(data, dtype=np.uint8)
    if arr.ndim != 3:
        return
    rgb = arr[..., :3]
    img_obj.set_data(rgb)
    img_obj.set_extent([0, rgb.shape[1], rgb.shape[0], 0])
    ax.set_title(f"{label} Camera  {rgb.shape[1]}×{rgb.shape[0]}")


def redraw_lidar(ax, pts: np.ndarray, label: str) -> None:
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    ax.cla()
    ax.scatter(x, y, c=z, cmap=_cmap, norm=_norm, s=1, linewidths=0)
    ax.set_title(f"{label} LiDAR  {len(pts):,} pts  (360°)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_xlim(-LIDAR_RANGE, LIDAR_RANGE)
    ax.set_ylim(-LIDAR_RANGE, LIDAR_RANGE)
    ax.set_aspect("equal")
    ax.set_facecolor("#111111")
    ax.grid(True, linewidth=0.4, alpha=0.4)


# ── Main loop ─────────────────────────────────────────────────────────────────
print("[viewer] Streaming — close window or Ctrl-C to stop.")
print("[viewer] LiDAR panels require sim started with --lidar\n")

_last_cam   = 0.0
_last_lidar = 0.0

try:
    while plt.fignum_exists(fig.number):
        now = time.monotonic()
        redraw = False

        if now - _last_lidar >= LIDAR_INTERVAL:
            for agent, ax in (("uav", ax_uav_lidar), ("ugv", ax_ugv_lidar)):
                raw = request({"cmd": "get_lidar_frame", "agent": agent})
                if raw and isinstance(raw, dict):
                    pts_raw = raw.get(LIDAR_KEY)
                    if pts_raw is not None:
                        pts = _extract_points(pts_raw)
                        if pts is not None and len(pts) > 0:
                            full_scan = accumulate(agent, pts)
                            if full_scan is not None:
                                redraw_lidar(ax, full_scan, agent.upper())
                                redraw = True
            _last_lidar = now

        if now - _last_cam >= CAM_INTERVAL:
            update_camera(img_uav, ax_uav_cam,
                          request({"cmd": "get_camera_frame", "agent": "uav"}), "UAV")
            update_camera(img_ugv, ax_ugv_cam,
                          request({"cmd": "get_camera_frame", "agent": "ugv"}), "UGV")
            _last_cam = now
            redraw = True

        if redraw:
            fig.canvas.draw_idle()

        plt.pause(0.01)

except KeyboardInterrupt:
    pass

print("[viewer] Closed.")
