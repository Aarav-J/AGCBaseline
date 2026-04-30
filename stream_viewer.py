"""
stream_viewer.py — Live camera + depth viewer for HCRA.

Four panels in one window:
    [UAV Camera]   [UGV Camera]
    [UAV Depth]    [UGV Depth]

Depth is a float32 (H, W) image in metres, pixel-aligned with the color camera
above it — same FOV, consistent H×W every frame, zero variability.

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

DEPTH_MIN, DEPTH_MAX = 0.0, 50.0   # metres for colormap clipping
CAM_INTERVAL   = 0.2               # seconds between camera fetches
DEPTH_INTERVAL = 0.05              # seconds between depth fetches (~20 Hz)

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


# ── Figure ────────────────────────────────────────────────────────────────────
_blank_rgb   = np.zeros((480, 640, 3), dtype=np.uint8)
_blank_depth = np.zeros((480, 640), dtype=np.float32)

fig = plt.figure(figsize=(14, 9))
fig.suptitle("HCRA Live Stream", fontsize=12, fontweight="bold")

ax_uav_cam   = fig.add_subplot(2, 2, 1)
ax_ugv_cam   = fig.add_subplot(2, 2, 2)
ax_uav_depth = fig.add_subplot(2, 2, 3)
ax_ugv_depth = fig.add_subplot(2, 2, 4)

for ax in (ax_uav_cam, ax_ugv_cam, ax_uav_depth, ax_ugv_depth):
    ax.axis("off")

img_uav_cam   = ax_uav_cam.imshow(_blank_rgb,   aspect="auto")
img_ugv_cam   = ax_ugv_cam.imshow(_blank_rgb,   aspect="auto")

_norm  = mcolors.Normalize(vmin=DEPTH_MIN, vmax=DEPTH_MAX)
_cmap  = plt.cm.plasma
img_uav_depth = ax_uav_depth.imshow(_blank_depth, aspect="auto",
                                     cmap=_cmap, norm=_norm)
img_ugv_depth = ax_ugv_depth.imshow(_blank_depth, aspect="auto",
                                     cmap=_cmap, norm=_norm)

ax_uav_cam.set_title("UAV Camera  (waiting…)")
ax_ugv_cam.set_title("UGV Camera  (waiting…)")
ax_uav_depth.set_title("UAV Depth  (waiting…)")
ax_ugv_depth.set_title("UGV Depth  (waiting…)")

sm = plt.cm.ScalarMappable(cmap=_cmap, norm=_norm)
sm.set_array([])
fig.colorbar(sm, ax=[ax_uav_depth, ax_ugv_depth], shrink=0.8, label="depth (m)")

plt.tight_layout()
plt.ion()
plt.show()


# ── Helpers ───────────────────────────────────────────────────────────────────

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


def update_depth(img_obj, ax, data, label: str) -> None:
    if data is None:
        return
    depth = np.array(data, dtype=np.float32)
    if depth.ndim != 2:
        return
    img_obj.set_data(depth)
    img_obj.set_extent([0, depth.shape[1], depth.shape[0], 0])
    ax.set_title(f"{label} Depth  {depth.shape[1]}×{depth.shape[0]}  "
                 f"(med {np.nanmedian(depth):.1f} m)")


# ── Main loop ─────────────────────────────────────────────────────────────────
print("[viewer] Streaming — close window or Ctrl-C to stop.\n")

_last_cam   = 0.0
_last_depth = 0.0

try:
    while plt.fignum_exists(fig.number):
        now = time.monotonic()
        redraw = False

        if now - _last_depth >= DEPTH_INTERVAL:
            update_depth(img_uav_depth, ax_uav_depth,
                         request({"cmd": "get_depth_frame", "agent": "uav"}), "UAV")
            update_depth(img_ugv_depth, ax_ugv_depth,
                         request({"cmd": "get_depth_frame", "agent": "ugv"}), "UGV")
            _last_depth = now
            redraw = True

        if now - _last_cam >= CAM_INTERVAL:
            update_camera(img_uav_cam, ax_uav_cam,
                          request({"cmd": "get_camera_frame", "agent": "uav"}), "UAV")
            update_camera(img_ugv_cam, ax_ugv_cam,
                          request({"cmd": "get_camera_frame", "agent": "ugv"}), "UGV")
            _last_cam = now
            redraw = True

        if redraw:
            fig.canvas.draw_idle()

        plt.pause(0.01)

except KeyboardInterrupt:
    pass

print("[viewer] Closed.")
