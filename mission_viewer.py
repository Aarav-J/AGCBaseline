"""
HCRA Mission Dashboard — 2×2 live matplotlib viewer.

Layout:
  [UAV SOG]        [UGV SOG]
  [UAV camera+det] [UGV camera+det]

Reads fixed-path files written by the agent processes:
  {agent_dir}/latest_sog.png        — refreshed each SOG save
  {agent_dir}/latest_annotated.jpg  — refreshed every perception tick

Call run_viewer_loop() from the mission_main.py main thread.
It blocks until stop_event is set, all agent processes exit, or the
window is closed by the user.
"""

import os
import time
import threading

import numpy as np

try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False

try:
    from PIL import Image
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


# ── Helpers ───────────────────────────────────────────────────────────────────

def _try_load(path: str):
    """Load an image file as an RGB uint8 numpy array. Returns None on any failure."""
    if not _HAS_PIL:
        return None
    try:
        img = Image.open(path).convert("RGB")
        return np.array(img)
    except Exception:
        return None


def _blank(h: int, w: int, fill: int = 20) -> np.ndarray:
    a = np.full((h, w, 3), fill, dtype=np.uint8)
    return a


# ── Main entry point ──────────────────────────────────────────────────────────

def run_viewer_loop(
    uav_dir: str,
    ugv_dir: str,
    stop_event: threading.Event,
    procs: dict | None = None,
    poll_s: float = 0.5,
) -> None:
    """
    Run the live 4-panel dashboard in the calling (main) thread.

    Blocks until:
      - stop_event is set (done signal or Ctrl+C from caller), OR
      - all entries in procs have exited (agents finished normally), OR
      - the matplotlib window is closed by the user.

    Falls back to a plain sleep loop if matplotlib/PIL are unavailable.
    """
    if not _HAS_MPL or not _HAS_PIL:
        _fallback_wait(stop_event, procs)
        return

    plt.ion()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("HCRA Mission Dashboard", fontsize=13, fontweight="bold")

    axes[0, 0].set_title("UAV — Semantic Occupancy Grid", fontsize=10)
    axes[1, 0].set_title("UAV — Camera  (GDINO detections)", fontsize=10)
    axes[0, 1].set_title("UGV — Semantic Occupancy Grid", fontsize=10)
    axes[1, 1].set_title("UGV — Camera  (GDINO detections)", fontsize=10)

    for ax in axes.flat:
        ax.axis("off")

    im_uav_sog = axes[0, 0].imshow(_blank(400, 400), aspect="auto")
    im_uav_cam = axes[1, 0].imshow(_blank(480, 640, fill=0), aspect="auto")
    im_ugv_sog = axes[0, 1].imshow(_blank(400, 400), aspect="auto")
    im_ugv_cam = axes[1, 1].imshow(_blank(480, 640, fill=0), aspect="auto")

    plt.tight_layout()
    plt.pause(0.001)

    sources = [
        (im_uav_sog, os.path.join(uav_dir, "latest_sog.png")),
        (im_uav_cam, os.path.join(uav_dir, "latest_annotated.jpg")),
        (im_ugv_sog, os.path.join(ugv_dir, "latest_sog.png")),
        (im_ugv_cam, os.path.join(ugv_dir, "latest_annotated.jpg")),
    ]
    mtimes = {path: 0.0 for _, path in sources}

    while not stop_event.is_set():
        # Check if all agent processes have exited
        if procs and all(p.poll() is not None for p in procs.values()):
            print("\n[Main] All agent processes exited.")
            break

        # Check if the window has been closed by the user
        if not plt.fignum_exists(fig.number):
            print("\n[Main] Viewer window closed.")
            stop_event.set()
            break

        changed = False
        for im, path in sources:
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            if mtime > mtimes[path]:
                mtimes[path] = mtime
                arr = _try_load(path)
                if arr is not None:
                    im.set_data(arr)
                    changed = True

        if changed:
            fig.canvas.draw_idle()

        try:
            plt.pause(poll_s)
        except Exception:
            break

    plt.close(fig)


def _fallback_wait(stop_event: threading.Event, procs: dict | None) -> None:
    while not stop_event.is_set():
        if procs and all(p.poll() is not None for p in procs.values()):
            print("\n[Main] All agent processes exited.")
            break
        time.sleep(1.0)
