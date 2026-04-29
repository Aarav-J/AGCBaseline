"""
Live camera viewer for HCRA.

Import and call update() each step from sim.py, or run standalone
by importing api from the running sim namespace.

Usage in sim.py — add after api is created:
    from camera_viewer import CameraViewer
    viewer = CameraViewer(api, save_dir=None)   # or save_dir="/tmp/hcra_frames"

Then inside the main while loop:
    viewer.update()
"""

import numpy as np

try:
    import matplotlib
    matplotlib.use("TkAgg")  # works on most Linux desktops; try "Qt5Agg" if TkAgg fails
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


class CameraViewer:
    """
    Shows UAV and UGV camera feeds in a live matplotlib window,
    and optionally saves frames to disk.

    Call viewer.update() once per render step (not every physics step —
    rendering at 20-30 fps is enough).
    """

    def __init__(self, api, fps: int = 20, save_dir: str | None = None):
        self._api = api
        self._period = max(1, int(50 / fps))  # assuming 50 Hz render rate
        self._tick = 0
        self._save_dir = save_dir
        self._frame_idx = 0

        if save_dir:
            import os
            os.makedirs(save_dir, exist_ok=True)

        if _HAS_MPL:
            plt.ion()
            self._fig, self._axes = plt.subplots(1, 2, figsize=(12, 5))
            self._fig.suptitle("HCRA Camera Feeds")
            self._axes[0].set_title("UAV (forward)")
            self._axes[1].set_title("UGV / Spot (forward)")
            for ax in self._axes:
                ax.axis("off")
            # Placeholder images
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            self._im_uav = self._axes[0].imshow(blank)
            self._im_ugv = self._axes[1].imshow(blank)
            plt.tight_layout()
            plt.pause(0.001)

    def update(self) -> None:
        self._tick += 1
        if self._tick % self._period != 0:
            return

        uav_frame = self._api.get_camera_frame("uav")
        ugv_frame = self._api.get_camera_frame("ugv")

        if uav_frame is None and ugv_frame is None:
            return

        if _HAS_MPL:
            self._update_mpl(uav_frame, ugv_frame)

        if _HAS_CV2:
            self._update_cv2(uav_frame, ugv_frame)

        if self._save_dir:
            self._save_frames(uav_frame, ugv_frame)

        self._frame_idx += 1

    # ── Backends ─────────────────────────────────────────────────────────────────

    def _update_mpl(self, uav_frame, ugv_frame):
        if uav_frame is not None:
            self._im_uav.set_data(uav_frame[:, :, :3])
        if ugv_frame is not None:
            self._im_ugv.set_data(ugv_frame[:, :, :3])
        self._fig.canvas.draw_idle()
        plt.pause(0.001)

    def _update_cv2(self, uav_frame, ugv_frame):
        if uav_frame is not None:
            bgr = cv2.cvtColor(uav_frame[:, :, :3], cv2.COLOR_RGB2BGR)
            cv2.imshow("UAV camera", bgr)
        if ugv_frame is not None:
            bgr = cv2.cvtColor(ugv_frame[:, :, :3], cv2.COLOR_RGB2BGR)
            cv2.imshow("UGV camera", bgr)
        cv2.waitKey(1)

    def _save_frames(self, uav_frame, ugv_frame):
        import os
        if uav_frame is not None:
            path = os.path.join(self._save_dir, f"uav_{self._frame_idx:06d}.png")
            _save_png(uav_frame, path)
        if ugv_frame is not None:
            path = os.path.join(self._save_dir, f"ugv_{self._frame_idx:06d}.png")
            _save_png(ugv_frame, path)


def _save_png(rgba: np.ndarray, path: str) -> None:
    if _HAS_CV2:
        bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, bgr)
    elif _HAS_MPL:
        import matplotlib.pyplot as plt
        plt.imsave(path, rgba[:, :, :3])
