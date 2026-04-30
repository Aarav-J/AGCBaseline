"""
Processes robot camera frames using Grounding DINO to produce world-space detections.

Load FrameProcessor once at startup; call process() each perception tick.
No isaacim imports — safe to run in the mission process separate from sim.py.
"""

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

GDINO_MODEL_ID = "IDEA-Research/grounding-dino-base"

# Camera intrinsics for 640×480, 8mm focal length, 20.955mm horizontal aperture
# fx = (8.0 / 20.955) * 640 ≈ 244.5 px; square pixels → fy = fx
_FX = 244.5
_FY = 244.5
_CX = 320.0
_CY = 240.0

# Sample depth near the bottom of the detection box (ground contact point)
_ANCHOR_INSET_FRAC = 0.08

# Static vocabulary — outdoor navigation + common urban objects
NAVIGATION_LABELS = (
    "tree . building . structure . church . vehicle . car . truck . "
    "person . road . path . wall . fence . rock . water . bush . "
    "trash can . garbage bin . bin . dumpster . container . barrel . "
    "bench . sign . pole . hydrant . mailbox ."
)


class FrameProcessor:
    """Load GDINO once; project 2D detections to world coordinates via depth."""

    def __init__(self, labels: str = NAVIGATION_LABELS, threshold: float = 0.2):
        self.threshold = threshold
        self.labels = labels.lower().strip()
        if not self.labels.endswith("."):
            self.labels += "."
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[FrameProcessor] Loading GDINO on {self._device}...")
        self._processor = AutoProcessor.from_pretrained(GDINO_MODEL_ID)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            GDINO_MODEL_ID
        ).to(self._device)
        print("[FrameProcessor] Ready.")

    def process(
        self,
        rgb_np: np.ndarray,       # (H, W, 3|4) uint8
        depth_np: "np.ndarray | None",  # (H, W) float32 meters; None → skip projection
        cam_pos: np.ndarray,      # (3,) world position
        cam_quat: np.ndarray,     # (4,) [w,x,y,z] world orientation
    ) -> list:
        """
        Returns list of (world_x, world_y, label, confidence).
        Detections with no valid depth are dropped.
        """
        if rgb_np.ndim == 3 and rgb_np.shape[2] == 4:
            rgb_np = rgb_np[:, :, :3]

        image = Image.fromarray(rgb_np.astype(np.uint8))
        h, w = rgb_np.shape[:2]

        inputs = self._processor(
            images=image, text=self.labels, return_tensors="pt"
        ).to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs)

        # transformers <4.43 uses box_threshold/text_threshold; newer versions use threshold
        try:
            results = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=self.threshold,
                text_threshold=self.threshold,
                target_sizes=[(h, w)],
            )[0]
        except TypeError:
            results = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=self.threshold,
                target_sizes=[(h, w)],
            )[0]

        boxes = results["boxes"].cpu().tolist()
        labels = results["labels"]
        scores = results["scores"].cpu().tolist()

        R_cam = _quat_to_rot_matrix(cam_quat)
        detections = []

        for box, label, score in zip(boxes, labels, scores):
            x0, y0, x1, y1 = box
            box_h = max(1.0, y1 - y0)
            anchor_u = (x0 + x1) / 2.0
            anchor_v = y1 - _ANCHOR_INSET_FRAC * box_h

            if depth_np is None:
                continue
            d = _sample_depth(depth_np, anchor_u, anchor_v)
            if d is None or d < 0.1 or not np.isfinite(d):
                continue

            # Isaac Sim camera: looks along local -Z
            X_cam = (anchor_u - _CX) / _FX * d
            Y_cam = -(anchor_v - _CY) / _FY * d
            Z_cam = -d

            P_world = R_cam @ np.array([X_cam, Y_cam, Z_cam]) + cam_pos
            detections.append((float(P_world[0]), float(P_world[1]), str(label), float(score)))

        return detections


def _sample_depth(depth: np.ndarray, u: float, v: float, window: int = 5) -> "float | None":
    """Median depth in a small neighborhood around pixel (u, v). Returns None if invalid."""
    h, w = depth.shape
    ui, vi = int(round(u)), int(round(v))
    r = window // 2
    u0 = max(0, ui - r);  u1 = min(w, ui + r + 1)
    v0 = max(0, vi - r);  v1 = min(h, vi + r + 1)
    patch = depth[v0:v1, u0:u1]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def _quat_to_rot_matrix(q: np.ndarray) -> np.ndarray:
    """Quaternion [w, x, y, z] → 3×3 rotation matrix. No isaacim dependency."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - w*z),   2*(x*z + w*y)],
        [  2*(x*y + w*z), 1 - 2*(x*x + z*z),   2*(y*z - w*x)],
        [  2*(x*z - w*y),   2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])
