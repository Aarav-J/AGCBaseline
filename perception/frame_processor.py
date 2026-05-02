"""
Processes robot camera frames using Grounding DINO to produce world-space detections.

Load FrameProcessor once at startup; call process() each perception tick.
No isaacim imports — safe to run in the mission process separate from sim.py.
"""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers.*")

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

GDINO_MODEL_ID = "IDEA-Research/grounding-dino-base"

# Camera intrinsics for 640×480, 8mm focal length, 20.955mm horizontal aperture
# fx = (8.0 / 20.955) * 640 ≈ 244.5 px; square pixels → fy = fx
_FX = 244.5
_FY = 244.5
_CX = 320.0
_CY = 240.0

# Inset (as fraction of bbox dim) when sampling depth — trims a margin to avoid
# bleed-over into background pixels at the bbox edge.
_DEPTH_BBOX_INSET_FRAC = 0.15

# Static vocabulary — outdoor navigation + common urban objects
NAVIGATION_LABELS = (
    "tree . church . vehicle . "
    "person . "
    "trash can . garbage bin . bin . dumpster . container . barrel . "
    "bench . sign . pole . hydrant . mailbox ."
)

# Box colour palette (cycles by detection index)
_PALETTE = [
    "#FF3333", "#33FF57", "#3385FF", "#FF9933",
    "#CC33FF", "#33FFEE", "#FF33CC", "#FFFF33",
]


def _iou(a: list, b: list) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _nms(
    boxes: list, labels: list, scores: list, iou_thresh: float = 0.45
) -> tuple[list, list, list]:
    """Suppress lower-confidence boxes that heavily overlap a higher-confidence one."""
    if len(boxes) <= 1:
        return boxes, labels, scores
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    keep: list[int] = []
    suppressed: set[int] = set()
    for i in order:
        if i in suppressed:
            continue
        keep.append(i)
        for j in order:
            if j != i and j not in suppressed:
                if _iou(boxes[i], boxes[j]) > iou_thresh:
                    suppressed.add(j)
    return [boxes[k] for k in keep], [labels[k] for k in keep], [scores[k] for k in keep]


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

    # ── Inference ──────────────────────────────────────────────────────────────

    def _infer(self, rgb_np: np.ndarray) -> tuple[list, list, list]:
        """Run GDINO on one frame. Returns (boxes, text_labels, scores)."""
        image = Image.fromarray(rgb_np.astype(np.uint8))
        h, w = rgb_np.shape[:2]

        inputs = self._processor(
            images=image, text=self.labels, return_tensors="pt"
        ).to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning,
                                    message=".*labels.*text_labels.*")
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

        boxes  = results["boxes"].cpu().tolist()
        labels = results.get("text_labels", results.get("labels", []))
        scores = results["scores"].cpu().tolist()

        # Drop detections with empty/whitespace labels (GDINO occasionally produces these)
        filtered = [(b, l, s) for b, l, s in zip(boxes, labels, scores)
                    if str(l).strip()]
        if filtered:
            boxes, labels, scores = zip(*filtered)
            boxes, labels, scores = list(boxes), list(labels), list(scores)
        else:
            boxes, labels, scores = [], [], []

        boxes, labels, scores = _nms(boxes, labels, scores)
        return boxes, labels, scores

    # ── World-space projection ─────────────────────────────────────────────────

    def process(
        self,
        rgb_np: np.ndarray,
        depth_np: "np.ndarray | None",
        cam_pos: np.ndarray,
        cam_quat: np.ndarray,
    ) -> list:
        """Returns list of (world_x, world_y, label, confidence)."""
        if rgb_np.ndim == 3 and rgb_np.shape[2] == 4:
            rgb_np = rgb_np[:, :, :3]
        boxes, labels, scores = self._infer(rgb_np)
        return self._project(boxes, labels, scores, depth_np, cam_pos, cam_quat)

    def process_annotated(
        self,
        rgb_np: np.ndarray,
        depth_np: "np.ndarray | None",
        cam_pos: np.ndarray,
        cam_quat: np.ndarray,
    ) -> tuple[list, Image.Image]:
        """Returns (detections, annotated_PIL_image).

        Same as process() but also returns a PIL image with bounding boxes drawn.
        """
        if rgb_np.ndim == 3 and rgb_np.shape[2] == 4:
            rgb_np = rgb_np[:, :, :3]
        boxes, labels, scores = self._infer(rgb_np)
        detections = self._project(boxes, labels, scores, depth_np, cam_pos, cam_quat)
        annotated  = self.draw_boxes(rgb_np, boxes, labels, scores)
        return detections, annotated

    def _project(
        self,
        boxes: list,
        labels: list,
        scores: list,
        depth_np: "np.ndarray | None",
        cam_pos: np.ndarray,
        cam_quat: np.ndarray,
    ) -> list:
        if depth_np is None:
            return []
        R_cam = _quat_to_rot_matrix(cam_quat)
        detections = []
        _debug_this_call = (not hasattr(self, "_proj_debug_count"))
        if _debug_this_call:
            self._proj_debug_count = 0
        self._proj_debug_count += 1
        _print_debug = (self._proj_debug_count % 10 == 1)  # every 10 calls

        for box, label, score in zip(boxes, labels, scores):
            x0, y0, x1, y1 = box
            box_w = max(1.0, x1 - x0)
            box_h = max(1.0, y1 - y0)

            # Sample MIN depth across the (slightly inset) bbox. The object is
            # always closer than the sky / background visible in its bbox, so the
            # minimum valid depth picks the object face regardless of whether the
            # camera tilts down (UAV) or forward (UGV).
            ix = _DEPTH_BBOX_INSET_FRAC * box_w
            iy = _DEPTH_BBOX_INSET_FRAC * box_h
            d  = _sample_min_depth(depth_np, x0 + ix, y0 + iy, x1 - ix, y1 - iy)
            if d is None or d < 0.1 or not np.isfinite(d):
                continue

            # Use bbox center for the backprojection ray direction.
            anchor_u = (x0 + x1) / 2.0
            anchor_v = (y0 + y1) / 2.0

            # Isaac Sim camera: looks along local -Z
            X_cam = (anchor_u - _CX) / _FX * d
            Y_cam = -(anchor_v - _CY) / _FY * d
            Z_cam = -d

            P_world = R_cam @ np.array([X_cam, Y_cam, Z_cam]) + cam_pos

            # Sanity check: valid world points must be above deep-underground level
            if P_world[2] < -3.0:
                if _print_debug:
                    print(f"[PROJ SKIP] label={label!r} P_world_z={P_world[2]:.1f} (below ground)")
                    _print_debug = False
                continue

            if _print_debug:
                look = R_cam @ np.array([0.0, 0.0, -1.0])
                print(
                    f"[PROJ DEBUG] label={label!r} anchor=({anchor_u:.0f},{anchor_v:.0f})"
                    f" depth={d:.3f}m  cam_pos=({cam_pos[0]:.1f},{cam_pos[1]:.1f},{cam_pos[2]:.1f})"
                    f"  look=({look[0]:.2f},{look[1]:.2f},{look[2]:.2f})"
                    f"  P_world=({P_world[0]:.1f},{P_world[1]:.1f},{P_world[2]:.1f})"
                )
                _print_debug = False  # only first det per 50-call window

            detections.append((float(P_world[0]), float(P_world[1]), str(label), float(score)))
        return detections

    # ── Visualisation ──────────────────────────────────────────────────────────

    @staticmethod
    def draw_boxes(
        rgb_np: np.ndarray,
        boxes: list,
        labels: list,
        scores: list,
    ) -> Image.Image:
        """Draw GDINO bounding boxes on the image. Returns a PIL Image."""
        img  = Image.fromarray(rgb_np.astype(np.uint8))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        except (OSError, IOError):
            font = ImageFont.load_default()

        for i, (box, label, score) in enumerate(zip(boxes, labels, scores)):
            colour = _PALETTE[i % len(_PALETTE)]
            x0, y0, x1, y1 = box
            draw.rectangle([x0, y0, x1, y1], outline=colour, width=2)
            text = f"{label} {score:.2f}"
            # Text background
            bbox = draw.textbbox((x0, y0 - 16), text, font=font)
            draw.rectangle(bbox, fill=colour)
            draw.text((x0, y0 - 16), text, fill="white", font=font)

        return img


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


def _sample_min_depth(
    depth: np.ndarray,
    x0: float, y0: float, x1: float, y1: float,
) -> "float | None":
    """Minimum finite positive depth within the pixel region [x0,x1) × [y0,y1).

    Using minimum instead of median picks the nearest surface inside the bbox,
    which corresponds to the actual object face rather than background / sky.
    """
    h, w = depth.shape
    u0 = max(0, int(np.floor(x0)))
    u1 = min(w, int(np.ceil(x1)))
    v0 = max(0, int(np.floor(y0)))
    v1 = min(h, int(np.ceil(y1)))
    if u1 <= u0 or v1 <= v0:
        return None
    patch = depth[v0:v1, u0:u1]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if valid.size == 0:
        return None
    return float(np.min(valid))


def _quat_to_rot_matrix(q: np.ndarray) -> np.ndarray:
    """Quaternion [w, x, y, z] → 3×3 rotation matrix. No isaacim dependency."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - w*z),   2*(x*z + w*y)],
        [  2*(x*y + w*z), 1 - 2*(x*x + z*z),   2*(y*z - w*x)],
        [  2*(x*z - w*y),   2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])
