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

# Static vocabulary — outdoor navigation + common urban objects.
# Includes generic structure synonyms ("building", "structure", "tower") so a
# placeholder asset that GDINO would not label "church" still gets detected
# as a salient structure that the planner can then approach.
NAVIGATION_LABELS = (
    "tree . church . building . structure . tower . vehicle . "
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
        Raw GDINO output is stashed on the instance (``self.last_raw``) for
        the eval harness to log per frame without changing the return type.
        """
        if rgb_np.ndim == 3 and rgb_np.shape[2] == 4:
            rgb_np = rgb_np[:, :, :3]
        boxes, labels, scores = self._infer(rgb_np)
        detections = self._project(boxes, labels, scores, depth_np, cam_pos, cam_quat)
        annotated  = self.draw_boxes(rgb_np, boxes, labels, scores)
        self.last_raw = [
            {"bbox": [float(v) for v in b], "label": str(l), "score": float(s)}
            for b, l, s in zip(boxes, labels, scores)
        ]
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
        """Project 2D detections to world coordinates.

        Strategy:
          1. If depth is available, take the MEDIAN finite depth inside the bbox
             (excluding sky/inf), backproject through the bbox-CENTER pixel, and
             then drop the result onto the world ground plane (z=0).  This works
             whether the object's base is in frame or clipped — the bbox centre
             is reliably on the object face for any framing.
          2. If depth is unavailable (or no valid samples), fall back to ground-
             plane ray intersection through the bbox-bottom-center pixel.

        The "drop to z=0" step assumes ground-attached objects, which matches
        every label in NAVIGATION_LABELS.
        """
        R_cam = _quat_to_rot_matrix(cam_quat)
        detections: list = []

        if not hasattr(self, "_proj_debug_count"):
            self._proj_debug_count = 0
        self._proj_debug_count += 1
        _print_debug = (self._proj_debug_count % 10 == 1)

        cam_z = float(cam_pos[2])

        for box, label, score in zip(boxes, labels, scores):
            x0, y0, x1, y1 = box
            cu = (x0 + x1) / 2.0
            cv = (y0 + y1) / 2.0

            P_world = None
            mode = "?"
            d = None

            # ---- Depth-based projection ----
            if depth_np is not None:
                d = _bbox_median_depth(depth_np, x0, y0, x1, y1)
                if d is not None and 0.1 < d < 500.0:
                    # Isaac camera convention: +X right, +Y down, look = -Z.
                    # No sign flip on Y_cam — pixels below the principal point
                    # project to world points "below" the optical axis.
                    X_cam = (cu - _CX) / _FX * d
                    Y_cam = (cv - _CY) / _FY * d
                    Z_cam = -d
                    P3 = R_cam @ np.array([X_cam, Y_cam, Z_cam]) + cam_pos
                    # Drop onto ground (ground-attached object assumption).
                    P_world = np.array([P3[0], P3[1], 0.0])
                    mode = "depth"

            # ---- Ground-plane ray fallback ----
            if P_world is None and cam_z > 0.05:
                anchor_u = cu
                anchor_v = float(y1)        # bottom-of-bbox
                ray_cam = np.array([
                    (anchor_u - _CX) / _FX,
                    (anchor_v - _CY) / _FY,
                    -1.0,
                ])
                ray_world = R_cam @ ray_cam
                if ray_world[2] >= -1e-3:
                    if _print_debug:
                        print(f"[PROJ SKIP] label={label!r} ray_z={ray_world[2]:+.3f} "
                              "(not pointing down — ground not in view)")
                        _print_debug = False
                    continue
                t = -cam_z / ray_world[2]
                if t > 500.0:
                    if _print_debug:
                        print(f"[PROJ SKIP] label={label!r} t={t:.1f}m (too far)")
                        _print_debug = False
                    continue
                P_world = cam_pos + t * ray_world
                P_world[2] = 0.0
                mode = "ray"

            if P_world is None:
                continue

            if _print_debug:
                d_str = f"{d:.1f}m" if d is not None else "—"
                print(f"[PROJ {mode}] label={label!r} pixel=({cu:.0f},{cv:.0f}) "
                      f"d={d_str}  cam_pos=({cam_pos[0]:.1f},{cam_pos[1]:.1f},{cam_pos[2]:.1f})"
                      f"  P_world=({P_world[0]:.1f},{P_world[1]:.1f})")
                _print_debug = False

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


def _bbox_median_depth(
    depth: np.ndarray, x0: float, y0: float, x1: float, y1: float,
) -> "float | None":
    """Median of finite, positive depth values inside the pixel region.

    Robust to the (often present) sky / out-of-range pixels at the bbox edges,
    which show up as inf or huge values.  Returns None if no valid samples.
    """
    h, w = depth.shape
    u0 = max(0, int(np.floor(x0)))
    u1 = min(w, int(np.ceil(x1)))
    v0 = max(0, int(np.floor(y0)))
    v1 = min(h, int(np.ceil(y1)))
    if u1 <= u0 or v1 <= v0:
        return None
    patch = depth[v0:v1, u0:u1]
    valid = patch[np.isfinite(patch) & (patch > 0) & (patch < 500.0)]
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
