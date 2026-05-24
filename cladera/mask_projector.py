"""Project GSAM/GDINO masks and boxes to sim world coordinates."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from perception.frame_processor import FrameProcessor

_FX = 244.5
_FY = 244.5
_CX = 320.0
_CY = 240.0


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _mask_median_depth(depth: np.ndarray, mask: np.ndarray) -> Optional[float]:
    if depth is None:
        return None
    ys, xs = np.where(mask.astype(bool))
    if len(xs) == 0:
        return None
    vals = depth[ys, xs]
    finite = vals[np.isfinite(vals) & (vals > 0.1) & (vals < 500.0)]
    if len(finite) == 0:
        return None
    return float(np.median(finite))


def _backproject(u: float, v: float, d: float, cam_pos: np.ndarray, cam_quat: np.ndarray) -> np.ndarray:
    R = _quat_to_rot(cam_quat)
    X_cam = (u - _CX) / _FX * d
    Y_cam = (v - _CY) / _FY * d
    Z_cam = -d
    P3 = R @ np.array([X_cam, Y_cam, Z_cam]) + cam_pos
    return np.array([P3[0], P3[1], 0.0])


def project_mask_detection(
    mask: np.ndarray,
    label: str,
    confidence: float,
    depth: Optional[np.ndarray],
    cam_pos: np.ndarray,
    cam_quat: np.ndarray,
) -> Optional[tuple[float, float, str, float]]:
    import cv2

    mask_u8 = mask.astype(np.uint8)
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    cy, cx = np.unravel_index(np.argmax(dist), dist.shape)
    d = _mask_median_depth(depth, mask)
    if d is None:
        return None
    P = _backproject(float(cx), float(cy), d, cam_pos, cam_quat)
    return float(P[0]), float(P[1]), label, confidence


def project_box_detection(
    box: list,
    label: str,
    confidence: float,
    depth: Optional[np.ndarray],
    cam_pos: np.ndarray,
    cam_quat: np.ndarray,
) -> Optional[tuple[float, float, str, float]]:
    x0, y0, x1, y1 = box
    cu, cv = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    if depth is not None:
        h, w = depth.shape
        x0i, y0i = max(0, int(x0)), max(0, int(y0))
        x1i, y1i = min(w, int(x1)), min(h, int(y1))
        patch = depth[y0i:y1i, x0i:x1i]
        finite = patch[np.isfinite(patch) & (patch > 0.1) & (patch < 500.0)]
        if len(finite):
            d = float(np.median(finite))
            P = _backproject(cu, cv, d, cam_pos, cam_quat)
            return float(P[0]), float(P[1]), label, confidence
    cam_z = float(cam_pos[2])
    if cam_z > 0.05:
        R = _quat_to_rot(cam_quat)
        ray = R @ np.array([(cu - _CX) / _FX, (y1 - _CY) / _FY, -1.0])
        if ray[2] < -1e-3:
            t = -cam_z / ray[2]
            P = cam_pos + t * ray
            return float(P[0]), float(P[1]), label, confidence
    return None


def gsam_result_to_detections(
    gsam_ret: dict,
    depth: Optional[np.ndarray],
    cam_pos: np.ndarray,
    cam_quat: np.ndarray,
) -> list[tuple[float, float, str, float]]:
    out: list[tuple[float, float, str, float]] = []
    labels = gsam_ret.get("labels") or []
    scores = gsam_ret.get("scores") or []
    masks = gsam_ret.get("masks")
    if masks is None:
        return out
    for i, label in enumerate(labels):
        conf = float(scores[i]) if i < len(scores) else 0.5
        det = project_mask_detection(masks[i], label, conf, depth, cam_pos, cam_quat)
        if det:
            out.append(det)
    return out


def frame_processor_to_detections(
    processor: FrameProcessor,
    rgb: np.ndarray,
    depth: Optional[np.ndarray],
    cam_pos: np.ndarray,
    cam_quat: np.ndarray,
) -> list[tuple[float, float, str, float]]:
    return processor.process(rgb, depth, cam_pos, cam_quat)
