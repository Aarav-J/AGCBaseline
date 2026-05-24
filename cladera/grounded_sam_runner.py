"""Grounded SAM2 runner with GDINO fallback."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent.parent
_SYMBIOTE = _REPO / "Air-GroundColab" / "air" / "symbiote-ag"


def _resolve_config() -> dict:
    cfg_path = Path(__file__).parent / "config" / "grounding_sam.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    models = os.environ.get("HCRA_MODELS", str(Path.home() / "models"))
    if not cfg.get("sam2_checkpoint"):
        cfg["sam2_checkpoint"] = str(Path(models) / "sam2.1_hiera_large.pt")
    if not cfg.get("sam2_model_config"):
        cfg["sam2_model_config"] = str(
            _SYMBIOTE / "config" / "sam2.1_hiera_l.yaml"
        )
    return cfg


class PerceptionRunner:
    """GSAM when available; otherwise GDINO via FrameProcessor."""

    def __init__(self, default_text: str = ""):
        self._cfg = _resolve_config()
        if default_text:
            self._cfg["default_text"] = default_text
        self._gsam = None
        self._gdino = None
        self._mode = "gdino"
        self._try_load_gsam()

    def _try_load_gsam(self) -> None:
        ckpt = Path(self._cfg["sam2_checkpoint"])
        if not ckpt.is_file():
            print(f"[GSAM] checkpoint missing ({ckpt}); using GDINO fallback")
            return
        try:
            sys.path.insert(0, str(_SYMBIOTE))
            from symbiote_ag.segrapher.grounded_sam2 import GroundedSam2Runner

            self._gsam = GroundedSam2Runner(self._cfg)
            self._mode = "gsam"
            print("[GSAM] GroundedSam2Runner loaded")
        except Exception as e:
            print(f"[GSAM] load failed ({e}); using GDINO fallback")

    def _ensure_gdino(self):
        if self._gdino is None:
            from perception.frame_processor import FrameProcessor

            labels = self._cfg.get("default_text", "").replace(" . ", " . ")
            self._gdino = FrameProcessor(labels=labels)

    def run(self, rgb_bgr_or_rgb: np.ndarray, text: Optional[str] = None) -> dict[str, Any]:
        if self._mode == "gsam" and self._gsam is not None:
            import cv2

            if rgb_bgr_or_rgb.shape[2] == 4:
                rgb_bgr_or_rgb = rgb_bgr_or_rgb[:, :, :3]
            bgr = cv2.cvtColor(rgb_bgr_or_rgb, cv2.COLOR_RGB2BGR)
            prompt = text or self._cfg["default_text"]
            try:
                return self._gsam.run(bgr, text=prompt)
            except Exception as e:
                print(f"[GSAM] inference error: {e}; falling back to GDINO")
                self._mode = "gdino"

        self._ensure_gdino()
        if text:
            self._gdino.labels = text.lower().strip()
            if not self._gdino.labels.endswith("."):
                self._gdino.labels += "."
        rgb = rgb_bgr_or_rgb[:, :, :3] if rgb_bgr_or_rgb.shape[2] >= 3 else rgb_bgr_or_rgb
        boxes, labels, scores = self._gdino._infer(rgb)
        masks = []
        for box in boxes:
            x0, y0, x1, y1 = [int(v) for v in box]
            m = np.zeros(rgb.shape[:2], dtype=bool)
            m[y0:y1, x0:x1] = True
            masks.append(m)
        return {
            "labels": labels,
            "scores": scores,
            "masks": np.array(masks) if masks else np.zeros((0, *rgb.shape[:2])),
            "annotated": rgb,
        }
