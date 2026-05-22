"""
Thread-safe wrapper around SemanticOccupancyGrid2D for live mission use.
"""

import math
import os
import re
import sys
import threading

import matplotlib
matplotlib.use("Agg")  # must be set before sogv3 imports matplotlib.pyplot

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "condensed-spatial-map-across-frames"))
from sogv3 import SemanticOccupancyGrid2D, save_timestep_artifacts

CLASS_MAP = {
    "unknown": 0,
    "church": 1,
    "tree": 2,
    "person": 3,
    "structure": 4,
    "building": 4,
    "tower": 4,
    "vehicle": 5,
    "car": 5,
    "truck": 5,
    "road": 6,
    "path": 6,
    "wall": 7,
    "fence": 7,
    "rock": 8,
    "water": 9,
    "bush": 10,
    "trash can": 11,
    "garbage bin": 11,
    "bin": 11,
    "dumpster": 11,
    "container": 11,
    "barrel": 12,
    "bench": 13,
    "sign": 14,
    "pole": 14,
    "hydrant": 15,
    "mailbox": 16,
}

ID_TO_NAME = {
    0: "unknown", 1: "church", 2: "tree", 3: "person",
    4: "structure", 5: "vehicle", 6: "road", 7: "wall",
    8: "rock", 9: "water", 10: "bush", 11: "bin",
    12: "barrel", 13: "bench", 14: "sign", 15: "hydrant", 16: "mailbox",
}

CLASS_COLORS = {
    "unknown": "gray", "church": "red", "tree": "green",
    "person": "blue", "structure": "orange", "building": "orange",
    "vehicle": "purple", "car": "purple", "truck": "purple",
    "road": "tan", "path": "tan", "wall": "brown", "fence": "brown",
    "rock": "darkgray", "water": "cyan", "bush": "olive",
    "bin": "navy", "trash can": "navy", "garbage bin": "navy",
    "dumpster": "navy", "container": "navy", "barrel": "teal",
    "bench": "salmon", "sign": "yellow", "pole": "yellow",
    "hydrant": "crimson", "mailbox": "steelblue",
}


_ALLOWED_LABELS = set(CLASS_MAP) - {"unknown"}


class SOGManager:
    """Thread-safe Semantic Occupancy Grid for one agent."""

    def __init__(self, name: str, resolution: float = 0.5):
        self.name = name
        self._sog = SemanticOccupancyGrid2D(resolution=resolution, initial_size=100)
        self._lock = threading.Lock()
        self._robot_positions: list = []
        self._capture_count = 0
        self._path_positions: list = []   # all robot positions, including ticks without detections
        self._path_step: int = 0
        # Maps (label, grid_x_bucket, grid_y_bucket) → source_agent string.
        self._source_map: dict[tuple, str] = {}
        # Buckets that have been observed from within VERIFY_RADIUS_M of the
        # projected detection — used to gate MISSION COMPLETE so an agent must
        # physically approach a candidate before declaring success.
        self._verified: set[tuple] = set()
        # Buckets the VLM has independently confirmed / rejected as the goal
        # target.  Confirmed entries can short-circuit the close-range
        # verification gate; rejected entries are blocked from MISSION COMPLETE
        # even if the local distance check passes.
        self._vlm_confirmed: dict[tuple, str] = {}
        self._vlm_rejected:  dict[tuple, str] = {}
        # Metric source records used after SOG object merging. Bucket keys can
        # drift when detections are merged, so keep the original points too.
        self._source_points: list[dict] = []
        # Snapshot used by get_objects_delta() to return only new/changed detections.
        # Maps object key → confidence at last delta call.
        self._delta_snapshot: dict[str, float] = {}

    @staticmethod
    def _normalize_label(raw: str) -> "str | None":
        """Clean GDINO text output and return a known map label, if any."""
        s = str(raw).lower().strip()
        s = re.sub(r"[^a-z0-9 ]+", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s if s in _ALLOWED_LABELS else None

    # ── VLM tagging ─────────────────────────────────────────────────────────

    def _bucket(self, x: float, y: float) -> tuple[int, int]:
        return (int(x / 2), int(y / 2))

    def vlm_confirm(self, label: str, x: float, y: float, reason: str = "") -> None:
        with self._lock:
            bx, by = self._bucket(x, y)
            self._vlm_confirmed[(label, bx, by)] = reason
            # Confirming overrides any prior rejection at this bucket.
            self._vlm_rejected.pop((label, bx, by), None)
        print(f"[SOG/{self.name}] VLM ✓ CONFIRMED {label}@({x:.1f},{y:.1f}) — {reason}")

    def vlm_reject(self, label: str, x: float, y: float, reason: str = "") -> None:
        with self._lock:
            bx, by = self._bucket(x, y)
            # Don't downgrade a previously confirmed bucket (treat confirmations
            # as sticky — a later out-of-frame view shouldn't undo a positive ID).
            if (label, bx, by) in self._vlm_confirmed:
                return
            self._vlm_rejected[(label, bx, by)] = reason
        print(f"[SOG/{self.name}] VLM ✗ REJECTED {label}@({x:.1f},{y:.1f}) — {reason}")

    def vlm_status(self, label: str, x: float, y: float, tol_buckets: int = 1) -> "str | None":
        """Return 'confirmed', 'rejected', or None for nearby VLM tags."""
        with self._lock:
            bx, by = self._bucket(x, y)
            for dbx in range(-tol_buckets, tol_buckets + 1):
                for dby in range(-tol_buckets, tol_buckets + 1):
                    if (label, bx + dbx, by + dby) in self._vlm_confirmed:
                        return "confirmed"
            for dbx in range(-tol_buckets, tol_buckets + 1):
                for dby in range(-tol_buckets, tol_buckets + 1):
                    if (label, bx + dbx, by + dby) in self._vlm_rejected:
                        return "rejected"
            return None

    def is_verified(self, label: str, x: float, y: float, tol_buckets: int = 1) -> bool:
        """True iff a 'self' detection of the same label was projected to within
        ``VERIFY_RADIUS_M`` (3m) of the camera at some point — i.e. the robot
        actually got close enough to confirm the candidate is really there.

        Buckets are 2m wide; ``tol_buckets`` widens the match radius to account
        for projection noise between viewpoints.
        """
        with self._lock:
            if not self._verified:
                return False
            bx, by = int(x / 2), int(y / 2)
            for dbx in range(-tol_buckets, tol_buckets + 1):
                for dby in range(-tol_buckets, tol_buckets + 1):
                    if (label, bx + dbx, by + dby) in self._verified:
                        return True
            return False

    def record_position(
        self,
        robot_pos: tuple,
        robot_yaw_rad: float = 0.0,
    ) -> None:
        """Track robot path without requiring detections. Call every perception tick."""
        with self._lock:
            self._path_step += 1
            self._path_positions.append({
                "capture_id": self._path_step,
                "x":       float(robot_pos[0]),
                "y":       float(robot_pos[1]),
                "yaw_rad": float(robot_yaw_rad),
                "yaw_deg": float(math.degrees(robot_yaw_rad)),
            })

    def update(
        self,
        detections: list,
        robot_pos: tuple,
        robot_yaw_rad: float = 0.0,
        source_agent: str = "self",
        record_robot_position: bool = True,
    ) -> None:
        """Update SOG with world-space detections. Thread-safe.

        source_agent: "self" for own camera, or peer agent_id (e.g. "hawk", "tracker")
        for detections received via NL broadcast and parsed by report_peer_finding().
        """
        normalized = []
        dropped_labels = []
        for x, y, label, conf in detections:
            norm_label = self._normalize_label(label)
            if norm_label is not None:
                normalized.append((x, y, norm_label, conf))
            else:
                dropped_labels.append(str(label))

        detections = normalized
        if dropped_labels:
            print(f"[SOG/{self.name}] Dropped unmapped label(s): {sorted(set(dropped_labels))}")
        if not detections:
            return

        with self._lock:
            self._sog.update_map_global(detections, CLASS_MAP)
            if record_robot_position:
                self._capture_count += 1
                self._robot_positions.append({
                    "capture_id": self._capture_count,
                    "x":       float(robot_pos[0]),
                    "y":       float(robot_pos[1]),
                    "yaw_rad": float(robot_yaw_rad),
                    "yaw_deg": float(math.degrees(robot_yaw_rad)),
                })
            # Record source for each detection (bucketed to 2m for deduplication)
            VERIFY_RADIUS_M = 3.0
            rx, ry = float(robot_pos[0]), float(robot_pos[1])
            for gx, gy, label, _conf in detections:
                key = (label, int(gx / 2), int(gy / 2))
                # "self" beats peer (direct observation is authoritative)
                if source_agent == "self" or key not in self._source_map:
                    self._source_map[key] = source_agent
                self._upsert_source_point(label, gx, gy, source_agent)
                # Verification: only when "self" detection was made from close range.
                # Peer detections never mark verified — each agent must verify itself.
                if source_agent == "self":
                    if math.hypot(gx - rx, gy - ry) <= VERIFY_RADIUS_M:
                        self._verified.add(key)

    def inject_peer_detection(
        self,
        label: str,
        x: float,
        y: float,
        confidence: float,
        source_agent: str,
    ) -> None:
        """
        Add a single detection received via NL from a peer agent.
        This bypasses FrameProcessor — the coordinates come from the peer's NL message.
        """
        self.update(
            detections=[(x, y, label, confidence)],
            robot_pos=(x, y),
            robot_yaw_rad=0.0,
            source_agent=source_agent,
            record_robot_position=False,
        )

    def _upsert_source_point(
        self, label: str, x: float, y: float, source_agent: str
    ) -> None:
        """Track source near the raw detection point; direct observation wins."""
        for point in self._source_points:
            if point["label"] != label:
                continue
            if math.hypot(point["x"] - x, point["y"] - y) <= 4.0:
                point["x"] = float(x)
                point["y"] = float(y)
                if source_agent == "self" or point["source"] != "self":
                    point["source"] = source_agent
                return
        self._source_points.append({
            "label": label,
            "x": float(x),
            "y": float(y),
            "source": source_agent,
        })

    @staticmethod
    def _resolve_source_for_object(
        obj: dict,
        source_map: dict[tuple, str],
        source_points: list[dict],
    ) -> str:
        key = (obj["label"], int(obj["x"] / 2), int(obj["y"] / 2))
        bucket_source = source_map.get(key)
        nearest_source = None
        nearest_dist = float("inf")
        for point in source_points:
            if point["label"] != obj["label"]:
                continue
            dist = math.hypot(point["x"] - obj["x"], point["y"] - obj["y"])
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_source = point["source"]
        if nearest_source is not None and nearest_dist <= 6.0:
            if nearest_source == "self" or bucket_source is None:
                return nearest_source
            return bucket_source
        return bucket_source or "self"

    def get_objects(
        self,
        conf_threshold: float = 0.05,
        include_peer: bool = True,
    ) -> list:
        """Return all discovered objects with source_agent field. Thread-safe."""
        with self._lock:
            objects = self._sog.get_discovered_objects(
                ID_TO_NAME,
                conf_threshold=conf_threshold,
                classes_to_merge=["church"],
                merge_radius=4.0,
            )
            source_map_copy = dict(self._source_map)
            source_points_copy = list(self._source_points)

        for obj in objects:
            obj["source"] = self._resolve_source_for_object(
                obj, source_map_copy, source_points_copy
            )

        if not include_peer:
            objects = [obj for obj in objects if obj.get("source") == "self"]

        return objects

    def get_objects_delta(
        self,
        conf_threshold: float = 0.05,
        include_peer: bool = True,
    ) -> tuple[list, list]:
        """
        Return (new_objects, updated_objects) since the last call to this method.

        new_objects:     objects not seen in the previous snapshot
        updated_objects: objects whose confidence increased by > 0.1

        Calling this resets the snapshot for next call.
        Use scan_area(mode='delta') to surface only fresh detections.
        """
        current = self.get_objects(conf_threshold, include_peer=include_peer)
        new_snap: dict[str, float] = {}
        new_objs, upd_objs = [], []

        for obj in current:
            key = f"{obj['label']}_{int(obj['x'])}_{int(obj['y'])}"
            new_snap[key] = obj["confidence"]
            if key not in self._delta_snapshot:
                new_objs.append(obj)
            elif obj["confidence"] - self._delta_snapshot[key] > 0.1:
                upd_objs.append(obj)

        self._delta_snapshot = new_snap
        return new_objs, upd_objs

    def get_summary(self, near_x: float = 0.0, near_y: float = 0.0, radius: float = 1000.0) -> str:
        """Return natural-language SOG summary. Thread-safe."""
        with self._lock:
            objects = self._sog.get_discovered_objects(
                ID_TO_NAME, conf_threshold=0.05,
                classes_to_merge=["church"], merge_radius=4.0,
            )
            latest_pose = self._robot_positions[-1] if self._robot_positions else None

        if not objects:
            return "SOG is empty — no objects detected yet."

        if radius < 1000:
            objects = [
                o for o in objects
                if math.hypot(o["x"] - near_x, o["y"] - near_y) <= radius
            ]

        if not objects:
            return f"No objects detected within {radius:.0f}m of ({near_x:.1f}, {near_y:.1f})."

        pose_str = ""
        if latest_pose:
            pose_str = f"Agent at ({latest_pose['x']:.1f}, {latest_pose['y']:.1f}). "

        lines = [f"{pose_str}{len(objects)} object(s) in SOG:"]
        for obj in sorted(objects, key=lambda o: -o["confidence"])[:12]:
            dist = math.hypot(obj["x"] - near_x, obj["y"] - near_y)
            vlm = self.vlm_status(obj["label"], obj["x"], obj["y"])
            tag = "  [VLM✓]" if vlm == "confirmed" else ("  [VLM✗]" if vlm == "rejected" else "")
            lines.append(
                f"  {obj['label']:12s}  ({obj['x']:7.1f}, {obj['y']:7.1f})  "
                f"conf={obj['confidence']:.2f}  dist={dist:.1f}m{tag}"
            )
        return "\n".join(lines)

    def save_debug(self, output_dir: str) -> str:
        """Save SOG JSON + PNGs for the current state. Thread-safe. Returns summary_text."""
        with self._lock:
            # Prefer detection-linked positions; fall back to bare path positions so
            # the UGV (which may have fewer/no detections) still gets a SOG plot.
            if self._robot_positions:
                positions_copy = list(self._robot_positions)
                step_idx  = self._capture_count
                capture_id = positions_copy[-1]["capture_id"]
            elif self._path_positions:
                positions_copy = list(self._path_positions)
                step_idx  = self._path_step
                capture_id = positions_copy[-1]["capture_id"]
            else:
                return "No data to save."

        result = save_timestep_artifacts(
            semantic_map=self._sog,
            id_to_name_map=ID_TO_NAME,
            robot_positions_so_far=positions_copy,
            current_capture_id=capture_id,
            step_idx=step_idx,
            output_dir=output_dir,
            conf_threshold=0.05,
            color_map=CLASS_COLORS,
            classes_to_merge=["church"],
            merge_radius=4.0,
        )
        return result["summary_text"]
