"""
Communication state vector for the learned gate.

CommState is a 12-dimensional snapshot of everything relevant to the
broadcast decision at a single moment.  It is extracted by
extract_comm_state() and consumed by CommGateBase.decide().

Dimensions
----------
 0  label_id / 16            — normalized object class
 1  confidence               — detection confidence [0,1]
 2  dist_self / 200          — distance from self to detection (normalized)
 3  is_target_relevant       — 1 if label matches mission goal keywords
 4  partner_info_gain        — ToM: how novel is this to partner [0,1]
 5  partner_dist / 200       — distance from partner to detection (normalized)
 6  partner_phase / 4        — partner's last known phase (normalized)
 7  own_phase / 4            — own current phase (normalized)
 8  own_info_gain            — how novel to own SOG [0,1]
 9  time_since_bcast / 120   — seconds since last broadcast (capped+normalized)
10  mission_elapsed_norm     — mission time / 10min [0,1]
11  is_aerial                — 1 if aerial agent (UAV), 0 if ground (UGV)
"""

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from mission.agent_loop import ToolContext

STATE_DIM = 12

# Keywords that signal a detection is mission-relevant
_GOAL_KEYWORDS: dict[str, list[str]] = {
    "person": ["person", "people", "human", "civilian", "victim", "survivor"],
    "vehicle": ["vehicle", "car", "truck", "van"],
    "building": ["building", "structure", "house"],
    "barrel": ["barrel", "container", "hazmat"],
}

_PHASE_IDS = {
    "SEARCH": 0, "APPROACH": 1, "VERIFY": 2, "COMPLETE": 3, "REASSIGN": 4
}


def _label_is_relevant(label: str, goal: str) -> float:
    goal_lower = goal.lower()
    label_lower = label.lower()
    if label_lower in goal_lower:
        return 1.0
    for kw_group in _GOAL_KEYWORDS.values():
        if label_lower in kw_group:
            if any(kw in goal_lower for kw in kw_group):
                return 1.0
    return 0.0


@dataclass
class CommState:
    label_id_norm:              float   # dim  0
    confidence:                 float   # dim  1
    dist_self_norm:             float   # dim  2
    is_target_relevant:         float   # dim  3
    partner_info_gain:          float   # dim  4  ← ToM signal
    partner_dist_norm:          float   # dim  5
    partner_phase_norm:         float   # dim  6
    own_phase_norm:             float   # dim  7
    own_info_gain:              float   # dim  8
    time_since_broadcast_norm:  float   # dim  9
    mission_elapsed_norm:       float   # dim 10
    is_aerial:                  float   # dim 11

    def to_tensor(self) -> np.ndarray:
        return np.array([
            self.label_id_norm,
            self.confidence,
            self.dist_self_norm,
            self.is_target_relevant,
            self.partner_info_gain,
            self.partner_dist_norm,
            self.partner_phase_norm,
            self.own_phase_norm,
            self.own_info_gain,
            self.time_since_broadcast_norm,
            self.mission_elapsed_norm,
            self.is_aerial,
        ], dtype=np.float32)


def extract_comm_state(
    ctx: "ToolContext",
    label: str,
    x: float,
    y: float,
    conf: float,
) -> CommState:
    """
    Build a CommState snapshot for a broadcast decision.

    ctx  — live ToolContext (has SOG, memory, partner_models, etc.)
    label / x / y / conf  — the detection being considered for broadcast
    """
    from perception.sog_manager import CLASS_MAP

    ox, oy, _ = ctx.memory.current_pos

    # ── Own features ─────────────────────────────────────────────────────────
    dist_self = math.hypot(x - ox, y - oy)

    # Own info gain: delta vs. current SOG confidence at this location
    existing = next(
        (o for o in ctx.sog.get_objects(conf_threshold=0.0)
         if o["label"] == label and math.hypot(o["x"] - x, o["y"] - y) < 5.0),
        None,
    )
    own_ig = max(0.0, conf - (existing["confidence"] if existing else 0.0))

    own_phase = _PHASE_IDS.get(ctx.memory.mission_phase.value, 0)

    # ── ToM features ─────────────────────────────────────────────────────────
    partner_ig     = 0.5   # default when no partner model available
    partner_dist   = 200.0
    partner_phase  = 0

    if ctx.partner_models:
        # Use first / primary partner; averaged for N>2 (future extension)
        primary_id = next(iter(ctx.partner_models))
        pm = ctx.partner_models[primary_id]
        partner_ig = pm.information_gain(x, y, conf, label)

        px, py  = pm.last_known_pos()
        partner_dist = math.hypot(x - px, y - py)

        # Parse partner phase from working memory peer status
        status = ctx.memory.peer_status.get(primary_id, "")
        for phase_name, phase_id in _PHASE_IDS.items():
            if phase_name in status.upper():
                partner_phase = phase_id
                break

    # ── Temporal features ─────────────────────────────────────────────────────
    now = time.time()
    dt_bcast = min(120.0, now - ctx._last_broadcast_time)
    elapsed  = min(600.0, now - ctx.mission_start_time)   # cap at 10 min

    return CommState(
        label_id_norm             = CLASS_MAP.get(label, 0) / 16.0,
        confidence                = conf,
        dist_self_norm            = min(1.0, dist_self / 200.0),
        is_target_relevant        = _label_is_relevant(label, ctx.goal),
        partner_info_gain         = partner_ig,
        partner_dist_norm         = min(1.0, partner_dist / 200.0),
        partner_phase_norm        = partner_phase / 4.0,
        own_phase_norm            = own_phase / 4.0,
        own_info_gain             = own_ig,
        time_since_broadcast_norm = dt_bcast / 120.0,
        mission_elapsed_norm      = elapsed / 600.0,
        is_aerial                 = 1.0 if ctx.sim_id == "uav" else 0.0,
    )
