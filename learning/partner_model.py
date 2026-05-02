"""
Theory-of-Mind partner belief model.

Estimates what a peer agent knows about the environment based on:
  1. Broadcasts we received from them (explicit, high confidence).
  2. Their movement trajectory × their sensor FoV (inferred coverage).

information_gain(x, y, conf, label) answers:
  "How much new information would broadcasting this give my partner?"
  = max(0, my_conf − estimated_partner_conf_at(x, y))

High gain → partner doesn't know yet → broadcast.
Near-zero gain → redundant → suppress.
"""

import math
import time
from collections import deque
from typing import Optional


class PartnerBeliefModel:
    """Lightweight model of what one partner agent currently knows."""

    # Broadcast knowledge decays over 10 minutes (stale sightings matter less).
    _BROADCAST_HALFLIFE_S = 600.0
    # Trajectory coverage: confident only within FoV, decays over 3 minutes.
    _TRAJ_HALFLIFE_S = 180.0
    # Max inferred coverage confidence (we infer, not observed directly).
    _MAX_INFERRED_CONF = 0.40
    # Bucket size for spatial dedup (2 m).
    _BUCKET = 2.0
    # Keep last 60 trajectory positions.
    _MAX_TRAJ = 60

    def __init__(self, partner_id: str, fov_radius_m: float = 25.0):
        self.partner_id  = partner_id
        self.fov_radius  = fov_radius_m
        # (bx, by) → {label, conf, ts}
        self._broadcasts: dict[tuple[int, int], dict] = {}
        # deque of (x, y, ts)
        self._trajectory: deque = deque(maxlen=self._MAX_TRAJ)

    # ── Update ────────────────────────────────────────────────────────────────

    def observe_broadcast(
        self,
        label: str,
        x: float,
        y: float,
        conf: float,
    ) -> None:
        """Partner explicitly told us they detected this."""
        key = self._bucket(x, y)
        existing = self._broadcasts.get(key)
        if existing is None or conf >= existing["conf"]:
            self._broadcasts[key] = {"label": label, "conf": conf, "ts": time.time()}

    def observe_position(self, x: float, y: float) -> None:
        """Heartbeat update — partner is at (x, y) right now."""
        self._trajectory.append((x, y, time.time()))

    # ── Query ─────────────────────────────────────────────────────────────────

    def estimated_conf(
        self,
        x: float,
        y: float,
        label: Optional[str] = None,
    ) -> float:
        """
        Estimate partner's current confidence about location (x, y).

        Returns a value in [0, 1]:
          - ~conf   if partner explicitly broadcast a detection here
          - ~0.4    if partner's trajectory passed within FoV
          - 0.0     if we have no evidence they've observed this area
        """
        key = self._bucket(x, y)

        # 1. Direct broadcast (strongest evidence)
        b = self._broadcasts.get(key)
        if b is not None:
            if label is None or b["label"] == label:
                age   = time.time() - b["ts"]
                decay = math.exp(-age * math.log(2) / self._BROADCAST_HALFLIFE_S)
                return b["conf"] * decay

        # 2. Trajectory coverage (inferred)
        for px, py, ts in reversed(self._trajectory):   # most recent first
            dist = math.hypot(px - x, py - y)
            if dist < self.fov_radius:
                age      = time.time() - ts
                spatial  = 1.0 - dist / self.fov_radius
                temporal = math.exp(-age * math.log(2) / self._TRAJ_HALFLIFE_S)
                return self._MAX_INFERRED_CONF * spatial * temporal

        return 0.0

    def information_gain(
        self,
        x: float,
        y: float,
        conf: float,
        label: Optional[str] = None,
    ) -> float:
        """
        How much new information would broadcasting (x, y, conf) give partner?
        Returns value in [0, 1].  Near 0 → redundant.  Near 1 → highly novel.
        """
        p_known = self.estimated_conf(x, y, label)
        return max(0.0, conf - p_known)

    def last_known_pos(self) -> tuple[float, float]:
        """Most recent position we know about (from heartbeat)."""
        if self._trajectory:
            x, y, _ = self._trajectory[-1]
            return float(x), float(y)
        return 0.0, 0.0

    def get_recent_positions(self, n: int = 30) -> list[tuple[float, float, float]]:
        """Return last n (x, y, ts) positions for reward resolution."""
        traj = list(self._trajectory)
        return traj[-n:]

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _bucket(self, x: float, y: float) -> tuple[int, int]:
        return (int(x / self._BUCKET), int(y / self._BUCKET))
