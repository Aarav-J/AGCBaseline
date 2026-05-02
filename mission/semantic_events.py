"""
Semantic event log — replaces the binary HAZARD/CLEAR mission map.

Event types:
  sighting    First detection at this location; confidence may be low.
  confirmed   Agent physically verified with high confidence.
  negative    Agent arrived to investigate, found nothing (resolves a sighting).
  blocked     Movement or access blocked at this location.
  clear_path  Area traversed successfully, confirmed safe.
  landmark    Stable navigation reference (church, building corner, etc.).
  anomaly     Unexpected observation.

Each event carries: type, label, position, confidence, source agent,
timestamp, notes, and current mission phase.  Events from peers are logged
with source_agent = the peer's id so provenance is always clear.

Agents share event knowledge purely through NL broadcasts.  The receiver
parses the NL, then calls log() to create a locally-owned copy of the event
with the appropriate source_agent tag.
"""

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

VALID_TYPES = frozenset({
    "sighting", "confirmed", "negative",
    "blocked", "clear_path", "landmark", "anomaly",
})

# Deduplication radius by label (metres) — how close two events of the same
# label must be to be treated as the same physical object.
_DEDUP_RADIUS: dict[str, float] = {
    "person":    5.0,
    "vehicle":   8.0,
    "car":       8.0,
    "truck":     8.0,
    "building": 20.0,
    "structure": 20.0,
    "church":   20.0,
    "tree":      8.0,
}
_DEDUP_DEFAULT = 6.0


@dataclass
class SemanticEvent:
    event_type:   str
    label:        str
    x:            float
    y:            float
    confidence:   float
    agent:        str           # agent that owns this log
    source_agent: str           # "self" or peer id
    timestamp:    float = field(default_factory=time.time)
    notes:        str = ""
    phase:        str = ""
    resolved:     bool = False
    resolution:   str = ""      # "confirmed", "negative", "duplicate"

    def age_s(self) -> float:
        return time.time() - self.timestamp

    def _age_str(self) -> str:
        a = self.age_s()
        return f"{a:.0f}s ago" if a < 120 else f"{a / 60:.1f}min ago"

    def to_line(self, ref_x: float = 0.0, ref_y: float = 0.0) -> str:
        dist  = math.hypot(self.x - ref_x, self.y - ref_y)
        src   = f" [from {self.source_agent}]" if self.source_agent != "self" else ""
        res   = f" [RESOLVED:{self.resolution}]" if self.resolved else ""
        note  = f" — {self.notes}" if self.notes else ""
        return (
            f"  [{self.event_type:10s}] {self.label:12s}"
            f" ({self.x:7.1f},{self.y:7.1f})"
            f" conf={self.confidence:.2f} dist={dist:.0f}m"
            f" {self._age_str()}{src}{res}{note}"
        )


class SemanticEventLog:
    """Thread-safe semantic event log for one agent."""

    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self._events: list[SemanticEvent] = []
        self._lock = threading.Lock()

    # ── Write ─────────────────────────────────────────────────────────────────

    def log(
        self,
        event_type: str,
        label: str,
        x: float,
        y: float,
        confidence: float,
        notes: str = "",
        phase: str = "",
        source_agent: str = "self",
    ) -> str:
        if event_type not in VALID_TYPES:
            return f"[EVENT] Unknown type '{event_type}'. Valid: {', '.join(sorted(VALID_TYPES))}"

        radius = _DEDUP_RADIUS.get(label.lower(), _DEDUP_DEFAULT)

        with self._lock:
            # Update existing nearby unresolved event of same type instead of duplicating
            if event_type in ("sighting", "landmark"):
                for e in self._events:
                    if (e.label == label
                            and e.event_type == event_type
                            and not e.resolved
                            and math.hypot(e.x - x, e.y - y) < radius):
                        old = e.confidence
                        e.confidence = max(e.confidence, confidence)
                        e.timestamp  = time.time()
                        if notes:
                            e.notes = notes
                        return (
                            f"[EVENT] Updated {event_type}: {label} at "
                            f"({x:.1f},{y:.1f}) conf {old:.2f}→{e.confidence:.2f}"
                        )

            evt = SemanticEvent(
                event_type=event_type, label=label, x=x, y=y,
                confidence=confidence, agent=self.agent_id,
                source_agent=source_agent, notes=notes, phase=phase,
            )
            self._events.append(evt)

        return (
            f"[EVENT] Logged {event_type}: {label} at ({x:.1f},{y:.1f})"
            f" conf={confidence:.2f}" + (f" — {notes}" if notes else "")
        )

    def resolve(
        self,
        label: str,
        x: float,
        y: float,
        resolution: str = "negative",
    ) -> str:
        radius = _DEDUP_RADIUS.get(label.lower(), 10.0)
        with self._lock:
            for e in self._events:
                if (e.label == label and not e.resolved
                        and math.hypot(e.x - x, e.y - y) < radius):
                    e.resolved   = True
                    e.resolution = resolution
                    return (
                        f"[EVENT] Resolved {e.event_type} for {label} at "
                        f"({e.x:.1f},{e.y:.1f}) → {resolution}"
                    )
        return f"[EVENT] No unresolved {label} event near ({x:.1f},{y:.1f})."

    # ── Query ─────────────────────────────────────────────────────────────────

    def query(
        self,
        event_type: Optional[str] = None,
        label: Optional[str] = None,
        near_x: float = 0.0,
        near_y: float = 0.0,
        radius: float = 500.0,
        resolved: Optional[bool] = None,
        max_results: int = 15,
    ) -> str:
        with self._lock:
            events = list(self._events)

        filtered = []
        for e in events:
            if event_type and e.event_type != event_type:
                continue
            if label and e.label.lower() != label.lower():
                continue
            if math.hypot(e.x - near_x, e.y - near_y) > radius:
                continue
            if resolved is not None and e.resolved != resolved:
                continue
            filtered.append(e)

        if not filtered:
            return "[EVENTS] No matching events."

        filtered.sort(key=lambda e: -e.timestamp)
        lines = [f"[EVENTS] {len(filtered)} result(s) (most recent first):"]
        for e in filtered[:max_results]:
            lines.append(e.to_line(near_x, near_y))
        return "\n".join(lines)

    def unresolved_sightings(self) -> list[SemanticEvent]:
        with self._lock:
            return [e for e in self._events
                    if e.event_type == "sighting" and not e.resolved]

    # ── Header summary ────────────────────────────────────────────────────────

    def header_summary(self, n: int = 6) -> str:
        with self._lock:
            recent = sorted(self._events, key=lambda e: -e.timestamp)[:n]
        if not recent:
            return "  (none)"
        lines = []
        for e in recent:
            res = " [resolved]" if e.resolved else ""
            lines.append(
                f"  [{e.event_type:10s}] {e.label:12s}"
                f" ({e.x:6.1f},{e.y:6.1f}) conf={e.confidence:.2f}{res}"
            )
        return "\n".join(lines)

    def to_list(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "type": e.event_type, "label": e.label,
                    "x": e.x, "y": e.y, "confidence": e.confidence,
                    "source": e.source_agent, "age_s": round(e.age_s(), 1),
                    "resolved": e.resolved, "notes": e.notes,
                }
                for e in self._events
            ]
