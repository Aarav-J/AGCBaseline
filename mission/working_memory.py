"""
Structured working memory for a single HCRA agent.

Replaces BufferedChatCompletionContext(buffer_size=10) with:
  - Always-visible header injected fresh into every LLM call:
      current position, mission goal, zone plan, mission phase,
      key findings (with source and age), recent events summary,
      peer status, explored zones
  - Rolling conversation buffer (last BUFFER_TURNS turns)

Header never ages out — key facts are always in context.
Buffer limits token cost without losing strategic context.

Mission phases drive phase-specific system-prompt instructions:
  SEARCH    → coverage sweep, broadcast any detection > 0.5 conf
  APPROACH  → direct move toward confirmed target
  VERIFY    → multi-angle scan within 30m, need 2 × conf > 0.75
  COMPLETE  → broadcast summary, send done signal
  REASSIGN  → false positive; reset and resume search
"""

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Optional


class MissionPhase(str, Enum):
    SEARCH   = "SEARCH"
    APPROACH = "APPROACH"
    VERIFY   = "VERIFY"
    COMPLETE = "COMPLETE"
    REASSIGN = "REASSIGN"


_PHASE_GUIDANCE: dict[MissionPhase, str] = {
    MissionPhase.SEARCH: (
        "PRIMARY: coverage sweep. Call get_next_frontier() for every move. "
        "After each move call scan_area(mode='delta') to see new detections. "
        "Broadcast ANY detection above conf=0.5 immediately. "
        "Your partner may be investigating leads — don't repeat their explored zones."
    ),
    MissionPhase.APPROACH: (
        "TARGET ACQUIRED — move directly to it. "
        "Use direct_move() toward the phase target coordinates. "
        "Broadcast your current position after each move. "
        "Do NOT deviate to scan other objects. Once within 30m, switch to scan_area() at multiple headings."
    ),
    MissionPhase.VERIFY: (
        "VERIFY: scan from at least 3 different headings (look_at_heading → scan_area). "
        "If you get 2+ scans with conf > 0.75 → call broadcast('[MISSION COMPLETE] ...') with full details. "
        "If all scans return conf < 0.4 → call resolve_event() and wait for REASSIGN."
    ),
    MissionPhase.COMPLETE: (
        "MISSION VERIFIED. Broadcast '[MISSION COMPLETE]' with target label, coordinates, and confidence. "
        "Do not make any more moves."
    ),
    MissionPhase.REASSIGN: (
        "FALSE POSITIVE — target not confirmed. Resume search from current position. "
        "Call get_next_frontier() immediately and continue sweeping."
    ),
}


@dataclass
class Finding:
    label:      str
    x:          float
    y:          float
    confidence: float
    source:     str       # "self" or peer agent_id
    note:       str = ""
    timestamp:  float = field(default_factory=time.time)

    def to_line(self) -> str:
        src  = f" [from {self.source}]" if self.source != "self" else ""
        note = f" — {self.note}"        if self.note           else ""
        age  = time.time() - self.timestamp
        age_s = f"{age:.0f}s" if age < 120 else f"{age/60:.0f}min"
        return (
            f"  {self.label:12s} ({self.x:7.1f},{self.y:7.1f})"
            f" conf={self.confidence:.2f} [{age_s} ago]{src}{note}"
        )


class WorkingMemory:
    """Structured agent memory: always-visible header + rolling message buffer."""

    BUFFER_TURNS = 8   # keep last 8 back-and-forth turns (16 messages)

    def __init__(
        self,
        agent_id: str,
        partner_ids: list[str],
        goal: str,
        assigned_zone: str = "unassigned",
        plan_notes: str = "",
    ):
        self.agent_id    = agent_id
        self.partner_ids = list(partner_ids)
        self.goal        = goal
        self.assigned_zone = assigned_zone
        self.plan_notes  = plan_notes

        self.current_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.sub_task:    str = "initial scan"
        self.key_findings: list[Finding] = []
        self.explored_zones: list[str] = []
        self.peer_status: dict[str, str] = {pid: "unknown" for pid in partner_ids}

        # Mission phase state
        self.mission_phase:   MissionPhase = MissionPhase.SEARCH
        self.phase_target:    Optional[tuple[str, float, float, float]] = None  # (label, x, y, conf)
        self.phase_verify_n:  int = 0   # high-conf scans accumulated in VERIFY

        self._buffer: Deque[dict] = deque(maxlen=self.BUFFER_TURNS * 2)

    # ── Position / task ───────────────────────────────────────────────────────

    def update_position(self, x: float, y: float, z: float = 0.0) -> None:
        self.current_pos = (float(x), float(y), float(z))

    def set_sub_task(self, task: str) -> None:
        self.sub_task = task

    # ── Phase transitions ─────────────────────────────────────────────────────

    def transition(
        self,
        phase: MissionPhase,
        target: Optional[tuple[str, float, float, float]] = None,
    ) -> str:
        old = self.mission_phase
        self.mission_phase = phase
        if target:
            self.phase_target = target
        if phase in (MissionPhase.SEARCH, MissionPhase.REASSIGN):
            self.phase_target   = None
            self.phase_verify_n = 0
        return f"[PHASE] {old.value} → {phase.value}" + (
            f" target={target[0]} at ({target[1]:.1f},{target[2]:.1f})"
            if target else ""
        )

    def increment_verify(self) -> int:
        self.phase_verify_n += 1
        return self.phase_verify_n

    # ── Findings ─────────────────────────────────────────────────────────────

    def add_finding(
        self,
        label: str,
        x: float,
        y: float,
        confidence: float,
        source: str = "self",
        note: str = "",
    ) -> None:
        for f in self.key_findings:
            if f.label == label and abs(f.x - x) < 5.0 and abs(f.y - y) < 5.0:
                f.confidence = max(f.confidence, confidence)
                f.timestamp  = time.time()
                if note:
                    f.note = note
                if source == "self":   # direct observation wins
                    f.source = source
                return
        self.key_findings.append(Finding(label, x, y, confidence, source, note))
        self.key_findings.sort(key=lambda f: -f.confidence)
        self.key_findings = self.key_findings[:20]

    def add_explored_zone(self, description: str) -> None:
        if description not in self.explored_zones:
            self.explored_zones.append(description)
        self.explored_zones = self.explored_zones[-12:]

    def update_peer_status(self, agent_id: str, status: str) -> None:
        self.peer_status[agent_id] = status
        # Dynamically add new peers (supports N > 2)
        if agent_id not in self.partner_ids:
            self.partner_ids.append(agent_id)

    # ── Buffer ────────────────────────────────────────────────────────────────

    def push(self, message: dict) -> None:
        self._buffer.append(message)

    def get_buffer(self) -> list[dict]:
        return list(self._buffer)

    # ── Header ────────────────────────────────────────────────────────────────

    def to_header(self, event_log_summary: str = "") -> str:
        px, py, pz = self.current_pos
        lines = [
            "╔══ WORKING MEMORY ═══════════════════════════════════════════",
            f"║ Agent    : {self.agent_id.upper()}",
            f"║ Goal     : {self.goal}",
            f"║ Zone     : {self.assigned_zone}",
            f"║ Position : ({px:.1f}, {py:.1f}, {pz:.1f})",
            f"║ Sub-task : {self.sub_task}",
        ]

        # Phase block
        phase_str = self.mission_phase.value
        if self.phase_target:
            lbl, tx, ty, tc = self.phase_target
            phase_str += f" — {lbl} at ({tx:.1f},{ty:.1f}) conf={tc:.2f}"
        lines.append(f"║ Phase    : {phase_str}")
        guidance = _PHASE_GUIDANCE.get(self.mission_phase, "")
        if guidance:
            lines.append(f"║ → {guidance}")

        # Plan notes
        if self.plan_notes:
            lines.append("║")
            for ln in self.plan_notes.split("\n")[:4]:
                lines.append(f"║ Plan: {ln}")

        # Key findings
        lines.append("║")
        if self.key_findings:
            lines.append(f"║ Key findings ({len(self.key_findings)}):")
            for f in self.key_findings[:8]:
                lines.append("║" + f.to_line())
        else:
            lines.append("║ Key findings: none yet")

        # Recent events
        if event_log_summary and event_log_summary.strip() != "(none)":
            lines.append("║")
            lines.append("║ Recent events:")
            for ln in event_log_summary.strip().split("\n")[:6]:
                lines.append(f"║{ln}")

        # Explored zones
        if self.explored_zones:
            lines.append("║")
            lines.append("║ Explored zones (recent):")
            for z in self.explored_zones[-5:]:
                lines.append(f"║   {z}")

        # Peer status
        if self.peer_status:
            lines.append("║")
            lines.append("║ Partners:")
            for pid, status in self.peer_status.items():
                lines.append(f"║   {pid.upper()}: {status}")

        lines.append("╚═══════════════════════════════════════════════════════════")
        return "\n".join(lines)
