"""
Per-mission data collection for communication policy training.

Usage
-----
In mission_agent.py, pass --collect-data to create a DataCollector and
pass it to run_agent().  The collector logs every broadcast decision with:
  - the 12-dim state vector at decision time
  - the gate action taken ("full" during data collection)
  - the detection label/coords for retroactive labeling
  - partner positions (for trajectory-based coverage checking)

After the mission, reward_labeler.py reads the output JSON and assigns
rewards, then train.py converts it to a training set.

Output format
-------------
{
  "rollout_id": "hawk_20260501_143200",
  "agent_id": "hawk",
  "outcome": {"success": bool, "time_s": float, "n_broadcasts": int},
  "events": [
    {
      "ts": float,           ← seconds since mission start
      "agent_id": "hawk",
      "label": "person",
      "x": 19.0, "y": -14.0,
      "confidence": 0.82,
      "state_vec": [0.18, 0.82, ...],   ← 12 floats
      "actual_action": "full",
      "reward": null,        ← filled in by reward_labeler.py
      "redundant": false,    ← filled in by reward_labeler.py
      "partner_investigated": false
    },
    ...
  ],
  "partner_trajectory": [[ts, from_id, x, y], ...],
}
"""

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from learning.comm_state import CommState


@dataclass
class BroadcastEvent:
    ts:              float
    agent_id:        str
    label:           str
    x:               float
    y:               float
    confidence:      float
    state_vec:       list        # 12 floats
    actual_action:   str         # detail level used
    reward:          Optional[float] = None
    redundant:       bool = False
    partner_investigated: bool = False


class DataCollector:
    """
    Attached to one agent for one mission run.

    All timestamps are seconds since mission start (for reproducibility).
    """

    def __init__(
        self,
        rollout_id: str,
        agent_id:   str,
        output_path: str,
    ):
        self.rollout_id   = rollout_id
        self.agent_id     = agent_id
        self.output_path  = output_path

        self.events: list[BroadcastEvent] = []
        # [(ts, from_id, x, y)] — for post-hoc coverage analysis
        self.partner_trajectory: list[tuple] = []

        self._mission_start = time.time()
        self._success       = False
        self._final_time    = 0.0
        self._saved         = False

    # ── Logging ───────────────────────────────────────────────────────────────

    def log_broadcast(
        self,
        state:   CommState,
        action:  str,
        label:   str,
        x:       float,
        y:       float,
        conf:    float,
    ) -> None:
        """Call from broadcast() inside ToolContext each time a message goes out."""
        self.events.append(BroadcastEvent(
            ts            = time.time() - self._mission_start,
            agent_id      = self.agent_id,
            label         = label,
            x             = x,
            y             = y,
            confidence    = conf,
            state_vec     = state.to_tensor().tolist(),
            actual_action = action,
        ))

    def log_partner_position(self, from_id: str, x: float, y: float) -> None:
        """Call whenever a partner [POSITION] heartbeat is parsed."""
        self.partner_trajectory.append(
            (time.time() - self._mission_start, from_id, float(x), float(y))
        )

    # ── Finalization ──────────────────────────────────────────────────────────

    def finalize(self, success: bool, n_broadcasts: int) -> None:
        """Call at mission end (success or timeout).  Writes JSON to disk."""
        self._success    = success
        self._final_time = time.time() - self._mission_start
        self._save()

    def _save(self) -> None:
        if self._saved:
            return
        self._saved = True
        os.makedirs(os.path.dirname(os.path.abspath(self.output_path)), exist_ok=True)
        data = {
            "rollout_id": self.rollout_id,
            "agent_id":   self.agent_id,
            "outcome": {
                "success":      self._success,
                "time_s":       self._final_time,
                "n_broadcasts": len(self.events),
            },
            "events":             [asdict(e) for e in self.events],
            "partner_trajectory": self.partner_trajectory,
        }
        with open(self.output_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[DataCollector/{self.agent_id}] Saved {len(self.events)} event(s) → {self.output_path}")
