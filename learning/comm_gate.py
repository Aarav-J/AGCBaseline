"""
Communication gate variants.

All gates implement CommGateBase.decide(state) → detail_level string.

Detail levels
-------------
  "suppress"  — do not transmit
  "mention"   — label only, no coordinates  (low-value signal)
  "coords"    — label + coordinates         (actionable)
  "full"      — original message unchanged  (high value / urgent)

Gates
-----
  AlwaysBroadcastGate  — baseline: never suppress (used during data collection)
  NeverBroadcastGate   — ablation: always suppress
  EntropyGate          — threshold on partner information gain (interpretable baseline)
  MLPCommGate          — learned 2-layer MLP (static, deployed after offline training)
  OnlineCommGate       — MLPCommGate + online RL: adapts during deployment via
                          delayed reward signals from partner trajectory
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from learning.comm_state import CommState, STATE_DIM

DETAIL_LEVELS = ["suppress", "mention", "coords", "full"]
DETAIL_IDX    = {v: i for i, v in enumerate(DETAIL_LEVELS)}


class CommGateBase:
    def decide(self, state: CommState) -> str:
        raise NotImplementedError

    def decide_batch(self, states: list[CommState]) -> list[str]:
        return [self.decide(s) for s in states]


# ── Deterministic baselines ────────────────────────────────────────────────────

class AlwaysBroadcastGate(CommGateBase):
    """Never suppress. Used for data collection — ensures full coverage."""
    def decide(self, state: CommState) -> str:
        return "full"


class NeverBroadcastGate(CommGateBase):
    """Always suppress. Ablation: does silence hurt?"""
    def decide(self, state: CommState) -> str:
        return "suppress"


# ── Entropy / information-gain gate (interpretable baseline) ──────────────────

class EntropyGate(CommGateBase):
    """
    Threshold on partner information gain (the ToM signal).

    tau_suppress: partner_info_gain below this → suppress  (partner knows)
    tau_coords:   gain above this → coords level
    tau_full:     gain above this → full message

    Defaults give a smooth 4-level ramp.
    """

    def __init__(
        self,
        tau_suppress: float = 0.20,
        tau_coords:   float = 0.45,
        tau_full:     float = 0.65,
    ):
        self.tau_suppress = tau_suppress
        self.tau_coords   = tau_coords
        self.tau_full     = tau_full

    def decide(self, state: CommState) -> str:
        ig = state.partner_info_gain
        if ig < self.tau_suppress:
            return "suppress"
        if ig < self.tau_coords:
            return "mention"
        if ig < self.tau_full:
            return "coords"
        return "full"


# ── Learned MLP gate (static) ─────────────────────────────────────────────────

class MLPCommGate(CommGateBase):
    """
    2-hidden-layer MLP for communication gating.

    Pure-numpy inference — zero extra deploy dependencies.
    Weights are exported from the torch training run in train.py.

    Architecture: Linear(12→64) → ReLU → Linear(64→64) → ReLU → Linear(64→4)
    """

    def __init__(self, state_dim: int = STATE_DIM, hidden: int = 64):
        rng    = np.random.default_rng(42)
        scale1 = np.sqrt(2.0 / state_dim)
        scale2 = np.sqrt(2.0 / hidden)
        self.w1 = rng.standard_normal((state_dim, hidden)).astype(np.float32) * scale1
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.w2 = rng.standard_normal((hidden, hidden)).astype(np.float32) * scale2
        self.b2 = np.zeros(hidden, dtype=np.float32)
        self.w3 = rng.standard_normal((hidden, 4)).astype(np.float32) * scale2
        self.b3 = np.zeros(4, dtype=np.float32)

    # ── Forward ───────────────────────────────────────────────────────────────

    def _relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, x)

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max())
        return e / e.sum()

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (state_dim,) → probs: (4,)"""
        h1 = self._relu(x @ self.w1 + self.b1)
        h2 = self._relu(h1 @ self.w2 + self.b2)
        return self._softmax(h2 @ self.w3 + self.b3)

    def forward_batch(self, X: np.ndarray) -> np.ndarray:
        """X: (N, state_dim) → probs: (N, 4)"""
        h1     = self._relu(X @ self.w1 + self.b1)
        h2     = self._relu(h1 @ self.w2 + self.b2)
        logits = h2 @ self.w3 + self.b3
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    # ── Gate interface ────────────────────────────────────────────────────────

    def decide(self, state: CommState) -> str:
        probs = self.forward(state.to_tensor())
        return DETAIL_LEVELS[int(np.argmax(probs))]

    def decide_batch(self, states: list[CommState]) -> list[str]:
        X     = np.stack([s.to_tensor() for s in states])
        probs = self.forward_batch(X)
        return [DETAIL_LEVELS[int(i)] for i in np.argmax(probs, axis=1)]

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save weights to .npz (path may or may not include .npz suffix)."""
        np.savez(
            path,
            w1=self.w1, b1=self.b1,
            w2=self.w2, b2=self.b2,
            w3=self.w3, b3=self.b3,
        )

    @classmethod
    def load(cls, path: str) -> "MLPCommGate":
        """Load from .npz file (add suffix if missing)."""
        if not path.endswith(".npz"):
            path = path + ".npz"
        d    = np.load(path)
        gate = cls(state_dim=d["w1"].shape[0], hidden=d["w1"].shape[1])
        gate.w1, gate.b1 = d["w1"], d["b1"]
        gate.w2, gate.b2 = d["w2"], d["b2"]
        gate.w3, gate.b3 = d["w3"], d["b3"]
        return gate


# ── Online comm gate (adapts during deployment) ────────────────────────────────

@dataclass
class _Pending:
    """A broadcast decision awaiting its delayed reward signal."""
    state_vec:  np.ndarray   # 12-dim snapshot at decision time
    action_idx: int          # index into DETAIL_LEVELS
    label:      str
    x:          float
    y:          float
    ts:         float        # time.time() when broadcast was made


class OnlineCommGate(MLPCommGate):
    """
    MLPCommGate that adapts its weights in real-time during a mission.

    How it works
    ------------
    1. Every time the agent broadcasts a detection, submit_pending() registers
       the (state, action, location, timestamp) in a pending buffer.
    2. At the start of each LLM turn, resolve_rewards() is called with the
       partner's recent trajectory.  For each pending entry:
         - If partner's position moved within investigate_radius of the broadcast
           location after the broadcast → reward = +1.0 (actionable)
         - If the reward_window_s timeout expires with no investigation → reward = −0.05
       The resolved (state, action, reward) tuples go into a replay buffer.
    3. Whenever the replay buffer has enough samples a mini-batch gradient
       update is computed via pure-numpy backpropagation.
    4. Epsilon-greedy exploration: 10% of decisions are overridden with a
       random action so the gate observes outcomes it would normally suppress.
       Epsilon decays toward epsilon_min over time.
    5. save() / load() are inherited from MLPCommGate — updated weights persist
       across missions for continual learning.

    Learning rate hierarchy
    -----------------------
      offline training (train.py):  lr = 1e-3  (large updates, clean data)
      online deployment (here):     lr = 5e-5  (tiny, don't destroy prior)

    Gradient clipping (clip_norm = 1.0) prevents a single bad experience from
    catastrophically overwriting the offline prior.
    """

    def __init__(
        self,
        state_dim:           int   = STATE_DIM,
        hidden:              int   = 64,
        online_lr:           float = 5e-5,
        epsilon:             float = 0.10,
        epsilon_min:         float = 0.02,
        epsilon_decay:       float = 0.995,   # per weight update
        buffer_size:         int   = 300,
        min_batch:           int   = 8,
        reward_window_s:     float = 60.0,
        investigate_radius:  float = 15.0,
        clip_norm:           float = 1.0,
    ):
        super().__init__(state_dim, hidden)
        self.online_lr          = online_lr
        self.epsilon            = epsilon
        self.epsilon_min        = epsilon_min
        self.epsilon_decay      = epsilon_decay
        self.reward_window      = reward_window_s
        self.investigate_radius = investigate_radius
        self.clip_norm          = clip_norm

        self._pending:  list[_Pending]       = []
        self._replay:   deque                = deque(maxlen=buffer_size)
        self._min_batch = min_batch
        self._n_updates = 0
        self._rng       = np.random.default_rng()

    # ── Gate interface (ε-greedy override) ───────────────────────────────────

    def decide(self, state: CommState) -> str:
        if self._rng.random() < self.epsilon:
            # Exploration: random action (ensures we observe all outcomes)
            return DETAIL_LEVELS[int(self._rng.integers(0, 4))]
        return super().decide(state)   # greedy

    # ── Pending reward registration ───────────────────────────────────────────

    def submit_pending(
        self,
        state:  CommState,
        action: str,
        label:  str,
        x:      float,
        y:      float,
    ) -> None:
        """Register a just-executed broadcast for later reward assignment."""
        self._pending.append(_Pending(
            state_vec  = state.to_tensor(),
            action_idx = DETAIL_IDX[action],
            label      = label,
            x          = x,
            y          = y,
            ts         = time.time(),
        ))

    # ── Reward resolution + weight update ────────────────────────────────────

    def resolve_rewards(
        self,
        partner_positions: list[tuple[float, float, float]],  # (x, y, ts)
        now: float,
    ) -> int:
        """
        Evaluate pending broadcast decisions against partner trajectory.

        partner_positions: recent (x, y, ts) tuples from PartnerBeliefModel.
        now:               current time.time().

        Returns number of entries resolved this call.
        """
        resolved     = 0
        still_pending: list[_Pending] = []

        for p in self._pending:
            age = now - p.ts

            if age > self.reward_window:
                # Timed out — partner never investigated
                self._buffer_and_update(p.state_vec, p.action_idx, reward=-0.05)
                resolved += 1
            else:
                # Check if partner moved to this location after the broadcast
                investigated = any(
                    pts > p.ts
                    and math.hypot(px - p.x, py - p.y) < self.investigate_radius
                    for px, py, pts in partner_positions
                )
                if investigated:
                    self._buffer_and_update(p.state_vec, p.action_idx, reward=+1.0)
                    resolved += 1
                else:
                    still_pending.append(p)

        self._pending = still_pending
        return resolved

    # ── Gradient update ───────────────────────────────────────────────────────

    def _buffer_and_update(
        self, x: np.ndarray, action_idx: int, reward: float
    ) -> None:
        self._replay.append((x, action_idx, reward))
        if len(self._replay) < self._min_batch:
            return

        batch_n = min(32, len(self._replay))
        indices = self._rng.choice(len(self._replay), batch_n, replace=False)
        batch   = [self._replay[i] for i in indices]

        X  = np.stack([b[0] for b in batch])            # (N, 12)
        ya = np.array([b[1] for b in batch], dtype=int) # (N,)
        r  = np.array([b[2] for b in batch])            # (N,)

        # Sample weights proportional to |reward|
        w = np.abs(r)
        w = w / (w.max() + 1e-8)

        # ── Forward pass ──────────────────────────────────────────────────────
        h1     = np.maximum(0.0, X  @ self.w1 + self.b1)   # (N, H)
        h2     = np.maximum(0.0, h1 @ self.w2 + self.b2)   # (N, H)
        logits = h2 @ self.w3 + self.b3                     # (N, 4)
        logits -= logits.max(axis=1, keepdims=True)
        probs  = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)            # (N, 4)

        # ── Gradient of cross-entropy at output ───────────────────────────────
        # dL/dlogits for CE loss
        d_out = probs.copy()
        d_out[np.arange(batch_n), ya] -= 1.0

        # Policy gradient sign:
        #   r > 0 → reinforce chosen action (use CE gradient as-is)
        #   r < 0 → penalise chosen action (negate CE gradient)
        signs  = np.where(r > 0, 1.0, -1.0)[:, None]
        d_out  = d_out * signs * w[:, None] / batch_n

        # ── Backprop through layer 3 ──────────────────────────────────────────
        dw3 = h2.T @ d_out          # (H, 4)
        db3 = d_out.sum(axis=0)     # (4,)

        # ── Backprop through layer 2 ──────────────────────────────────────────
        d_h2  = d_out @ self.w3.T                           # (N, H)
        d_h2 *= (h2 > 0).astype(np.float32)                # ReLU mask
        dw2   = h1.T @ d_h2                                 # (H, H)
        db2   = d_h2.sum(axis=0)

        # ── Backprop through layer 1 ──────────────────────────────────────────
        d_h1  = d_h2 @ self.w2.T                            # (N, H)
        d_h1 *= (h1 > 0).astype(np.float32)                # ReLU mask
        dw1   = X.T @ d_h1                                  # (12, H)
        db1   = d_h1.sum(axis=0)

        # ── Gradient clipping ─────────────────────────────────────────────────
        c = self.clip_norm
        for g in (dw1, db1, dw2, db2, dw3, db3):
            np.clip(g, -c, c, out=g)

        # ── Weight update (SGD) ───────────────────────────────────────────────
        lr = self.online_lr
        self.w1 -= lr * dw1;  self.b1 -= lr * db1
        self.w2 -= lr * dw2;  self.b2 -= lr * db2
        self.w3 -= lr * dw3;  self.b3 -= lr * db3

        # Decay exploration after each weight update
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self._n_updates += 1

    # ── Diagnostics ──────────────────────────────────────────────────────────

    def stats(self) -> dict:
        return {
            "n_updates":  self._n_updates,
            "epsilon":    round(self.epsilon, 4),
            "pending":    len(self._pending),
            "replay_buf": len(self._replay),
        }
