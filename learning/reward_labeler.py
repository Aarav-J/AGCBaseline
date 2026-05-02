"""
Post-hoc reward labeling for broadcast decisions.

Reads rollout JSONs written by DataCollector and assigns a scalar reward
to each broadcast event.  Results are written back to the same file.

Reward components
-----------------
  +0.3                mission success bonus (shared across all decisions)
  −beta               per-broadcast token cost (default β = 0.05)
  +1.0                partner moved toward this location after broadcast
                        (within investigation_radius m, investigation_window s)
  −0.5                redundant: same label within 20m, 30s earlier
  +0.5 × is_target    target-relevant broadcast on a successful mission
  −1.0                false positive: partner investigated, found nothing
                        (proxy: broadcast of conf < 0.3 that was "full")

Usage
-----
  python -m learning.reward_labeler --dir ./rollout_data
  # or import and call label_rollout() directly
"""

import argparse
import json
import math
import os


def label_rollout(
    path: str,
    beta: float = 0.05,
    investigation_radius: float = 15.0,
    investigation_window: float = 60.0,
    redundancy_radius: float = 20.0,
    redundancy_window: float = 30.0,
) -> dict:
    """
    Assign rewards to every event in a rollout JSON.
    Modifies the file in-place and returns the updated data dict.
    """
    with open(path) as f:
        data = json.load(f)

    events      = data.get("events", [])
    outcome     = data.get("outcome", {})
    partner_traj = data.get("partner_trajectory", [])

    success = outcome.get("success", False)

    for i, ev in enumerate(events):
        reward = 0.0

        # Mission success bonus
        if success:
            reward += 0.3

        # Per-broadcast cost
        if ev.get("actual_action", "full") != "suppress":
            reward -= beta

        ev_ts = ev.get("ts", 0.0)
        ev_x  = ev.get("x", 0.0)
        ev_y  = ev.get("y", 0.0)

        # ── Actionability: did partner head toward this location? ─────────────
        actionable = False
        for traj_ts, from_id, px, py in partner_traj:
            if ev_ts < traj_ts < ev_ts + investigation_window:
                if math.hypot(px - ev_x, py - ev_y) < investigation_radius:
                    actionable = True
                    break
        if actionable:
            reward += 1.0
            ev["partner_investigated"] = True

        # ── Redundancy: same label broadcast within radius/window before ──────
        redundant = False
        for j, other in enumerate(events):
            if j >= i:
                break
            if (other.get("label") == ev.get("label")
                    and other.get("actual_action", "full") != "suppress"
                    and (ev_ts - other.get("ts", 0.0)) < redundancy_window
                    and math.hypot(
                        other.get("x", 0.0) - ev_x,
                        other.get("y", 0.0) - ev_y
                    ) < redundancy_radius):
                redundant = True
                break
        if redundant:
            reward -= 0.5
            ev["redundant"] = True

        # ── Target-relevant on success ────────────────────────────────────────
        state_vec = ev.get("state_vec", [])
        is_relevant = state_vec[3] if len(state_vec) > 3 else 0.0
        if is_relevant > 0.5 and success:
            reward += 0.5

        # ── Proxy false positive: low-conf "full" broadcast not investigated ──
        conf = ev.get("confidence", 1.0)
        if conf < 0.30 and ev.get("actual_action") == "full" and not actionable:
            reward -= 1.0

        ev["reward"] = round(float(reward), 4)

    data["events"] = events
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

    n_labeled = sum(1 for e in events if e.get("reward") is not None)
    pos = sum(1 for e in events if (e.get("reward") or 0) > 0)
    neg = sum(1 for e in events if (e.get("reward") or 0) < 0)
    print(f"[RewardLabeler] {os.path.basename(path)}: "
          f"{n_labeled} events, {pos} positive, {neg} negative.")
    return data


def label_directory(
    directory: str,
    **kwargs,
) -> int:
    """Label all JSON rollout files in a directory. Returns count processed."""
    count = 0
    for fname in sorted(os.listdir(directory)):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(directory, fname)
        try:
            label_rollout(path, **kwargs)
            count += 1
        except Exception as e:
            print(f"[RewardLabeler] Error on {fname}: {e}")
    print(f"[RewardLabeler] Labeled {count} rollout(s) in {directory}.")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Label reward for rollout JSONs")
    parser.add_argument("--dir",  required=True, help="Directory of rollout JSON files")
    parser.add_argument("--beta", type=float, default=0.05, help="Per-broadcast cost")
    args = parser.parse_args()
    label_directory(args.dir, beta=args.beta)
