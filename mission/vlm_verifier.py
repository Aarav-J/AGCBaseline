"""
Background VLM second-opinion verifier.

Runs in its own thread per agent.  Every ``interval`` seconds it:
  1. Picks the top goal-matching SOG candidates (the ones the planner is most
     likely to commit to).
  2. Rotates the camera/gimbal to face each candidate and grabs a frame.
  3. Sends those frames to Claude vision with the mission goal as context.
  4. Parses the verdict and tags each candidate as VLM-confirmed or
     VLM-rejected on the SOG.

The VLM is a slower, more discriminating signal than GDINO, so it filters
out false positives GDINO is prone to (e.g. labelling a small grid artifact
as 'structure').  A real deployment would run an on-device VLM on a
Jetson AGX Orin — ~60s per inference — so we sleep to match that latency.
This keeps the rest of the system honest about how stale the VLM verdict
will be at planning time.

Usage (started from agent_loop.run_agent):
    vlm = VlmVerifier(agent_id, sim_id, goal, sog, send_cmd)
    vlm.start()
    ...
    vlm.stop(); vlm.join()
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import threading
import time
from typing import Callable, Optional

import numpy as np
from PIL import Image


# ── Defaults ─────────────────────────────────────────────────────────────────

VLM_INTERVAL_S     = 30.0     # how often to run the verifier
VLM_LATENCY_S      = 60.0     # simulated total round-trip (matches Jetson AGX Orin)
VLM_CAND_MAX       = 3        # how many top SOG candidates to check per cycle
VLM_FRAME_SETTLE_S = 1.5      # wait for camera buffer after a heading change
VLM_IMAGE_MAX_DIM  = 512      # downscale frames before encoding
VLM_MIN_CAND_DIST_M = 5.0     # skip VLM verification for candidates this close to
                              # the agent — close frames are dominated by self-body /
                              # floor texture and produce unreliable verdicts.


def _b64_jpeg(arr: np.ndarray, max_dim: int = VLM_IMAGE_MAX_DIM) -> str:
    """Encode an RGB uint8 ndarray as a base64 JPEG, downscaled to ``max_dim``."""
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    img = Image.fromarray(arr.astype(np.uint8))
    w, h = img.size
    s = min(1.0, max_dim / float(max(w, h)))
    if s < 1.0:
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def _heading_to_target(rx: float, ry: float, tx: float, ty: float) -> float:
    """World-frame heading (degrees) from (rx, ry) toward (tx, ty)."""
    return float(math.degrees(math.atan2(ty - ry, tx - rx)))


# ── VLM clients ──────────────────────────────────────────────────────────────

_VLM_PROMPT_HEAD = (
    "You are a strict, skeptical vision verifier for a robot search team.\n"
    "Mission goal: \"{goal}\".\n\n"
    "Your job: given an image and a candidate detection (label + world "
    "coordinates), decide whether the image clearly contains the OBJECT "
    "DESCRIBED IN THE GOAL — not just any plausible-looking surface.\n\n"
    "Default to REJECT. Confirm a candidate ONLY if the image plainly shows "
    "an object that visually matches what the goal describes, identifiable "
    "by distinctive features (overall shape, size relative to scene, context, "
    "color), and occupies a meaningful portion of the frame.\n\n"
    "REJECT in these common false-positive cases:\n"
    "  - Frame is mostly empty floor or sky with no clear target object.\n"
    "  - Only a tiny distant silhouette (<5% of frame) — too small to verify.\n"
    "  - Frame shows ONLY robot self-body parts (legs, rotors, chassis fill "
    "the lower portion with no other context).\n"
    "  - Frame is dominated by smooth featureless surfaces with no "
    "recognizable target geometry.\n"
    "  - The visible object's category doesn't match the goal — e.g. a "
    "vehicle when the goal is a building, or a building when the goal is a "
    "specific person.\n"
    "  - Rendering artifacts, shadows, or floor texture only.\n\n"
    "Do NOT hallucinate the target from the goal description. If the visible "
    "object lacks distinctive features tying it to the goal, REJECT. It is "
    "better to reject a borderline candidate than to confirm a misidentified "
    "one — false confirms cause the robot team to commit to wrong coordinates."
)

_VLM_PROMPT_TAIL = (
    "Respond with ONLY a JSON object:\n"
    "{\"verdicts\": [{\"i\": 1, \"confirmed\": true|false, "
    "\"reason\": \"short phrase\", "
    "\"bbox\": {\"u\": 0..1, \"v\": 0..1, \"w\": 0..1, \"h\": 0..1}, "
    "\"region\": \"left|center|right\", "
    "\"distance_m\": float}, ...]}.\n"
    "Be strict — confirm ONLY if the image shows a clear building/church/"
    "structure matching the goal. For confirmed candidates ONLY, also report:\n"
    "  - bbox: a tight image-normalized bounding box around the matching "
    "building. u = left edge / image_width, v = top edge / image_height, "
    "w = width / image_width, h = height / image_height. Use values in [0,1]. "
    "Make it as tight as you can.\n"
    "  - region: which horizontal third of the image the building occupies "
    "most (left / center / right) — this is a coarse fallback if bbox isn't "
    "reliable.\n"
    "  - distance_m: rough metres-to-the-building estimate, 2..80. Use scale "
    "and perspective cues.\n"
    "Omit bbox / region / distance_m when not confirmed."
)


def _parse_verdicts(text: str, n_frames: int) -> list[dict]:
    """Shared parser for both Claude and OpenAI verifier text responses."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return [{"confirmed": False, "reason": "no JSON in VLM response"}
                for _ in range(n_frames)]
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return [{"confirmed": False, "reason": "VLM JSON parse failed"}
                for _ in range(n_frames)]
    out = [{"confirmed": False, "reason": "missing"} for _ in range(n_frames)]
    for v in obj.get("verdicts", []):
        try:
            idx = int(v["i"]) - 1
            if not (0 <= idx < n_frames):
                continue
            region = v.get("region")
            region = (str(region).lower().strip()
                      if isinstance(region, str) else None)
            if region not in ("left", "center", "right"):
                region = None
            try:
                dist = float(v.get("distance_m"))
                if not (1.0 <= dist <= 150.0):
                    dist = None
            except (TypeError, ValueError):
                dist = None
            # bbox: optional, must be all 4 numbers in [0,1] and w/h > 0
            bbox_in = v.get("bbox") or {}
            bbox = None
            try:
                u = float(bbox_in.get("u")); vv = float(bbox_in.get("v"))
                w = float(bbox_in.get("w")); h  = float(bbox_in.get("h"))
                if (0.0 <= u <= 1.0 and 0.0 <= vv <= 1.0
                        and 0.0 < w <= 1.0 and 0.0 < h <= 1.0
                        and u + w <= 1.001 and vv + h <= 1.001):
                    bbox = {"u": u, "v": vv, "w": w, "h": h}
            except (TypeError, ValueError, AttributeError):
                bbox = None
            out[idx] = {
                "confirmed":  bool(v.get("confirmed", False)),
                "reason":     str(v.get("reason", ""))[:200],
                "region":     region,
                "distance_m": dist,
                "bbox":       bbox,
            }
        except Exception:
            continue
    return out


class _ClaudeVlm:
    """Anthropic vision API wrapper."""

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model = model
        self._client = None

    def _ensure(self):
        if self._client is not None:
            return
        import anthropic
        self._client = anthropic.Anthropic()

    def verify(self, goal: str, frames: list[tuple[np.ndarray, dict]]) -> list[dict]:
        if not frames:
            return []
        self._ensure()
        content: list = [{"type": "text", "text": _VLM_PROMPT_HEAD.format(goal=goal)}]
        for i, (img, cand) in enumerate(frames, start=1):
            content.append({"type": "text",
                            "text": f"--- Candidate {i}: GDINO label='{cand['label']}' "
                                    f"at ({cand['x']:.1f},{cand['y']:.1f}) "
                                    f"conf={cand['confidence']:.2f} ---"})
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg",
                "data": _b64_jpeg(img),
            }})
        content.append({"type": "text", "text": _VLM_PROMPT_TAIL})
        resp = self._client.messages.create(
            model=self.model, max_tokens=500,
            messages=[{"role": "user", "content": content}],
        )
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return _parse_verdicts(text, len(frames))


class _OpenAiVlm:
    """OpenAI vision API wrapper (gpt-4o / gpt-4o-mini)."""

    def __init__(self, model: str = "gpt-4o"):
        self.model = model
        self._client = None

    def _ensure(self):
        if self._client is not None:
            return
        import openai
        # API key picked up from OPENAI_API_KEY env var by default.
        self._client = openai.OpenAI()

    def verify(self, goal: str, frames: list[tuple[np.ndarray, dict]]) -> list[dict]:
        if not frames:
            return []
        self._ensure()
        content: list = [{"type": "text", "text": _VLM_PROMPT_HEAD.format(goal=goal)}]
        for i, (img, cand) in enumerate(frames, start=1):
            content.append({"type": "text",
                            "text": f"--- Candidate {i}: GDINO label='{cand['label']}' "
                                    f"at ({cand['x']:.1f},{cand['y']:.1f}) "
                                    f"conf={cand['confidence']:.2f} ---"})
            b64 = _b64_jpeg(img)
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text": _VLM_PROMPT_TAIL})
        resp = self._client.chat.completions.create(
            model=self.model, max_tokens=500,
            messages=[{"role": "user", "content": content}],
        )
        text = (resp.choices[0].message.content or "").strip()
        return _parse_verdicts(text, len(frames))


def _make_vlm(model: str):
    """Pick VLM impl from a model-name string."""
    m = (model or "").lower()
    if m.startswith("gpt") or m.startswith("openai") or "/" in m and "openai" in m:
        return _OpenAiVlm(model=model)
    return _ClaudeVlm(model=model)


# ── Verifier thread ──────────────────────────────────────────────────────────

class VlmVerifier(threading.Thread):
    """Background loop that calls the VLM and tags SOG entries.

    The thread sleeps ``interval`` seconds between cycles, then runs one
    verification pass.  After the (fast) Claude call, it sleeps the remainder
    of ``simulated_latency`` so the wall-clock cycle matches an on-device
    Jetson AGX Orin inference.
    """

    def __init__(
        self,
        agent_id: str,
        sim_id: str,
        goal: str,
        sog,
        send_cmd: Callable,
        peer_comm=None,
        interval: float = VLM_INTERVAL_S,
        simulated_latency: float = VLM_LATENCY_S,
        max_candidates: int = VLM_CAND_MAX,
        model: str = "claude-sonnet-4-6",
        eval_log_path: Optional[str] = None,
    ):
        super().__init__(daemon=True, name=f"vlm-{agent_id}")
        self.agent_id          = agent_id
        self.sim_id            = sim_id
        self.goal              = goal
        self.sog               = sog
        self.send              = send_cmd
        self.peer_comm         = peer_comm
        self.interval          = float(interval)
        self.simulated_latency = float(simulated_latency)
        self.max_candidates    = int(max_candidates)
        self.eval_log_path     = eval_log_path
        self._stop             = threading.Event()
        self._lock             = threading.Lock()
        self._vlm              = _make_vlm(model)
        self.model             = model
        self._cycle            = 0
        # Heading-set command depends on platform; same as gimbal_sweep().
        self._set_heading_cmd = (
            "set_uav_look_heading" if sim_id == "uav" else "set_ugv_heading"
        )

    def stop(self):
        self._stop.set()

    def run(self):
        print(f"[VLM/{self.agent_id}] Verifier started "
              f"(interval={self.interval}s, latency={self.simulated_latency}s).")
        # Initial delay so agents have time to populate the SOG.
        if self._stop.wait(self.interval):
            return
        while not self._stop.is_set():
            try:
                self._cycle += 1
                self._run_one_cycle()
            except Exception as e:
                print(f"[VLM/{self.agent_id}] cycle error: {e}")
            if self._stop.wait(self.interval):
                break

    # ── Cycle ────────────────────────────────────────────────────────────────

    def _run_one_cycle(self) -> None:
        cycle_t0 = time.time()
        # Fetch agent pose once for both candidate filtering and downstream
        # heading calculations.
        agent_xy: "tuple[float, float] | None" = None
        try:
            pose = self.send({"cmd": "get_pose", "agent": self.sim_id})
            if pose.get("ok") and pose.get("result"):
                agent_xy = (float(pose["result"]["position"][0]),
                            float(pose["result"]["position"][1]))
        except Exception:
            pass

        cands = self._pick_candidates(agent_xy=agent_xy)
        if not cands:
            self._log_event({"kind": "vlm_skip", "reason": "no goal candidates",
                             "cycle": self._cycle})
            return

        # Capture per-candidate snapshot (rgb + depth + pose).  Keep the
        # full snapshot so we can re-project the center pixel after a confirm.
        snaps: list[tuple[dict, dict]] = []
        for c in cands:
            snap = self._capture_snapshot_toward(c["x"], c["y"])
            if snap is not None:
                snaps.append((snap, c))

        if not snaps:
            self._log_event({"kind": "vlm_skip", "reason": "no frames captured",
                             "cycle": self._cycle, "n_cands": len(cands)})
            return

        # The VLM only needs the RGB; bundle accordingly.
        frames: list[tuple[np.ndarray, dict]] = [(s["rgb"], c) for s, c in snaps]

        # Persist the exact frames sent to the VLM so we can debug verdicts.
        if self.eval_log_path:
            try:
                fdir = os.path.join(os.path.dirname(self.eval_log_path),
                                    f"vlm_cycle_{self._cycle:03d}")
                os.makedirs(fdir, exist_ok=True)
                for i, (img, cand) in enumerate(frames, start=1):
                    Image.fromarray(img[:, :, :3].astype(np.uint8)).save(
                        os.path.join(fdir,
                            f"cand{i}_{cand['label']}_{cand['x']:.1f}_{cand['y']:.1f}.jpg"),
                        quality=85,
                    )
            except Exception as e:
                print(f"[VLM/{self.agent_id}] frame dump error: {e}")

        print(f"[VLM/{self.agent_id}] cycle {self._cycle}: calling Claude with "
              f"{len(frames)} candidate frame(s)…")
        api_t0 = time.time()
        try:
            verdicts = self._vlm.verify(self.goal, frames)
        except Exception as e:
            print(f"[VLM/{self.agent_id}] Claude call failed: {e}")
            self._log_event({"kind": "vlm_error", "cycle": self._cycle,
                             "error": str(e)[:300]})
            verdicts = []
        api_dt = time.time() - api_t0

        # Apply verdicts to SOG.  On CONFIRM we additionally re-project the
        # image-center pixel using the same snapshot's depth array — when this
        # disagrees with the original SOG entry by >5m, the GDINO+depth
        # pipeline put it in the wrong place.  Inject a corrected entry at
        # the re-projected coordinates (marked VLM-confirmed) and reject the
        # old one.  This lets the agent navigate to where the VLM actually
        # saw the goal-target, not the noisy bbox-depth projection.
        #
        # HCRA_VLM_FILTER_ONLY=1 — VLM acts as a filter only: REJECTs are
        # applied to the SOG, CONFIRMs are dropped. For testing whether
        # VLM-as-confirmer is net helpful or harmful.
        filter_only = bool(os.environ.get("HCRA_VLM_FILTER_ONLY"))
        from mission.agent_loop import _extract_goal_keywords
        goal_kws = _extract_goal_keywords(self.goal)
        reproj_events: list[dict] = []
        for (snap, cand), v in zip(snaps, verdicts):
            if not v.get("confirmed"):
                self.sog.vlm_reject(cand["label"], cand["x"], cand["y"],
                                    reason=v.get("reason", ""))
                continue
            if filter_only:
                # Filter-only mode: drop the confirm but DON'T mark the SOG
                # entry as VLM-confirmed (leaves it untagged so the planner
                # treats it as ordinary GDINO output, not a verified goal).
                print(f"[VLM/{self.agent_id}] filter-only: dropping confirm of "
                      f"{cand['label']}@({cand['x']:.1f},{cand['y']:.1f})")
                continue

            old_xy = (float(cand["x"]), float(cand["y"]))
            new_xy = self._reproject_center(
                snap, region=v.get("region"), vlm_distance=v.get("distance_m"),
                bbox=v.get("bbox"),
            )
            # Sanity: drop reprojections that landed implausibly far from the
            # agent (typically a sky-pixel backprojection). VLM frequently
            # over-estimates distance, but >60m from the camera is almost
            # certainly a bad sample given our world scale.
            if new_xy is not None:
                cam_xy = (float(snap["cam_pos"][0]), float(snap["cam_pos"][1]))
                if math.hypot(new_xy[0] - cam_xy[0], new_xy[1] - cam_xy[1]) > 60.0:
                    new_xy = None
            err = (math.hypot(new_xy[0] - old_xy[0], new_xy[1] - old_xy[1])
                   if new_xy is not None else 0.0)
            final_xy = new_xy if (new_xy is not None and err > 5.0) else old_xy
            relocated = (new_xy is not None and err > 5.0)

            if relocated:
                self.sog.vlm_reject(
                    cand["label"], old_xy[0], old_xy[1],
                    reason=(f"VLM confirmed image but projection was off by "
                            f"{err:.1f}m → relocated to "
                            f"({final_xy[0]:.1f},{final_xy[1]:.1f})"),
                )
                reproj_events.append({
                    "label":        cand["label"],
                    "old":          list(old_xy),
                    "new":          list(final_xy),
                    "delta_m":      err,
                    "had_bbox":     v.get("bbox") is not None,
                    "vlm_distance": v.get("distance_m"),
                })

            # If GDINO mislabeled this (e.g. "vehicle"/"tree" for the church),
            # inject a goal-matching "structure" entry at final coords so the
            # planner's goal-match logic actually picks it up.
            lbl_lower = str(cand["label"]).lower()
            label_is_goal = any(kw in lbl_lower or lbl_lower in kw for kw in goal_kws)
            if not label_is_goal:
                self.sog.inject_peer_detection(
                    "structure", final_xy[0], final_xy[1],
                    float(cand.get("confidence", 0.6)),
                    source_agent="vlm",
                )
                self.sog.vlm_confirm(
                    "structure", final_xy[0], final_xy[1],
                    reason=v.get("reason", "")
                           + f" [relabeled from '{cand['label']}']",
                )

            # Either inject at the corrected coords (if we moved) or just
            # confirm in place.  In both cases we confirm so subsequent VLM
            # cycles don't re-check the same bucket.
            if relocated:
                self.sog.inject_peer_detection(
                    cand["label"], final_xy[0], final_xy[1],
                    float(cand.get("confidence", 0.6)),
                    source_agent="vlm",
                )
                self.sog.vlm_confirm(
                    cand["label"], final_xy[0], final_xy[1],
                    reason=(v.get("reason", "")
                            + f" [re-projected, Δ={err:.1f}m]"),
                )
            else:
                self.sog.vlm_confirm(cand["label"], cand["x"], cand["y"],
                                     reason=v.get("reason", ""))

        # Sleep the remainder of the simulated Jetson latency so the verdict
        # is "visible" to the rest of the system only after ~60s wall-clock.
        sleep_left = max(0.0, self.simulated_latency - api_dt)
        msg = ", ".join(f"#{i+1}={'OK' if v.get('confirmed') else 'NO'}"
                        for i, v in enumerate(verdicts))
        print(f"[VLM/{self.agent_id}] cycle {self._cycle}: {msg or 'no verdicts'} "
              f"(api={api_dt:.1f}s, simulating jetson sleep={sleep_left:.1f}s)")
        self._log_event({
            "kind": "vlm_cycle", "cycle": self._cycle,
            "wall_s":     time.time() - cycle_t0,
            "api_s":      api_dt,
            "candidates": [{"label": c["label"], "x": c["x"], "y": c["y"],
                            "conf": c["confidence"]} for c in cands],
            "verdicts":   verdicts,
            "reprojections": reproj_events,
        })
        if self._stop.wait(sleep_left):
            return

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _pick_candidates(self, agent_xy: "tuple[float, float] | None" = None) -> list[dict]:
        """Candidates the VLM should check this cycle.

        Two passes:
          1. Untagged goal-matching SOG entries, ranked by confidence.
          2. If room remains: untagged high-confidence entries with ANY label.
             GDINO frequently mislabels the goal target as "vehicle" / "tree";
             letting the VLM rule on those too means a confirmed mislabel
             becomes a goal-matching "structure" entry via the relabel path.
        Tagged entries (confirmed or rejected) are skipped so each cycle
        reaches fresh candidates. Candidates within VLM_MIN_CAND_DIST_M of
        the agent are also skipped — close frames are dominated by self-body
        and floor texture and produce unreliable verdicts.
        """
        from mission.agent_loop import _extract_goal_keywords  # avoid circular at import time
        kws = _extract_goal_keywords(self.goal)
        objs = self.sog.get_objects(conf_threshold=0.0)

        def _untagged(o: dict) -> bool:
            return self.sog.vlm_status(o["label"], o["x"], o["y"]) is None

        def _is_goal_label(o: dict) -> bool:
            lbl = str(o.get("label", "")).lower()
            return any(kw in lbl or lbl in kw for kw in kws) if kws else False

        def _far_enough(o: dict) -> bool:
            if agent_xy is None:
                return True
            return math.hypot(o["x"] - agent_xy[0], o["y"] - agent_xy[1]) \
                   >= VLM_MIN_CAND_DIST_M

        # Pass 1: goal-matching, far enough, by confidence desc.
        primary = sorted(
            (o for o in objs if _untagged(o) and _is_goal_label(o) and _far_enough(o)),
            key=lambda o: -o["confidence"],
        )[: self.max_candidates]

        room = self.max_candidates - len(primary)
        if room <= 0:
            return primary

        # Pass 2: non-goal-matching but conf ≥ 0.4 — possible mislabels.
        secondary = sorted(
            (o for o in objs if _untagged(o) and not _is_goal_label(o)
             and float(o["confidence"]) >= 0.4 and _far_enough(o)),
            key=lambda o: -o["confidence"],
        )[: room]

        return primary + secondary

    def _capture_snapshot_toward(self, tx: float, ty: float) -> "dict | None":
        """Rotate gimbal/body toward (tx,ty) and capture one full snapshot.

        Returns a dict with keys: rgb (HxWx3 uint8), depth (HxW float32 or None),
        cam_pos (3-vec), cam_quat (4-vec).  None on any failure.
        """
        try:
            pose = self.send({"cmd": "get_pose", "agent": self.sim_id})
            if not (pose.get("ok") and pose.get("result")):
                return None
            rx, ry, _ = pose["result"]["position"]
            heading = _heading_to_target(rx, ry, tx, ty)
            self.send({"cmd": self._set_heading_cmd, "heading_deg": heading})
            time.sleep(VLM_FRAME_SETTLE_S)
            snap = self.send({"cmd": "get_camera_snapshot", "agent": self.sim_id})
            if not (snap.get("ok") and snap.get("result")):
                return None
            res = snap["result"]
            rgb = res.get("rgb")
            if not rgb:
                return None
            arr = np.asarray(rgb, dtype=np.uint8)
            if arr.ndim != 3 or arr.size == 0:
                return None
            depth = res.get("depth")
            depth_arr = None
            if depth:
                depth_arr = np.asarray(depth, dtype=np.float32)
                if depth_arr.ndim != 2 or depth_arr.size == 0:
                    depth_arr = None
            return {
                "rgb":      arr,
                "depth":    depth_arr,
                "cam_pos":  np.asarray(res.get("cam_pos",  [0.0, 0.0, 0.0])),
                "cam_quat": np.asarray(res.get("cam_quat", [1.0, 0.0, 0.0, 0.0])),
            }
        except Exception:
            return None

    def _reproject_debug(self, msg: str) -> None:
        if os.environ.get("HCRA_VLM_DEBUG"):
            print(f"[VLM/{self.agent_id}] reproj: {msg}")

    def _reproject_center(self, snap: dict, region: "str | None" = None,
                          vlm_distance: "float | None" = None,
                          bbox: "dict | None" = None,
                          ) -> "tuple[float, float] | None":
        """Re-derive world (x,y) from the candidate-facing snapshot.

        Strategy, in priority order:
          1. If the VLM returned a normalized bbox {u,v,w,h}: sample depth
             inside that bbox only — the tightest ROI we'll ever get.
          2. Else fall back to the region-third heuristic (left/center/right).
          3. Inside the chosen ROI, take the median depth of valid pixels
             (or use vlm_distance if available), then take the pixel centroid
             of pixels close to that depth. Backproject the centroid.

        Returns None when there isn't enough valid depth in the ROI.
        """
        depth = snap.get("depth")
        if depth is None:
            self._reproject_debug("depth is None — returning")
            return None
        from perception.frame_processor import _quat_to_rot_matrix, _FX, _FY, _CX, _CY
        h, w = depth.shape
        cam_pos  = np.asarray(snap["cam_pos"])
        cam_quat = np.asarray(snap["cam_quat"])
        self._reproject_debug(
            f"cam_pos=({cam_pos[0]:.2f},{cam_pos[1]:.2f},{cam_pos[2]:.2f}) "
            f"cam_quat=[{cam_quat[0]:.3f},{cam_quat[1]:.3f},{cam_quat[2]:.3f},{cam_quat[3]:.3f}] "
            f"depth shape={depth.shape} bbox={bbox} region={region} vlm_d={vlm_distance}")

        # Build ROI mask: prefer VLM bbox, fall back to region heuristic.
        roi_mask = np.zeros((h, w), dtype=bool)
        used_bbox = False
        if bbox is not None:
            u = float(bbox["u"]); v = float(bbox["v"])
            bw = float(bbox["w"]); bh = float(bbox["h"])
            col_lo = max(0, int(round(u  * w)))
            col_hi = min(w, int(round((u + bw) * w)))
            row_lo = max(0, int(round(v  * h)))
            row_hi = min(h, int(round((v + bh) * h)))
            if col_hi > col_lo and row_hi > row_lo:
                roi_mask[row_lo:row_hi, col_lo:col_hi] = True
                used_bbox = True
                self._reproject_debug(
                    f"bbox roi cols=[{col_lo},{col_hi}] rows=[{row_lo},{row_hi}]")
        if not used_bbox:
            # Region-third fallback (legacy heuristic). Drop bottom 15% / top 5%.
            col_lo, col_hi = 0, w
            if region == "left":
                col_lo, col_hi = 0, w // 3
            elif region == "center":
                col_lo, col_hi = w // 3, 2 * w // 3
            elif region == "right":
                col_lo, col_hi = 2 * w // 3, w
            row_lo = int(0.05 * h)
            row_hi = int(0.85 * h)
            roi_mask[row_lo:row_hi, col_lo:col_hi] = True

        valid_mask = roi_mask & np.isfinite(depth) & (depth > 0.5) & (depth < 500.0)
        if not np.any(valid_mask):
            self._reproject_debug("no valid depth in ROI — returning")
            return None

        # Depth threshold. The VLM's distance_m estimate is unreliable — it
        # routinely under- or over-estimates by 3-5×. The depth map from the
        # sim is ground truth. So:
        #   - With a tight VLM bbox: ROI median depth IS the building distance.
        #     Use it as ground truth, ignore vlm_distance.
        #   - Without a bbox (region fallback): 25th percentile is the best
        #     near-surface proxy; still ignore vlm_distance unless the depth
        #     map disagrees with it by more than 2×, in which case the depth
        #     map probably picked up foreground floor.
        roi_med = float(np.median(depth[valid_mask]))
        if used_bbox:
            d_thresh = roi_med * 1.3
        else:
            p25 = float(np.percentile(depth[valid_mask], 25))
            d_thresh = p25 * 1.2

        near_mask = valid_mask & (depth <= d_thresh)
        if not np.any(near_mask):
            self._reproject_debug(
                f"no pixels ≤ d_thresh={d_thresh:.2f}m (roi_med={roi_med:.2f}m) — returning")
            return None
        ys, xs = np.where(near_mask)
        cu = float(xs.mean()); cv = float(ys.mean())
        self._reproject_debug(
            f"roi_med={roi_med:.2f}m d_thresh={d_thresh:.2f}m "
            f"valid_n={int(valid_mask.sum())} near_n={int(near_mask.sum())} "
            f"centroid=({cu:.1f},{cv:.1f})")
        # Backprojection distance: median of the near-surface pixels.
        # Sanity-clamp against vlm_distance ONLY if vlm_distance disagrees by
        # more than 3× — that indicates one of the two is way off; trust the
        # depth map by default.
        d_depth = float(np.median(depth[near_mask]))
        d = d_depth
        if vlm_distance is not None:
            ratio = d_depth / max(0.1, float(vlm_distance))
            if ratio > 3.0 or ratio < 0.33:
                # Depth median is implausibly far from the VLM's estimate; the
                # depth map probably sampled background. Fall back to vlm_distance.
                d = float(vlm_distance)

        # Backproject (cu, cv) at depth d.
        X_cam = (cu - _CX) / _FX * d
        Y_cam = (cv - _CY) / _FY * d
        Z_cam = -d
        R = _quat_to_rot_matrix(cam_quat)
        P3 = R @ np.array([X_cam, Y_cam, Z_cam]) + cam_pos
        self._reproject_debug(
            f"d_depth={d_depth:.2f}m d_used={d:.2f}m "
            f"cam_xyz=({X_cam:.2f},{Y_cam:.2f},{Z_cam:.2f}) "
            f"→ world P3=({P3[0]:.2f},{P3[1]:.2f},{P3[2]:.2f})")
        return (float(P3[0]), float(P3[1]))

    def _log_event(self, payload: dict) -> None:
        if not self.eval_log_path:
            return
        try:
            os.makedirs(os.path.dirname(self.eval_log_path), exist_ok=True)
            with open(self.eval_log_path, "a") as f:
                row = {"t": time.time(), "agent": self.agent_id}
                row.update(payload)
                f.write(json.dumps(row, default=str) + "\n")
        except Exception:
            pass
