"""
Frontier-based exploration for HCRA agents.

A "frontier" is an unexplored cell adjacent to explored space.

Scoring prioritizes:
  - Large unexplored clusters (systematic coverage)
  - Cells near known obstacles (occlusion bonus — target may be hiding behind building)
  - Cells in the agent's assigned zone
  - Cells far from peer agents (avoid redundant coverage)

The goal_hint string is scanned for keywords like "hiding", "behind", "corner"
to amplify the occlusion bonus when the task implies a concealed target.
"""

import math
from typing import Optional


class FrontierExplorer:
    """
    Tracks explored/unexplored space on a coarse grid (default 5m resolution).

    Frontier detection runs on this coarse grid; world-coordinate outputs
    are suitable for direct_move() calls.
    """

    def __init__(self, resolution: float = 5.0, map_size: float = 600.0):
        self._res = resolution
        self._half = map_size / 2.0
        self._n = int(map_size / resolution)

        self._explored: set[tuple[int, int]] = set()
        self._occupied: set[tuple[int, int]] = set()
        self._peer_explored: dict[str, set[tuple[int, int]]] = {}
        self._blocked: set[tuple[int, int]] = set()

    # ── Coordinate helpers ────────────────────────────────────────────────────

    def _to_grid(self, x: float, y: float) -> tuple[int, int]:
        gi = int((x + self._half) / self._res)
        gj = int((y + self._half) / self._res)
        return (
            max(0, min(self._n - 1, gi)),
            max(0, min(self._n - 1, gj)),
        )

    def _to_world(self, gi: int, gj: int) -> tuple[float, float]:
        x = gi * self._res - self._half + self._res * 0.5
        y = gj * self._res - self._half + self._res * 0.5
        return x, y

    # ── State updates ─────────────────────────────────────────────────────────

    def mark_explored(self, x: float, y: float, radius: float = 15.0) -> None:
        """Mark cells within radius of world (x, y) as explored."""
        self._mark_cells(x, y, radius, self._explored)

    def mark_peer_explored(
        self, x: float, y: float, radius: float, agent_id: str
    ) -> None:
        """Mark cells as explored by a peer (counted as explored, tracked separately)."""
        if agent_id not in self._peer_explored:
            self._peer_explored[agent_id] = set()
        self._mark_cells(x, y, radius, self._explored)
        self._mark_cells(x, y, radius, self._peer_explored[agent_id])

    def mark_obstacle(self, x: float, y: float, radius: float = 4.0) -> None:
        self._mark_cells(x, y, radius, self._occupied)

    def mark_blocked(self, x: float, y: float, radius: float = 8.0) -> None:
        """Mark a failed navigation target so planners do not keep retrying it."""
        self._mark_cells(x, y, radius, self._blocked)

    def _is_blocked(self, cell: tuple[int, int]) -> bool:
        return cell in self._occupied or cell in self._blocked

    def _sync_obstacles_from_sog(self, sog_objects: Optional[list[dict]]) -> None:
        if not sog_objects:
            return
        for obj in sog_objects:
            if obj.get("label") in ("building", "structure", "wall", "fence"):
                self.mark_obstacle(obj["x"], obj["y"], radius=5.0)

    def _mark_cells(
        self,
        x: float,
        y: float,
        radius: float,
        target: set,
    ) -> None:
        ri = int(radius / self._res) + 1
        gi0, gj0 = self._to_grid(x, y)
        for di in range(-ri, ri + 1):
            for dj in range(-ri, ri + 1):
                if math.hypot(di, dj) * self._res <= radius:
                    cell = (gi0 + di, gj0 + dj)
                    if 0 <= cell[0] < self._n and 0 <= cell[1] < self._n:
                        target.add(cell)

    # ── Frontier detection ────────────────────────────────────────────────────

    def _find_frontiers(self) -> list[tuple[int, int]]:
        """Unexplored cells with at least one explored neighbour (4-connectivity)."""
        if not self._explored:
            return []
        frontiers = []
        for gi, gj in self._explored:
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb = (gi + di, gj + dj)
                if (
                    0 <= nb[0] < self._n
                    and 0 <= nb[1] < self._n
                    and nb not in self._explored
                    and not self._is_blocked(nb)
                ):
                    frontiers.append(nb)
        return list(set(frontiers))

    def _occlusion_score(self, gi: int, gj: int, reach: int = 3) -> float:
        """Number of obstacle cells within `reach` grid steps."""
        count = 0
        for di in range(-reach, reach + 1):
            for dj in range(-reach, reach + 1):
                if (gi + di, gj + dj) in self._occupied:
                    count += 1
        return float(count)

    def _cluster_frontiers(
        self, frontiers: list[tuple[int, int]]
    ) -> list[list[tuple[int, int]]]:
        """BFS cluster adjacent (8-connected) frontier cells."""
        unvisited = set(frontiers)
        clusters: list[list[tuple[int, int]]] = []
        while unvisited:
            start = next(iter(unvisited))
            cluster: list[tuple[int, int]] = []
            q = [start]
            while q:
                cell = q.pop()
                if cell in unvisited:
                    unvisited.remove(cell)
                    cluster.append(cell)
                    for di in (-1, 0, 1):
                        for dj in (-1, 0, 1):
                            nb = (cell[0] + di, cell[1] + dj)
                            if nb in unvisited:
                                q.append(nb)
            clusters.append(cluster)
        return clusters

    # ── Zone bonus ────────────────────────────────────────────────────────────

    def _zone_bonus(self, x: float, y: float, zone_desc: str) -> float:
        if not zone_desc:
            return 0.0
        zl = zone_desc.lower()
        if "north" in zl and y > 0:
            return 4.0
        if "south" in zl and y < 0:
            return 4.0
        if "east" in zl and x > 0:
            return 4.0
        if "west" in zl and x < 0:
            return 4.0
        return 0.0

    # ── Main API ──────────────────────────────────────────────────────────────

    def get_next_frontier(
        self,
        current_x: float,
        current_y: float,
        sog_objects: Optional[list[dict]] = None,
        goal_hint: str = "",
        peer_positions: Optional[dict[str, tuple[float, float]]] = None,
        assigned_zone: str = "",
        min_dist: float = 20.0,
    ) -> Optional[tuple[float, float]]:
        """
        Return world (x, y) of the best next frontier to explore.

        Scoring per cluster:
          base   = cluster_size * 2
          occ    = mean occlusion score of cluster cells
          hint   = occ * 2 if goal_hint contains occlusion keywords
          zone   = +4 if cluster centre is in assigned zone
          dist   = −0.015 * distance from current pos
          peer   = −0.15 * overlap with any peer's explored cells

        Returns None if no frontiers remain (zone fully covered).
        """
        self._sync_obstacles_from_sog(sog_objects)

        # Mark peer explored areas if their positions are known
        if peer_positions:
            for pid, (px, py) in peer_positions.items():
                self.mark_peer_explored(px, py, radius=15.0, agent_id=pid)

        frontiers = self._find_frontiers()
        if not frontiers:
            return self._heuristic_start(
                current_x, current_y, assigned_zone, peer_positions
            )

        clusters = self._cluster_frontiers(frontiers)

        occlusion_keywords = {"hiding", "behind", "corner", "alley", "doorway", "hidden"}
        hint_amplify = any(w in goal_hint.lower() for w in occlusion_keywords)

        best_score = float("-inf")
        best_pos: Optional[tuple[float, float]] = None

        for cluster in clusters:
            cx = sum(self._to_world(c[0], c[1])[0] for c in cluster) / len(cluster)
            cy = sum(self._to_world(c[0], c[1])[1] for c in cluster) / len(cluster)
            dist = math.hypot(cx - current_x, cy - current_y)

            # Skip clusters too close (agent is already there)
            if dist < min_dist:
                continue

            occ = sum(self._occlusion_score(*c) for c in cluster) / len(cluster)
            hint_bonus = occ * 2.0 if hint_amplify else 0.0
            zone_bonus = self._zone_bonus(cx, cy, assigned_zone)

            # Peer overlap penalty
            peer_penalty = 0.0
            peer_claimed = set().union(*self._peer_explored.values()) if self._peer_explored else set()
            overlap = sum(1 for c in cluster if c in peer_claimed)
            peer_penalty = overlap * 0.15

            score = (
                len(cluster) * 2.0
                + occ
                + hint_bonus
                + zone_bonus
                - 0.015 * dist
                - peer_penalty
            )

            if score > best_score:
                best_score = score
                best_pos = (cx, cy)

        return best_pos

    def _heuristic_start(
        self,
        current_x: float,
        current_y: float,
        assigned_zone: str,
        peer_positions: Optional[dict],
    ) -> tuple[float, float]:
        """Fallback when no mapped frontiers exist — use zone-based start."""
        zl = assigned_zone.lower() if assigned_zone else ""
        candidates = []
        if "north" in zl:
            candidates.append((current_x, max(current_y + 60.0, 60.0)))
        elif "south" in zl:
            candidates.append((current_x, min(current_y - 60.0, -60.0)))
        elif "east" in zl:
            candidates.append((max(current_x + 60.0, 60.0), current_y))
        elif "west" in zl:
            candidates.append((min(current_x - 60.0, -60.0), current_y))
        else:
            candidates.append((current_x + 70.0, current_y))

        for dx, dy in ((0.0, 0.0), (40.0, 0.0), (-40.0, 0.0), (0.0, 40.0), (0.0, -40.0)):
            bx, by = candidates[0]
            candidates.append((bx + dx, by + dy))

        # Nudge away from peer to avoid overlap
        for tx, ty in candidates:
            cell = self._to_grid(tx, ty)
            if self._is_blocked(cell):
                continue
            if peer_positions and any(
                math.hypot(tx - px, ty - py) < 30.0
                for px, py in peer_positions.values()
            ):
                continue
            return tx, ty

        return candidates[0]

    # ── Heading-aware sector marking ──────────────────────────────────────────

    def mark_explored_sector(
        self,
        x: float,
        y: float,
        heading_rad: float,
        fov_half_rad: float = 0.9,
        range_m: float = 25.0,
    ) -> None:
        """Mark a pie-sector wedge as explored based on camera heading and FoV.

        fov_half_rad: half the horizontal FoV in radians (default ≈52° for 640px/fx=244).
        range_m:      maximum detection range.
        """
        ri = int(range_m / self._res) + 1
        gi0, gj0 = self._to_grid(x, y)
        for di in range(-ri, ri + 1):
            for dj in range(-ri, ri + 1):
                dist = math.hypot(di, dj) * self._res
                if dist > range_m:
                    continue
                cell = (gi0 + di, gj0 + dj)
                if not (0 <= cell[0] < self._n and 0 <= cell[1] < self._n):
                    continue
                if dist < self._res:
                    # Agent's own cell — always explored
                    self._explored.add(cell)
                    continue
                wx, wy = self._to_world(gi0 + di, gj0 + dj)
                angle = math.atan2(wy - y, wx - x)
                diff = (angle - heading_rad + math.pi) % (2 * math.pi) - math.pi
                if abs(diff) <= fov_half_rad:
                    self._explored.add(cell)

    # ── Systematic coverage grid ───────────────────────────────────────────────

    def _make_coverage_grid(self, spacing: float, bounds: float) -> list:
        """Generate a lawnmower boustrophedon grid within ±bounds."""
        pts = []
        row = 0
        y = -bounds
        while y <= bounds + spacing * 0.1:
            xs = []
            x = -bounds
            while x <= bounds + spacing * 0.1:
                xs.append(x)
                x += spacing
            if row % 2 == 1:
                xs = xs[::-1]
            for xv in xs:
                pts.append((xv, y))
            y += spacing
            row += 1
        return pts

    def get_coverage_waypoint(
        self,
        current_x: float,
        current_y: float,
        spacing: float = 60.0,
        bounds: float = 100.0,
        sog_objects: Optional[list[dict]] = None,
        peer_positions: Optional[dict[str, tuple[float, float]]] = None,
    ) -> Optional[tuple[float, float]]:
        """Return the nearest unvisited lawnmower waypoint.

        A waypoint is considered visited once any perception tick has covered
        its grid cell via mark_explored_sector(). Use in early SEARCH phase
        before reactive frontier exploration has enough data.
        """
        cache_key = (spacing, bounds)
        if not hasattr(self, "_cov_cache") or self._cov_cache[0] != cache_key:
            self._cov_cache = (cache_key, self._make_coverage_grid(spacing, bounds))
        grid = self._cov_cache[1]
        self._sync_obstacles_from_sog(sog_objects)
        peer_claimed = set()
        if peer_positions:
            for pid, (px, py) in peer_positions.items():
                self.mark_peer_explored(px, py, radius=15.0, agent_id=pid)
            peer_claimed = set().union(*self._peer_explored.values()) if self._peer_explored else set()

        best: Optional[tuple[float, float]] = None
        best_dist = float("inf")
        for wx, wy in grid:
            gi, gj = self._to_grid(wx, wy)
            if (gi, gj) in self._explored:
                continue
            if self._is_blocked((gi, gj)) or (gi, gj) in peer_claimed:
                continue
            d = math.hypot(wx - current_x, wy - current_y)
            if d > spacing * 0.25 and d < best_dist:
                best_dist = d
                best = (wx, wy)
        return best

    def coverage_waypoints_remaining(
        self, spacing: float = 60.0, bounds: float = 100.0
    ) -> int:
        """Count unvisited waypoints in the coverage grid."""
        cache_key = (spacing, bounds)
        if not hasattr(self, "_cov_cache") or self._cov_cache[0] != cache_key:
            self._cov_cache = (cache_key, self._make_coverage_grid(spacing, bounds))
        return sum(
            1 for wx, wy in self._cov_cache[1]
            if (
                self._to_grid(wx, wy) not in self._explored
                and not self._is_blocked(self._to_grid(wx, wy))
            )
        )

    # ── Coverage stats ─────────────────────────────────────────────────────────

    def coverage_fraction(self) -> float:
        total = self._n * self._n - len(self._occupied)
        if total <= 0:
            return 1.0
        return min(1.0, len(self._explored) / max(1, total))

    def summary(self) -> str:
        frontiers = self._find_frontiers()
        return (
            f"explored={len(self._explored)} cells, "
            f"frontiers={len(frontiers)}, "
            f"blocked={len(self._blocked)} cells, "
            f"coverage={self.coverage_fraction():.1%}"
        )
