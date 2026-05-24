"""Graph-based navigation for UGV in Isaac Sim."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from cladera.isaac_bridge import IsaacBridge


class GraphNavigator:
    def __init__(
        self,
        bridge: "IsaacBridge",
        graph,
        prompt_former,
        nav_timeout_s: float = 90.0,
        goal_tol_m: float = 3.0,
    ):
        self.bridge = bridge
        self.graph = graph
        self.prompt_former = prompt_former
        self.nav_timeout_s = nav_timeout_s
        self.goal_tol_m = goal_tol_m

    def _node_xy(self, node: str) -> Optional[tuple[float, float]]:
        coords, ok = self.graph.get_node_coords(node)
        if not ok:
            return None
        return float(coords[0]), float(coords[1])

    def navigate_to(self, goal: str) -> bool:
        if self.graph.current_location == goal:
            return True

        if not self.graph.contains_node(goal):
            self.prompt_former.update(
                freeform_updates=[f"Navigation failed: unknown node {goal!r}."]
            )
            return False

        if not self.graph.path_exists_from_current_loc(goal):
            self.prompt_former.update(
                freeform_updates=[
                    f"No graph path from {self.graph.current_location} to {goal}."
                ]
            )
            return False

        nav_success = False
        for _attempt in range(3):
            if not self.graph.path_exists_from_current_loc(goal):
                break
            path = self.graph.get_path(self.graph.current_location, goal)
            step_ok = True
            for node in path:
                if node == self.graph.current_location:
                    continue
                xy = self._node_xy(node)
                if xy is None:
                    step_ok = False
                    break
                self.bridge.go_to("ugv", xy[0], xy[1])
                ok = self.bridge.wait_at_goal(
                    "ugv",
                    timeout_s=self.nav_timeout_s,
                    target_xy=xy,
                    tol_m=self.goal_tol_m,
                )
                if ok:
                    self.graph.update_location(node)
                else:
                    prev = self.graph.current_location
                    self.graph.remove_edge(prev, node)
                    self.prompt_former.update(removed_connections=[[prev, node]])
                    step_ok = False
                    break
            nav_success = step_ok and self.graph.current_location == goal
            if nav_success:
                break
        return nav_success

    def navigate_to_object(self, object_name: str) -> bool:
        if not self.graph.contains_node(object_name):
            return False
        ntype = self.graph.get_node_type(object_name)
        if ntype == "object":
            xy = self._node_xy(object_name)
            if xy is None:
                return False
            self.bridge.go_to("ugv", xy[0], xy[1])
            ok = self.bridge.wait_at_goal(
                "ugv", timeout_s=self.nav_timeout_s, target_xy=xy, tol_m=self.goal_tol_m
            )
            if ok:
                neighbors = self.graph.get_neighbors(object_name)
                if neighbors:
                    self.graph.update_location(neighbors[0])
            return ok
        return self.navigate_to(object_name)

    def heading_toward(self, x: float, y: float) -> None:
        px, py, _ = self.bridge.get_pose("ugv")
        deg = math.degrees(math.atan2(x - px, y - py))
        try:
            self.bridge.set_heading("ugv", deg)
        except Exception:
            pass
