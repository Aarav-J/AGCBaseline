"""Cladera-compatible semantic graph helpers (sim world frame)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Optional

Detection = tuple[float, float, str, float]  # x, y, label, confidence


def load_graph(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def save_graph(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def _sanitize_label(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower().strip()).strip("_") or "object"


def detections_to_graph_payload(
    detections: list[Detection],
    existing: Optional[dict] = None,
    dedup_m: float = 3.0,
) -> dict:
    """Build graph JSON fragment from world detections."""
    data = existing or {
        "origin": [0, 0],
        "objects": [],
        "regions": [],
        "object_connections": [],
        "region_connections": [],
    }
    counts: dict[str, int] = {}
    for obj in data.get("objects", []):
        base = obj["name"].rsplit("_", 1)[0]
        if base in counts:
            try:
                idx = int(obj["name"].rsplit("_", 1)[-1])
                counts[base] = max(counts[base], idx + 1)
            except ValueError:
                pass

    region_name = "ground_1"
    if not data.get("regions"):
        data["regions"] = [{"name": region_name, "coords": [0.0, 0.0]}]

    for x, y, label, conf in detections:
        if conf < 0.2:
            continue
        base = _sanitize_label(label)
        if base == "road":
            _add_road_region(data, x, y, dedup_m)
            continue

        if not _is_new_object(data["objects"], x, y, base, dedup_m):
            continue

        idx = counts.get(base, 0)
        name = f"{base}_{idx}"
        counts[base] = idx + 1
        data["objects"].append({"name": name, "coords": [round(x, 1), round(y, 1)]})
        data["object_connections"].append([name, region_name])

    return data


def _is_new_object(objects: list, x: float, y: float, base: str, dedup_m: float) -> bool:
    for obj in objects:
        ox, oy = obj["coords"]
        if base in obj["name"] and math.hypot(x - ox, y - oy) < dedup_m:
            return False
    return True


def _add_road_region(data: dict, x: float, y: float, dedup_m: float) -> None:
    regions = data.setdefault("regions", [])
    for reg in regions:
        if reg["name"].startswith("road"):
            rx, ry = reg["coords"]
            if math.hypot(x - rx, y - ry) < dedup_m:
                return
    n = sum(1 for r in regions if r["name"].startswith("road"))
    name = f"road_{n}"
    regions.append({"name": name, "coords": [round(x, 1), round(y, 1)]})
    if n > 0:
        prev = f"road_{n - 1}"
        data.setdefault("region_connections", []).append([prev, name])


def merge_aerial_into_handler(incoming: dict, graph, prompt_former) -> list[dict]:
    """Merge UAV graph JSON into GraphHandler; return new node info for logging."""
    from spine.mapping.graph_util import GraphHandler

    filter_words = {"building", "car"}
    filtered = {
        "objects": [],
        "regions": incoming.get("regions", []),
        "object_connections": [],
        "region_connections": incoming.get("region_connections", []),
    }
    for node in incoming.get("objects", []):
        base = node["name"].split("_")[0]
        if base not in filter_words:
            filtered["objects"].append(node)
    for conn in incoming.get("object_connections", []):
        if conn[0].split("_")[0] not in filter_words and conn[1].split("_")[0] not in filter_words:
            filtered["object_connections"].append(conn)

    tmp = GraphHandler("")
    tmp.reset(json.dumps(filtered), current_location="", utm_origin=None)

    existing_nodes = set(graph.graph.nodes)
    existing_edges = {tuple(sorted(e)) for e in graph.graph.edges}
    new_nodes: list[dict] = []

    for node in tmp.graph.nodes:
        if node not in existing_nodes:
            attrs = dict(tmp.graph.nodes[node])
            attrs["source"] = "from_uav"
            graph.update_with_node(node=node, edges=[], attrs=attrs)
            info = {"name": node, **attrs}
            new_nodes.append(info)
            prompt_former.update(new_nodes=[info])

    for edge in tmp.graph.edges:
        e = tuple(sorted(edge))
        if e not in existing_edges:
            graph.update_with_edge(edge)
            prompt_former.update(new_connections=[list(edge)])

    if new_nodes:
        prompt_former.update(
            freeform_updates=[
                "Some updates are from the aerial mapper (source=from_uav)."
            ]
        )
    return new_nodes


def merge_ground_into_handler(incoming: dict, graph, prompt_former, prefer_m: float = 3.0) -> list[dict]:
    """Merge UGV detections; UGV wins within prefer_m of existing nodes."""
    from spine.mapping.graph_util import GraphHandler

    tmp = GraphHandler("")
    tmp.reset(json.dumps(incoming), current_location="", utm_origin=None)
    new_nodes: list[dict] = []

    for node in tmp.graph.nodes:
        attrs = dict(tmp.graph.nodes[node])
        coords = attrs.get("coords")
        if coords is None:
            continue

        replaced = False
        for existing in list(graph.graph.nodes):
            ex, ey = graph.graph.nodes[existing]["coords"]
            if math.hypot(coords[0] - ex, coords[1] - ey) < prefer_m:
                graph.graph.nodes[existing]["coords"] = coords
                graph.graph.nodes[existing]["source"] = "from_ugv"
                replaced = True
                break

        if not replaced and node not in graph.graph.nodes:
            attrs["source"] = "from_ugv"
            graph.update_with_node(node=node, edges=[], attrs=attrs)
            new_nodes.append({"name": node, **attrs})
            prompt_former.update(new_nodes=[{"name": node, **attrs}])

    for edge in tmp.graph.edges:
        if edge[0] in graph.graph.nodes and edge[1] in graph.graph.nodes:
            if not graph.graph.has_edge(edge[0], edge[1]):
                graph.update_with_edge(edge)
                prompt_former.update(new_connections=[list(edge)])

    return new_nodes


def goal_to_label_string(goal: str) -> str:
    stop = {
        "go", "to", "the", "a", "an", "and", "or", "of", "for", "near", "at",
        "find", "look", "search", "locate", "approach", "investigate", "from",
    }
    words = [w.strip(".,!?") for w in goal.lower().split()]
    keywords = [w for w in words if w and w not in stop and len(w) > 2]
    extras = ["road", "building", "structure", "church"]
    labels = list(dict.fromkeys(keywords + extras))
    return " . ".join(labels) + " ."
