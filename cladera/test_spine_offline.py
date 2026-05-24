#!/usr/bin/env python3
"""Offline SPINE smoke test (no sim)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "Air-GroundColab" / "ground" / "SPINE" / "src"))

from spine.mapping.graph_util import GraphHandler  # noqa: E402
from spine.spine import SPINE  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Go to the church")
    p.add_argument(
        "--graph",
        default=str(Path(__file__).parent / "graphs" / "church_full.json"),
    )
    p.add_argument("--init-node", default="ground_1")
    args = p.parse_args()

    graph = GraphHandler(graph_path=args.graph, init_node=args.init_node)
    planner = SPINE(graph=graph)
    resp, success, logs = planner.request(f"task: {args.task}")

    print(f"success={success}")
    for line in logs:
        print(line)
    print(f"plan={resp.get('plan')}")
    print(f"reasoning={resp.get('reasoning', '')[:200]}")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
