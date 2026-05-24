"""Lightweight ZMQ pub/sub for graph JSON between Cladera processes."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Optional

TOPIC_PORTS = {
    "overhead_graph": 5570,
    "uav_labels": 5571,
    "ground_graph": 5572,
    "done_signal": 5573,
}


class GraphBusPublisher:
    def __init__(self, topic: str, log_path: Optional[str] = None):
        import zmq

        if topic not in TOPIC_PORTS:
            raise ValueError(f"unknown topic {topic!r}")
        self.topic = topic
        self._port = TOPIC_PORTS[topic]
        self._log_path = log_path
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.PUB)
        self._sock.bind(f"tcp://*:{self._port}")

    def publish(self, payload: Any) -> None:
        msg = json.dumps({"topic": self.topic, "ts": time.time(), "payload": payload})
        self._sock.send_string(msg)
        if self._log_path:
            with open(self._log_path, "a") as f:
                f.write(json.dumps({"topic": self.topic, "ts": time.time(), "bytes": len(msg)}) + "\n")

    def close(self) -> None:
        self._sock.close()
        self._ctx.term()


class GraphBusSubscriber:
    def __init__(self, topic: str):
        import zmq

        if topic not in TOPIC_PORTS:
            raise ValueError(f"unknown topic {topic!r}")
        self.topic = topic
        self._port = TOPIC_PORTS[topic]
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.SUB)
        self._sock.connect(f"tcp://127.0.0.1:{self._port}")
        self._sock.setsockopt_string(zmq.SUBSCRIBE, "")

    def recv(self, timeout_ms: int = 100) -> Optional[Any]:
        import zmq

        if self._sock.poll(timeout_ms):
            raw = self._sock.recv_string()
            data = json.loads(raw)
            if data.get("topic") == self.topic:
                return data.get("payload")
        return None

    def close(self) -> None:
        self._sock.close()
        self._ctx.term()


def graph_bus_log_path(output_dir: str) -> str:
    path = Path(output_dir) / "graph_bus.jsonl"
    os.makedirs(output_dir, exist_ok=True)
    return str(path)
