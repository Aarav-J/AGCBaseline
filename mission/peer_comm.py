"""
ZMQ-based NL peer communication for HCRA agents.

Each agent has its own PUB port (from registry).
Agents SUB to all peers listed in the registry.
A separate commander channel (SUB to mission_main's PUB) delivers
human operator messages to every agent simultaneously.

Message format (peer channel):
  {"from": "hawk", "msg": "I see a person at (19, -14).", "ts": 1234.5}

Commander message format:
  {"msg": "Prioritise the north quadrant.", "ts": 1234.5}

For real hardware: set hosts in registry.json.
For sim: all hosts are "localhost".
"""

import json
import queue
import threading
import time


class PeerComm:
    """
    Unified peer + commander subscriber for one agent.

    Usage:
        comm = PeerComm.from_registry(registry, "hawk")
        comm.start()
        comm.broadcast("I see a person at (19,-14).")
        for msg in comm.poll_peers():
            ...
        cmd = comm.poll_commander()
    """

    def __init__(
        self,
        my_id: str,
        pub_port: int,
        commander_host: str = "",
        commander_port: int = 0,
    ):
        self.my_id = my_id
        self._pub_port = pub_port
        self._subscriptions: list[dict] = []   # [{peer_id, host, port}]
        self._commander_host = commander_host
        self._commander_port = commander_port

        self._peer_inbox:     queue.Queue = queue.Queue(maxsize=500)
        self._commander_inbox: queue.Queue = queue.Queue(maxsize=100)
        self._stop = threading.Event()
        self._started = False

        try:
            import zmq as _zmq
            self._zmq = _zmq
        except ImportError:
            raise RuntimeError("pyzmq required: pip install pyzmq")

        self._ctx      = self._zmq.Context()
        self._pub_sock = self._ctx.socket(self._zmq.PUB)
        self._pub_sock.bind(f"tcp://*:{pub_port}")

        self._peer_socks: list[tuple[str, object]] = []
        self._cmd_sock = None

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_registry(cls, registry, agent_id: str) -> "PeerComm":
        """Build PeerComm from an AgentRegistry, subscribing to all peers."""
        spec = registry.get(agent_id)
        if spec is None:
            raise ValueError(f"Agent '{agent_id}' not in registry.")

        comm = cls(
            my_id=agent_id,
            pub_port=spec.pub_port,
            commander_host=spec.host,   # commander binds on same machine as sim
            commander_port=registry.commander_port,
        )
        for peer in registry.peers_of(agent_id):
            comm.subscribe_peer(peer.id, host=peer.host, port=peer.pub_port)
        return comm

    # ── Config ────────────────────────────────────────────────────────────────

    def subscribe_peer(self, peer_id: str, host: str, port: int) -> None:
        if self._started:
            raise RuntimeError("Cannot add subscriptions after start().")
        self._subscriptions.append({"peer_id": peer_id, "host": host, "port": port})

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        if self._started:
            return

        # Peer sockets
        for sub in self._subscriptions:
            sock = self._ctx.socket(self._zmq.SUB)
            sock.connect(f"tcp://{sub['host']}:{sub['port']}")
            sock.setsockopt_string(self._zmq.SUBSCRIBE, "")
            self._peer_socks.append((sub["peer_id"], sock))

        # Commander socket (optional — skip if no port configured)
        if self._commander_port:
            self._cmd_sock = self._ctx.socket(self._zmq.SUB)
            self._cmd_sock.connect(
                f"tcp://{self._commander_host or 'localhost'}:{self._commander_port}"
            )
            self._cmd_sock.setsockopt_string(self._zmq.SUBSCRIBE, "")

        threading.Thread(
            target=self._recv_loop,
            daemon=True,
            name=f"peer-recv-{self.my_id}",
        ).start()
        self._started = True
        time.sleep(0.15)   # let ZMQ handshake settle

    def stop(self) -> None:
        self._stop.set()

    # ── Send ──────────────────────────────────────────────────────────────────

    def broadcast(self, message: str) -> None:
        """Send NL text to all peer agents."""
        payload = json.dumps({
            "from": self.my_id,
            "msg":  message,
            "ts":   time.time(),
        })
        self._pub_sock.send_string(payload)

    # ── Receive ───────────────────────────────────────────────────────────────

    def poll_peers(self) -> list[dict]:
        """Return all pending inbound peer messages (non-blocking)."""
        msgs = []
        while True:
            try:
                msgs.append(self._peer_inbox.get_nowait())
            except queue.Empty:
                break
        return msgs

    def poll_commander(self) -> "str | None":
        """Return one pending commander message text, or None."""
        try:
            return self._commander_inbox.get_nowait()
        except queue.Empty:
            return None

    def poll_all_commander(self) -> list[str]:
        msgs = []
        while True:
            m = self.poll_commander()
            if m is None:
                break
            msgs.append(m)
        return msgs

    # ── Recv loop ─────────────────────────────────────────────────────────────

    def _recv_loop(self) -> None:
        poller = self._zmq.Poller()
        for _, sock in self._peer_socks:
            poller.register(sock, self._zmq.POLLIN)
        if self._cmd_sock:
            poller.register(self._cmd_sock, self._zmq.POLLIN)

        while not self._stop.is_set():
            events = dict(poller.poll(timeout=200))

            # Peer messages
            for peer_id, sock in self._peer_socks:
                if sock in events:
                    try:
                        raw  = sock.recv_string(flags=self._zmq.NOBLOCK)
                        data = json.loads(raw)
                        if data.get("from") != self.my_id:
                            # Drop silently if inbox full (backpressure)
                            try:
                                self._peer_inbox.put_nowait(data)
                            except queue.Full:
                                pass
                    except Exception:
                        pass

            # Commander messages
            if self._cmd_sock and self._cmd_sock in events:
                try:
                    raw  = self._cmd_sock.recv_string(flags=self._zmq.NOBLOCK)
                    data = json.loads(raw)
                    try:
                        self._commander_inbox.put_nowait(data.get("msg", ""))
                    except queue.Full:
                        pass
                except Exception:
                    pass
