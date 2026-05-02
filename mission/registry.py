"""
Agent registry for HCRA multi-agent missions.

Created by mission_main.py before spawning agents.
Read by each agent process on startup.

Enables:
  - peer_comm.py to subscribe to all peers without hardcoded ports
  - planner.py to generate one zone per agent
  - mission_main.py to spawn N agents generically

For real hardware: generate the registry on the planning machine,
copy to all robots, run mission_agent.py --registry /path/to/file.json
"""

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

# Reserved ports
SIM_PORT          = 5556
COMMANDER_PUB_PORT = 5559   # mission_main PUBs; all agents SUB
DONE_PULL_PORT    = 5560    # agents PUSH done signals; mission_main PULLs
AGENT_PORT_BASE   = 5561    # agent[0]=5561, agent[1]=5562, ...


@dataclass
class AgentCapabilities:
    modality: str         # "aerial" | "ground"
    altitude_m: float
    step_size_m: float    # typical single-move distance
    fov_radius_m: float   # approximate sensor footprint radius
    can_hover: bool


@dataclass
class AgentSpec:
    id: str               # logical name  ("hawk", "tracker", "eagle", ...)
    role: str             # human-readable for the planner prompt
    sim_id: str           # Isaac Sim key ("uav", "ugv", "ugv2", ...)
    pub_port: int         # this agent's ZMQ PUB port
    host: str             # machine hostname/IP
    output_dir: str
    capabilities: AgentCapabilities

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AgentSpec":
        caps = AgentCapabilities(**d["capabilities"])
        return cls(
            id=d["id"], role=d["role"], sim_id=d["sim_id"],
            pub_port=d["pub_port"], host=d["host"],
            output_dir=d["output_dir"], capabilities=caps,
        )


class AgentRegistry:
    def __init__(
        self,
        sim_port: int = SIM_PORT,
        commander_port: int = COMMANDER_PUB_PORT,
        done_port: int = DONE_PULL_PORT,
    ):
        self.sim_port = sim_port
        self.commander_port = commander_port
        self.done_port = done_port
        self._agents: list[AgentSpec] = []
        self._created_at = time.time()

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def default_two_agent(
        cls,
        output_dir: str = "./mission_output",
        hawk_host: str = "localhost",
        tracker_host: str = "localhost",
    ) -> "AgentRegistry":
        reg = cls()
        reg.add(AgentSpec(
            id="hawk", role="Aerial UAV scout — fast wide-area coverage at 25m altitude",
            sim_id="uav", pub_port=AGENT_PORT_BASE, host=hawk_host,
            output_dir=os.path.join(output_dir, "uav"),
            capabilities=AgentCapabilities(
                modality="aerial", altitude_m=25.0, step_size_m=80.0,
                fov_radius_m=50.0, can_hover=True,
            ),
        ))
        reg.add(AgentSpec(
            id="tracker", role="Ground UGV investigator — slow near-obstacle inspection",
            sim_id="ugv", pub_port=AGENT_PORT_BASE + 1, host=tracker_host,
            output_dir=os.path.join(output_dir, "ugv"),
            capabilities=AgentCapabilities(
                modality="ground", altitude_m=0.5, step_size_m=40.0,
                fov_radius_m=20.0, can_hover=False,
            ),
        ))
        return reg

    # ── Management ────────────────────────────────────────────────────────────

    def add(self, spec: AgentSpec) -> None:
        if any(a.id == spec.id for a in self._agents):
            raise ValueError(f"Agent '{spec.id}' already registered.")
        self._agents.append(spec)

    def get(self, agent_id: str) -> Optional[AgentSpec]:
        return next((a for a in self._agents if a.id == agent_id), None)

    def peers_of(self, agent_id: str) -> list[AgentSpec]:
        return [a for a in self._agents if a.id != agent_id]

    @property
    def agents(self) -> list[AgentSpec]:
        return list(self._agents)

    # ── Serialization ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "created_at": self._created_at,
            "sim_port": self.sim_port,
            "commander_port": self.commander_port,
            "done_port": self.done_port,
            "agents": [a.to_dict() for a in self._agents],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AgentRegistry":
        reg = cls(
            sim_port=d.get("sim_port", SIM_PORT),
            commander_port=d.get("commander_port", COMMANDER_PUB_PORT),
            done_port=d.get("done_port", DONE_PULL_PORT),
        )
        reg._created_at = d.get("created_at", time.time())
        for ad in d.get("agents", []):
            reg._agents.append(AgentSpec.from_dict(ad))
        return reg

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "AgentRegistry":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def summary(self) -> str:
        lines = [f"Registry — {len(self._agents)} agent(s):"]
        for a in self._agents:
            lines.append(
                f"  {a.id:10s} [{a.sim_id}] port={a.pub_port} "
                f"host={a.host} {a.capabilities.modality}"
            )
        return "\n".join(lines)
