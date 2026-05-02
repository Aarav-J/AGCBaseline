"""
One-shot planning phase for HCRA missions.

Runs before agents start. Single LLM call:
  input:  goal, list of agent specs + initial SOG, environment description
  output: per-agent zone + strategy JSON (one entry per agent_id)

N-agent ready: plan keys match agent_ids from the registry.
Fallback plan generated if LLM call fails.
"""

import json
import os
import time


_PLANNER_SYSTEM = """\
You are a mission planner for a heterogeneous robot team.

Given the mission goal, list of available agents (with capabilities),
and their initial environment scans, output a search plan assigning
complementary zones and strategies to each agent.

RULES:
- Environment is 300-600m across. Use large movement steps.
- For "find a person" goals: the person may be hiding behind an obstacle.
  Aerial agents sweep open areas; ground agents investigate near-obstacle zones.
- Zones must be non-overlapping and collectively cover the environment.
- Each strategy must describe a systematic sweep pattern, not random walks.
- Coordination: aerial agents broadcast sightings; ground agents investigate.

Respond with ONLY valid JSON (no markdown, no prose):
{
  "<agent_id>": {
    "zone": "<zone description with rough bounds>",
    "strategy": "<ordered sweep pattern — directions and distances>",
    "priority_targets": ["<type>", ...],
    "stopping_condition": "<when this agent calls MISSION COMPLETE>"
  },
  ...one key per agent...,
  "coordination": "<how agents share findings via NL broadcast>"
}"""


async def run_planner(
    goal: str,
    agents: list[dict],          # list of {id, role, capabilities, start_pos, initial_sog}
    model: str = "gpt-4o",
) -> dict:
    """
    Run the planning LLM call.

    agents format (one dict per agent):
        {
            "id": "hawk",
            "role": "Aerial UAV scout ...",
            "capabilities": {"modality": "aerial", "step_size_m": 80, ...},
            "start_pos": [0.0, 5.0, 25.0],
            "initial_sog": "SOG is empty — no objects detected yet.",
        }

    Returns a plan dict keyed by agent_id.
    """
    # Build user message describing the team
    agent_lines = []
    for a in agents:
        pos = a.get("start_pos", [0, 0, 0])
        caps = a.get("capabilities", {})
        agent_lines.append(
            f"  {a['id'].upper()}: {a['role']}\n"
            f"    modality={caps.get('modality','?')}  "
            f"step={caps.get('step_size_m','?')}m  "
            f"fov={caps.get('fov_radius_m','?')}m\n"
            f"    start_pos=({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f})\n"
            f"    initial_scan:\n"
            + "\n".join(f"      {ln}" for ln in a.get("initial_sog", "empty").split("\n"))
        )

    user_msg = (
        f"MISSION GOAL: {goal}\n\n"
        f"AGENTS ({len(agents)}):\n"
        + "\n".join(agent_lines)
        + "\n\nGenerate the search plan now."
    )

    raw = ""
    try:
        if "claude" in model.lower():
            import anthropic
            client = anthropic.AsyncAnthropic()
            resp   = await client.messages.create(
                model=model, max_tokens=1200,
                system=_PLANNER_SYSTEM,
                messages=[{"role": "user", "content": user_msg}],
            )
            raw = resp.content[0].text.strip()
        else:
            import openai
            client = openai.AsyncOpenAI()
            resp   = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": _PLANNER_SYSTEM},
                    {"role": "user",   "content": user_msg},
                ],
                response_format={"type": "json_object"},
                temperature=0.3,
            )
            raw = resp.choices[0].message.content.strip()

        plan = json.loads(raw)
        print(f"[Planner] Plan generated for {len(agents)} agent(s).")
        return plan

    except Exception as e:
        print(f"[Planner] Warning: {e}. Using default plan.")
        return _default_plan(agents)


def _default_plan(agents: list[dict]) -> dict:
    """Fallback: divide environment into N roughly equal compass zones."""
    n = len(agents)
    directions = ["north", "south", "east", "west",
                  "northeast", "northwest", "southeast", "southwest"]
    plan: dict = {}
    for i, a in enumerate(agents):
        zone_dir = directions[i % len(directions)]
        caps     = a.get("capabilities", {})
        step     = caps.get("step_size_m", 60)
        plan[a["id"]] = {
            "zone": f"{zone_dir.capitalize()} sector",
            "strategy": f"Sweep {zone_dir} {step}m, then perpendicular, repeat outward.",
            "priority_targets": ["open areas", "near-obstacle zones"],
            "stopping_condition": "Visual/physical confirmation of mission target.",
        }
    plan["coordination"] = (
        "Each agent broadcasts sightings with label + coordinates + confidence. "
        "Ground agents investigate coordinates from aerial agents."
    )
    return plan


def plan_notes_for_agent(plan: dict, agent_id: str) -> str:
    """Return concise plan text for injection into working memory."""
    p = plan.get(agent_id, {})
    coord = plan.get("coordination", "")
    return (
        f"Zone: {p.get('zone', '?')}  |  "
        f"Strategy: {p.get('strategy', '?')}  |  "
        f"Done when: {p.get('stopping_condition', '?')}  |  "
        f"Coord: {coord}"
    )


def save_plan(plan: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"plan": plan, "ts": time.time()}, f, indent=2)


def load_plan(path: str) -> dict:
    with open(path) as f:
        return json.load(f)["plan"]
