"""
TRACKER (UGV) agent — thin wrapper around mission_agent.py.

Equivalent to:
    python mission_agent.py --agent-id tracker ...

Usage (standalone, no registry):
    python mission_tracker.py --goal "Find the person" [--sim-host localhost]

Usage (with registry from mission_main.py):
    python mission_tracker.py --goal "..." --registry /tmp/hcra_registry_1234.json \\
                              --plan /tmp/hcra_plan_1234.json

Environment (real hardware without registry):
    SIM_HOST=<sim machine IP>
    SIM_PORT=5556
"""

import os
import sys

# Inject --agent-id=tracker as the first positional unless already provided.
if not any(a.startswith("--agent-id") for a in sys.argv[1:]):
    sys.argv.insert(1, "--agent-id=tracker")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mission_agent import main

main()
