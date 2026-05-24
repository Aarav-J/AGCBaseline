"""Cladera-inspired air-ground baseline for Isaac Sim (SPINE + semantic graph)."""

from pathlib import Path

CLADERA_DIR = Path(__file__).resolve().parent
REPO_ROOT = CLADERA_DIR.parent
SPINE_SRC = REPO_ROOT / "Air-GroundColab" / "ground" / "SPINE" / "src"
SYMBIOTE_AG = REPO_ROOT / "Air-GroundColab" / "air" / "symbiote-ag"
GRAPHS_DIR = CLADERA_DIR / "graphs"
CONFIG_DIR = CLADERA_DIR / "config"
