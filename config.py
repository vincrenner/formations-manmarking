"""Paths and constants.

Paths are read from `.env` in the repository root and can be overridden by environment
variables (see .env.example).
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def _read_env_file(path):
    env = {}
    if not path.exists():
        return env
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip("'\"")
    return env


_ENV = {**_read_env_file(REPO_ROOT / ".env"), **os.environ}


def _path(key, default):
    path = Path(_ENV.get(key, default))
    return path if path.is_absolute() else REPO_ROOT / path


# Inputs (proprietary, not part of the repository)
# DFL tracking data: <TRACKING_DATA_PATH>/<MatchId>/tracking.parquet
TRACKING_DATA_PATH = _path("TRACKING_DATA_PATH", REPO_ROOT / "data" / "tracking")
# DFL phases with formation labels (MatchId, TeamId, PhaseId, Type, StartFrame,
# EndFrame, formation, phase_type),
# one season (Bundesliga 2025/26: 306 matches)
PHASES_FILE = _path("PHASES_FILE", REPO_ROOT / "data" / "phases.parquet")
# Inputs that ship with the repository
CLUBS_FILE = REPO_ROOT / "data" / "clubs.json"  # {dfl_id, name} per club
COACH_CHANGES_FILE = (
    REPO_ROOT / "data" / "coach_changes.csv"
)  # club, outgoing, incoming, date (public sources)
# Outputs
CACHE_PATH = _path(
    "CACHE_PATH", REPO_ROOT / "data" / "cache"
)  # intermediate arrays (derived from the inputs)
RESULTS_PATH = _path(
    "RESULTS_PATH", REPO_ROOT / "results"
)  # tables (results/tables) and figures (results/figures)
TABLES_PATH = RESULTS_PATH / "tables"
FIGURES_PATH = RESULTS_PATH / "figures"

# Size removal of the phase shapes (formations.roles.normalize): "aniso" = unit spread
# per axis, so a shape describes
# the arrangement only and distances are in spread units.
SHAPE_SCALING = "aniso"
WORKERS = int(_ENV.get("WORKERS", 20))

FPS = 25  # DFL tracking frame rate [Hz]
BALL_ID = "BALL"  # team_id of the ball rows in the tracking data
SECTIONS = ("firstHalf", "secondHalf")

# Orientation: within a half, the two teams' mean x (all players, all frames) must be at
# least this far apart.
MIN_CENTROID_GAP = 5.0  # [m]

# A player is part of a phase if he is tracked in at least this fraction of its frames.
MIN_COVERAGE = 0.5
