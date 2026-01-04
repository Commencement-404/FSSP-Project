# UI_Config.py
TOTAL_EVAL_BUDGET = 300

# Stores: {"FRONT": {"algo": "GA", "pri": 1}, "BACK": {"algo": "SA", "pri": 2}, ...}
FACE_SETTINGS = {}

# This will be computed automatically based on the face settings
MANUAL_STRATEGY_MAP = {}

# SEEDING OPTIONS: "NEH", "RANDOM", or "HEURISTIC_NAME"
SEEDING_STRATEGY = "NEH"

# --- NEW SETTINGS ---
MAX_CYCLES = 100  # Default loop limit