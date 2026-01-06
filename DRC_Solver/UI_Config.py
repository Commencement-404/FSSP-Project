# UI_Config.py

# Stores: {"FRONT": {"algo": "GA", "pri": 1}, "BACK": {"algo": "SA", "pri": 2}, ...}
FACE_SETTINGS = {
    "FRONT": {"algo": "IG",          "priority": 1},
    "BACK":  {"algo": "PSO",         "priority": 2},
    "UP":    {"algo": "TABU_SEARCH", "priority": 3},
    "DOWN":  {"algo": "GA",          "priority": 4},
    "LEFT":  {"algo": "SA",          "priority": 5},
    "RIGHT": {"algo": "GRASP",       "priority": 6}
}

# This will be computed automatically based on the face settings
MANUAL_STRATEGY_MAP = {}

# SEEDING OPTIONS: "NEH", "RANDOM", or "HEURISTIC_NAME"
SEEDING_STRATEGY = "NEH"

# --- NEW SETTINGS ---
MAX_CYCLES = 150  # Default loop limit
TOTAL_EVAL_BUDGET = 500

# --- NEW: Selected Benchmark File ---
SELECTED_FILENAME = "ins_20_10_01.txt" # Default