import logging

logger = logging.getLogger("DRC_Registry")

def get_algo_func(algo_name):
    """Lazy-loading registry to map UI strings to mathematical functions."""
    
    name = algo_name.upper().strip()

    if name == "GA":
        from Heuristics.Stickers import run_ga
        return run_ga
    elif name == "SA":
        from Heuristics.Stickers import run_sa
        return run_sa
    elif name in ["TABU", "TABU_SEARCH"]:
        from Heuristics.Stickers import run_tabu
        return run_tabu
    elif name == "ACO":
        from Heuristics.Stickers import run_aco
        return run_aco
    elif name == "GRASP":
        from Heuristics.Stickers import run_grasp
        return run_grasp
    elif name == "NEH":
        from Heuristics.ConstructiveNeh import run_neh
        return run_neh
    # --- NEW ADDITION ---
    elif name == "PSO":
        from Heuristics.PSO import run_pso
        return run_pso
    elif name == "IG":
        from Heuristics.Stickers import run_ig
        return run_ig

    # Fallback if UI misbehaves
    return lambda active, inst, budg: active