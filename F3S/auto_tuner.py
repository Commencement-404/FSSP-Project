

# Experimental, Not done Yet
# Dont work on it too hard


import os
import glob
import random
import json
import time
import statistics
from typing import Dict, Any, List

# Import your core library
import fssp_core as core

# =========================================================
#  1. TUNING CONFIGURATION
# =========================================================

# List the SPECIFIC filenames you want to use for training.
# The loader will find them automatically.
TRAIN_FILENAMES = [
    "ins_20_5_01.txt",  # Small
    "ins_50_10_01.txt", # Medium
    # "ins_100_20_01.txt" # Large (Uncomment if you have cpu budget)
]

# Tuning Budget
TOTAL_CYCLES = 50       # Cycles per solver
TIME_LIMIT_PER_RUN = 2.0 # Max seconds per instance before penalty

# Parameter Search Spaces
PARAM_SPACES = {
    "SA": {
        "init": {
            "initial_temp": {"type": "float", "min": 1000.0, "max": 10000.0},
            "cooling_rate": {"type": "float", "min": 0.85, "max": 0.995}
        },
        "solve": {
            "max_outer": {"type": "int", "min": 50, "max": 300},
            "max_inner": {"type": "int", "min": 100, "max": 2000}
        }
    },
    "GA": {
        "init": {
            "pop_size": {"type": "int", "min": 50, "max": 300},
            "mutation_rate": {"type": "float", "min": 0.05, "max": 0.5},
            "crossover_rate": {"type": "float", "min": 0.6, "max": 1.0}
        },
        "solve": {
            "generations": {"type": "int", "min": 50, "max": 300}
        }
    },
    "Tabu": {
        "init": {
            "max_iter": {"type": "int", "min": 100, "max": 1000},
            # We handle the min/max range logic in sample_params
            "tabu_range_min": {"type": "int", "min": 5, "max": 15},
            "tabu_range_max": {"type": "int", "min": 16, "max": 50}
        },
        "solve": {}
    },
    "GRASP": {
        "init": {
            "alpha": {"type": "float", "min": 0.0, "max": 1.0}
        },
        "solve": {
            "iterations": {"type": "int", "min": 10, "max": 100}
        }
    },
    "HybridPSO": {
        "init": {
            "num_particles": {"type": "int", "min": 10, "max": 100},
            "w": {"type": "float", "min": 0.4, "max": 0.9},
            "c1": {"type": "float", "min": 1.0, "max": 2.5},
            "c2": {"type": "float", "min": 1.0, "max": 2.5}
        },
        "solve": {
            "iterations": {"type": "int", "min": 20, "max": 100}
        }
    },
    "Scatter": {
        "init": {
            "ref_set_size": {"type": "int", "min": 5, "max": 30},
            "max_iter": {"type": "int", "min": 5, "max": 50}
        },
        "solve": {}
    }
}

# =========================================================
#  2. FILE LOADING LOGIC
# =========================================================

def find_file_path(filename):
    # 1. Get the FSSP root folder
    #    We are in FSSP/F3S/logger.py, so we go up two levels (..) to reach FSSP
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))

    # 2. Parse the folder name from the file (ins_20_5_01.txt -> 20_5)
    parts = filename.split("_")  # ['ins', '20', '5', '01.txt']
    folder_name = f"{parts[1]}_{parts[2]}"

    # 3. Build the exact path: FSSP/Benchmarks/Taillard/20_5/filename
    return os.path.join(project_root, "Benchmarks", "Taillard", folder_name, filename)

# =========================================================
#  3. HELPER FUNCTIONS
# =========================================================

def sample_params(solver_name):
    """Generates a random configuration based on PARAM_SPACES."""
    space = PARAM_SPACES.get(solver_name)
    if not space: return {}, {}
    
    init_params = {}
    solve_params = {}
    
    # 1. Sample Init Params
    for key, rule in space["init"].items():
        if rule["type"] == "int":
            init_params[key] = random.randint(rule["min"], rule["max"])
        elif rule["type"] == "float":
            init_params[key] = round(random.uniform(rule["min"], rule["max"]), 3)

    # Constraint Check for Tabu: Min must be < Max
    if solver_name == "Tabu":
        if init_params["tabu_range_min"] >= init_params["tabu_range_max"]:
             init_params["tabu_range_max"] = init_params["tabu_range_min"] + 5

    # 2. Sample Solve Params
    for key, rule in space["solve"].items():
        if rule["type"] == "int":
            solve_params[key] = random.randint(rule["min"], rule["max"])
        elif rule["type"] == "float":
            solve_params[key] = round(random.uniform(rule["min"], rule["max"]), 3)
            
    return init_params, solve_params

def prepare_params_for_core(solver_name, raw_init):
    """
    Adapts the JSON-friendly params (like tabu_min/max) 
    into the actual Python objects (tuples) expected by fssp_core classes.
    """
    clean_init = raw_init.copy()
    
    if solver_name == "Tabu":
        # Convert separate keys back to tuple for the Class
        t_min = clean_init.pop("tabu_range_min")
        t_max = clean_init.pop("tabu_range_max")
        clean_init["tabu_range"] = (t_min, t_max)
        
    return clean_init

def evaluate_config(solver_class, init_params, solve_params, instances, solver_name):
    gaps = []
    times = []
    
    # Convert JSON params to Python Class params
    core_init = prepare_params_for_core(solver_name, init_params)
    
    for inst_def in instances:
        instance = inst_def['obj']
        best_known = inst_def['ub']
        
        try:
            solver = solver_class(instance, **core_init)
            
            start = time.time()
            # Pass None as seed to force internal generation (or use NEH if you prefer)
            # For tuning, we usually assume standalone performance or consistent NEH seeding.
            # Let's use NEH seed if the class supports it, or None. 
            # To keep it simple/fast: None (Random/Default)
            seq, mksp = solver.solve(seed=None, **solve_params)
            elapsed = time.time() - start
            
            gap = 0.0
            if best_known > 0:
                gap = ((mksp - best_known) / best_known) * 100
            
            gaps.append(gap)
            times.append(elapsed)
            
        except Exception as e:
            # print(f"    [!] Error: {e}")
            return 999.0, 999.0 
            
    avg_gap = statistics.mean(gaps) if gaps else 999.0
    avg_time = statistics.mean(times) if times else 999.0
    
    return avg_gap, avg_time

# =========================================================
#  4. MAIN TUNER LOOP
# =========================================================

def main():
    print("--- 🧠 FSSP Auto-Tuner (JSON Preset Generator) ---")
    
    # 1. Load Training Instances
    loaded_instances = []
    print(f"[1] Finding and Loading {len(TRAIN_FILENAMES)} instances...")
    
    for filename in TRAIN_FILENAMES:
        path = find_file_path(filename)
        if path and os.path.exists(path):
            print(f"    -> Loaded: {filename}")
            inst = core.FSSPInstance.from_file(path)
            loaded_instances.append({
                "name": filename,
                "obj": inst,
                "ub": inst.upper_bound
            })
        else:
            print(f"    [ERROR] Could not find file: {filename}")
            
    if not loaded_instances:
        print("[CRITICAL] No instances loaded. Exiting.")
        return

    # 2. Results Container (Formatted for runner_presets.json)
    # We preset NEH as it is deterministic/parameter-less usually
    final_output = {
        "TUNED_PROFILE": {
            "NEH": {
                "active": True,
                "use_neh_seed": True,
                "init": {},
                "solve": {}
            }
        }
    }

    # 3. Solvers to Tune
    solvers_map = {
        "SA": core.SASolver,
        "GA": core.GASolver,
        "Tabu": core.TabuSolver,
        "GRASP": core.GRASPSolver,
        "HybridPSO": core.HybridPSOSolver,
        "Scatter": core.ScatterSearchSolver
    }

    # 4. Loop
    for name, cls in solvers_map.items():
        if name not in PARAM_SPACES: continue

        print(f"\n[2] Tuning: {name} ({TOTAL_CYCLES} cycles)...")
        
        best_score = float('inf')
        best_gap_rec = float('inf')
        best_p_init = {}
        best_p_solve = {}
        
        for i in range(1, TOTAL_CYCLES + 1):
            p_init, p_solve = sample_params(name)
            
            avg_gap, avg_time = evaluate_config(cls, p_init, p_solve, loaded_instances, name)
            
            # Penalize Time
            score = avg_gap
            if avg_time > TIME_LIMIT_PER_RUN:
                score += (avg_time - TIME_LIMIT_PER_RUN) * 10
            
            if score < best_score:
                best_score = score
                best_gap_rec = avg_gap
                best_p_init = p_init
                best_p_solve = p_solve
                print(f"    Cycle {i:02d}: Gap {avg_gap:5.2f}% | Time {avg_time:5.3f}s | ⭐ NEW BEST")

        # 5. Format Result for JSON
        final_output["TUNED_PROFILE"][name] = {
            "active": True,
            "use_neh_seed": True, # Preserving your requested flag
            "init": best_p_init,
            "solve": best_p_solve
        }
        print(f"    ✅ Finished {name}. Best Gap: {best_gap_rec:.2f}%")

    # 6. Save
    out_file = "runner_presets.json"
    print(f"\n[3] Saving formatted presets to '{out_file}'...")
    
    # If file exists, we might want to append, but here we overwrite or merge
    # Let's just dump the new profile.
    if os.path.exists(out_file):
        try:
            with open(out_file, 'r') as f:
                existing_data = json.load(f)
        except:
            existing_data = {}
    else:
        existing_data = {}

    # Update/Merge
    existing_data.update(final_output)

    with open(out_file, "w") as f:
        json.dump(existing_data, f, indent=4)
    
    print("Done.")

if __name__ == "__main__":
    main()
