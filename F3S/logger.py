import os
import glob
import time
import json
import datetime
import concurrent.futures
from typing import Dict, Any, List
from pathlib import Path
# Import your core library
import fssp_core as core

# =========================================================
#  1. CONFIGURATION & TUNING
# =========================================================
project_root = next(p for p in Path(__file__).parents if (p / "Benchmarks").exists())

# 3. Join the paths (Pathlib handles the slashes for you)
BENCHMARK_ROOT = project_root / "Benchmarks" / "Taillard"
RESULTS_ROOT = "results"

# Target Sizes to Run
TARGET_SIZES = ["20_5", "20_10", "20_20"]
#TARGET_SIZES = ["50_5", "50_10", "50_20"]
#TARGET_SIZES = ["100_5", "100_10", "100_20"] 
#TARGET_SIZES = ["200_10", "200_20"]
#TARGET_SIZES = ["500_20"]

# Solver Attributes (These will now be saved to JSON)
SOLVER_CONFIG = {
    "NEH": {
        "active": True,
    },
    "SA": {
        "active": True,
        "class": core.SASolver,
        "init": {"initial_temp": 5000.0, "cooling_rate": 0.96},
        "solve": {"max_outer": 100, "max_inner": 800} 
    },
    "Tabu": {
        "active": True,
        "class": core.TabuSolver,
        "init": {"max_iter": 100, "tabu_range": (10, 25)},
        "solve": {}
    },
    "GA": {
        "active": True,
        "class": core.GASolver,
        "init": {"pop_size": 100, "mutation_rate": 0.2, "crossover_rate": 0.9},
        "solve": {"generations": 150}
    },
    "GRASP": {
        "active": True,
        "class": core.GRASPSolver,
        "init": {"alpha": 0.2}, 
        "solve": {"iterations": 20}
    },
    "HybridPSO": {
        "active": True,
        "class": core.HybridPSOSolver,
        "init": {"num_particles": 30},
        "solve": {"iterations": 50}
    },
    "Scatter": {
        "active": True,
        "class": core.ScatterSearchSolver,
        "init": {"ref_set_size": 10, "max_iter": 15},
        "solve": {}
    }
}

# =========================================================
#  2. WORKER FUNCTION
# =========================================================

def run_single_solver(name: str, instance_data: dict, seed_seq: List[str], config: dict):
    """
    Runs in a parallel process.
    """
    try:
        instance = core.FSSPInstance(instance_data)
        solver_cls = SOLVER_CONFIG[name]["class"]
        
        # Init
        solver = solver_cls(instance, **config["init"])
        
        start_time = time.time()
        
        # Solve
        if name == "SA":
            seq, mksp = solver.solve(initial_seq=seed_seq, **config["solve"])
        else:
            seq, mksp = solver.solve(seed=seed_seq, **config["solve"])
            
        elapsed = time.time() - start_time
        
        return {
            "name": name,
            "success": True,
            "makespan": mksp,
            "time": elapsed,
            "sequence": seq
        }
    except Exception as e:
        return {"name": name, "success": False, "error": str(e)}

# =========================================================
#  3. MAIN LOGIC
# =========================================================

def calculate_gap(makespan, best_known):
    if not best_known or best_known == 0: return 0.0
    return round(((makespan - best_known) / best_known) * 100, 2)

def process_file_parallel_solvers(file_path, output_folder):
    instance_name = os.path.basename(file_path).replace(".txt", "")
    print(f"\n[>] Instance: {instance_name}")
    
    try:
        instance = core.FSSPInstance.from_file(file_path)
    except Exception as e:
        print(f"    [Error] Failed to load file: {e}")
        return

    results_data = {
        "metadata": {
            "instance": instance_name,
            "jobs": instance.num_jobs,
            "machines": instance.num_machines,
            "best_known_ub": instance.upper_bound,
            "theoretical_lb": instance.lower_bound
        },
        "results": {}
    }

    # --- PHASE 1: SEQUENTIAL NEH ---
    print("    Running NEH (Sequential)...")
    t_start = time.time()
    neh_solver = core.NEHSolver(instance)
    neh_seq, neh_mksp = neh_solver.solve()
    neh_time = time.time() - t_start
    
    # SAVE NEH RESULT
    results_data["results"]["NEH"] = {
        "makespan": neh_mksp,
        "time": round(neh_time, 4),
        "sequence": neh_seq,
        "gap_pct": calculate_gap(neh_mksp, instance.upper_bound),
        "parameters": "Deterministic" # <--- NEW: Explicitly state no params
    }
    
    seed_sequence = neh_seq 

    # --- PHASE 2: PARALLEL META-HEURISTICS ---
    tasks = {}
    instance_data_safe = instance.jobs 
    
    with concurrent.futures.ProcessPoolExecutor() as executor:
        for name, cfg in SOLVER_CONFIG.items():
            if name == "NEH" or not cfg.get("active", False):
                continue
            
            print(f"    -> Queuing {name}...")
            future = executor.submit(run_single_solver, name, instance_data_safe, seed_sequence, cfg)
            tasks[future] = name

        # Collect Results
        for future in concurrent.futures.as_completed(tasks):
            solver_name = tasks[future]
            
            # MERGE PARAMETERS FOR LOGGING
            # We combine 'init' and 'solve' dictionaries to save them together
            raw_init = SOLVER_CONFIG[solver_name].get("init", {})
            raw_solve = SOLVER_CONFIG[solver_name].get("solve", {})
            full_params = {**raw_init, **raw_solve}

            try:
                res = future.result()
                if res["success"]:
                    gap = calculate_gap(res["makespan"], instance.upper_bound)
                    print(f"       [{solver_name}] Done. MKSP: {res['makespan']} ({gap}%)")
                    
                    results_data["results"][solver_name] = {
                        "makespan": res["makespan"],
                        "time": round(res["time"], 4),
                        "sequence": res["sequence"],
                        "gap_pct": gap,
                        "parameters": full_params # <--- NEW: Saving the config used
                    }
                else:
                    results_data["results"][solver_name] = {"error": res['error']}
            except Exception as e:
                print(f"       [{solver_name}] CRITICAL EXCEPTION: {e}")

    # Save to JSON
    output_path = os.path.join(output_folder, f"{instance_name}.json")
    with open(output_path, "w") as f:
        json.dump(results_data, f, indent=4)

def main():
    print("--- DIAGNOSTIC CHECK ---")
    if not os.path.exists(BENCHMARK_ROOT):
        print(f"[CRITICAL ERROR] Benchmark directory not found: {os.path.abspath(BENCHMARK_ROOT)}")
        return

    global_timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"\nStarting Run: {global_timestamp}")

    for size in TARGET_SIZES:
        source_dir = os.path.join(BENCHMARK_ROOT, size)
        target_dir = os.path.join(RESULTS_ROOT, size, global_timestamp)
        
        if not os.path.exists(source_dir): continue
        files = sorted(glob.glob(os.path.join(source_dir, "*.txt")))
        
        if not os.path.exists(target_dir): os.makedirs(target_dir)
            
        for f in files:
            process_file_parallel_solvers(f, target_dir)

    print("\nBatch Run Complete.")

if __name__ == "__main__":
    main()
