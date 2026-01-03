import os
import glob
import time
import json
import datetime
import fssp_core as core  # Ensure this is in the same folder

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

BENCHMARK_ROOT = os.path.join("benchmarks", "taillard")

# Target Sizes
# 2. List of sizes you want to process in this batch
# Add or remove folders here as needed.
TARGET_SIZES = ["20_5", "20_10", "20_20"]
#TARGET_SIZES = ["50_5", "50_10", "50_20"]
#TARGET_SIZES = ["100_5", "100_10", "100_20"] 
#TARGET_SIZES = ["200_10", "200_20", "500_20"]
#TARGET_SIZES = ["500_20"]

# ---------------------------------------------------------
# TUNED SOLVER CONFIGURATION
# ---------------------------------------------------------
SOLVER_CONFIG = {
    "NEH": {
        "init": {}, 
        "solve": {}
    },
    "SA": {
        # FIX: "More Juice"
        # Increased cooling_rate to 0.99 (super slow cooling)
        # Increased inner loops to 1000 (more exploration per temp)
        "init": {"initial_temp": 5000.0, "cooling_rate": 0.99},
        "solve": {"max_outer": 100, "max_inner": 1000} 
    },
    "Tabu": {
        # FIX: "Too Long"
        # Your core's Tabu checks ~5000 neighbors per iteration for 100 jobs.
        # We drop max_iter to 50. It will still be effective because
        # each individual iteration is very high quality.
        "init": {"max_iter": 50, "tabu_range": (10, 30)},
        "solve": {}
    },
    "GA": {
        # Balanced settings
        "init": {"pop_size": 100, "mutation_rate": 0.2},
        "solve": {"generations": 200}
    },
    "GRASP": {
        # GRASP with Path Relinking is reliable.
        "init": {"alpha": 0.15}, 
        "solve": {"iterations": 20}
    },
    "HybridPSO": {
        # FIX: "Won't Work" -> Switched to Hybrid
        # Hybrid applies local search to particles. 
        # Low iterations (50) because the internal local search is expensive.
        "init": {"num_particles": 40},
        "solve": {"iterations": 50}
    },
    "Scatter": {
        # Excellent for Flow Shop.
        "init": {"ref_set_size": 10, "max_iter": 15},
        "solve": {}
    }
}

# ---------------------------------------------------------
# Logic
# ---------------------------------------------------------

def calculate_gap(makespan, best_known):
    if not best_known or best_known == "N/A" or best_known == 0:
        return "N/A"
    try:
        bk = float(best_known)
        return round(((makespan - bk) / bk) * 100, 2)
    except:
        return "N/A"

def run_solvers_on_file(file_path, output_folder):
    instance_name = os.path.basename(file_path).replace(".txt", "")
    print(f"\n[>] Processing: {instance_name}")
    
    try:
        instance = core.FSSPInstance.from_file(file_path)
    except Exception as e:
        print(f"    [Error] Load failed for {file_path}: {e}")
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

    # 1. Run NEH (Baseline & Seeding)
    print("    Running NEH...")
    start = time.time()
    neh_solver = core.NEHSolver(instance)
    neh_seq, neh_mksp = neh_solver.solve()
    
    results_data["results"]["NEH"] = {
        "makespan": neh_mksp,
        "time": round(time.time() - start, 4),
        "sequence": neh_seq,
        "gap_pct": calculate_gap(neh_mksp, instance.upper_bound) 
    }
    seed_seq = neh_seq 

    # 2. Meta-heuristics
    # We explicitly map "PSO" to the HybridPSOSolver class here
    solver_mapping = [
        ("SA", core.SASolver), 
        ("Tabu", core.TabuSolver),
        ("GA", core.GASolver), 
        ("GRASP", core.GRASPSolver),
        ("HybridPSO", core.HybridPSOSolver), # Explicitly using Hybrid
        ("Scatter", core.ScatterSearchSolver)
    ]

    for name, cls in solver_mapping:
        if name not in SOLVER_CONFIG: continue
        
        print(f"    Running {name}...")
        try:
            start = time.time()
            solver_obj = cls(instance, **SOLVER_CONFIG[name]["init"])
            
            solve_params = SOLVER_CONFIG[name]["solve"]
            
            # Handle specific signature differences
            if name == "SA":
                 seq, mksp = solver_obj.solve(initial_seq=seed_seq, **solve_params)
            else:
                 seq, mksp = solver_obj.solve(seed=seed_seq, **solve_params)
            
            elapsed = round(time.time() - start, 4)
            gap = calculate_gap(mksp, instance.upper_bound)
            
            print(f"      -> Makespan: {mksp} | Time: {elapsed}s | Gap: {gap}%")

            results_data["results"][name] = {
                "makespan": mksp,
                "time": elapsed,
                "sequence": seq,
                "gap_pct": gap
            }
        except Exception as e:
            print(f"    [!] Error in {name}: {e}")
            results_data["results"][name] = {"error": str(e)}

    # Save
    output_path = os.path.join(output_folder, f"{instance_name}.json")
    with open(output_path, "w") as f:
        json.dump(results_data, f, indent=4)

def main():
    global_timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    print(f"Starting Batch Run: {global_timestamp}")
    print(f"Target Sizes: {TARGET_SIZES}")

    for size in TARGET_SIZES:
        current_benchmark_dir = os.path.join(BENCHMARK_ROOT, size)
        
        if not os.path.exists(current_benchmark_dir):
            print(f"\n[SKIP] Folder not found: {current_benchmark_dir}")
            continue

        print(f"\n{'='*50}")
        print(f"Starting Benchmarks for Size: {size}")
        print(f"{'='*50}")

        final_dir = os.path.join("results", size, global_timestamp)
        if not os.path.exists(final_dir):
            os.makedirs(final_dir)

        files = sorted(glob.glob(os.path.join(current_benchmark_dir, "*.txt")))
        
        if not files:
            print(f"[WARN] No .txt files found in {current_benchmark_dir}")
            continue

        for f in files:
            run_solvers_on_file(f, final_dir)

    print(f"\n{'='*50}")
    print("BATCH COMPLETE. Results saved.")
    print(f"{'='*50}")

if __name__ == "__main__":
    main()
