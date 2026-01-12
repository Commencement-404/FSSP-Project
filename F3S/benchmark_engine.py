import os
import glob
import time
import json
import datetime
import concurrent.futures
import statistics
from pathlib import Path

# Custom Core Import
import fssp_core as core

# --- 1. ROBUST PATH CONFIGURATION ---
# Handles finding the 'Benchmarks' folder whether running from script dir or parent
CURRENT_SCRIPT_DIR = Path(__file__).parent.resolve()
POSSIBLE_BENCH_PATHS = [
    CURRENT_SCRIPT_DIR / "Benchmarks",
    CURRENT_SCRIPT_DIR.parent / "Benchmarks"
]

BENCHMARK_BASE = None
for p in POSSIBLE_BENCH_PATHS:
    if p.exists():
        BENCHMARK_BASE = p
        break
if BENCHMARK_BASE is None:
    BENCHMARK_BASE = CURRENT_SCRIPT_DIR / "Benchmarks"

DEFAULT_RESULTS_ROOT = CURRENT_SCRIPT_DIR / "results"

# --- 2. HELPER FUNCTIONS ---

def calculate_gap(makespan, best_known):
    """Calculates percentage gap from Best Known Upper Bound."""
    if not best_known or best_known == 0: return 0.0
    return round(((makespan - best_known) / best_known) * 100, 2)

def run_solver_repetitions(solver_name, solver_class, instance_data, seed_seq, config, repetitions):
    """
    Worker function for the process pool.
    Instantiates the solver and runs it N times, collecting statistics.
    """
    try:
        makespans = []
        times = []
        best_seq = None
        best_mksp_of_all = float('inf')
        worst_mksp_of_all = float('-inf')

        # 1. Clean Configuration
        init_params = config.get("init", {})
        solve_params = config.get("solve", {})

        # 2. Run Repetitions
        for _ in range(repetitions):
            # Re-instantiate per run to ensure fresh state (important for Tabu/GA history)
            # We recreate the instance from the raw dict data to avoid pickling issues
            instance = core.FSSPInstance(instance_data)
            
            # Instantiate the Dynamic Class
            solver = solver_class(instance, **init_params)
            
            start_time = time.time()
            
            # SOLVE
            # We pass solve_params as kwargs (e.g., iterations=100)
            seq, mksp = solver.solve(seed=seed_seq, **solve_params)
            
            elapsed = time.time() - start_time
            
            makespans.append(mksp)
            times.append(elapsed)

            if mksp < best_mksp_of_all:
                best_mksp_of_all = mksp
                best_seq = seq
            
            if mksp > worst_mksp_of_all:
                worst_mksp_of_all = mksp

        # 3. Calculate Statistics
        avg_mksp = statistics.mean(makespans)
        avg_time = statistics.mean(times)
        std_dev = statistics.stdev(makespans) if repetitions > 1 else 0.0

        return {
            "name": solver_name, 
            "success": True, 
            "makespan": avg_mksp,       # Average
            "best_makespan": best_mksp_of_all,
            "worst_makespan": worst_mksp_of_all,
            "std_dev": round(std_dev, 2),
            "time": avg_time,
            "sequence": best_seq,
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"name": solver_name, "success": False, "error": str(e)}

# --- 3. MAIN RUNNER CLASS ---

class BenchmarkRunner:
    def __init__(self, log_callback=print):
        self.log = log_callback
        self.stop_flag = False

    def run(self, target_sizes, solver_configs, custom_files=None, output_root=None, benchmark_set="Taillard", repetitions=1):
        timestamp_dt = datetime.datetime.now()
        folder_timestamp = timestamp_dt.strftime("%Y-%m-%d_%H-%M-%S")
        
        meta_date = timestamp_dt.strftime("%Y-%m-%d")
        meta_time = timestamp_dt.strftime("%H:%M:%S")

        self.log(f"--- Starting Run: {folder_timestamp} (Reps={repetitions}) ---")
        
        # Setup Output Directory
        base_output_dir = Path(output_root) if output_root and str(output_root).strip() else DEFAULT_RESULTS_ROOT
        try: os.makedirs(base_output_dir, exist_ok=True)
        except: pass

        # Gather Files
        files_to_process = []
        current_benchmark_root = BENCHMARK_BASE / benchmark_set

        # 1. Folder-based files
        if target_sizes:
            if not current_benchmark_root.exists():
                self.log(f"[ERROR] Benchmark set '{benchmark_set}' not found at {current_benchmark_root}")
            else:
                for size in target_sizes:
                    source_dir = current_benchmark_root / size
                    if source_dir.exists():
                        found = sorted(glob.glob(str(source_dir / "*.txt")))
                        files_to_process.extend([(f, size) for f in found])
                    else:
                        self.log(f"[WARN] Folder '{size}' not found.")

        # 2. Custom files
        if custom_files:
            for f_path in custom_files:
                if os.path.exists(f_path):
                    parent = os.path.basename(os.path.dirname(f_path))
                    files_to_process.append((f_path, parent))

        if not files_to_process:
            self.log("[ERROR] No files found to process.")
            return

        self.log(f"Queue: {len(files_to_process)} instances.")

        # --- PROCESS LOOP ---
        for i, (f_path, size_label) in enumerate(files_to_process):
            if self.stop_flag: 
                self.log("[STOP] Benchmark Aborted.")
                break

            instance_name = os.path.basename(f_path).replace(".txt", "")
            target_dir = base_output_dir / size_label / folder_timestamp
            if not target_dir.exists(): os.makedirs(target_dir, exist_ok=True)

            self.log(f"Processing {instance_name} ({i+1}/{len(files_to_process)})...")
            self._process_instance(
                f_path, target_dir, solver_configs, instance_name, 
                repetitions, meta_date, meta_time
            )

        self.log(">>> Benchmark Run Complete. <<<")

    def _process_instance(self, file_path, output_folder, solver_configs, instance_name, repetitions, meta_date, meta_time):
        # 1. LOAD INSTANCE (This was the missing part causing the NameError)
        try:
            instance = core.FSSPInstance.from_file(file_path)
        except Exception as e:
            self.log(f"  [ERROR] Load Failed for {instance_name}: {e}")
            return

        # Prepare Result Structure
        results_data = {
            "metadata": {
                "instance": instance_name,
                "jobs": instance.num_jobs,
                "machines": instance.num_machines,
                "best_known_ub": instance.upper_bound,
                "theoretical_lb": instance.lower_bound,
                "date": meta_date,          
                "time": meta_time,          
                "repetitions": repetitions  
            },
            "results": {}
        }

        # 2. NEH BASELINE (Deterministic Heuristic)
        # We always run NEH once to get a baseline and potential seed for others
        t_start = time.time()
        neh_solver = core.NEHSolver(instance)
        neh_seq, neh_mksp = neh_solver.solve()
        neh_time = time.time() - t_start
        
        results_data["results"]["NEH"] = {
            "makespan": neh_mksp, 
            "best_makespan": neh_mksp,
            "worst_makespan": neh_mksp,
            "std_dev": 0.0,
            "time": round(neh_time, 4), 
            "sequence": neh_seq,
            "gap_pct": calculate_gap(neh_mksp, instance.upper_bound), 
            "parameters": "Deterministic"
        }

        # 3. METAHEURISTICS (Parallel Execution)
        # Get the Truth from Core about what classes exist
        registry = core.get_solver_metadata()
        
        # We pass raw job data (dict) to workers to avoid pickling complex objects
        instance_jobs_data = instance.jobs
        
        tasks = {}
        with concurrent.futures.ProcessPoolExecutor() as executor:
            for name, cfg in solver_configs.items():
                
                # Filter inactive
                if not cfg.get("active", False): continue
                
                # Filter NEH (already ran above)
                if name == "NEH" or "NEHSolver" in name: continue
                
                # Safety check
                if name not in registry:
                    self.log(f"  [WARN] Config found for '{name}' but class not found in Core. Skipping.")
                    continue
                
                # Get the Class object
                solver_class = registry[name]["class"]
                
                # Determine Seed
                seed_to_use = neh_seq if cfg.get("use_neh_seed", True) else None
                
                # Submit Task
                future = executor.submit(
                    run_solver_repetitions, 
                    name, 
                    solver_class, 
                    instance_jobs_data, 
                    seed_to_use, 
                    cfg, 
                    repetitions
                )
                tasks[future] = name

            # Collect Results
            for future in concurrent.futures.as_completed(tasks):
                s_name = tasks[future]
                cfg = solver_configs[s_name]
                try:
                    res = future.result()
                    if res["success"]:
                        gap = calculate_gap(res["makespan"], instance.upper_bound)
                        
                        # Logging
                        if repetitions > 1:
                            self.log(f"  -> {s_name}: Avg {res['makespan']:.1f} (Best {res['best_makespan']}) | Gap {gap}%")
                        else:
                            self.log(f"  -> {s_name}: {int(res['makespan'])} (Gap {gap}%)")

                        # Save Params for reproducibility
                        full_params = {**cfg.get("init", {}), **cfg.get("solve", {})}
                        if "use_neh_seed" in cfg:
                            full_params["seeded_by_neh"] = cfg["use_neh_seed"]

                        results_data["results"][s_name] = {
                            "makespan": res["makespan"],
                            "best_makespan": res["best_makespan"],
                            "worst_makespan": res["worst_makespan"],
                            "std_dev": res["std_dev"],
                            "time": round(res["time"], 4),
                            "sequence": res["sequence"],
                            "gap_pct": gap,
                            "parameters": full_params
                        }
                    else:
                        self.log(f"  -> {s_name} Error: {res['error']}")
                        results_data["results"][s_name] = {"error": res['error']}
                except Exception as e:
                    self.log(f"  -> {s_name} CRASH: {e}")

        # Write to JSON
        out_path = Path(output_folder) / f"{instance_name}.json"
        try:
            with open(out_path, "w") as f:
                json.dump(results_data, f, indent=4)
        except Exception as e:
            self.log(f"  [ERROR] Failed to write JSON: {e}")