import os
import glob
import time
import json
import datetime
import concurrent.futures
import statistics
from pathlib import Path
import fssp_core as core

# --- ROBUST PATH CONFIGURATION ---
CURRENT_SCRIPT_DIR = Path(__file__).parent.resolve()

# Try to find Benchmarks folder in current or parent directory
possible_bench_paths = [
    CURRENT_SCRIPT_DIR / "Benchmarks",
    CURRENT_SCRIPT_DIR.parent / "Benchmarks"
]

BENCHMARK_BASE = None
for p in possible_bench_paths:
    if p.exists():
        BENCHMARK_BASE = p
        break

if BENCHMARK_BASE is None:
    # Fallback for creating folders if not found
    BENCHMARK_BASE = CURRENT_SCRIPT_DIR / "Benchmarks"

DEFAULT_RESULTS_ROOT = CURRENT_SCRIPT_DIR / "results"

def calculate_gap(makespan, best_known):
    if not best_known or best_known == 0: return 0.0
    return round(((makespan - best_known) / best_known) * 100, 2)

def adapt_parameters(solver_name, raw_config):
    init_params = raw_config.get("init", {}).copy()
    if solver_name == "Tabu":
        t_min = init_params.pop("tabu_range_min", 10)
        t_max = init_params.pop("tabu_range_max", 25)
        init_params["tabu_range"] = (int(t_min), int(t_max))
    return init_params

def run_solver_repetitions(solver_name, solver_class, instance_data, seed_seq, config, repetitions):
    try:
        makespans = []
        times = []
        best_seq = None
        best_mksp_of_all = float('inf')

        clean_init_params = adapt_parameters(solver_name, config)
        solve_params = config.get("solve", {})

        for _ in range(repetitions):
            instance = core.FSSPInstance(instance_data)
            solver = solver_class(instance, **clean_init_params)
            
            start_time = time.time()
            if solver_name == "SA":
                seq, mksp = solver.solve(initial_seq=seed_seq, **solve_params)
            else:
                seq, mksp = solver.solve(seed=seed_seq, **solve_params)
            elapsed = time.time() - start_time
            
            makespans.append(mksp)
            times.append(elapsed)

            if mksp < best_mksp_of_all:
                best_mksp_of_all = mksp
                best_seq = seq

        avg_mksp = statistics.mean(makespans)
        avg_time = statistics.mean(times)
        min_mksp = min(makespans)
        max_mksp = max(makespans)
        std_dev = statistics.stdev(makespans) if repetitions > 1 else 0.0

        return {
            "name": solver_name, 
            "success": True, 
            "makespan": avg_mksp,       
            "time": avg_time,
            "sequence": best_seq,       
            "best_makespan": min_mksp,
            "worst_makespan": max_mksp,
            "std_dev": round(std_dev, 2)
        }

    except Exception as e:
        return {"name": solver_name, "success": False, "error": str(e)}

class BenchmarkRunner:
    def __init__(self, log_callback=print):
        self.log = log_callback
        self.stop_flag = False

    def run(self, target_sizes, solver_configs, custom_files=None, output_root=None, benchmark_set="Taillard", repetitions=1):
        timestamp_dt = datetime.datetime.now()
        folder_timestamp = timestamp_dt.strftime("%Y-%m-%d_%H-%M-%S")
        
        # Metadata values
        meta_date = timestamp_dt.strftime("%Y-%m-%d")
        meta_time = timestamp_dt.strftime("%H:%M:%S")

        self.log(f"--- Starting Run: {folder_timestamp} (Reps={repetitions}) ---")
        
        # 1. Setup Paths
        current_benchmark_root = BENCHMARK_BASE / benchmark_set
        
        if output_root and str(output_root).strip():
            base_output_dir = Path(output_root)
        else:
            base_output_dir = DEFAULT_RESULTS_ROOT
            
        try: os.makedirs(base_output_dir, exist_ok=True)
        except: pass

        files_to_process = []

        # 2. Add Folder-based files
        if target_sizes:
            if not current_benchmark_root.exists():
                self.log(f"[ERROR] Benchmark set '{benchmark_set}' not found.")
            else:
                for size in target_sizes:
                    source_dir = current_benchmark_root / size
                    if source_dir.exists():
                        found = sorted(glob.glob(str(source_dir / "*.txt")))
                        files_to_process.extend([(f, size) for f in found])
                    else:
                        self.log(f"[WARN] Folder '{size}' not found.")

        # 3. Add Custom files
        if custom_files:
            for f_path in custom_files:
                if os.path.exists(f_path):
                    parent = os.path.basename(os.path.dirname(f_path))
                    files_to_process.append((f_path, parent))

        if not files_to_process:
            self.log("[ERROR] No files found.")
            return

        self.log(f"Queue: {len(files_to_process)} instances.")

        for i, (f_path, size_label) in enumerate(files_to_process):
            if self.stop_flag: 
                self.log("[STOP] Aborted.")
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
        try:
            instance = core.FSSPInstance.from_file(file_path)
        except Exception as e:
            self.log(f"  [ERROR] Load Failed: {e}")
            return

        # --- GLOBAL METADATA ---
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

        # --- NEH (Run EXACTLY ONCE) ---
        t_start = time.time()
        neh_solver = core.NEHSolver(instance)
        neh_seq, neh_mksp = neh_solver.solve()
        neh_time = time.time() - t_start
        
        results_data["results"]["NEH"] = {
            "makespan": neh_mksp, 
            "time": round(neh_time, 4), 
            "sequence": neh_seq,
            "gap_pct": calculate_gap(neh_mksp, instance.upper_bound), 
            "parameters": "Deterministic"
        }

        tasks = {}
        instance_jobs_data = instance.jobs
        
        solver_map = {
            "SA": core.SASolver, "GA": core.GASolver, "Tabu": core.TabuSolver,
            "GRASP": core.GRASPSolver, "HybridPSO": core.HybridPSOSolver, "Scatter": core.ScatterSearchSolver
        }

        with concurrent.futures.ProcessPoolExecutor() as executor:
            for name, cfg in solver_configs.items():
                # --- OPTIMIZATION: SKIP NEH IN LOOP ---
                if name == "NEH" or not cfg.get("active", False): continue
                if name not in solver_map: continue
                
                seed_to_use = neh_seq if cfg.get("use_neh_seed", True) else None
                
                # Submit job
                future = executor.submit(run_solver_repetitions, name, solver_map[name], instance_jobs_data, seed_to_use, cfg, repetitions)
                tasks[future] = name

            for future in concurrent.futures.as_completed(tasks):
                s_name = tasks[future]
                cfg = solver_configs[s_name]
                try:
                    res = future.result()
                    if res["success"]:
                        gap = calculate_gap(res["makespan"], instance.upper_bound)
                        
                        if repetitions > 1:
                            self.log(f"  -> {s_name}: Avg {res['makespan']:.1f} (Best {res['best_makespan']}) | Gap {gap}%")
                        else:
                            self.log(f"  -> {s_name}: {int(res['makespan'])} (Gap {gap}%)")

                        full_params = {**cfg.get("init", {}), **cfg.get("solve", {})}
                        if "use_neh_seed" in cfg:
                            full_params["seeded_by_neh"] = cfg["use_neh_seed"]

                        # Store result WITHOUT repeating repetitions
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