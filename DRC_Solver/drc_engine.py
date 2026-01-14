import os
import time
import json
import datetime
from pathlib import Path
from typing import Dict, Callable, Optional
import ast

# Import the Brain 
try:
    import drc_fast as core
except ImportError:
    import drc_core as core

# --- 1. DEFAULT PATHS ---
CURRENT_SCRIPT_DIR = Path(__file__).parent.resolve()
RESULTS_BASE = CURRENT_SCRIPT_DIR / "Results"

# --- 2. ENGINE CLASS ---

class DRCEngine:
    def __init__(self, log_callback: Optional[Callable[[str], None]] = None):
        self.log_callback = log_callback if log_callback else print
        self.stop_flag = False

    def log(self, msg: str):
        print(msg)
        if self.log_callback != print:
            self.log_callback(msg)

    def run_single_instance(self, 
                            file_path: str, 
                            config: Dict, 
                            output_dir: Optional[str] = None,
                            custom_run_name: Optional[str] = None):
        
        self.stop_flag = False
        file_path = Path(file_path)
        instance_name = file_path.stem
        
        if custom_run_name:
            run_id = custom_run_name
        else:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            run_id = f"{instance_name}_{ts}"

        # 1. LOAD INSTANCE
        try:
            if not file_path.exists():
                raise FileNotFoundError(f"Benchmark file does not exist: {file_path}")
            instance = core.JSSPInstance.from_taillard_file(str(file_path))
        except Exception as e:
            self.log(f"[CRITICAL ERROR] Failed to load instance: {e}")
            raise e 

        # 2. SETUP SOLVER
        max_cycles = int(config.get("max_cycles", 100))
        budget_per_cycle = int(config.get("budget", 500)) 
        seed_method = config.get("seed_method", "NEH")
        face_config = config.get("faces", {})
        threads = int(config.get("threads", 8))
        active_cap = int(config.get("active_cap", 50))
        
        self.log("-" * 65)
        self.log(f"DEEP RUBIK SOLVER | Running: {file_path.name}")
        self.log(f"Size: {instance.num_jobs}x{instance.num_machines} | Target (Taillard UB): {instance.target_makespan}")
        self.log(f"Islands (Threads): {threads} | Population: {active_cap} per Cubie")
        self.log(f"Budget: {budget_per_cycle} ticks/cycle | Cycles: {max_cycles}")
        self.log(f"Config: {seed_method} Seed | Allow Dupes: {config.get('allow_duplicates', True)}")
        self.log("") 

        # Prepare storage for census data
        census_data = {"identities": {}, "counts": {}}

        try:
            solver = core.RubiksCubeSolver(
                instance=instance,
                face_config=face_config,
                config=config,           
                seed_method=seed_method,
                active_cap=active_cap,
                threads=threads
            )

            # --- CUBIE CENSUS REPORT (Strict Formatting) ---
            if hasattr(solver, 'get_census'):
                identities, counts = solver.get_census()
                census_data = {"identities": identities, "counts": counts}
                
                self.log("=== CUBIE CENSUS (Border Town Lottery) ===")
                
                # 1. Distribution Summary
                summary = ", ".join([f"{k}: {v}" for k, v in counts.items()])
                self.log(f"Solver Distribution: {summary}")
                self.log("")
                self.log("Identities:")

                # 2. 3x3x3 Grid Printout
                for x in range(3):
                    for y in range(3):
                        row_parts = []
                        for z in range(3):
                            if x == 1 and y == 1 and z == 1:
                                name = "CORE"
                            else:
                                raw_key = str((x, y, z))
                                name = identities.get(raw_key, identities.get((x,y,z), "Unknown"))
                            
                            entry = f"({x}, {y}, {z}): {name}"
                            row_parts.append(f"{entry:<28}")
                        
                        self.log("  " + "".join(row_parts))
                    self.log("") 
                
                self.log("=" * 42)
                self.log("")
            # ---------------------------------------------

        except Exception as e:
            self.log(f"[CRITICAL ERROR] Solver Init Failed: {e}")
            raise e

        # 3. OPTIMIZATION LOOP
        start_time = time.time()
        best_makespan = float('inf')
        best_sequence = []
        trajectory = [] 
        
        try:
            for cycle in range(1, max_cycles + 1):
                cycle_start = time.time()
                
                if self.stop_flag:
                    self.log("[STOP] User aborted execution via GUI.")
                    break

                # --- RUN CYCLE ---
                results = solver.run_cycle(budget_per_cubie=budget_per_cycle)
                cycle_duration = time.time() - cycle_start

                current_best = results["global_best"]
                current_avg = results.get("global_avg", current_best)
                current_seq = results["global_seq"]
                
                # Telemetry
                rotation_info = results.get("rotation") 
                osmosis_events = results.get("osmosis_count", 0)
                snapshot = results["grid_snapshot"]
                clean_snapshot = {str(k): v for k, v in snapshot.items()}

                # Gap Calculation
                gap_str = "N/A"
                if instance.target_makespan > 0:
                    gap = ((current_best - instance.target_makespan) / instance.target_makespan) * 100
                    gap_str = f"+{gap:.2f}%"

                # New Best Log
                if current_best < best_makespan:
                    best_makespan = current_best
                    best_sequence = list(current_seq)
                    
                    # FIND WINNER
                    origin_cubie = "Unknown"
                    origin_id = "Unknown"
                    neighbor_ids = []
                    
                    for pos_str, info in clean_snapshot.items():
                        if info['fitness'] == best_makespan:
                            origin_cubie = pos_str
                            origin_id = info.get('algo', 'Unknown')
                            break
                    
                    if origin_cubie != "Unknown":
                        try:
                            x, y, z = ast.literal_eval(origin_cubie)
                            offsets = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
                            for dx, dy, dz in offsets:
                                nx, ny, nz = x + dx, y + dy, z + dz
                                n_key = str((nx, ny, nz))
                                if n_key in clean_snapshot:
                                    n_algo = clean_snapshot[n_key].get('algo', 'Unknown')
                                    neighbor_ids.append(n_algo)
                        except: pass

                    self.log("")
                    self.log("★" * 58)
                    self.log(f" NEW GLOBAL BEST FOUND AT CYCLE {cycle}")
                    self.log(f" Makespan: {best_makespan}")
                    self.log(f" Cubie {origin_cubie} = \"{origin_id}\"")
                    self.log(f" Neighbors = {neighbor_ids}")
                    self.log("★" * 58)
                    self.log("")

                # Periodic Logging
                self.log(f"Cycle {cycle:03d} | Best: {int(current_best)} | Avg: {current_avg:.1f} | Gap: {gap_str} | Time: {cycle_duration:.2f}s")
                
                if osmosis_events > 0:
                     self.log(f"   ↳ [MIGRATION] Heartbeat: {osmosis_events} solutions exchanged.")
                
                if rotation_info:
                     rot_str = ", ".join(rotation_info)
                     self.log(f"   ↳ [SEISMIC EVENT] Aftershock Chain: {rot_str}")

                # Trajectory Data
                trajectory.append({
                    "cycle": cycle,
                    "makespan": current_best,
                    "avg": current_avg,
                    "snapshot": clean_snapshot,
                    "timestamp": round(time.time() - start_time, 2),
                    "rotation": rotation_info, 
                    "osmosis_events": osmosis_events
                })

        except KeyboardInterrupt:
            self.log("\n[STOP] Execution Interrupted by User (Ctrl+C).")
        
        except Exception as e:
            self.log(f"\n[CRITICAL ERROR] Runtime Crash: {e}")
            import traceback
            traceback.print_exc()

        total_time = time.time() - start_time
        
        # 4. REPORT & SAVE
        gap_final = 0.0
        if instance.target_makespan > 0:
            gap_final = ((best_makespan - instance.target_makespan) / instance.target_makespan) * 100

        self.log("")
        self.log("=" * 30)
        self.log("FINAL RESULTS")
        self.log(f"Target: {instance.target_makespan}")
        self.log(f"Best Result: {best_makespan}")
        self.log(f"Gap = {gap_final:.2f}%")
        self.log(f"Total Time: {total_time:.4f}s")
        self.log("")
        self.log("Best Sequence Found:")
        self.log(str(best_sequence))
        self.log("=" * 30)
        
        result_payload = {
            "metadata": {
                "instance": instance_name,
                "run_id": run_id,
                "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "target_ub": instance.target_makespan,
                "total_time": round(total_time, 4)
            },
            "config": config,
            "census": census_data,
            "final_result": {
                "makespan": best_makespan,
                "gap_pct": round(gap_final, 2),
                "sequence": best_sequence
            },
            "trajectory": trajectory
        }

        self._save_results(output_dir, run_id, result_payload)

    def _save_results(self, folder, name, data):
        if not folder: 
            folder = RESULTS_BASE
        out_path = Path(folder)
        try:
            out_path.mkdir(parents=True, exist_ok=True)
            filename = name if name.endswith(".json") else f"{name}.json"
            full_path = out_path / filename
            with open(full_path, 'w') as f:
                json.dump(data, f, indent=4)
            self.log(f"\nRESULTS SAVED: {full_path}")
        except Exception as e:
            self.log(f"[CRITICAL ERROR] Could not save JSON: {e}")
            raise e