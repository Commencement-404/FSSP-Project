import os
import time
import json
import datetime
import sys
from pathlib import Path
from typing import Dict, Callable, Optional

# Import the Brain
import drc_core as core

# --- 1. DEFAULT PATHS ---
CURRENT_SCRIPT_DIR = Path(__file__).parent.resolve()
RESULTS_BASE = CURRENT_SCRIPT_DIR / "Results"

# --- 2. ENGINE CLASS ---

class DRCEngine:
    """
    Orchestrates the execution of the Deep Rubik's Cube Solver.
    """
    def __init__(self, log_callback: Optional[Callable[[str], None]] = None):
        # If no callback provided, default to standard print
        self.log_callback = log_callback if log_callback else print
        self.stop_flag = False

    def log(self, msg: str):
        """Central logging: sends to callback AND stdout."""
        print(msg)
        if self.log_callback != print:
            self.log_callback(msg)

    def run_single_instance(self, 
                            file_path: str, 
                            config: Dict, 
                            output_dir: Optional[str] = None,
                            custom_run_name: Optional[str] = None):
        """
        Runs the solver on a single benchmark file.
        """
        self.stop_flag = False
        file_path = Path(file_path)
        instance_name = file_path.stem
        
        # Determine Run Name immediately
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
        
        # --- PRINT HEADER ---
        self.log("-" * 65)
        self.log(f"DEEP RUBIK SOLVER | Running: {file_path.name}")
        self.log(f"Size: {instance.num_jobs}x{instance.num_machines} | Target (Taillard UB): {instance.target_makespan}")
        self.log(f"Cores: 8 | Seeding: {seed_method}")
        self.log(f"Budget: {budget_per_cycle} | Cycles: {max_cycles}")
        self.log("")
        self.log("-" * 20 + " FACE CONFIGURATION " + "-" * 25)
        
        face_order = ["FRONT", "BACK", "UP", "DOWN", "LEFT", "RIGHT"]
        for i, face in enumerate(face_order):
            cfg = face_config.get(face, {})
            algo = cfg.get("solver", "N/A").replace("Solver", "") 
            self.log(f"[{face:<5}] Algo: {algo:<12} | Priority: {i+1}")
        self.log("-" * 65)
        self.log("") 

        try:
            solver = core.RubiksCubeSolver(
                instance=instance,
                face_config=face_config,
                seed_method=seed_method,
                active_cap=20,  
                threads=8       
            )
        except Exception as e:
            self.log(f"[CRITICAL ERROR] Solver Init Failed: {e}")
            raise e

        # 3. OPTIMIZATION LOOP
        start_time = time.time()
        best_makespan = float('inf')
        best_sequence = []
        trajectory = [] 
        
        for cycle in range(1, max_cycles + 1):
            cycle_start = time.time()
            if self.stop_flag:
                self.log("[STOP] User aborted execution.")
                break

            # --- RUN CYCLE ---
            results = solver.run_cycle(budget_per_cubie=budget_per_cycle)
            cycle_duration = time.time() - cycle_start

            current_best = results["global_best"]
            current_avg = results.get("global_avg", current_best)
            current_seq = results["global_seq"]
            rotation_occured = results["rotation"]
            snapshot = results["grid_snapshot"]
            
            clean_snapshot = {str(k): v for k, v in snapshot.items()}

            gap = 0.0
            gap_str = "N/A"
            if instance.target_makespan > 0:
                gap = ((current_best - instance.target_makespan) / instance.target_makespan) * 100
                gap_str = f"+{gap:.2f}%"

            if current_best < best_makespan:
                best_makespan = current_best
                best_sequence = list(current_seq)
                
                origin_cubie = "Unknown"
                for pos, info in clean_snapshot.items():
                    if info['fitness'] == best_makespan:
                        origin_cubie = pos
                        break
                
                self.log("")
                self.log("★" * 58)
                self.log(f" NEW GLOBAL BEST FOUND AT CYCLE {cycle}")
                self.log(f" Makespan: {best_makespan}")
                self.log(f" Origin Cubie: {origin_cubie}")
                self.log("★" * 58)
                self.log("")

            self.log(f"Cycle {cycle:03d} | Best: {int(current_best)} | Avg: {current_avg:.1f} | Gap: {gap_str} | Time: {cycle_duration:.2f}s")

            if rotation_occured:
                 self.log("     >>> [!] Face Rotation Triggered")

            trajectory.append({
                "cycle": cycle,
                "makespan": current_best,
                "avg": current_avg,
                "snapshot": clean_snapshot,
                "timestamp": round(time.time() - start_time, 2),
                "rotation": rotation_occured
            })

        total_time = time.time() - start_time
        
        # 4. REPORT & SAVE (Updated Format)
        gap_final = 0.0
        if instance.target_makespan > 0:
            gap_final = ((best_makespan - instance.target_makespan) / instance.target_makespan) * 100

        self.log("")
        self.log("=" * 30)
        self.log("FINAL RESULTS")
        self.log(f"Target: {instance.target_makespan}")
        self.log(f"Best Result: {best_makespan}")
        self.log(f"Gap = {gap_final:.2f}%")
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

if __name__ == "__main__":
    print("This is the Engine module.")