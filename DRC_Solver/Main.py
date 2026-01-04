import tkinter as tk
import os
import time
import UI_Config as ui_config
from UI.Gui_Launcher import RubikGUI
from Core.Controller import CubeController
from Core.Visualizer import LiveVisualizer 
from Utils.Loader import load_taillard_file
from pathlib import Path

class JSSPInstance:
    def __init__(self, jobs_dict):
        self.jobs = jobs_dict
        self.num_jobs = len(jobs_dict)
        self.num_machines = len(next(iter(jobs_dict.values())))

    def calculate_makespan(self, sequence):
        m_completion = [0] * self.num_machines
        for job_id in sequence:
            p_times = self.jobs[job_id]
            m_completion[0] += p_times[0]
            for k in range(1, self.num_machines):
                m_completion[k] = max(m_completion[k], m_completion[k-1]) + p_times[k]
        return m_completion[-1]

def main():
    root = tk.Tk()
    app = RubikGUI(root)
    root.mainloop()

    if not ui_config.FACE_SETTINGS:
        print("[!] No face settings configured. Exiting.")
        return

    # 2. Configure Taillard File Path
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    filename= "ins_20_10_09.txt"
    name = os.path.splitext(filename)[0]
    parts = name.split("_")
    middle_dir = f"{parts[1]}_{parts[2]}"

    file_path = os.path.join(
        BASE_DIR, "Benchmarks", "Taillard", middle_dir, filename
    )

    # 3. Load Data
    try:
        raw_data, n, m, target = load_taillard_file(file_path)
    except Exception as e:
        print(f"[ERROR] {e}")
        return

    # 4. Initialize Solver
    instance = JSSPInstance(raw_data)
    controller = CubeController(instance)
    
    # Initialize Visualizer
    visualizer = LiveVisualizer(title=f"Deep Rubik Dashboard | {filename}")

    print("-" * 65)
    print(f"DEEP RUBIK SOLVER | Running: {os.path.basename(file_path)}")
    print(f"Size: {n}x{m} | Target (Taillard UB): {target}")
    print(f"Cores: 8 | Seeding: {ui_config.SEEDING_STRATEGY}")
    print(f"Budget: {ui_config.TOTAL_EVAL_BUDGET} | Cycles: {ui_config.MAX_CYCLES}")
    print("-" * 65)

    # 5. Continuous Search Loop
    global_best_makespan = float('inf')
    global_best_sequence = []

    try:
        print("\nStarting Continuous Meta-Heuristic Search...\n")
        limit = ui_config.MAX_CYCLES

        for cycle in range(1, limit + 1):
            start_time = time.time()
            
            # 1. Execute one macro-cycle
            rotation_triggered = controller.run_macro_cycle()
            
            # 2. Collect Stats from all Cubies
            cycle_best_val = float('inf')
            cycle_lead_pos = None
            
            all_fitness_values = [] 
            
            # --- NEW: Grid Data Dictionary for Heatmap ---
            grid_snapshot = {}
            
            for pos, cubie in controller.grid.items():
                best_ind = cubie.stack.get_best()
                
                if best_ind:
                    fit = best_ind.fitness
                    all_fitness_values.append(fit)
                    grid_snapshot[pos] = fit  # Store for Heatmap
                    
                    # Update Cycle Best
                    if fit < cycle_best_val:
                        cycle_best_val = fit
                        cycle_lead_pos = pos

                    # Update Global Best
                    if fit < global_best_makespan:
                        global_best_makespan = fit
                        global_best_sequence = best_ind.sequence
                        
                        print("\n" + "★"*50)
                        print(f" NEW GLOBAL BEST FOUND AT CYCLE {cycle}")
                        print(f" Makespan: {global_best_makespan}")
                        print(f" Origin: {pos}")
                        print("★"*50 + "\n")

            cycle_avg = sum(all_fitness_values) / len(all_fitness_values) if all_fitness_values else 0

            # 3. Update Visualizer (Graph + Heatmaps)
            visualizer.update(cycle, global_best_makespan, cycle_avg, grid_snapshot)

            # 4. Reporting
            elapsed = time.time() - start_time
            current_gap = ((cycle_best_val - target) / target) * 100
            
            status = (f"Cycle {cycle:03} | Best: {cycle_best_val} | "
                    f"Avg: {cycle_avg:.1f} | Gap: {current_gap:+.2f}% | "
                    f"Time: {elapsed:.2f}s")
            
            if cycle_best_val <= target:
                print(f"{status} [BELOW TARGET!]")
            else:
                print(status)

            if rotation_triggered:
                print(f"      >>> [!] Face Rotation Triggered")

    except KeyboardInterrupt:
        print("\nSearch Interrupted by User.")

    print("\n" + "="*30)
    print("FINAL RESULTS")
    print(f"Target: {target}")
    print(f"Best Result: {global_best_makespan}")
    
    print("Close the graph window to exit.")
    visualizer.keep_open()

if __name__ == "__main__":
    main()