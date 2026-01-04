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
        """Standard PFSSP makespan calculation."""
        m_completion = [0] * self.num_machines
        for job_id in sequence:
            p_times = self.jobs[job_id]
            m_completion[0] += p_times[0]
            for k in range(1, self.num_machines):
                m_completion[k] = max(m_completion[k], m_completion[k-1]) + p_times[k]
        return m_completion[-1]

def main():
    # 1. Start Algorithm Selection UI
    root = tk.Tk()
    app = RubikGUI(root)
    root.mainloop()

    if not ui_config.FACE_SETTINGS:
        print("[!] No face settings configured. Exiting.")
        return

    # 2. Configure Taillard File Path
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    filename= "ins_20_10_09.txt"
    name = os.path.splitext(filename)[0]     # "ins_20_5_09"
    parts = name.split("_")                  # ["ins", "20", "5", "09"]
    middle_dir = f"{parts[1]}_{parts[2]}"    # "20_5"

    file_path = os.path.join(
        BASE_DIR, "Benchmarks", "Taillard", middle_dir, filename
    )

    # 3. Load Data using improved loader
    try:
        raw_data, n, m, target = load_taillard_file(file_path)
    except Exception as e:
        print(f"[ERROR] {e}")
        return

    # 4. Initialize Solver
    instance = JSSPInstance(raw_data)
    controller = CubeController(instance)
    
    # --- VISUALIZATION SETUP ---
    visualizer = LiveVisualizer(title=f"Deep Rubik Dashboard | {filename}", target_value=target)

    print("-" * 65)
    print(f"DEEP RUBIK SOLVER | Running: {os.path.basename(file_path)}")
    print(f"Size: {n}x{m} | Target (Taillard UB): {target}")
    print(f"Cores: 8 | Seeding: {ui_config.SEEDING_STRATEGY}")
    print(f"Budget: {ui_config.TOTAL_EVAL_BUDGET} | Cycles: {ui_config.MAX_CYCLES}")
    
    # --- NEW: PRINT FACE CONFIGURATION ---
    print("\n" + "-" * 20 + " FACE CONFIGURATION " + "-" * 25)
    # Sort settings by priority so you see the execution order (1 -> 6)
    sorted_faces = sorted(ui_config.FACE_SETTINGS.items(), key=lambda x: x[1]['priority'])
    for face, settings in sorted_faces:
        print(f"[{face:<5}] Algo: {settings['algo']:<12} | Priority: {settings['priority']}")
    print("-" * 65)

    # 5. Continuous Search Loop
    # ---------------------------------------------------------
    global_best_makespan = float('inf')
    global_best_sequence = []

    try:
        print("\nStarting Continuous Meta-Heuristic Search...\n")
        
        limit = ui_config.MAX_CYCLES

        for cycle in range(1, limit + 1):
            start_time = time.time()
            
            # 1. Execute one macro-cycle (3 ticks + rotation check)
            rotation_triggered = controller.run_macro_cycle()
            
            # 2. Collect Stats from all Cubies
            cycle_best_val = float('inf')
            cycle_lead_pos = None
            
            all_fitness_values = [] 
            grid_snapshot = {}
            
            for pos, cubie in controller.grid.items():
                best_ind = cubie.stack.get_best()
                
                if best_ind:
                    fit = best_ind.fitness
                    all_fitness_values.append(fit)
                    grid_snapshot[pos] = fit 
                    
                    if fit < cycle_best_val:
                        cycle_best_val = fit
                        cycle_lead_pos = pos

                    if fit < global_best_makespan:
                        global_best_makespan = fit
                        global_best_sequence = best_ind.sequence  
                        
                        print("\n" + "★"*50)
                        print(f" NEW GLOBAL BEST FOUND AT CYCLE {cycle}")
                        print(f" Makespan: {global_best_makespan}")
                        print(f" Origin Cubie: {pos}")
                        print("★"*50 + "\n")
            
            cycle_avg = sum(all_fitness_values) / len(all_fitness_values) if all_fitness_values else 0
            is_target_reached = (global_best_makespan <= target)

            # 4. UPDATE VISUALIZER
            visualizer.update(
                cycle, 
                global_best_makespan, 
                cycle_avg, 
                grid_snapshot, 
                rotation_event=rotation_triggered,
                target_reached=is_target_reached
            )

            # 5. Reporting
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
                print(f"      >>> [!] Face Rotation Triggered (Diverging Search)")

    except KeyboardInterrupt:
        print("\nSearch Interrupted by User.")

    # ---------------------------------------------------------
    # Final Summary
    # ---------------------------------------------------------
    print("\n" + "="*30)
    print("FINAL RESULTS")
    print(f"Target: {target}")
    print(f"Best Result: {global_best_makespan}")
    if global_best_makespan != float('inf'):
        gap = ((global_best_makespan - target) / target) * 100
        print(f"Gap = {gap:.2f}%")
        print("\nBest Sequence Found:")
        print(global_best_sequence)
    print("="*30)
    
    print("Close the graph window to exit.")
    visualizer.keep_open()

if __name__ == "__main__":
    main()