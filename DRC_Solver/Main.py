import tkinter as tk
import os
import time
import UI_Config as ui_config
from UI.Gui_Launcher import RubikGUI
from Core.Controller import CubeController
from Core.Visualizer import LiveVisualizer 
from Utils.Loader import load_taillard_file
from pathlib import Path

# Import centralized calculation
from Heuristics.Stickers import calculate_mksp

# Suppress GTK Warnings
os.environ['G_MESSAGES_DEBUG'] = 'none'

class JSSPInstance:
    def __init__(self, jobs_dict):
        self.jobs = jobs_dict
        self.num_jobs = len(jobs_dict)
        self.num_machines = len(next(iter(jobs_dict.values())))

    def calculate_makespan(self, sequence):
        return calculate_mksp(sequence, self)

def main():
    root = tk.Tk()
    app = RubikGUI(root)
    root.mainloop()

    if not ui_config.FACE_SETTINGS:
        print("[!] No face settings configured. Exiting.")
        return

    # ----------------------------------------------------
    # DYNAMIC FILE LOADING
    # ----------------------------------------------------
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 1. Get Filename from UI Config
    filename = ui_config.SELECTED_FILENAME
    
    # 2. Derive Directory from Filename (e.g. "ins_50_10_01" -> "50_10")
    # This logic assumes Taillard naming convention: ins_{jobs}_{machines}_{seed}.txt
    try:
        name = os.path.splitext(filename)[0]     # "ins_50_10_01"
        parts = name.split("_")                  # ["ins", "50", "10", "01"]
        middle_dir = f"{parts[1]}_{parts[2]}"    # "50_10"
    except IndexError:
        print(f"[ERROR] Filename '{filename}' does not match Taillard format (ins_X_Y_Z.txt).")
        return

    file_path = os.path.join(
        BASE_DIR, "Benchmarks", "Taillard", middle_dir, filename
    )
    
    if not os.path.exists(file_path):
        print(f"[ERROR] File not found at: {file_path}")
        # Fallback to search recursively if structure doesn't match
        print("Attempting recursive search...")
        found = False
        for r, d, f in os.walk(os.path.join(BASE_DIR, "Benchmarks")):
            if filename in f:
                file_path = os.path.join(r, filename)
                found = True
                break
        if not found:
            return

    # 3. Load Data
    try:
        raw_data, n, m, target = load_taillard_file(file_path)
    except Exception as e:
        print(f"[ERROR] {e}")
        return

    # 4. Initialize Solver
    instance = JSSPInstance(raw_data)
    controller = CubeController(instance)
    
    visualizer = LiveVisualizer(title=f"Deep Rubik | {filename}", target_value=target)

    print("-" * 65)
    print(f"DEEP RUBIK SOLVER | Running: {filename}")
    print(f"Size: {n}x{m} | Target (Taillard UB): {target}")
    print(f"Cores: 8 | Seeding: {ui_config.SEEDING_STRATEGY}")
    print(f"Budget: {ui_config.TOTAL_EVAL_BUDGET} | Cycles: {ui_config.MAX_CYCLES}")
    
    print("\n" + "-" * 20 + " FACE CONFIGURATION " + "-" * 25)
    sorted_faces = sorted(ui_config.FACE_SETTINGS.items(), key=lambda x: x[1]['priority'])
    for face, settings in sorted_faces:
        print(f"[{face:<5}] Algo: {settings['algo']:<12} | Priority: {settings['priority']}")
    print("-" * 65)

    # 5. Continuous Search Loop
    global_best_makespan = float('inf')
    global_best_sequence = []

    try:
        print("\nStarting Continuous Meta-Heuristic Search...\n")
        limit = ui_config.MAX_CYCLES

        for cycle in range(1, limit + 1):
            start_time = time.time()
            rotation_triggered = controller.run_macro_cycle()
            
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

            visualizer.update(
                cycle, global_best_makespan, cycle_avg, grid_snapshot, 
                rotation_event=rotation_triggered, target_reached=is_target_reached
            )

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