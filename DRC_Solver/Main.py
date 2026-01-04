import tkinter as tk
import os
import time
import UI_Config as ui_config
from UI.Gui_Launcher import RubikGUI
from Core.Controller import CubeController
from Utils.Loader import load_taillard_file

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
    # Point this to your ins_50_10_09.txt file
    file_path = "/home/arcura/Desktop/School Stuff/year 4/bitirme projesi/project_alpha/FSSP/Benchmarks/Taillard/50_10/ins_50_10_09.txt"
    
    # 3. Load Data using improved loader
    try:
        raw_data, n, m, target = load_taillard_file(file_path)
    except Exception as e:
        print(f"[ERROR] {e}")
        return

    # 4. Initialize Solver
    instance = JSSPInstance(raw_data)
    controller = CubeController(instance)
    
    print("-" * 65)
    print(f"DEEP RUBIK SOLVER | Running: {os.path.basename(file_path)}")
    print(f"Size: {n}x{m} | Target (Taillard UB): {target}")
    print(f"Cores: 8 | Seeding: {ui_config.SEEDING_STRATEGY}")
    print("-" * 65)

    # 5. Continuous Search Loop
    try:
        for cycle in range(1, 1001):
            start_time = time.time()
            
            # Execute one macro-cycle (3 ticks + rotation check)
            rotation_triggered = controller.run_macro_cycle()
            
            # Find the best result across all 26 cubies
            best_val = float('inf')
            lead_pos = None
            for pos, cubie in controller.grid.items():
                fit = cubie.stack.get_best_fitness()
                if fit < best_val:
                    best_val = fit
                    lead_pos = pos
            
            elapsed = time.time() - start_time
            gap = ((best_val - target) / target) * 100
            
            # Real-time Status
            status = f"Cycle {cycle:03} | Best: {best_val} | Gap: {gap:+.2f}% | Time: {elapsed:.2f}s | Lead: {lead_pos}"
            
            if best_val <= target:
                print(f"{status} [BELOW TARGET!]")
            else:
                print(status)

            if rotation_triggered:
                print(f"      >>> [!] Face Rotation Triggered (Diverging Search)")

    except KeyboardInterrupt:
        print("\n[!] Search Interrupted by User.")
    finally:
        controller.shutdown()
        print("[SYSTEM] Clean shutdown complete.")

if __name__ == "__main__":
    main()