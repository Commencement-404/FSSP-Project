import tkinter as tk
import sys
import os
import random
import UI_Config as ui_config
from UI.Gui_Launcher import RubikGUI
from Core.Controller import CubeController

class JSSPInstance:
    """Wrapper to bridge raw data with heuristic logic."""
    def __init__(self, jobs_dict):
        self.jobs = jobs_dict  # Format: {"J1": [10, 20], "J2": [5, 15]}
        self.num_jobs = len(jobs_dict)
        self.num_machines = len(next(iter(jobs_dict.values())))

    def calculate_makespan(self, sequence):
        """Simulation engine using dictionary lookups."""
        m_times = [0] * self.num_machines
        for job_id in sequence:
            p_times = self.jobs[job_id]
            m_times[0] += p_times[0]
            for k in range(1, self.num_machines):
                m_times[k] = max(m_times[k], m_times[k-1]) + p_times[k]
        return m_times[-1]

def main():
    root = tk.Tk()
    app = RubikGUI(root)
    root.mainloop()

    if not ui_config.FACE_SETTINGS:
        return

    # DATA PREPARATION: Must be a Dictionary
    num_jobs, num_machines = 20, 5
    raw_data = {
        f"J{i+1}": [random.randint(5, 50) for _ in range(num_machines)]
        for i in range(num_jobs)
    }
    
    instance = JSSPInstance(raw_data)
    controller = CubeController(instance)
    
    print(f"\n[SYSTEM] Genesis: {ui_config.SEEDING_STRATEGY} | Pool: 8 Workers")

    try:
        for cycle in range(1, 501):
            rotation = controller.run_macro_cycle()
            if cycle % 10 == 0:
                best = min(c.stack.get_best_fitness() for c in controller.grid.values())
                print(f"Cycle {cycle:03} | Best Makespan: {best}")
            if rotation:
                print(f"Cycle {cycle:03} | [!] Rotation")
    except KeyboardInterrupt:
        pass
    finally:
        controller.shutdown()

if __name__ == "__main__":
    main()