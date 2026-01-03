import tkinter as tk
import UI_Config as ui_config
from UI.Gui_Launcher import RubikGUI
from Core.Controller import CubeController

def main():
    root = tk.Tk()
    RubikGUI(root)
    root.mainloop()

    if not any(ui_config.MANUAL_STRATEGY_MAP.values()):
        print("Error: No configuration saved. Exiting.")
        return

    controller = CubeController(instance_data="JSSP_DATA")
    print("--- Deep Rubik JSSP Solver Initialized ---")
    
    try:
        for cycle in range(500):
            controller.run_macro_cycle()
            
            # Print global best every 10 cycles
            if cycle % 10 == 0:
                best_fit = min(c.stack.get_best_fitness() for c in controller.grid.values())
                print(f"Cycle {cycle:03} | Global Best Makespan: {best_fit:.2f}")
    except KeyboardInterrupt:
        print("\nSolver terminated by user.")

if __name__ == "__main__":
    main()