import tkinter as tk
from tkinter import ttk
import random
import UI_Config as ui_config

class RubikGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Deep Rubik: Configuration")
        self.root.geometry("600x750") 
        self.algos = ["GA", "SA", "TABU_SEARCH", "ACO", "GRASP", "VNS"]
        self.face_data = {}
        
        # UI Variables
        self.seed_var = tk.StringVar(value="NEH") 
        self.max_cycles_var = tk.IntVar(value=ui_config.MAX_CYCLES)
        self.budget_var = tk.IntVar(value=ui_config.TOTAL_EVAL_BUDGET)
        
        self._build_ui()

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill="both", expand=True)

        # --- SECTION 1: Simulation Settings ---
        sim_frame = ttk.LabelFrame(main_frame, text="Global Simulation Settings", padding=10)
        sim_frame.grid(row=0, column=0, columnspan=3, sticky="ew", pady=10)

        ttk.Label(sim_frame, text="Max Cycles:").grid(row=0, column=0, padx=5, sticky="e")
        ttk.Spinbox(sim_frame, from_=10, to=10000, textvariable=self.max_cycles_var, width=8).grid(row=0, column=1, padx=5, sticky="w")
        
        ttk.Label(sim_frame, text="Eval Budget (per tick):").grid(row=0, column=2, padx=5, sticky="e")
        ttk.Spinbox(sim_frame, from_=50, to=5000, textvariable=self.budget_var, width=8).grid(row=0, column=3, padx=5, sticky="w")

        # --- SECTION 2: Seeding Strategy ---
        seed_frame = ttk.LabelFrame(main_frame, text="Genesis Seeding Strategy", padding=10)
        seed_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=10)
        
        ttk.Radiobutton(seed_frame, text="Pure Random", variable=self.seed_var, 
                        value="RANDOM").pack(side="left", padx=20)
        ttk.Radiobutton(seed_frame, text="NEH Seeded", variable=self.seed_var, 
                        value="NEH").pack(side="left", padx=20)

        # --- SECTION 3: Face Config ---
        # Header Row for Buttons
        header_frame = ttk.Frame(main_frame)
        header_frame.grid(row=2, column=0, columnspan=3, pady=(20, 10), sticky="ew")
        
        ttk.Label(header_frame, text="Face Priority & Algorithms", 
                  font=('Arial', 10, 'bold')).pack(side="left")
        
        # Button Container (Right aligned)
        btn_container = ttk.Frame(header_frame)
        btn_container.pack(side="right")

        # NEW BUTTON: Shuffle Algorithms
        ttk.Button(btn_container, text="🎲 Algos", 
                   command=self.shuffle_algorithms).pack(side="left", padx=5)

        # EXISTING BUTTON: Shuffle Priorities
        ttk.Button(btn_container, text="🎲 Priorities", 
                   command=self.shuffle_priorities).pack(side="left", padx=5)

        # Face Rows
        faces = ['FRONT', 'BACK', 'UP', 'DOWN', 'LEFT', 'RIGHT']
        for i, face in enumerate(faces):
            row = i + 3
            ttk.Label(main_frame, text=f"{face}:").grid(row=row, column=0, sticky="w", pady=5)
            
            algo_var = tk.StringVar(value=self.algos[i % len(self.algos)])
            ttk.OptionMenu(main_frame, algo_var, algo_var.get(), *self.algos).grid(row=row, column=1, padx=10)
            
            # Priority Spinbox
            pri_var = tk.IntVar(value=i+1)
            pri_spin = ttk.Spinbox(main_frame, from_=1, to=6, textvariable=pri_var, width=5)
            pri_spin.grid(row=row, column=2)
            
            self.face_data[face] = (algo_var, pri_var)

        # Start Button
        ttk.Button(self.root, text="GENERATE PIPELINES & START", command=self.save).pack(pady=30)

    def shuffle_priorities(self):
        """Randomly assigns unique priorities (1-6) to the faces."""
        priorities = [1, 2, 3, 4, 5, 6]
        random.shuffle(priorities)
        
        for i, (face, (algo, pri_var)) in enumerate(self.face_data.items()):
            pri_var.set(priorities[i])

    def shuffle_algorithms(self):
        """Randomly distributes the unique algorithms across the faces."""
        # Create a copy of the list and shuffle it to ensure one of each type
        shuffled_algos = list(self.algos)
        random.shuffle(shuffled_algos)
        
        for i, (face, (algo_var, pri)) in enumerate(self.face_data.items()):
            algo_var.set(shuffled_algos[i])

    def save(self):
        # 1. Save Global Settings
        ui_config.MAX_CYCLES = self.max_cycles_var.get()
        ui_config.TOTAL_EVAL_BUDGET = self.budget_var.get()
        
        print(f"UI: Max Cycles set to {ui_config.MAX_CYCLES}")
        print(f"UI: Evaluation Budget set to {ui_config.TOTAL_EVAL_BUDGET}")

        # 2. Save Seeding Choice
        ui_config.SEEDING_STRATEGY = self.seed_var.get()

        # 3. Save Raw Face Settings
        temp_settings = {}
        for face, (algo, pri) in self.face_data.items():
            temp_settings[face] = {"algo": algo.get(), "priority": pri.get()}
        ui_config.FACE_SETTINGS = temp_settings
        
        self.root.destroy()