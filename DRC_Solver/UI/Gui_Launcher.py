import tkinter as tk
from tkinter import ttk
import UI_Config as ui_config

class RubikGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Deep Rubik: Face Priority & Algorithm Config")
        self.root.geometry("600x650") # Increased height for seeding UI
        self.algos = ["GA", "SA", "TABU_SEARCH", "ACO", "GRASP", "VNS"]
        self.face_data = {}
        
        # Track seeding strategy choice
        self.seed_var = tk.StringVar(value="RANDOM")
        
        self._build_ui()

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill="both", expand=True)

        # 1. Seeding Strategy Section (New)
        seed_frame = ttk.LabelFrame(main_frame, text="Genesis Seeding Strategy", padding=10)
        seed_frame.grid(row=0, column=0, columnspan=3, sticky="ew", pady=10)
        
        ttk.Radiobutton(seed_frame, text="Pure Random", variable=self.seed_var, 
                        value="RANDOM").pack(side="left", padx=20)
        ttk.Radiobutton(seed_frame, text="NEH Seeded", variable=self.seed_var, 
                        value="NEH").pack(side="left", padx=20)

        # 2. Face Config Section
        ttk.Label(main_frame, text="Set Algorithm and Priority (1 highest / 6 lowest)", 
                  font=('Arial', 10, 'bold')).grid(row=1, column=0, columnspan=3, pady=10)
        
        faces = ['FRONT', 'BACK', 'UP', 'DOWN', 'LEFT', 'RIGHT']
        for i, face in enumerate(faces):
            row = i + 2
            ttk.Label(main_frame, text=f"{face}:").grid(row=row, column=0, sticky="w", pady=5)
            
            algo_var = tk.StringVar(value=self.algos[i % len(self.algos)])
            ttk.OptionMenu(main_frame, algo_var, algo_var.get(), *self.algos).grid(row=row, column=1, padx=10)
            
            pri_var = tk.IntVar(value=i+1)
            pri_spin = ttk.Spinbox(main_frame, from_=1, to=6, textvariable=pri_var, width=5)
            pri_spin.grid(row=row, column=2)
            
            self.face_data[face] = (algo_var, pri_var)

        ttk.Button(self.root, text="GENERATE PIPELINES & START", command=self.save).pack(pady=20)

    def save(self):
        # 1. Save Seeding Choice
        ui_config.SEEDING_STRATEGY = self.seed_var.get()
        print(f"UI: Seeding strategy set to {ui_config.SEEDING_STRATEGY}")

        # 2. Save Raw Face Settings
        temp_settings = {}
        for face, (algo, pri) in self.face_data.items():
            temp_settings[face] = {"algo": algo.get(), "priority": pri.get()}
        ui_config.FACE_SETTINGS = temp_settings
        
        self.root.destroy()