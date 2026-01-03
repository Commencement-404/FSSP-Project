import tkinter as tk
from tkinter import ttk
import UI_Config as ui_config

class RubikGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Deep Rubik: Face Priority & Algorithm Config")
        self.root.geometry("600x500")
        self.algos = ["GA", "SA", "TABU_SEARCH", "VNS", "HILL_CLIMBING"]
        self.face_data = {}
        self._build_ui()

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill="both", expand=True)

        ttk.Label(main_frame, text="Set Algorithm and Priority for each Face(1 highest / 6 lowest)", font=('Arial', 12, 'bold')).grid(row=0, column=0, columnspan=3, pady=10)
        
        faces = ['FRONT', 'BACK', 'UP', 'DOWN', 'LEFT', 'RIGHT']
        for i, face in enumerate(faces):
            ttk.Label(main_frame, text=f"{face}:").grid(row=i+1, column=0, sticky="w", pady=5)
            
            # Algorithm Selector
            algo_var = tk.StringVar(value=self.algos[i % len(self.algos)])
            ttk.OptionMenu(main_frame, algo_var, algo_var.get(), *self.algos).grid(row=i+1, column=1, padx=10)
            
            # Priority Selector (1 is highest priority/Tick 0)
            pri_var = tk.IntVar(value=i+1)
            pri_spin = ttk.Spinbox(main_frame, from_=1, to=6, textvariable=pri_var, width=5)
            pri_spin.grid(row=i+1, column=2)
            
            self.face_data[face] = (algo_var, pri_var)

        ttk.Button(self.root, text="GENERATE PIPELINES & START", command=self.save).pack(pady=20)

    def save(self):
        # 1. Save Raw Face Settings
        temp_settings = {}
        for face, (algo, pri) in self.face_data.items():
            temp_settings[face] = {"algo": algo.get(), "pri": pri.get()}
        ui_config.FACE_SETTINGS = temp_settings
        
        # 2. Automatically generate the 26-piece pipelines based on these rules
        self.root.destroy()