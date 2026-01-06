import tkinter as tk
from tkinter import ttk
import random
import os
import UI_Config as ui_config

class RubikGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Deep Rubik: Configuration")
        
        # 1. WINDOW SIZING & RESIZING LOGIC
        # Set a comfortable default size
        self.root.geometry("700x900") 
        # Prevent the window from being squashed too small
        self.root.minsize(650, 800)
        
        # 2. ALGORITHMS & DATA
        self.algos = ["GA", "SA", "TABU_SEARCH", "ACO", "GRASP", "VNS", "PSO", "IG"]
        self.face_data = {}
        
        # UI Variables
        self.seed_var = tk.StringVar(value="NEH") 
        self.max_cycles_var = tk.IntVar(value=ui_config.MAX_CYCLES)
        self.budget_var = tk.IntVar(value=ui_config.TOTAL_EVAL_BUDGET)
        
        # New Selection Variables
        self.size_var = tk.StringVar()
        self.file_var = tk.StringVar()
        
        # Data Structure: {"20 Jobs x 5 Machines": ["ins_...01.txt", ...]}
        self.benchmark_data = self._scan_benchmarks()
        
        self._build_ui()

    def _scan_benchmarks(self):
        """
        Scans Benchmarks folder and groups files by problem size (NxM).
        """
        data = {}
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        bench_dir = os.path.join(base_dir, "Benchmarks", "Taillard")
        
        if os.path.exists(bench_dir):
            for root, dirs, fnames in os.walk(bench_dir):
                for fname in fnames:
                    if fname.endswith(".txt") and fname.startswith("ins_"):
                        try:
                            # Format: ins_20_5_01.txt
                            parts = fname.replace("ins_", "").replace(".txt", "").split("_")
                            size_key = f"{parts[0]} Jobs x {parts[1]} Machines"
                            
                            if size_key not in data:
                                data[size_key] = []
                            data[size_key].append(fname)
                        except:
                            continue
                            
        # Sort by Job Count (Number of jobs is the first integer in string)
        sorted_data = {k: sorted(v) for k, v in sorted(data.items(), key=lambda item: int(item[0].split()[0]))}
        return sorted_data

    def _update_file_list(self, event=None):
        """Callback when a Size is selected."""
        selected_size = self.size_var.get()
        if selected_size in self.benchmark_data:
            files = self.benchmark_data[selected_size]
            self.file_combo['values'] = files
            if files:
                self.file_combo.current(0) # Select first file by default

    def _build_ui(self):
        # ... (Layout setup remains the same) ...
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        main_frame = ttk.Frame(self.root, padding=25)
        main_frame.pack(fill="both", expand=True)
        main_frame.columnconfigure(1, weight=1)

        # --- SECTION 1: Problem Selection (Same as before) ---
        prob_frame = ttk.LabelFrame(main_frame, text="Select Problem Instance", padding=15)
        prob_frame.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 15))
        prob_frame.columnconfigure(1, weight=1)
        
        ttk.Label(prob_frame, text="1. Problem Size:", font=('Arial', 10)).grid(row=0, column=0, sticky="w", pady=5)
        size_list = list(self.benchmark_data.keys())
        self.size_combo = ttk.Combobox(prob_frame, textvariable=self.size_var, values=size_list, state="readonly")
        self.size_combo.grid(row=0, column=1, padx=10, sticky="ew")
        self.size_combo.bind("<<ComboboxSelected>>", self._update_file_list)

        ttk.Label(prob_frame, text="2. Instance File:", font=('Arial', 10)).grid(row=1, column=0, sticky="w", pady=5)
        self.file_combo = ttk.Combobox(prob_frame, textvariable=self.file_var, state="readonly")
        self.file_combo.grid(row=1, column=1, padx=10, sticky="ew")
        
        if size_list:
            self.size_combo.current(0)
            self._update_file_list()

        # --- SECTION 2: Global Settings (Same as before) ---
        sim_frame = ttk.LabelFrame(main_frame, text="Global Simulation Settings", padding=15)
        sim_frame.grid(row=2, column=0, columnspan=3, sticky="ew", pady=10)
        sim_frame.columnconfigure(1, weight=1)
        sim_frame.columnconfigure(3, weight=1)

        ttk.Label(sim_frame, text="Max Cycles:").grid(row=0, column=0, padx=5, sticky="e")
        ttk.Spinbox(sim_frame, from_=10, to=10000, textvariable=self.max_cycles_var, width=10).grid(row=0, column=1, padx=5, sticky="w")
        
        ttk.Label(sim_frame, text="Eval Budget (per tick):").grid(row=0, column=2, padx=5, sticky="e")
        ttk.Spinbox(sim_frame, from_=50, to=5000, textvariable=self.budget_var, width=10).grid(row=0, column=3, padx=5, sticky="w")

        # --- SECTION 3: Seeding (Same as before) ---
        seed_frame = ttk.LabelFrame(main_frame, text="Genesis Seeding Strategy", padding=15)
        seed_frame.grid(row=3, column=0, columnspan=3, sticky="ew", pady=10)
        
        ttk.Radiobutton(seed_frame, text="Pure Random", variable=self.seed_var, value="RANDOM").pack(side="left", padx=30)
        ttk.Radiobutton(seed_frame, text="NEH Seeded (Recommended)", variable=self.seed_var, value="NEH").pack(side="left", padx=30)

        # --- SECTION 4: Face Config (UPDATED LOGIC HERE) ---
        header_frame = ttk.Frame(main_frame)
        header_frame.grid(row=4, column=0, columnspan=3, pady=(25, 10), sticky="ew")
        ttk.Label(header_frame, text="Face Priority & Algorithms", font=('Arial', 11, 'bold')).pack(side="left")
        
        btn_container = ttk.Frame(header_frame)
        btn_container.pack(side="right")
        ttk.Button(btn_container, text="🎲 Shuffle Algos", command=self.shuffle_algorithms).pack(side="left", padx=5)
        ttk.Button(btn_container, text="🎲 Shuffle Priorities", command=self.shuffle_priorities).pack(side="left", padx=5)

        faces = ['FRONT', 'BACK', 'UP', 'DOWN', 'LEFT', 'RIGHT']
        for i, face in enumerate(faces):
            row = i + 5
            ttk.Label(main_frame, text=f"{face}:", font=('Arial', 9, 'bold')).grid(row=row, column=0, sticky="w", pady=8)
            
            # --- NEW: Check UI_Config for defaults ---
            default_algo = self.algos[i % len(self.algos)]
            default_pri = i + 1
            
            # If the config file has settings, load them!
            if face in ui_config.FACE_SETTINGS:
                saved_algo = ui_config.FACE_SETTINGS[face].get('algo', default_algo)
                saved_pri = ui_config.FACE_SETTINGS[face].get('priority', default_pri)
                
                # Verify the algo exists in our list (e.g. if you renamed IG to ITERATED_GREEDY)
                if saved_algo in self.algos:
                    default_algo = saved_algo
                default_pri = saved_pri

            algo_var = tk.StringVar(value=default_algo)
            om = ttk.OptionMenu(main_frame, algo_var, algo_var.get(), *self.algos)
            om.grid(row=row, column=1, padx=10, sticky="ew")
            
            pri_var = tk.IntVar(value=default_pri)
            ttk.Spinbox(main_frame, from_=1, to=6, textvariable=pri_var, width=5).grid(row=row, column=2, sticky="e")
            
            self.face_data[face] = (algo_var, pri_var)

        start_btn = ttk.Button(self.root, text="🚀 LAUNCH SOLVER", command=self.save)
        start_btn.pack(side="bottom", fill="x", padx=40, pady=30)

    def shuffle_priorities(self):
        priorities = [1, 2, 3, 4, 5, 6]
        random.shuffle(priorities)
        for i, (face, (algo, pri_var)) in enumerate(self.face_data.items()):
            pri_var.set(priorities[i])

    def shuffle_algorithms(self):
        shuffled_algos = list(self.algos)
        random.shuffle(shuffled_algos)
        for i, (face, (algo_var, pri)) in enumerate(self.face_data.items()):
            algo_var.set(shuffled_algos[i % len(shuffled_algos)])

    def save(self):
        ui_config.MAX_CYCLES = self.max_cycles_var.get()
        ui_config.TOTAL_EVAL_BUDGET = self.budget_var.get()
        ui_config.SEEDING_STRATEGY = self.seed_var.get()
        ui_config.SELECTED_FILENAME = self.file_var.get()

        temp_settings = {}
        for face, (algo, pri) in self.face_data.items():
            temp_settings[face] = {"algo": algo.get(), "priority": pri.get()}
        ui_config.FACE_SETTINGS = temp_settings
        
        self.root.destroy()