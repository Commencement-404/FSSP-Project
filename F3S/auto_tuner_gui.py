import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog, simpledialog
import threading
import json
import os
import random
import time
import statistics
import fssp_core as core

# --- PARAMETER SPACES (Moved here for encapsulation) ---
PARAM_SPACES = {
    "SA": {
        "init": {
            "initial_temp": {"type": "float", "min": 1000.0, "max": 10000.0},
            "cooling_rate": {"type": "float", "min": 0.85, "max": 0.995}
        },
        "solve": {
            "max_outer": {"type": "int", "min": 50, "max": 300},
            "max_inner": {"type": "int", "min": 100, "max": 2000}
        }
    },
    "GA": {
        "init": {
            "pop_size": {"type": "int", "min": 50, "max": 300},
            "mutation_rate": {"type": "float", "min": 0.05, "max": 0.5},
            "crossover_rate": {"type": "float", "min": 0.6, "max": 1.0}
        },
        "solve": {
            "generations": {"type": "int", "min": 50, "max": 300}
        }
    },
    "Tabu": {
        "init": {
            "max_iter": {"type": "int", "min": 100, "max": 1000},
            "tabu_range_min": {"type": "int", "min": 5, "max": 15},
            "tabu_range_max": {"type": "int", "min": 16, "max": 50}
        },
        "solve": {}
    },
    "GRASP": {
        "init": {
            "alpha": {"type": "float", "min": 0.0, "max": 1.0}
        },
        "solve": {
            "iterations": {"type": "int", "min": 10, "max": 100}
        }
    },
    "HybridPSO": {
        "init": {
            "num_particles": {"type": "int", "min": 10, "max": 100},
            "w": {"type": "float", "min": 0.4, "max": 0.9},
            "c1": {"type": "float", "min": 1.0, "max": 2.5},
            "c2": {"type": "float", "min": 1.0, "max": 2.5}
        },
        "solve": {
            "iterations": {"type": "int", "min": 20, "max": 100}
        }
    },
    "Scatter": {
        "init": {
            "ref_set_size": {"type": "int", "min": 5, "max": 30},
            "max_iter": {"type": "int", "min": 5, "max": 50}
        },
        "solve": {}
    }
}

class FSSPTunerGUI:
    def __init__(self, parent):
        self.parent = parent
        self.training_files = []
        self.tuning_results = {}
        self.is_tuning = False

        # --- UI Setup ---
        self.setup_layout()

    def setup_layout(self):
        paned = ttk.PanedWindow(self.parent, orient=tk.HORIZONTAL)
        paned.pack(fill='both', expand=True, padx=5, pady=5)

        # LEFT: Configuration
        frame_left = ttk.Frame(paned, width=400)
        paned.add(frame_left, weight=1)

        # 1. Training Files
        grp_files = ttk.LabelFrame(frame_left, text=" 1. Training Instances ", padding=5)
        grp_files.pack(fill='x', padx=5, pady=5)

        btn_box = ttk.Frame(grp_files)
        btn_box.pack(fill='x', pady=2)
        ttk.Button(btn_box, text="📂 Add Files", command=self.add_files).pack(side='left', fill='x', expand=True)
        ttk.Button(btn_box, text="❌ Clear", command=self.clear_files).pack(side='left', fill='x', expand=True)

        self.lst_files = tk.Listbox(grp_files, height=6)
        self.lst_files.pack(fill='x', pady=2)

        # 2. Solvers & Budget
        grp_conf = ttk.LabelFrame(frame_left, text=" 2. Tuning Budget ", padding=5)
        grp_conf.pack(fill='x', padx=5, pady=5)

        ttk.Label(grp_conf, text="Cycles per Solver:").grid(row=0, column=0, sticky='w')
        self.var_cycles = tk.IntVar(value=30)
        ttk.Entry(grp_conf, textvariable=self.var_cycles, width=10).grid(row=0, column=1, sticky='e', pady=2)

        ttk.Label(grp_conf, text="Max Time (s)/Run:").grid(row=1, column=0, sticky='w')
        self.var_time = tk.DoubleVar(value=2.0)
        ttk.Entry(grp_conf, textvariable=self.var_time, width=10).grid(row=1, column=1, sticky='e', pady=2)

        # 3. Solver Selection
        grp_solv = ttk.LabelFrame(frame_left, text=" 3. Solvers to Tune ", padding=5)
        grp_solv.pack(fill='both', expand=True, padx=5, pady=5)

        self.vars_solvers = {}
        for i, s in enumerate(PARAM_SPACES.keys()):
            v = tk.BooleanVar(value=True)
            self.vars_solvers[s] = v
            ttk.Checkbutton(grp_solv, text=s, variable=v).grid(row=i//2, column=i%2, sticky='w', padx=10, pady=2)

        # 4. Action Buttons
        self.btn_run = ttk.Button(frame_left, text="▶ START TUNING", command=self.start_tuning_thread)
        self.btn_run.pack(fill='x', padx=5, pady=10)

        self.btn_save = ttk.Button(frame_left, text="💾 Save to Presets", command=self.save_to_presets, state='disabled')
        self.btn_save.pack(fill='x', padx=5, pady=0)

        # RIGHT: Console / Results
        frame_right = ttk.Frame(paned)
        paned.add(frame_right, weight=2)

        ttk.Label(frame_right, text="Tuning Log & Results:", font=("Arial", 10, "bold")).pack(anchor='w', padx=5, pady=5)
        self.console = scrolledtext.ScrolledText(frame_right, state='disabled', bg="#1e1e1e", fg="#00ff00", font=("Consolas", 9))
        self.console.pack(fill='both', expand=True, padx=5, pady=5)

    def log(self, msg):
        self.console.configure(state='normal')
        self.console.insert(tk.END, str(msg) + "\n")
        self.console.see(tk.END)
        self.console.configure(state='disabled')

    def add_files(self):
        files = filedialog.askopenfilenames(title="Select Training Benchmarks", filetypes=[("Text", "*.txt")])
        if files:
            for f in files:
                if f not in self.training_files:
                    self.training_files.append(f)
                    self.lst_files.insert(tk.END, os.path.basename(f))

    def clear_files(self):
        self.training_files = []
        self.lst_files.delete(0, tk.END)

    def start_tuning_thread(self):
        if not self.training_files:
            messagebox.showwarning("Error", "Please add at least one training instance file.")
            return

        self.is_tuning = True
        self.btn_run.config(state='disabled')
        self.btn_save.config(state='disabled')
        self.console.configure(state='normal'); self.console.delete(1.0, tk.END); self.console.configure(state='disabled')

        # Gather active solvers
        active_solvers = [s for s, v in self.vars_solvers.items() if v.get()]
        cycles = self.var_cycles.get()
        time_limit = self.var_time.get()

        t = threading.Thread(target=self.run_tuning_logic, args=(active_solvers, cycles, time_limit))
        t.daemon = True
        t.start()

    def run_tuning_logic(self, active_solvers, cycles, time_limit):
        self.log(f"--- Tuning Started ---")
        self.log(f"Instances: {len(self.training_files)}")
        self.log(f"Budget: {cycles} cycles, {time_limit}s limit")

        # Load Instances
        loaded_instances = []
        for path in self.training_files:
            try:
                inst = core.FSSPInstance.from_file(path)
                loaded_instances.append({"obj": inst, "ub": inst.upper_bound})
            except Exception as e:
                self.log(f"[Err] Failed to load {os.path.basename(path)}: {e}")

        if not loaded_instances:
            self.log("[Fatal] No valid instances loaded.")
            self.reset_ui()
            return

        self.tuning_results = {
            "NEH": {"active": True, "use_neh_seed": True, "init": {}, "solve": {}}
        }

        solver_classes = {
            "SA": core.SASolver, "GA": core.GASolver, "Tabu": core.TabuSolver,
            "GRASP": core.GRASPSolver, "HybridPSO": core.HybridPSOSolver, "Scatter": core.ScatterSearchSolver
        }

        for name in active_solvers:
            if name not in solver_classes: continue
            cls = solver_classes[name]
            self.log(f"\n>>> Tuning {name}...")

            best_score = float('inf')
            best_config = (None, None) # init, solve

            for i in range(cycles):
                p_init, p_solve = self.sample_params(name)

                # Eval
                gaps = []
                times = []

                # Prepare params for Core (handle tuples like Tabu range)
                core_init = p_init.copy()
                if name == "Tabu" and "tabu_range_min" in core_init:
                    tmin = core_init.pop("tabu_range_min")
                    tmax = core_init.pop("tabu_range_max")
                    core_init["tabu_range"] = (tmin, tmax)

                for item in loaded_instances:
                    inst = item['obj']
                    ub = item['ub']
                    try:
                        solver = cls(inst, **core_init)
                        t0 = time.time()
                        # Use NEH seed implicitly or None for pure tuning?
                        # We'll use None (Random/Default) to tune raw power, or user preference.
                        # For simplicity, we assume None to see standalone strength
                        _, mksp = solver.solve(seed=None, **p_solve)
                        dur = time.time() - t0

                        gap = ((mksp - ub) / ub * 100) if ub > 0 else 0
                        gaps.append(gap)
                        times.append(dur)
                    except Exception:
                        gaps.append(100.0); times.append(10.0)

                avg_gap = statistics.mean(gaps) if gaps else 100.0
                avg_time = statistics.mean(times) if times else 10.0

                # Score: Minimize Gap, Penalize Time > limit
                score = avg_gap
                if avg_time > time_limit: score += (avg_time - time_limit) * 10

                if score < best_score:
                    best_score = score
                    best_config = (p_init, p_solve)
                    self.log(f"  Cycle {i+1}: Gap {avg_gap:.2f}% | Time {avg_time:.2f}s | NEW BEST")

            if best_config[0] is not None:
                self.tuning_results[name] = {
                    "active": True, "use_neh_seed": True, # Default to True for production
                    "init": best_config[0], "solve": best_config[1]
                }
                self.log(f"✅ {name} Tuned.")

        self.log("\n--- Tuning Complete ---")
        self.parent.after(0, self.enable_save)

    def enable_save(self):
        self.btn_run.config(state='normal')
        self.btn_save.config(state='normal')
        self.is_tuning = False

    def reset_ui(self):
        self.parent.after(0, lambda: self.btn_run.config(state='normal'))
        self.is_tuning = False

    def sample_params(self, name):
        space = PARAM_SPACES.get(name)
        if not space: return {}, {}

        init_p, solve_p = {}, {}

        for k, r in space["init"].items():
            if r["type"] == "int": init_p[k] = random.randint(r["min"], r["max"])
            elif r["type"] == "float": init_p[k] = round(random.uniform(r["min"], r["max"]), 3)

        if name == "Tabu":
            if init_p["tabu_range_min"] >= init_p["tabu_range_max"]:
                init_p["tabu_range_max"] = init_p["tabu_range_min"] + 5

        for k, r in space["solve"].items():
            if r["type"] == "int": solve_p[k] = random.randint(r["min"], r["max"])
            elif r["type"] == "float": solve_p[k] = round(random.uniform(r["min"], r["max"]), 3)

        return init_p, solve_p

    def save_to_presets(self):
        if not self.tuning_results: return

        name = simpledialog.askstring("Save Preset", "Enter a name for this tuned profile (e.g., 'Optimized_20_5'):")
        if not name: return

        preset_file = "runner_presets.json"
        data = {}

        if os.path.exists(preset_file):
            try:
                with open(preset_file, 'r') as f: data = json.load(f)
            except: pass

        data[name] = self.tuning_results

        try:
            with open(preset_file, 'w') as f: json.dump(data, f, indent=4)
            messagebox.showinfo("Success", f"Profile '{name}' saved to {preset_file}!")
        except Exception as e:
            messagebox.showerror("Error", str(e))
