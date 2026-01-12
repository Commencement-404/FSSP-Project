import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog, simpledialog
import threading
import json
import os
import sys
import matplotlib.pyplot as plt
from pathlib import Path

# Custom Modules
import fssp_core 
import benchmark_engine
import visualizer
import compare

# --- CONFIGURATION & PATHS ---
PRESET_FILE = "runner_presets.json"
CURRENT_SCRIPT_DIR = Path(__file__).parent.resolve()

# Robustly find Benchmarks folder
POSSIBLE_BENCH_PATHS = [
    CURRENT_SCRIPT_DIR / "Benchmarks",
    CURRENT_SCRIPT_DIR.parent / "Benchmarks"
]
BENCHMARK_BASE = None
for p in POSSIBLE_BENCH_PATHS:
    if p.exists():
        BENCHMARK_BASE = p
        break
if BENCHMARK_BASE is None:
    BENCHMARK_BASE = CURRENT_SCRIPT_DIR / "Benchmarks"

DEFAULT_OUTPUT_DIR = CURRENT_SCRIPT_DIR / "results"


class FSSPStudio:
    def __init__(self, root):
        self.root = root
        self.root.title("FSSP Studio: Dynamic Solver System")
        self.root.geometry("1600x950")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # 1. Load Configuration Dynamically (The "Radical" Change)
        self.config_data = self.load_configuration()
        
        self.custom_files = [] 
        self.runner_thread = None
        self.engine = None
        
        # Variables
        self.var_output_dir = tk.StringVar(value=str(DEFAULT_OUTPUT_DIR))
        self.var_bench_set = tk.StringVar()
        self.var_profile = tk.StringVar()
        self.var_reps = tk.IntVar(value=1)

        # UI Setup
        self.setup_styles()
        self.create_tabs()

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TFrame", background="#f0f0f0")
        style.configure("TLabel", background="#f0f0f0", font=("Segoe UI", 9))
        style.configure("TButton", font=("Segoe UI", 9))
        style.configure("Header.TLabel", font=("Segoe UI", 10, "bold"))

    def create_tabs(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        self.tab_runner = ttk.Frame(self.notebook)
        self.tab_viz = ttk.Frame(self.notebook)
        self.tab_compare = ttk.Frame(self.notebook)
        
        self.notebook.add(self.tab_runner, text=" 🚀 Configuration & Runner ")
        self.notebook.add(self.tab_viz, text=" 📊 Visualizer & Analysis ")
        self.notebook.add(self.tab_compare, text=" ⚖️ Multi-Run Comparator ")
        
        self.setup_runner_tab()
        self.setup_viz_tab()
        self.setup_compare_tab()

    # --- DYNAMIC CONFIGURATION LOGIC ---
    def load_configuration(self):
        """
        1. Asks fssp_core for the 'Truth' (what solvers exist in code).
        2. Generates a fresh 'DEFAULT' profile structure.
        3. Merges any saved user preferences (JSON) onto this fresh structure.
        """
        # Step A: Get the 'Code Truth'
        try:
            code_registry = fssp_core.get_solver_metadata()
        except AttributeError:
            messagebox.showerror("Error", "fssp_core.py is missing 'get_solver_metadata'. Please add it.")
            return {"DEFAULT": {}}

        # Build a clean "DEFAULT" profile from code
        fresh_default_profile = {}
        
        for name, meta in code_registry.items():
            fresh_default_profile[name] = {
                "active": False,        # Default new solvers to inactive
                "use_neh_seed": True,   # Default seed strategy
                "init": meta["init"],   # Params scraped from __init__
                "solve": meta["solve"]  # Params scraped from solve
            }
            # Special case: NEH usually active by default
            if "NEH" in name or name == "NEHSolver": 
                fresh_default_profile[name]["active"] = True

        # Container for the final config
        final_config = {"DEFAULT": fresh_default_profile}

        # Step B: Load JSON (User Preferences)
        if os.path.exists(PRESET_FILE):
            try:
                with open(PRESET_FILE, 'r') as f:
                    saved_data = json.load(f)
                
                # Step C: Smart Merge
                # We iterate over SAVED profiles (e.g., "HighAccuracy", "QuickTest")
                for profile_name, saved_profile in saved_data.items():
                    
                    # Start with a fresh copy of the code-truth structure
                    # This ensures this profile has all NEW solvers even if JSON is old
                    merged_profile = json.loads(json.dumps(fresh_default_profile)) 
                    
                    # Now apply saved values where they match the code
                    for solver_name, saved_settings in saved_profile.items():
                        
                        # Only process if this solver still exists in code
                        if solver_name in merged_profile:
                            
                            # 1. Restore Toggles
                            merged_profile[solver_name]["active"] = saved_settings.get("active", False)
                            merged_profile[solver_name]["use_neh_seed"] = saved_settings.get("use_neh_seed", True)
                            
                            # 2. Restore Parameters (Safe Merge)
                            # We only copy values for keys that actually exist in the code
                            # This prevents crashed if you renamed a parameter in Python
                            
                            # Init Params
                            for k, v in saved_settings.get("init", {}).items():
                                if k in merged_profile[solver_name]["init"]:
                                    merged_profile[solver_name]["init"][k] = v
                                    
                            # Solve Params
                            for k, v in saved_settings.get("solve", {}).items():
                                if k in merged_profile[solver_name]["solve"]:
                                    merged_profile[solver_name]["solve"][k] = v
                    
                    final_config[profile_name] = merged_profile

            except Exception as e:
                print(f"[Config] Error reading presets: {e}. Using defaults.")

        return final_config

    def on_closing(self):
        if self.runner_thread and self.runner_thread.is_alive():
            if not messagebox.askyesno("Exit", "Benchmark running. Stop and exit?"):
                return
            if self.engine: self.engine.stop_flag = True
        try: plt.close('all')
        except: pass
        self.root.destroy()
        os._exit(0)

    # --- Scanning Logic ---
    def scan_benchmark_sets(self):
        if not BENCHMARK_BASE or not BENCHMARK_BASE.exists(): 
            return ["Taillard"]
        sets = [d.name for d in BENCHMARK_BASE.iterdir() if d.is_dir()]
        return sorted(sets) if sets else ["Taillard"]

    def scan_sizes(self, set_name):
        if not BENCHMARK_BASE: return []
        bench_path = BENCHMARK_BASE / set_name
        if not bench_path.exists(): return []

        folders = [d.name for d in bench_path.iterdir() if d.is_dir()]
        
        def size_sort_key(name):
            try:
                parts = name.split('_')
                return int(parts[0]), int(parts[1])
            except:
                return (999999, 999999)
        
        folders.sort(key=size_sort_key)
        return folders

    # --- Runner Tab Construction ---
    def setup_runner_tab(self):
        paned = ttk.PanedWindow(self.tab_runner, orient=tk.HORIZONTAL)
        paned.pack(fill='both', expand=True)
        
        # --- LEFT: CONFIG ---
        frame_config = ttk.Frame(paned, width=500)
        paned.add(frame_config, weight=1)
        
        # 1. Profiles
        top_bar = ttk.LabelFrame(frame_config, text=" Profile Manager ", padding=10)
        top_bar.pack(fill='x', padx=10, pady=5)
        
        profiles = list(self.config_data.keys())
        self.cb_profile = ttk.Combobox(top_bar, textvariable=self.var_profile, values=profiles, state="readonly")
        self.cb_profile.pack(side='left', fill='x', expand=True)
        if profiles: self.cb_profile.current(0)
        self.cb_profile.bind("<<ComboboxSelected>>", self.refresh_config_ui)
        
        ttk.Button(top_bar, text="💾 Save", command=self.save_presets).pack(side='left', padx=2)
        ttk.Button(top_bar, text="🗑️ Delete", command=self.delete_profile).pack(side='left', padx=2)
        ttk.Button(top_bar, text="➕ New", command=self.create_profile).pack(side='left', padx=2)

        # 2. Benchmark Source
        sel_notebook = ttk.Notebook(frame_config)
        sel_notebook.pack(fill='x', padx=10, pady=5)
        
        self.frame_folders = ttk.Frame(sel_notebook, padding=5)
        sel_notebook.add(self.frame_folders, text="Benchmark Set")
        
        set_frame = ttk.Frame(self.frame_folders)
        set_frame.pack(fill='x', pady=5)
        ttk.Label(set_frame, text="Source:").pack(side='left')
        
        available_sets = self.scan_benchmark_sets()
        self.cb_bench_set = ttk.Combobox(set_frame, textvariable=self.var_bench_set, values=available_sets, state="readonly")
        self.cb_bench_set.pack(side='left', fill='x', expand=True, padx=5)
        if "Taillard" in available_sets: self.cb_bench_set.set("Taillard")
        elif available_sets: self.cb_bench_set.current(0)
        
        self.cb_bench_set.bind("<<ComboboxSelected>>", self.refresh_size_checkboxes)

        lbl_sizes = ttk.Label(self.frame_folders, text="Select Problem Sizes:", style="Header.TLabel")
        lbl_sizes.pack(anchor='w', pady=(5,0))
        
        # Scrollable Checkbox Area
        self.canvas_sizes = tk.Canvas(self.frame_folders, height=150, bg="white")
        scr_sizes = ttk.Scrollbar(self.frame_folders, orient="vertical", command=self.canvas_sizes.yview)
        self.frame_size_opts = ttk.Frame(self.canvas_sizes, style="TFrame")
        
        self.frame_size_opts.bind("<Configure>", lambda e: self.canvas_sizes.configure(scrollregion=self.canvas_sizes.bbox("all")))
        self.canvas_sizes.create_window((0, 0), window=self.frame_size_opts, anchor="nw")
        self.canvas_sizes.configure(yscrollcommand=scr_sizes.set)

        self.canvas_sizes.pack(side="left", fill="both", expand=True)
        scr_sizes.pack(side="right", fill="y")
        
        self.vars_sizes = {}
        self.refresh_size_checkboxes(None)

        # Custom File Tab
        self.frame_files = ttk.Frame(sel_notebook, padding=5)
        sel_notebook.add(self.frame_files, text="Custom Files")
        
        btn_box = ttk.Frame(self.frame_files)
        btn_box.pack(fill='x', pady=(0, 5))
        ttk.Button(btn_box, text="📂 Add Files...", command=self.add_custom_files).pack(side='left')
        ttk.Button(btn_box, text="❌ Clear List", command=self.clear_custom_files).pack(side='right')

        self.lst_files = tk.Listbox(self.frame_files, height=5, selectmode=tk.EXTENDED)
        self.lst_files.pack(side='left', fill='both', expand=True)
        scr_files = ttk.Scrollbar(self.frame_files, orient='vertical', command=self.lst_files.yview)
        scr_files.pack(side='right', fill='y')
        self.lst_files.config(yscrollcommand=scr_files.set)

        # 3. Solver Config Area
        lbl_solv = ttk.Label(frame_config, text=" Solver Configuration ", style="Header.TLabel")
        lbl_solv.pack(anchor='w', padx=10, pady=(10,0))

        canvas = tk.Canvas(frame_config, bg="#f9f9f9")
        scrollbar = ttk.Scrollbar(frame_config, orient="vertical", command=canvas.yview)
        self.scroll_frame = ttk.Frame(canvas)
        self.scroll_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        scrollbar.pack(side="right", fill="y")
        
        self.solver_ui_elements = {}
        self.refresh_config_ui(None)

        # --- RIGHT: EXECUTION ---
        frame_exec = ttk.Frame(paned, width=600)
        paned.add(frame_exec, weight=2)
        
        out_frame = ttk.LabelFrame(frame_exec, text=" Run Settings ", padding=5)
        out_frame.pack(fill='x', padx=10, pady=5)
        
        ttk.Label(out_frame, text="Repetitions (n):").pack(side='left', padx=5)
        self.spin_reps = ttk.Spinbox(out_frame, from_=1, to=100, textvariable=self.var_reps, width=5)
        self.spin_reps.pack(side='left', padx=5)

        ttk.Label(out_frame, text="Output Folder:").pack(side='left', padx=(10, 5))
        ttk.Entry(out_frame, textvariable=self.var_output_dir).pack(side='left', fill='x', expand=True, padx=5)
        ttk.Button(out_frame, text="📂", width=3, command=self.browse_output_dir).pack(side='left', padx=5)

        btn_frame = ttk.Frame(frame_exec, padding=10)
        btn_frame.pack(fill='x')
        self.btn_run = ttk.Button(btn_frame, text="▶ START BENCHMARK", command=self.start_benchmark)
        self.btn_run.pack(side='left', fill='x', expand=True, padx=5)
        self.btn_stop = ttk.Button(btn_frame, text="⏹ STOP", command=self.stop_benchmark, state="disabled")
        self.btn_stop.pack(side='left', fill='x', expand=True, padx=5)
        
        self.console = scrolledtext.ScrolledText(frame_exec, state='disabled', bg="#1e1e1e", fg="#00ff00", font=("Consolas", 10))
        self.console.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Console Context Menu
        self.context_menu = tk.Menu(self.root, tearoff=0)
        self.context_menu.add_command(label="Copy", command=self.copy_console_selection)
        self.context_menu.add_command(label="Clear", command=self.clear_console)
        self.console.bind("<Button-3>", lambda e: self.context_menu.tk_popup(e.x_root, e.y_root))

    def refresh_size_checkboxes(self, event):
        for widget in self.frame_size_opts.winfo_children():
            widget.destroy()
        self.vars_sizes = {}
        
        selected_set = self.cb_bench_set.get()
        sizes = self.scan_sizes(selected_set)
        
        if not sizes:
            ttk.Label(self.frame_size_opts, text="(No folders found)").pack()
            return

        for i, sz in enumerate(sizes):
            var = tk.BooleanVar(value=False)
            self.vars_sizes[sz] = var
            ttk.Checkbutton(self.frame_size_opts, text=sz, variable=var).grid(row=i//3, column=i%3, sticky='w', padx=5, pady=2)

    # --- Profile Logic ---
    def create_profile(self):
        name = simpledialog.askstring("New Profile", "Enter profile name:")
        if name and name not in self.config_data:
            # Clone current profile as template
            current = self.var_profile.get()
            # Deep copy trick
            self.config_data[name] = json.loads(json.dumps(self.config_data[current]))
            
            self.save_presets()
            self.cb_profile['values'] = list(self.config_data.keys())
            self.cb_profile.set(name)
            self.refresh_config_ui(None)

    def delete_profile(self):
        curr = self.var_profile.get()
        if curr == "DEFAULT": messagebox.showwarning("Error", "Cannot delete DEFAULT."); return
        if messagebox.askyesno("Delete", f"Delete profile '{curr}'?"):
            del self.config_data[curr]
            self.save_presets()
            self.cb_profile['values'] = list(self.config_data.keys())
            self.cb_profile.current(0)
            self.refresh_config_ui(None)

    # --- DYNAMIC UI REFRESH ---
    def refresh_config_ui(self, event):
        for widget in self.scroll_frame.winfo_children(): widget.destroy()
        self.solver_ui_elements = {}
        
        profile = self.var_profile.get()
        if profile not in self.config_data: return
        
        solvers_data = self.config_data[profile]
        
        # Sort so NEH is first, then others alphabetically
        sorted_keys = sorted(solvers_data.keys(), key=lambda x: 0 if "NEH" in x else 1)
        
        row_idx = 0
        for solver_name in sorted_keys:
            settings = solvers_data[solver_name]
            
            # Group Box
            s_frame = ttk.LabelFrame(self.scroll_frame, text=f" {solver_name} ", padding=5)
            s_frame.grid(row=row_idx, column=0, sticky='ew', padx=5, pady=5)
            self.scroll_frame.columnconfigure(0, weight=1)
            
            # Active Checkbox
            var_active = tk.BooleanVar(value=settings.get("active", True))
            ttk.Checkbutton(s_frame, text="Enable Solver", variable=var_active).pack(anchor='w')
            
            # NEH Seed Checkbox (Don't show for NEH)
            var_neh = None
            if "NEH" not in solver_name:
                var_neh = tk.BooleanVar(value=settings.get("use_neh_seed", True))
                ttk.Checkbutton(s_frame, text="Seed with NEH solution", variable=var_neh).pack(anchor='w')

            # Parameters Area
            params_store = {}
            if settings["init"] or settings["solve"]:
                p_frame = ttk.Frame(s_frame)
                p_frame.pack(fill='x', pady=5)
                
                def add_p_row(ptype, pdict):
                    for k, v in pdict.items():
                        row = ttk.Frame(p_frame)
                        row.pack(fill='x', pady=1)
                        ttk.Label(row, text=f"{k}:", width=15, anchor='e').pack(side='left', padx=(0,5))
                        e = ttk.Entry(row)
                        e.insert(0, str(v))
                        e.pack(side='left', fill='x', expand=True)
                        params_store[f"{ptype}|{k}"] = e

                add_p_row("init", settings.get("init", {}))
                add_p_row("solve", settings.get("solve", {}))
            
            self.solver_ui_elements[solver_name] = {
                "active": var_active, 
                "use_neh": var_neh, 
                "params": params_store
            }
            row_idx += 1

    def save_presets(self):
        profile = self.var_profile.get()
        if profile not in self.config_data: return
        
        # Scrape UI values back into memory
        for s_name, ui_data in self.solver_ui_elements.items():
            self.config_data[profile][s_name]["active"] = ui_data["active"].get()
            
            if ui_data["use_neh"]: 
                self.config_data[profile][s_name]["use_neh_seed"] = ui_data["use_neh"].get()
            
            # Reconstruct params dicts
            for key, entry in ui_data["params"].items():
                ptype, pname = key.split("|")
                raw = entry.get()
                # Type conversion
                try: val = float(raw) if "." in raw else int(raw)
                except: val = raw
                
                # Ensure structure exists
                if ptype not in self.config_data[profile][s_name]:
                    self.config_data[profile][s_name][ptype] = {}
                    
                self.config_data[profile][s_name][ptype][pname] = val
                
        with open(PRESET_FILE, 'w') as f: json.dump(self.config_data, f, indent=4)
        self.log_msg(f"✅ Saved profile '{profile}' to disk.")

    # --- Execution Logic ---
    def start_benchmark(self):
        self.save_presets() # Auto-save before run
        
        profile = self.var_profile.get()
        config = self.config_data[profile]
        
        folders = [sz for sz, var in self.vars_sizes.items() if var.get()]
        output_dir = self.var_output_dir.get()
        selected_set = self.var_bench_set.get()
        reps = self.var_reps.get()

        if not folders and not self.custom_files:
            messagebox.showwarning("Input Error", "Please select at least one Size Folder or Custom File.")
            return

        self.btn_run.config(state='disabled')
        self.btn_stop.config(state='normal')
        self.log_msg(f"--- Initializing Engine ({selected_set}) | Reps={reps} ---")
        
        # Instantiate Engine
        self.engine = benchmark_engine.BenchmarkRunner(log_callback=self.log_msg_threadsafe)
        
        self.runner_thread = threading.Thread(
            target=self.run_engine_thread, 
            args=(folders, config, output_dir, selected_set, reps), 
            daemon=True
        )
        self.runner_thread.start()

    def run_engine_thread(self, folders, config, output_dir, bench_set, reps):
        self.engine.run(
            target_sizes=folders, 
            solver_configs=config, 
            custom_files=self.custom_files, 
            output_root=output_dir,
            benchmark_set=bench_set,
            repetitions=reps
        )
        self.root.after(0, lambda: self.on_finish(output_dir))

    def stop_benchmark(self):
        if self.engine: 
            self.engine.stop_flag = True
            self.log_msg("🛑 Stopping... Please wait for current task to finish.")

    def on_finish(self, output_dir):
        self.btn_run.config(state='normal')
        self.btn_stop.config(state='disabled')
        self.log_msg("--- Benchmark Run Finished. ---")
        
        try:
            # Fix: Convert string to Path object here
            self.viz_app.root_results_dir = Path(output_dir) 
            self.viz_app.populate_size_dropdown()
            self.viz_app.load_data()
            self.log_msg("📊 Visualizer updated with new data.")
        except Exception as e:
            self.log_msg(f"Visualizer auto-update failed: {e}")

    # --- Utils ---
    def log_msg(self, msg):
        self.console.configure(state='normal')
        self.console.insert(tk.END, str(msg) + "\n")
        self.console.see(tk.END)
        self.console.configure(state='disabled')

    def log_msg_threadsafe(self, msg):
        self.root.after(0, lambda: self.log_msg(msg))

    def add_custom_files(self):
        files = filedialog.askopenfilenames(filetypes=[("Text Benchmarks", "*.txt")])
        if files:
            for f in files:
                if f not in self.custom_files:
                    self.custom_files.append(f)
                    self.lst_files.insert(tk.END, os.path.basename(f))
    
    def clear_custom_files(self):
        self.custom_files = []
        self.lst_files.delete(0, tk.END)

    def browse_output_dir(self):
        d = filedialog.askdirectory(initialdir=self.var_output_dir.get())
        if d: self.var_output_dir.set(d)

    def copy_console_selection(self):
        try:
            sel = self.console.get(tk.SEL_FIRST, tk.SEL_LAST)
            self.root.clipboard_clear()
            self.root.clipboard_append(sel)
        except: pass

    def clear_console(self):
        self.console.configure(state='normal')
        self.console.delete(1.0, tk.END)
        self.console.configure(state='disabled')

    def setup_viz_tab(self):
        self.viz_app = visualizer.FSSPVisualizerGUI(self.tab_viz)

    def setup_compare_tab(self):
        self.comp_app = compare.FSSPComparatorGUI(self.tab_compare)


if __name__ == "__main__":
    root = tk.Tk()
    # High DPI fix for Windows
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except: pass
    
    app = FSSPStudio(root)
    root.mainloop()