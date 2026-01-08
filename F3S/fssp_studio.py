import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog, simpledialog
import threading
import json
import os
import sys
import matplotlib.pyplot as plt
import benchmark_engine
import visualizer
import compare  # <--- NEW IMPORT

PRESET_FILE = "runner_presets.json"
DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

class FSSPStudio:
    def __init__(self, root):
        self.root = root
        self.root.title("FSSP Studio: Unified Benchmark & Analysis Environment")
        self.root.geometry("1600x950")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        self.config_data = self.load_presets()
        self.custom_files = [] 
        self.runner_thread = None
        self.engine = None
        self.var_output_dir = tk.StringVar(value=DEFAULT_OUTPUT_DIR)
        
        self.var_bench_set = tk.StringVar()

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        self.tab_runner = ttk.Frame(self.notebook)
        self.tab_viz = ttk.Frame(self.notebook)
        self.tab_compare = ttk.Frame(self.notebook) # <--- NEW TAB FRAME
        
        self.notebook.add(self.tab_runner, text=" 🚀 Configuration & Runner ")
        self.notebook.add(self.tab_viz, text=" 📊 Visualizer & Analysis ")
        self.notebook.add(self.tab_compare, text=" ⚖️ Multi-Run Comparator ") # <--- ADD TAB
        
        self.setup_runner_tab()
        self.setup_viz_tab()
        self.setup_compare_tab() # <--- SETUP

    def load_presets(self):
        if os.path.exists(PRESET_FILE):
            try:
                with open(PRESET_FILE, 'r') as f: return json.load(f)
            except: return {"DEFAULT": {}}
        return {"DEFAULT": {}}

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
        script_dir = os.path.dirname(os.path.abspath(__file__))
        bench_root = os.path.join(script_dir, "..", "Benchmarks")
        if not os.path.exists(bench_root): return ["Taillard"]
        sets = [d for d in os.listdir(bench_root) if os.path.isdir(os.path.join(bench_root, d))]
        return sorted(sets) if sets else ["Taillard"]

    def scan_sizes(self, set_name):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        bench_path = os.path.join(script_dir, "..", "Benchmarks", set_name)
        if not os.path.exists(bench_path): return []

        folders = [d for d in os.listdir(bench_path) if os.path.isdir(os.path.join(bench_path, d))]
        
        def size_sort_key(name):
            try:
                parts = name.split('_')
                return int(parts[0]), int(parts[1])
            except:
                return (999999, 999999)
        
        folders.sort(key=size_sort_key)
        return folders

    def setup_runner_tab(self):
        paned = ttk.PanedWindow(self.tab_runner, orient=tk.HORIZONTAL)
        paned.pack(fill='both', expand=True)
        
        # --- LEFT: CONFIG ---
        frame_config = ttk.Frame(paned, width=500)
        paned.add(frame_config, weight=1)
        
        # 1. Profiles
        top_bar = ttk.LabelFrame(frame_config, text=" Profile Manager ", padding=10)
        top_bar.pack(fill='x', padx=10, pady=5)
        
        self.var_profile = tk.StringVar()
        profiles = list(self.config_data.keys())
        self.cb_profile = ttk.Combobox(top_bar, textvariable=self.var_profile, values=profiles, state="readonly")
        self.cb_profile.pack(side='left', fill='x', expand=True)
        if profiles: self.cb_profile.current(0)
        self.cb_profile.bind("<<ComboboxSelected>>", self.refresh_config_ui)
        
        ttk.Button(top_bar, text="💾 Save", command=self.save_presets).pack(side='left', padx=2)
        ttk.Button(top_bar, text="🗑️ Delete", command=self.delete_profile).pack(side='left', padx=2)
        ttk.Button(top_bar, text="➕ New", command=self.create_profile).pack(side='left', padx=2)

        # 2. Benchmark Source Selection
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

        lbl_sizes = ttk.Label(self.frame_folders, text="Select Sizes:", font=("Arial", 9, "bold"))
        lbl_sizes.pack(anchor='w', pady=(5,0))
        
        self.canvas_sizes = tk.Canvas(self.frame_folders, height=150)
        scr_sizes = ttk.Scrollbar(self.frame_folders, orient="vertical", command=self.canvas_sizes.yview)
        self.frame_size_opts = ttk.Frame(self.canvas_sizes)

        self.frame_size_opts.bind("<Configure>", lambda e: self.canvas_sizes.configure(scrollregion=self.canvas_sizes.bbox("all")))
        self.canvas_sizes.create_window((0, 0), window=self.frame_size_opts, anchor="nw")
        self.canvas_sizes.configure(yscrollcommand=scr_sizes.set)

        self.canvas_sizes.pack(side="left", fill="both", expand=True)
        scr_sizes.pack(side="right", fill="y")
        
        self.vars_sizes = {}
        self.refresh_size_checkboxes(None)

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

        # 3. Solver Config
        lbl_solv = ttk.Label(frame_config, text=" Solver Settings ", font=("Arial", 10, "bold"))
        lbl_solv.pack(anchor='w', padx=10, pady=(10,0))

        canvas = tk.Canvas(frame_config)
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
        
        out_frame = ttk.LabelFrame(frame_exec, text=" Output Configuration ", padding=5)
        out_frame.pack(fill='x', padx=10, pady=5)
        
        ttk.Label(out_frame, text="Repetitions (n):").pack(side='left', padx=5)
        self.var_reps = tk.IntVar(value=1)
        self.spin_reps = ttk.Spinbox(out_frame, from_=1, to=100, textvariable=self.var_reps, width=5)
        self.spin_reps.pack(side='left', padx=5)

        ttk.Label(out_frame, text="Folder:").pack(side='left', padx=(10, 5))
        ttk.Entry(out_frame, textvariable=self.var_output_dir).pack(side='left', fill='x', expand=True, padx=5)
        ttk.Button(out_frame, text="📂 Browse", command=self.browse_output_dir).pack(side='left', padx=5)

        btn_frame = ttk.Frame(frame_exec, padding=10)
        btn_frame.pack(fill='x')
        self.btn_run = ttk.Button(btn_frame, text="▶ START RUN", command=self.start_benchmark)
        self.btn_run.pack(side='left', fill='x', expand=True, padx=5)
        self.btn_stop = ttk.Button(btn_frame, text="⏹ STOP", command=self.stop_benchmark, state="disabled")
        self.btn_stop.pack(side='left', fill='x', expand=True, padx=5)
        
        self.console = scrolledtext.ScrolledText(frame_exec, state='disabled', bg="#1e1e1e", fg="#00ff00", font=("Consolas", 10))
        self.console.pack(fill='both', expand=True, padx=10, pady=10)
        
        self.context_menu = tk.Menu(self.root, tearoff=0)
        self.context_menu.add_command(label="Copy", command=self.copy_console_selection)
        self.context_menu.add_command(label="Select All", command=self.select_all_console)
        self.context_menu.add_command(label="Clear", command=self.clear_console)
        self.console.bind("<Button-3>", self.show_context_menu)

    def refresh_size_checkboxes(self, event):
        for widget in self.frame_size_opts.winfo_children():
            widget.destroy()
        self.vars_sizes = {}
        
        selected_set = self.cb_bench_set.get()
        if not selected_set: return

        sizes = self.scan_sizes(selected_set)
        
        if not sizes:
            ttk.Label(self.frame_size_opts, text="(No folders found)").pack()
            return

        for i, sz in enumerate(sizes):
            var = tk.BooleanVar(value=False)
            self.vars_sizes[sz] = var
            ttk.Checkbutton(self.frame_size_opts, text=sz, variable=var).grid(row=i//3, column=i%3, sticky='w', padx=5, pady=2)

    def show_context_menu(self, event): self.context_menu.tk_popup(event.x_root, event.y_root)
    def copy_console_selection(self):
        try:
            sel = self.console.get(tk.SEL_FIRST, tk.SEL_LAST)
            self.root.clipboard_clear(); self.root.clipboard_append(sel)
        except: pass
    def select_all_console(self):
        self.console.tag_add(tk.SEL, "1.0", tk.END)
        return 'break'
    def clear_console(self):
        self.console.configure(state='normal'); self.console.delete(1.0, tk.END); self.console.configure(state='disabled')

    def create_profile(self):
        name = simpledialog.askstring("New Profile", "Enter profile name:")
        if name and name not in self.config_data:
            self.config_data[name] = self.config_data[self.var_profile.get()].copy() 
            self.save_presets()
            self.cb_profile['values'] = list(self.config_data.keys())
            self.cb_profile.set(name)
            self.refresh_config_ui(None)

    def delete_profile(self):
        curr = self.var_profile.get()
        if curr == "DEFAULT": messagebox.showwarning("Error", "Cannot delete DEFAULT."); return
        if messagebox.askyesno("Delete", f"Delete profile '{curr}'?"):
            del self.config_data[curr]
            with open(PRESET_FILE, 'w') as f: json.dump(self.config_data, f, indent=4)
            self.cb_profile['values'] = list(self.config_data.keys())
            if self.config_data: self.cb_profile.current(0)
            else: self.cb_profile.set('')
            self.refresh_config_ui(None)

    def add_custom_files(self):
        files = filedialog.askopenfilenames(filetypes=[("Text Benchmarks", "*.txt")])
        if files:
            for f in files:
                if f not in self.custom_files:
                    self.custom_files.append(f)
                    self.lst_files.insert(tk.END, os.path.basename(f))
    def clear_custom_files(self):
        self.custom_files = []; self.lst_files.delete(0, tk.END)
    def browse_output_dir(self):
        d = filedialog.askdirectory(initialdir=self.var_output_dir.get())
        if d: self.var_output_dir.set(d)

    def refresh_config_ui(self, event):
        for widget in self.scroll_frame.winfo_children(): widget.destroy()
        self.solver_ui_elements = {}
        profile = self.var_profile.get()
        if profile not in self.config_data: return
        solvers_data = self.config_data[profile]
        row_idx = 0
        sorted_keys = sorted(solvers_data.keys(), key=lambda x: 0 if x=="NEH" else 1)
        for solver_name in sorted_keys:
            settings = solvers_data[solver_name]
            s_frame = ttk.LabelFrame(self.scroll_frame, text=f" {solver_name} ", padding=5)
            s_frame.grid(row=row_idx, column=0, sticky='ew', padx=5, pady=5)
            self.scroll_frame.columnconfigure(0, weight=1)
            var_active = tk.BooleanVar(value=settings.get("active", True))
            ttk.Checkbutton(s_frame, text="Enable", variable=var_active).pack(anchor='w')
            var_neh = None
            if solver_name != "NEH":
                var_neh = tk.BooleanVar(value=settings.get("use_neh_seed", True))
                ttk.Checkbutton(s_frame, text="Use NEH Seed", variable=var_neh).pack(anchor='w')
            p_frame = ttk.Frame(s_frame); p_frame.pack(fill='x', pady=2)
            params_store = {}
            def add_p(ptype, pdict):
                for k, v in pdict.items():
                    sf = ttk.Frame(p_frame); sf.pack(fill='x', pady=1)
                    ttk.Label(sf, text=f"{k}:", width=15).pack(side='left')
                    e = ttk.Entry(sf); e.insert(0, str(v)); e.pack(side='right', fill='x', expand=True)
                    params_store[f"{ptype}|{k}"] = e
            add_p("init", settings.get("init", {}))
            add_p("solve", settings.get("solve", {}))
            self.solver_ui_elements[solver_name] = {"active": var_active, "use_neh": var_neh, "params": params_store}
            row_idx += 1

    def save_presets(self):
        profile = self.var_profile.get()
        if profile not in self.config_data: return
        for s_name, ui_data in self.solver_ui_elements.items():
            self.config_data[profile][s_name]["active"] = ui_data["active"].get()
            if ui_data["use_neh"]: self.config_data[profile][s_name]["use_neh_seed"] = ui_data["use_neh"].get()
            for key, entry in ui_data["params"].items():
                ptype, pname = key.split("|")
                raw = entry.get()
                try: val = float(raw) if "." in raw else int(raw)
                except: val = raw
                self.config_data[profile][s_name][ptype][pname] = val
        with open(PRESET_FILE, 'w') as f: json.dump(self.config_data, f, indent=4)
        self.log_msg(f"✅ Saved profile '{profile}'.")

    def log_msg(self, msg):
        self.console.configure(state='normal'); self.console.insert(tk.END, str(msg) + "\n"); self.console.see(tk.END); self.console.configure(state='disabled')

    def start_benchmark(self):
        self.save_presets()
        profile = self.var_profile.get()
        config = self.config_data[profile]
        
        folders = [sz for sz, var in self.vars_sizes.items() if var.get()]
        output_dir = self.var_output_dir.get()
        selected_set = self.var_bench_set.get()
        
        try:
            reps = int(self.var_reps.get())
        except:
            reps = 1

        if not folders and not self.custom_files:
            messagebox.showwarning("Input Error", "Select a Benchmark Folder OR Custom File.")
            return

        self.btn_run.config(state='disabled')
        self.btn_stop.config(state='normal')
        self.log_msg(f"--- Initializing Engine ({selected_set}) | Reps={reps} ---")
        
        self.engine = benchmark_engine.BenchmarkRunner(log_callback=self.log_msg)
        self.runner_thread = threading.Thread(
            target=self.run_engine, 
            args=(folders, config, output_dir, selected_set, reps), 
            daemon=True
        )
        self.runner_thread.start()

    def run_engine(self, folders, config, output_dir, bench_set, reps):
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
        if self.engine: self.engine.stop_flag = True

    def on_finish(self, output_dir):
        self.btn_run.config(state='normal')
        self.btn_stop.config(state='disabled')
        self.log_msg("--- Finished. ---")
        try:
            self.viz_app.root_results_dir = output_dir
            self.viz_app.populate_size_dropdown()
            self.viz_app.load_data()
            self.log_msg("Visualizer updated.")
        except: pass

    def setup_viz_tab(self):
        self.viz_app = visualizer.FSSPVisualizerGUI(self.tab_viz)

    def setup_compare_tab(self):
        # Attach the refactored comparator to the new tab
        self.comp_app = compare.FSSPComparatorGUI(self.tab_compare)

if __name__ == "__main__":
    root = tk.Tk()
    app = FSSPStudio(root)
    root.mainloop()