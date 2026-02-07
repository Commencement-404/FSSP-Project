import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import threading
import queue
import json
import os
import datetime
import re
import statistics
from pathlib import Path

# Architecture Imports
import drc_fast as core
import drc_engine as engine
import drc_replay

# Path Configuration
DEFAULT_BENCHMARK_ROOT = Path(__file__).parent.parent / "Benchmarks" / "Taillard"
PRESET_FILE = "drc_profiles.json"
DEFAULT_BATCH_OUT = Path(__file__).parent / "Batch_Results"

def natural_keys(text):
    """Sorts strings with embedded numbers naturally."""
    return [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', text)]

class DRCLauncher:
    def __init__(self, root):
        self.root = root
        self.root.title("Deep Rubik's Studio - Fast Edition")
        self.root.geometry("1100x1000") # Expanded width for new columns
        
        self.engine = engine.DRCEngine(log_callback=self.dummy_log)
        self.heuristic_registry = core.get_heuristic_metadata()
        self.profiles = {}
        self.current_profile_name = tk.StringVar()
        
        # Batch Variables
        self.var_batch_enabled = tk.BooleanVar(value=False)
        self.var_batch_target = tk.IntVar(value=10)
        self.var_batch_root = tk.StringVar(value=str(DEFAULT_BATCH_OUT))
        self.batch_selection = set() 
        self.batch_pause_request = False 
        
        # Calculation Variables
        self.var_calc_root = tk.StringVar(value=str(DEFAULT_BATCH_OUT))

        self.setup_master_layout()
        self.load_profiles()
        
        # Initial Scans & Auto Refresh
        self.scan_benchmarks_root()
        self.root.after(500, self.refresh_batch_tree) 
        
        self.queue = queue.Queue()
        self.progress_win = None
        self.root.after(100, self.poll_queue)

    def dummy_log(self, msg): pass

    def setup_master_layout(self):
        # 1. HEADER (Profiles)
        pf = ttk.LabelFrame(self.root, text=" 0. Profiles ", padding=5)
        pf.pack(fill='x', padx=10, pady=5)
        self.cb_profile = ttk.Combobox(pf, textvariable=self.current_profile_name, state="readonly", width=25)
        self.cb_profile.pack(side='left', padx=5)
        self.cb_profile.bind("<<ComboboxSelected>>", self.on_profile_change)
        ttk.Button(pf, text="💾 Save", command=self.save_current_profile).pack(side='left', padx=2)
        ttk.Button(pf, text="➕ New", command=self.create_profile).pack(side='left', padx=2)
        ttk.Button(pf, text="🗑️ Delete", command=self.delete_profile).pack(side='left', padx=2)

        # 2. TABS
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill='both', expand=True, padx=10, pady=5)
        
        self.tab_main = ttk.Frame(self.tabs, padding=10)
        self.tab_logic = ttk.Frame(self.tabs, padding=10)
        self.tab_batch = ttk.Frame(self.tabs, padding=10)
        self.tab_calc = ttk.Frame(self.tabs, padding=10) # Batch Calc Tab
        
        self.tabs.add(self.tab_main, text="  Configuration (Main)  ")
        self.tabs.add(self.tab_logic, text="  Advanced Manager  ")
        self.tabs.add(self.tab_batch, text="  Batch Testing  ") 
        self.tabs.add(self.tab_calc, text="  Batch Calculation  ")
        
        self._build_main_tab()
        self._build_manager_tab()
        self._build_batch_tab()
        self._build_calc_tab()

        # 3. FOOTER
        bot = ttk.Frame(self.root, padding=10)
        bot.pack(side="bottom", fill='x')
        self.btn_replay = ttk.Button(bot, text="👁 WATCH REPLAY (LOAD JSON)", command=self.load_replay)
        self.btn_replay.pack(fill='x', pady=5)
        
        # --- CONTROL GRID ---
        r = ttk.Frame(bot); r.pack(fill='x')
        
        # Start Button (Left)
        self.btn_run = ttk.Button(r, text="▶ START SIMULATION", style="Big.TButton", command=self.start_calc)
        self.btn_run.pack(side='left', fill='x', expand=True)
        
        # Control Buttons Frame (Right)
        self.f_controls = ttk.Frame(r)
        self.f_controls.pack(side='left', fill='x', padx=(5,0))
        
        self.btn_pause = ttk.Button(self.f_controls, text="⏸ PAUSE BATCH\n(Finish Item)", command=self.action_pause, state='disabled', width=15)
        self.btn_pause.pack(side='left', padx=1)
        
        self.btn_stop = ttk.Button(self.f_controls, text="⏹ STOP\n(Save Partial)", command=self.action_stop, state='disabled', width=15)
        self.btn_stop.pack(side='left', padx=1)
        
        self.btn_abort = ttk.Button(self.f_controls, text="☠ ABORT\n(Discard)", command=self.action_abort, state='disabled', width=15)
        self.btn_abort.pack(side='left', padx=1)
        
        s = ttk.Style()
        s.configure('Big.TButton', font=('Segoe UI', 10, 'bold'))

        s.map('Treeview', 
              foreground=[('selected', 'black')], 
              background=[('selected', 'white')]) 
        
        self.root.bind('<Escape>', lambda e: self.action_stop())

    # --- CALCULATION TAB BUILDER ---
    def _build_calc_tab(self):
        # 1. Configuration
        f_cfg = ttk.LabelFrame(self.tab_calc, text=" Source Configuration ", padding=10)
        f_cfg.pack(fill='x', pady=5)
        
        r1 = ttk.Frame(f_cfg); r1.pack(fill='x')
        ttk.Label(r1, text="Results Root:").pack(side='left')
        ttk.Entry(r1, textvariable=self.var_calc_root).pack(side='left', fill='x', expand=True, padx=5)
        ttk.Button(r1, text="📂", width=3, command=self.browse_calc_out).pack(side='left')
        
        r2 = ttk.Frame(f_cfg); r2.pack(fill='x', pady=(5,0))
        ttk.Button(r2, text="🧮 CALCULATE STATS (APRD & TIME)", command=self.action_calculate_stats).pack(side='left', fill='x', expand=True)
        ttk.Button(r2, text="💾 EXPORT TO CSV", command=self.action_export_csv).pack(side='left', padx=(5,0))

        # 2. Table
        f_tree = ttk.LabelFrame(self.tab_calc, text=" Performance Metrics ", padding=5)
        f_tree.pack(fill='both', expand=True, pady=5)
        
        cols = ("runs", "best_mksp", "aprd", "time")
        self.tree_calc = ttk.Treeview(f_tree, columns=cols, selectmode="browse")
        
        self.tree_calc.heading("#0", text="Instance / Group")
        self.tree_calc.heading("runs", text="N (Runs)")
        self.tree_calc.heading("best_mksp", text="Best Known")
        self.tree_calc.heading("aprd", text="APRD (Mean ± σ) %")
        self.tree_calc.heading("time", text="Time (Mean ± σ) s")
        
        self.tree_calc.column("#0", width=250)
        self.tree_calc.column("runs", width=60, anchor='center')
        self.tree_calc.column("best_mksp", width=100, anchor='center')
        self.tree_calc.column("aprd", width=150, anchor='center')
        self.tree_calc.column("time", width=150, anchor='center')
        
        sb = ttk.Scrollbar(f_tree, orient="vertical", command=self.tree_calc.yview)
        self.tree_calc.configure(yscrollcommand=sb.set)
        
        self.tree_calc.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')

    def browse_calc_out(self):
        d = filedialog.askdirectory()
        if d: self.var_calc_root.set(d)

    def action_calculate_stats(self):
        root_path = Path(self.var_calc_root.get())
        if not root_path.exists():
            return messagebox.showerror("Error", "Folder not found.")
            
        self.tree_calc.delete(*self.tree_calc.get_children())
        
        # Structure is Root -> Size -> Instance -> *.json
        sizes = sorted([x for x in root_path.iterdir() if x.is_dir()], key=lambda x: natural_keys(x.name))
        
        for size_dir in sizes:
            parent_node = self.tree_calc.insert("", "end", text=size_dir.name, open=True)
            instances = sorted([x for x in size_dir.iterdir() if x.is_dir()], key=lambda x: natural_keys(x.name))
            
            for inst_dir in instances:
                jsons = list(inst_dir.glob("*.json"))
                if not jsons: continue
                
                gaps = []
                times = []
                best_mksp_found = float('inf')
                
                for jf in jsons:
                    try:
                        with open(jf, 'r') as f: data = json.load(f)
                        
                        # Get Gap % (PRD)
                        final = data.get("final_result", {})
                        gap = final.get("gap_pct", 0.0)
                        mksp = final.get("makespan", float('inf'))
                        
                        # Get Time
                        meta = data.get("metadata", {})
                        t = meta.get("total_time", 0.0)
                        
                        gaps.append(gap)
                        times.append(t)
                        if mksp < best_mksp_found: best_mksp_found = mksp
                        
                    except: pass
                
                if not gaps: continue
                
                # Calculate Stats
                n = len(gaps)
                
                # APRD (Gap)
                mean_gap = statistics.mean(gaps)
                sigma_gap = statistics.stdev(gaps) if n > 1 else 0.0
                aprd_str = f"{mean_gap:.2f} ± {sigma_gap:.2f}"
                
                # Time
                mean_time = statistics.mean(times)
                sigma_time = statistics.stdev(times) if n > 1 else 0.0
                time_str = f"{mean_time:.2f} ± {sigma_time:.2f}"
                
                self.tree_calc.insert(parent_node, "end", text=inst_dir.name,
                                      values=(n, int(best_mksp_found), aprd_str, time_str))

    def action_export_csv(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path: return
        
        try:
            with open(path, 'w', encoding='utf-8') as f:
                f.write("Group,Instance,N,Best_Makespan,APRD_Mean,APRD_Sigma,Time_Mean,Time_Sigma\n")
                
                for group_id in self.tree_calc.get_children():
                    group_name = self.tree_calc.item(group_id, "text")
                    
                    for child_id in self.tree_calc.get_children(group_id):
                        vals = self.tree_calc.item(child_id, "values")
                        # vals = (n, best, aprd_str, time_str)
                        inst_name = self.tree_calc.item(child_id, "text")
                        n = vals[0]
                        best = vals[1]
                        
                        # Split "Mean ± Sigma"
                        aprd_parts = vals[2].split(' ± ')
                        time_parts = vals[3].split(' ± ')
                        
                        line = f"{group_name},{inst_name},{n},{best},{aprd_parts[0]},{aprd_parts[1]},{time_parts[0]},{time_parts[1]}\n"
                        f.write(line)
            messagebox.showinfo("Export", "CSV Export Successful!")
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    # --- ACTION HANDLERS (Standard Safe Abort) ---
    def action_pause(self):
        self.batch_pause_request = True
        self.btn_pause.config(text="PAUSING...", state='disabled')
        print("INFO: Batch Pause Requested. Will stop after current run completes.")

    def action_stop(self):
        self.engine.stop_flag = True
        self.btn_stop.config(text="STOPPING...", state='disabled')
        self.btn_pause.config(state='disabled')
        print("INFO: Graceful Stop Requested.")

    def action_abort(self):
        self.engine.abort_flag = True
        self.engine.stop_flag = True 
        self.btn_abort.config(text="ABORTING...", state='disabled')
        self.btn_pause.config(state='disabled')
        self.btn_stop.config(state='disabled')
        print("WARN: ABORT REQUESTED. Current result will be discarded.")

    def set_control_state(self, running=True, is_batch=False):
        if running:
            self.btn_run.config(state='disabled')
            self.btn_stop.config(state='normal', text="⏹ STOP\n(Save Partial)")
            self.btn_abort.config(state='normal', text="☠ ABORT\n(Discard)")
            
            if is_batch:
                self.btn_pause.config(state='normal', text="⏸ PAUSE BATCH\n(Finish Item)")
            else:
                self.btn_pause.config(state='disabled')
        else:
            self.btn_run.config(state='normal')
            self.btn_stop.config(state='disabled', text="⏹ STOP\n(Save Partial)")
            self.btn_abort.config(state='disabled', text="☠ ABORT\n(Discard)")
            self.btn_pause.config(state='disabled', text="⏸ PAUSE BATCH\n(Finish Item)")

    # --- BATCH TAB BUILDER ---
    def _build_batch_tab(self):
        # 1. Activation & Config
        f_cfg = ttk.LabelFrame(self.tab_batch, text=" Batch Configuration ", padding=10)
        f_cfg.pack(fill='x', pady=5)
        
        # Row 1: Enable & Target
        r1 = ttk.Frame(f_cfg); r1.pack(fill='x')
        self.chk_batch = ttk.Checkbutton(r1, text="ENABLE BATCH TESTING", variable=self.var_batch_enabled, command=self.on_batch_toggle)
        self.chk_batch.pack(side='left', padx=(0, 20))
        
        ttk.Label(r1, text="Target Runs (n):").pack(side='left')
        ttk.Spinbox(r1, textvariable=self.var_batch_target, from_=1, to=100, width=5).pack(side='left', padx=5)
        
        # Row 2: Output Folder
        r2 = ttk.Frame(f_cfg); r2.pack(fill='x', pady=5)
        ttk.Label(r2, text="Results Root:").pack(side='left')
        ttk.Entry(r2, textvariable=self.var_batch_root).pack(side='left', fill='x', expand=True, padx=5)
        ttk.Button(r2, text="📂", width=3, command=self.browse_batch_out).pack(side='left')

        # 2. Treeview (Instance Selection)
        f_tree = ttk.LabelFrame(self.tab_batch, text=" Instance Selection ", padding=5)
        f_tree.pack(fill='both', expand=True, pady=5)
        
        # Columns
        self.tree = ttk.Treeview(f_tree, columns=("status", "progress"), selectmode="browse")
        self.tree.heading("#0", text="Instance / Group")
        self.tree.heading("status", text="Select")
        self.tree.heading("progress", text="Progress")
        
        self.tree.column("#0", width=300)
        self.tree.column("status", width=50, anchor='center')
        self.tree.column("progress", width=120, anchor='center')
        
        sb = ttk.Scrollbar(f_tree, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        
        self.tree.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')

        # Bind Double Click
        self.tree.bind("<Double-1>", self.on_tree_double_click)
        
        # --- VISUAL TAGS ---
        self.tree.tag_configure('complete', background='#d1e7dd', foreground='black') 
        self.tree.tag_configure('partial', background='#fff3cd', foreground='black')  
        self.tree.tag_configure('empty', background='white', foreground='black')
        self.tree.tag_configure('checked', foreground='#1F51FF', font=('Segoe UI', 9, 'bold'))

        ttk.Button(self.tab_batch, text="🔄 Refresh Scan & Counts", command=self.refresh_batch_tree).pack(fill='x')

    # --- BATCH LOGIC ---
    def browse_batch_out(self):
        d = filedialog.askdirectory()
        if d: 
            self.var_batch_root.set(d)
            self.refresh_batch_tree()

    def on_batch_toggle(self):
        is_batch = self.var_batch_enabled.get()
        if is_batch:
            self.btn_run.config(text="▶ START BATCH RUN")
            self.tab_main.state(['disabled']) 
        else:
            self.btn_run.config(text="▶ START SIMULATION")
            self.tab_main.state(['!disabled'])

    def refresh_batch_tree(self):
        open_nodes = set()
        for child in self.tree.get_children():
            if self.tree.item(child, "open"):
                open_nodes.add(self.tree.item(child, "text"))
        self.tree.delete(*self.tree.get_children())
        
        src_root = Path(self.var_root.get())
        out_root = Path(self.var_batch_root.get())
        target_n = self.var_batch_target.get()
        if not src_root.exists(): return
        sizes = sorted([x for x in src_root.iterdir() if x.is_dir()], key=lambda x: natural_keys(x.name))
        
        for size_dir in sizes:
            instances = sorted(list(size_dir.glob("*.txt")), key=lambda x: natural_keys(x.name))
            group_total_existing = 0
            group_total_target = len(instances) * target_n
            child_data = [] 
            
            for inst_file in instances:
                inst_name = inst_file.stem
                inst_out_dir = out_root / size_dir.name / inst_name
                existing_runs = 0
                if inst_out_dir.exists():
                    existing_runs = len(list(inst_out_dir.glob("*.json")))
                group_total_existing += existing_runs
                child_data.append((inst_file, inst_name, existing_runs))

            group_tag = 'empty'
            if group_total_existing >= group_total_target and group_total_target > 0: group_tag = 'complete'
            elif group_total_existing > 0: group_tag = 'partial'
                
            group_is_sel = str(size_dir) in self.batch_selection
            group_check = "[x]" if group_is_sel else "[ ]"
            group_tags = [group_tag]
            if group_is_sel: group_tags.append('checked')
            
            is_open = size_dir.name in open_nodes
            size_node = self.tree.insert("", "end", text=size_dir.name, open=is_open,
                                         values=(group_check, f"{group_total_existing} / {group_total_target}"),
                                         tags=tuple(group_tags))
            
            for inst_file, inst_name, existing_runs in child_data:
                tag = 'empty'
                if existing_runs >= target_n: tag = 'complete'
                elif existing_runs > 0: tag = 'partial'
                full_path = str(inst_file)
                is_sel = full_path in self.batch_selection
                check = "[x]" if is_sel else "[ ]"
                final_tags = [tag]
                if is_sel: final_tags.append('checked')
                self.tree.insert(size_node, "end", iid=full_path, text=inst_name, 
                                 values=(check, f"{existing_runs} / {target_n}"),
                                 tags=tuple(final_tags))

    def on_tree_double_click(self, event):
        item_id = self.tree.identify_row(event.y)
        if not item_id: return "break" 
        is_file = os.path.isfile(item_id)
        if is_file:
            self._toggle_item(item_id)
        else:
            path_obj = Path(self.var_root.get()) / self.tree.item(item_id, "text")
            group_path_str = str(path_obj)
            new_state_selected = group_path_str not in self.batch_selection
            if new_state_selected: self.batch_selection.add(group_path_str)
            else:
                if group_path_str in self.batch_selection: self.batch_selection.remove(group_path_str)
            for child_id in self.tree.get_children(item_id):
                if new_state_selected: self.batch_selection.add(child_id)
                else:
                    if child_id in self.batch_selection: self.batch_selection.remove(child_id)
                self._update_item_visuals(child_id)
            self._update_item_visuals(item_id, is_group=True)
        return "break" 

    def _toggle_item(self, full_path):
        if full_path in self.batch_selection:
            self.batch_selection.remove(full_path)
        else:
            self.batch_selection.add(full_path)
        self._update_item_visuals(full_path)

    def _update_item_visuals(self, item_id, is_group=False):
        current_vals = self.tree.item(item_id, "values")
        if not current_vals: return 
        progress_str = current_vals[1]
        
        if is_group:
            path_key = str(Path(self.var_root.get()) / self.tree.item(item_id, "text"))
        else:
            path_key = item_id
            
        is_sel = path_key in self.batch_selection
        new_check = "[x]" if is_sel else "[ ]"
        
        try:
            curr, target = map(int, progress_str.split(" / "))
            tag = 'complete' if curr >= target and target > 0 else ('partial' if curr > 0 else 'empty')
        except: 
            tag = 'empty'
        
        final_tags = [tag]
        if is_sel: final_tags.append('checked')
        
        self.tree.item(item_id, values=(new_check, progress_str), tags=tuple(final_tags))


    # --- EXECUTION LOGIC ---

    def _build_main_tab(self):
        # A. File Selection
        bf = ttk.LabelFrame(self.tab_main, text=" Instance Selection ", padding=5)
        bf.pack(fill='x', pady=5)
        
        r1 = ttk.Frame(bf); r1.pack(fill='x')
        self.var_root = tk.StringVar(value=str(DEFAULT_BENCHMARK_ROOT))
        ttk.Entry(r1, textvariable=self.var_root).pack(side='left', fill='x', expand=True)
        ttk.Button(r1, text="📂", width=3, command=self.browse_root).pack(side='left', padx=2)
        
        r2 = ttk.Frame(bf); r2.pack(fill='x', pady=5)
        self.var_size = tk.StringVar()
        self.cb_size = ttk.Combobox(r2, textvariable=self.var_size, state="readonly", width=12)
        self.cb_size.pack(side='left', padx=2)
        self.cb_size.bind("<<ComboboxSelected>>", self.on_size_selected)
        
        self.var_inst = tk.StringVar()
        self.cb_inst = ttk.Combobox(r2, textvariable=self.var_inst, state="readonly", width=40)
        self.cb_inst.pack(side='left', fill='x', expand=True, padx=5)

        # B. Hyper-Heuristic Grid
        ff = ttk.LabelFrame(self.tab_main, text=" Face Heuristics Configuration ", padding=5)
        ff.pack(fill='both', expand=True, pady=10)
        ff.columnconfigure((0,1,2), weight=1)
        ff.rowconfigure((0,1), weight=1)
        
        layout = [
            ('FRONT', 0, 0, '#ffcccc'), ('BACK', 0, 1, '#ffcc99'), ('UP', 0, 2, '#ffffcc'),
            ('DOWN',  1, 0, '#ccffcc'), ('LEFT', 1, 1, '#ccffff'), ('RIGHT',1, 2, '#e6ccff')
        ]
        
        self.face_widgets = {}
        for name, r, c, color in layout:
            f_cont = tk.Frame(ff, bg="white", bd=1, relief="solid")
            f_cont.grid(row=r, column=c, sticky="nsew", padx=4, pady=4)
            tk.Label(f_cont, text=f" {name} ", bg=color, font=("Segoe UI", 9, "bold")).pack(fill='x')
            
            inner = ttk.Frame(f_cont, padding=2); inner.pack(fill='both', expand=True)
            
            v = tk.StringVar(value="GASolver")
            cb = ttk.Combobox(inner, textvariable=v, values=list(self.heuristic_registry.keys()), state="readonly")
            cb.pack(fill='x')
            
            p_frame = ttk.Frame(inner); p_frame.pack(fill='both', expand=True)
            self.face_widgets[name] = {"algo": v, "p_frame": p_frame, "params": {}}
            
            cb.bind("<<ComboboxSelected>>", lambda e, n=name: self.refresh_params_ui(n))
            self.refresh_params_ui(name)

    def _build_manager_tab(self):
        # 1. Global Resources
        f1 = ttk.LabelFrame(self.tab_logic, text=" 1. Global Resources ", padding=10)
        f1.pack(fill='x', pady=5)
        
        # Row 1: Cycles & Threads
        r1 = ttk.Frame(f1); r1.pack(fill='x')
        ttk.Label(r1, text="Max Cycles:", width=15).pack(side='left')
        self.var_cycles = tk.IntVar(value=100)
        ttk.Spinbox(r1, textvariable=self.var_cycles, from_=10, to=100000, width=8).pack(side='left')
        
        ttk.Label(r1, text="Threads (Islands):", width=15).pack(side='left', padx=(20,0))
        self.var_threads = tk.IntVar(value=8)
        ttk.Spinbox(r1, textvariable=self.var_threads, from_=1, to=64, width=8).pack(side='left')
        
        # Row 2: Budget & Population
        r2 = ttk.Frame(f1); r2.pack(fill='x', pady=5)
        ttk.Label(r2, text="Budget/Cycle:", width=15).pack(side='left')
        self.var_budget = tk.IntVar(value=500)
        ttk.Spinbox(r2, textvariable=self.var_budget, from_=50, to=10000, width=8).pack(side='left')
        
        ttk.Label(r2, text="Cubie Pop Size:", width=15).pack(side='left', padx=(20,0))
        self.var_active = tk.IntVar(value=50) 
        ttk.Spinbox(r2, textvariable=self.var_active, from_=10, to=1000, width=8).pack(side='left')

        # 2. Topology Manager
        f2 = ttk.LabelFrame(self.tab_logic, text=" 2. Topology & Migration Managers ", padding=10)
        f2.pack(fill='x', pady=5)
        
        # Rotation Trigger
        r3 = ttk.Frame(f2); r3.pack(fill='x', pady=5)
        ttk.Label(r3, text="Rotation Cooldown:", width=18).pack(side='left')
        self.var_trig_rot = tk.IntVar(value=20)
        ttk.Spinbox(r3, textvariable=self.var_trig_rot, from_=5, to=500, width=8).pack(side='left')
        ttk.Label(r3, text="cycles (Wait time between seismic events)").pack(side='left', padx=5)
        
        # Migration Trigger
        r4 = ttk.Frame(f2); r4.pack(fill='x', pady=5)
        ttk.Label(r4, text="Migration Interval:", width=18).pack(side='left')
        self.var_trig_os = tk.IntVar(value=5)
        ttk.Spinbox(r4, textvariable=self.var_trig_os, from_=1, to=100, width=8).pack(side='left')
        ttk.Label(r4, text="cycles (Heartbeat exchange frequency)").pack(side='left', padx=5)

        # Migration Volume
        r4b = ttk.Frame(f2); r4b.pack(fill='x', pady=5)
        ttk.Label(r4b, text="Migration Volume:", width=18).pack(side='left')
        self.var_mig_vol = tk.IntVar(value=1)
        ttk.Spinbox(r4b, textvariable=self.var_mig_vol, from_=1, to=20, width=8).pack(side='left')
        ttk.Label(r4b, text="individuals (Per exchange)").pack(side='left', padx=5)

        # Cataclysm Trigger
        r5 = ttk.Frame(f2); r5.pack(fill='x', pady=5)
        ttk.Label(r5, text="Cataclysm Stagnation:", width=18, foreground="red").pack(side='left')
        self.var_trig_cata = tk.IntVar(value=150)
        ttk.Spinbox(r5, textvariable=self.var_trig_cata, from_=50, to=5000, width=8).pack(side='left')
        ttk.Label(r5, text="cycles (Trigger 'Red Wedding')", foreground="red").pack(side='left', padx=5)

        # 3. Seeding & Diversity
        f3 = ttk.LabelFrame(self.tab_logic, text=" 3. Seeding & Diversity ", padding=10)
        f3.pack(fill='x', pady=5)
        
        # Seeding
        ttk.Label(f3, text="Initialization Strategy:", font=("Segoe UI", 9, "bold")).pack(anchor='w')
        self.var_seed = tk.StringVar(value="NEH")
        ttk.Radiobutton(f3, text="NEH (High Quality Start - Recommended)", variable=self.var_seed, value="NEH").pack(anchor='w', padx=10)
        ttk.Radiobutton(f3, text="Random (Pure Exploration)", variable=self.var_seed, value="RANDOM").pack(anchor='w', padx=10)

        # Diversity Toggle
        ttk.Label(f3, text="Genetic Diversity Control:", font=("Segoe UI", 9, "bold")).pack(anchor='w', pady=(10,0))
        self.var_allow_dupes = tk.BooleanVar(value=True)
        self.chk_dupes = ttk.Checkbutton(f3, text="Allow Duplicates in Population", variable=self.var_allow_dupes)
        self.chk_dupes.pack(anchor='w', padx=10)
        
        # 4. Diagnostics & Profiling
        f4 = ttk.LabelFrame(self.tab_logic, text=" 4. Diagnostics & Profiling ", padding=10)
        f4.pack(fill='x', pady=5)
        
        self.var_debug = tk.BooleanVar(value=False)
        self.var_debug_seq = tk.BooleanVar(value=False)
        self.var_profile = tk.BooleanVar(value=False)
        self.var_silent = tk.BooleanVar(value=False) # Silent Mode
        
        c1 = ttk.Checkbutton(f4, text="Enable Diagnosis (Detailed Logic Logs)", variable=self.var_debug)
        c1.pack(anchor='w', padx=5)
        c2 = ttk.Checkbutton(f4, text="Enable Population Census (Top/Bottom 3 per Cycle)", variable=self.var_debug_seq)
        c2.pack(anchor='w', padx=5)
        c3 = ttk.Checkbutton(f4, text="Enable Profiling (Runtime Performance per Cubie)", variable=self.var_profile)
        c3.pack(anchor='w', padx=5)
        
        c4 = ttk.Checkbutton(f4, text="Enable Silent Mode (Suppress Cycle Logs)", variable=self.var_silent)
        c4.pack(anchor='w', padx=5, pady=(5,0))


    def refresh_params_ui(self, face_name):
        w = self.face_widgets[face_name]
        algo = w["algo"].get()
        frame = w["p_frame"]
        
        for c in frame.winfo_children(): c.destroy()
        w["params"] = {}
        
        if algo not in self.heuristic_registry: return
        
        params_meta = self.heuristic_registry[algo]["params"]
        row = 0
        for p_key, default_val in params_meta.items():
            if p_key in ["pop_size"]: continue 
                
            tk.Label(frame, text=f"{p_key}:", font=("Segoe UI", 8)).grid(row=row, column=0, sticky='e')
            e = tk.Entry(frame, width=8, font=("Segoe UI", 8))
            e.insert(0, str(default_val))
            e.grid(row=row, column=1, sticky='w', padx=2)
            w["params"][p_key] = e
            row += 1

    def start_calc(self):
        # Reset Logic Flags
        self.batch_pause_request = False
        self.engine.stop_flag = False
        self.engine.abort_flag = False

        if self.var_batch_enabled.get():
            self.start_batch_run()
            return
            
        # SINGLE RUN
        size = self.var_size.get(); inst = self.var_inst.get()
        if not size or not inst: return messagebox.showerror("Error", "Select Instance")
        f_path = Path(self.var_root.get()) / size / inst
        if not f_path.exists(): return messagebox.showerror("Error", "File not found")

        run_name = simpledialog.askstring("Run ID", "Run Name:", initialvalue=f"{Path(inst).stem}_{datetime.datetime.now().strftime('%H%M')}")
        if not run_name: return 

        self.set_control_state(running=True, is_batch=False)
        
        self.progress_win = tk.Toplevel(self.root)
        self.progress_win.title("Working...")
        ttk.Label(self.progress_win, text="Initializing Deep Rubik's Core...").pack(pady=20, padx=20)
        
        cfg = self.get_ui_config()
        threading.Thread(target=self._run_thread, args=(str(f_path), cfg, run_name), daemon=True).start()

    def start_batch_run(self):
        # Collect file tasks
        # UPDATED: Sort tasks using natural keys so they execute in logical order (shortest to longest)
        tasks = sorted([p for p in self.batch_selection if os.path.isfile(p)], key=natural_keys)
        
        if not tasks:
            return messagebox.showerror("Batch Error", "No valid instances selected in Batch Tab.")
            
        self.set_control_state(running=True, is_batch=True)
        
        cfg = self.get_ui_config()
        out_root = self.var_batch_root.get()
        target = self.var_batch_target.get()
        
        threading.Thread(target=self._batch_worker, args=(tasks, cfg, out_root, target), daemon=True).start()

    def _batch_worker(self, tasks, config, out_root_str, target_n):
        self.engine.stop_flag = False
        self.engine.abort_flag = False
        self.engine.log_callback = print 
        out_root = Path(out_root_str)
        
        total_tasks = len(tasks)
        for i, f_path_str in enumerate(tasks):
            # CHECK BATCH LEVEL STOP
            if self.engine.stop_flag or self.engine.abort_flag: 
                break
            
            if self.batch_pause_request:
                self.queue.put("INFO: Batch Paused by User.")
                break

            f_path = Path(f_path_str)
            size_name = f_path.parent.name
            inst_name = f_path.stem
            
            specific_out_dir = out_root / size_name / inst_name
            specific_out_dir.mkdir(parents=True, exist_ok=True)
            
            existing = len(list(specific_out_dir.glob("*.json")))
            needed = max(0, target_n - existing)
            
            self.queue.put(f"INFO:Batch Progress: Instance {i+1}/{total_tasks} ({inst_name}) - Running {needed} times.")
            
            for r in range(needed):
                if self.engine.stop_flag or self.engine.abort_flag: 
                    break
                
                # Check Pause *between* repetitions
                if self.batch_pause_request:
                    break 

                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                run_id = f"{inst_name}_batch_{ts}_run{existing + r + 1}"
                
                try:
                    self.engine.run_single_instance(str(f_path), config, output_dir=str(specific_out_dir), custom_run_name=run_id)
                except Exception as e:
                    print(f"Batch Error on {inst_name}: {e}")
            
            self.queue.put("REFRESH_TREE")

        if self.engine.abort_flag:
            self.queue.put("ABORTED_BATCH")
        else:
            # Pause or natural finish
            if self.batch_pause_request:
                self.queue.put("PAUSED_BATCH")
            else:
                self.queue.put("DONE_BATCH")

    def _run_thread(self, f_path, config, run_name):
        try:
            self.engine.log_callback = print
            self.engine.run_single_instance(f_path, config, custom_run_name=run_name)
            if self.engine.abort_flag:
                self.queue.put("ABORTED")
            else:
                self.queue.put("DONE")
        except Exception as e:
            self.queue.put(f"ERR:{e}")
            import traceback
            traceback.print_exc()
        finally:
            self.root.after(0, self.reset_ui)

    def reset_ui(self):
        self.set_control_state(running=False)
        if self.progress_win: self.progress_win.destroy()

    def stop_benchmark(self):
        self.action_stop()

    def get_ui_config(self):
        cfg = {
            "max_cycles": self.var_cycles.get(),
            "budget": self.var_budget.get(),
            "active_cap": self.var_active.get(),
            "threads": self.var_threads.get(),
            "trigger_rotation": self.var_trig_rot.get(),
            "trigger_osmosis": self.var_trig_os.get(),
            "migration_volume": self.var_mig_vol.get(), 
            "cataclysm_stagnation": self.var_trig_cata.get(), 
            "seed_method": self.var_seed.get(),
            "allow_duplicates": self.var_allow_dupes.get(),
            "debug_mode": self.var_debug.get(),
            "debug_sequences": self.var_debug_seq.get(),
            "profile_mode": self.var_profile.get(),
            "silent_mode": self.var_silent.get(), 
            "faces": {}
        }
        for f, w in self.face_widgets.items():
            p_vals = {k: v.get() for k,v in w["params"].items()}
            cfg["faces"][f] = {"solver": w["algo"].get(), "params": p_vals}
        return cfg

    def poll_queue(self):
        try:
            while True:
                m = self.queue.get_nowait()
                if m == "DONE": 
                    messagebox.showinfo("Done", "Simulation Complete")
                elif m == "ABORTED":
                    messagebox.showwarning("Aborted", "Simulation Aborted (Data Discarded).")
                elif m == "DONE_BATCH":
                    self.reset_ui()
                    self.refresh_batch_tree()
                    messagebox.showinfo("Batch Complete", "Batch Queue Finished.")
                elif m == "ABORTED_BATCH":
                    self.reset_ui()
                    self.refresh_batch_tree()
                    messagebox.showwarning("Batch Aborted", "Batch Queue Aborted.")
                elif m == "PAUSED_BATCH":
                    self.reset_ui()
                    self.refresh_batch_tree()
                    messagebox.showinfo("Batch Paused", "Batch Queue Paused.")
                elif m == "REFRESH_TREE":
                    self.refresh_batch_tree()
                elif m.startswith("INFO:"):
                    print(m) 
                elif m.startswith("ERR:"): 
                    messagebox.showerror("Error", m)
        except: pass
        finally: self.root.after(100, self.poll_queue)

    def load_replay(self):
        f = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if f: 
            try:
                with open(f) as file: 
                    data = json.load(file)
                drc_replay.ReplayWindow(self.root, data)
            except Exception as e:
                messagebox.showerror("Replay Error", f"Failed to load replay: {e}")

    def browse_root(self):
        d = filedialog.askdirectory()
        if d: 
            self.var_root.set(d)
            self.scan_benchmarks_root()
            self.refresh_batch_tree()

    def scan_benchmarks_root(self):
        r = Path(self.var_root.get())
        if r.exists():
            sizes = sorted([x.name for x in r.iterdir() if x.is_dir()], key=natural_keys)
            self.cb_size['values'] = sizes
            if sizes: 
                target_size = "50_20"
                if target_size in sizes:
                    self.cb_size.set(target_size)
                else:
                    self.cb_size.current(0)
                self.on_size_selected(None)

    def on_size_selected(self, e):
        d = Path(self.var_root.get()) / self.var_size.get()
        if d.exists():
            fs = sorted([x.name for x in d.glob("*.txt")], key=natural_keys)
            self.cb_inst['values'] = fs
            if fs: 
                target_inst = "ins_50_20_05.txt"
                if target_inst in fs:
                    self.cb_inst.set(target_inst)
                else:
                    self.cb_inst.current(0)
    
    # --- Profile Mgmt ---
    def load_profiles(self):
        self.profiles = {"Default": self.get_ui_config()}
        if os.path.exists(PRESET_FILE):
            try: 
                with open(PRESET_FILE) as f: self.profiles.update(json.load(f))
            except: pass
        self.cb_profile['values'] = list(self.profiles.keys())
        
        if "Default" in self.profiles:
            self.cb_profile.set("Default")
            self.on_profile_change(None)

    def on_profile_change(self, e):
        name = self.current_profile_name.get()
        if name not in self.profiles: return
        p = self.profiles[name]
        self.var_cycles.set(p.get("max_cycles", 100))
        self.var_budget.set(p.get("budget", 200))
        self.var_active.set(p.get("active_cap", 50))
        self.var_threads.set(p.get("threads", 8))
        self.var_trig_rot.set(p.get("trigger_rotation", 20))
        self.var_trig_os.set(p.get("trigger_osmosis", 5))
        self.var_mig_vol.set(p.get("migration_volume", 1)) 
        self.var_trig_cata.set(p.get("cataclysm_stagnation", 150))
        self.var_seed.set(p.get("seed_method", "NEH"))
        self.var_allow_dupes.set(p.get("allow_duplicates", True))
        
        self.var_debug.set(p.get("debug_mode", False))
        self.var_debug_seq.set(p.get("debug_sequences", False))
        self.var_profile.set(p.get("profile_mode", False))
        self.var_silent.set(p.get("silent_mode", False)) 
        
        f_data = p.get("faces", {})
        for f, w in self.face_widgets.items():
            if f in f_data:
                w["algo"].set(f_data[f]["solver"])
                self.refresh_params_ui(f)
                for k, v in f_data[f]["params"].items():
                    if k in w["params"]: 
                        w["params"][k].delete(0, tk.END)
                        w["params"][k].insert(0, str(v))

    def save_current_profile(self):
        name = self.current_profile_name.get()
        if name:
            self.profiles[name] = self.get_ui_config()
            with open(PRESET_FILE, 'w') as f: json.dump(self.profiles, f, indent=4)
            self.load_profiles()

    def create_profile(self):
        n = simpledialog.askstring("New", "Name:")
        if n: self.current_profile_name.set(n); self.save_current_profile()

    def delete_profile(self):
        n = self.current_profile_name.get()
        if n and n != "Default" and n in self.profiles:
            del self.profiles[n]
            with open(PRESET_FILE, 'w') as f: json.dump(self.profiles, f, indent=4)
            self.load_profiles()
            self.current_profile_name.set("Default")

if __name__ == "__main__":
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except: pass
    root = tk.Tk()
    app = DRCLauncher(root)
    root.mainloop()