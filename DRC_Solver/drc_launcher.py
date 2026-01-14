import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import threading
import queue
import json
import os
import datetime
import re
from pathlib import Path

# Architecture Imports
import drc_fast as core
import drc_engine as engine
import drc_replay

# Path Configuration
DEFAULT_BENCHMARK_ROOT = Path(__file__).parent.parent / "Benchmarks" / "Taillard"
PRESET_FILE = "drc_profiles.json"

def natural_keys(text):
    """Sorts strings with embedded numbers naturally."""
    return [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', text)]

class DRCLauncher:
    def __init__(self, root):
        self.root = root
        self.root.title("Deep Rubik's Studio - Fast Edition")
        self.root.geometry("750x980") 
        
        self.engine = engine.DRCEngine(log_callback=self.dummy_log)
        self.heuristic_registry = core.get_heuristic_metadata()
        self.profiles = {}
        self.current_profile_name = tk.StringVar()
        
        self.setup_master_layout()
        self.load_profiles()
        self.scan_benchmarks_root()
        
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
        
        self.tabs.add(self.tab_main, text="  Configuration (Main)  ")
        self.tabs.add(self.tab_logic, text="  Advanced Manager  ")
        
        self._build_main_tab()
        self._build_manager_tab()

        # 3. FOOTER
        bot = ttk.Frame(self.root, padding=10)
        bot.pack(side="bottom", fill='x')
        self.btn_replay = ttk.Button(bot, text="👁 WATCH REPLAY (LOAD JSON)", command=self.load_replay)
        self.btn_replay.pack(fill='x', pady=5)
        
        r = ttk.Frame(bot); r.pack(fill='x')
        self.btn_run = ttk.Button(r, text="▶ START SIMULATION", style="Big.TButton", command=self.start_calc)
        self.btn_run.pack(side='left', fill='x', expand=True)
        self.btn_stop = ttk.Button(r, text="⏹ STOP", command=self.stop_benchmark, state='disabled')
        self.btn_stop.pack(side='left', fill='x', padx=(5,0))
        
        s = ttk.Style()
        s.configure('Big.TButton', font=('Segoe UI', 10, 'bold'))
        
        self.root.bind('<Escape>', lambda e: self.stop_benchmark())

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
        ttk.Label(f3, text="   (Uncheck to force unique individuals. Improves diversity but creates selection pressure.)", 
                  font=("Segoe UI", 8, "italic"), foreground="gray").pack(anchor='w', padx=10)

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
        size = self.var_size.get(); inst = self.var_inst.get()
        if not size or not inst: return messagebox.showerror("Error", "Select Instance")
        f_path = Path(self.var_root.get()) / size / inst
        if not f_path.exists(): return messagebox.showerror("Error", "File not found")

        run_name = simpledialog.askstring("Run ID", "Run Name:", initialvalue=f"{Path(inst).stem}_{datetime.datetime.now().strftime('%H%M')}")
        if not run_name: return 

        self.btn_run.config(state='disabled'); self.btn_stop.config(state='normal')
        self.progress_win = tk.Toplevel(self.root)
        self.progress_win.title("Working...")
        ttk.Label(self.progress_win, text="Initializing Deep Rubik's Core...").pack(pady=20, padx=20)
        
        cfg = self.get_ui_config()
        threading.Thread(target=self._run_thread, args=(str(f_path), cfg, run_name), daemon=True).start()

    def _run_thread(self, f_path, config, run_name):
        try:
            self.engine.log_callback = print
            self.engine.run_single_instance(f_path, config, custom_run_name=run_name)
            self.queue.put("DONE")
        except Exception as e:
            self.queue.put(f"ERR:{e}")
            import traceback
            traceback.print_exc()
        finally:
            self.root.after(0, self.reset_ui)

    def reset_ui(self):
        self.btn_run.config(state='normal'); self.btn_stop.config(state='disabled')
        if self.progress_win: self.progress_win.destroy()

    def stop_benchmark(self):
        self.engine.stop_flag = True
        self.btn_stop.config(text="Stopping...", state='disabled')

    def get_ui_config(self):
        cfg = {
            "max_cycles": self.var_cycles.get(),
            "budget": self.var_budget.get(),
            "active_cap": self.var_active.get(),
            "threads": self.var_threads.get(),
            "trigger_rotation": self.var_trig_rot.get(),
            "trigger_osmosis": self.var_trig_os.get(),
            "seed_method": self.var_seed.get(),
            "allow_duplicates": self.var_allow_dupes.get(),
            "faces": {}
        }
        for f, w in self.face_widgets.items():
            p_vals = {k: v.get() for k,v in w["params"].items()}
            cfg["faces"][f] = {"solver": w["algo"].get(), "params": p_vals}
        return cfg

    # --- Boilerplate Helpers ---
    def poll_queue(self):
        try:
            while True:
                m = self.queue.get_nowait()
                if m == "DONE": messagebox.showinfo("Done", "Simulation Complete")
                elif m.startswith("ERR:"): messagebox.showerror("Error", m)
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
        if d: self.var_root.set(d); self.scan_benchmarks_root()

    def scan_benchmarks_root(self):
        r = Path(self.var_root.get())
        if r.exists():
            sizes = sorted([x.name for x in r.iterdir() if x.is_dir()], key=natural_keys)
            self.cb_size['values'] = sizes
            if sizes: 
                # [CHANGE] Auto-select 50_20 if present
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
                # [CHANGE] Auto-select ins_50_20_05.txt if present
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
        self.var_seed.set(p.get("seed_method", "NEH"))
        self.var_allow_dupes.set(p.get("allow_duplicates", True))
        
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