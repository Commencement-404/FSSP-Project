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
import drc_core as core
import drc_engine as engine
import drc_replay

# Go up two levels: DRC_Solver -> FSSP -> Benchmarks
DEFAULT_BENCHMARK_ROOT = Path(__file__).parent.parent / "Benchmarks" / "Taillard"
PRESET_FILE = "drc_profiles.json"

def natural_keys(text):
    return [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', text)]

class DRCLauncher:
    def __init__(self, root):
        self.root = root
        self.root.title("Deep Rubik's Studio - Launcher")
        self.root.geometry("680x950") # Slightly wider for the merged view
        
        self.engine = engine.DRCEngine(log_callback=self.dummy_log)
        self.heuristic_registry = core.get_heuristic_metadata()
        self.profiles = {}
        self.current_profile_name = tk.StringVar()
        
        # --- UI CONSTRUCTION ---
        self.setup_master_layout()
        
        # --- INITIALIZATION ---
        self.load_profiles()
        self.scan_benchmarks_root()
        
        self.queue = queue.Queue()
        self.progress_win = None
        self.root.after(100, self.poll_queue)

    def dummy_log(self, msg): pass

    def setup_master_layout(self):
        # 1. FIXED HEADER: PROFILES
        pf_frame = ttk.LabelFrame(self.root, text=" 0. Profiles (Master Control) ", padding=10)
        pf_frame.pack(side="top", fill='x', padx=10, pady=5)
        
        r0 = ttk.Frame(pf_frame); r0.pack(fill='x')
        self.cb_profile = ttk.Combobox(r0, textvariable=self.current_profile_name, state="readonly", width=20)
        self.cb_profile.pack(side='left', padx=5)
        self.cb_profile.bind("<<ComboboxSelected>>", self.on_profile_change)
        
        ttk.Button(r0, text="💾 Save", command=self.save_current_profile).pack(side='left', padx=2)
        ttk.Button(r0, text="➕ New", command=self.create_profile).pack(side='left', padx=2)
        ttk.Button(r0, text="🗑️ Delete", command=self.delete_profile).pack(side='left', padx=2)

        # 2. TABBED INTERFACE (Merged Layout)
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(side="top", fill='both', expand=True, padx=10, pady=5)
        
        # Define Tabs
        self.tab_main = ttk.Frame(self.tabs, padding=10)
        self.tab_logic = ttk.Frame(self.tabs, padding=10)
        
        self.tabs.add(self.tab_main, text="  🛠️ Simulation Setup (Main)  ")
        self.tabs.add(self.tab_logic, text="  🧠 Deep Architecture (Advanced)  ")
        
        # Fill Tabs
        self._build_main_tab()   # Merged: Benchmark + Settings + Faces
        self._build_logic_tab()  # Deep Logic parameters

        # 3. FIXED FOOTER: ACTIONS
        act_frame = ttk.Frame(self.root, padding=10)
        act_frame.pack(side="bottom", fill='x', pady=5)
        
        self.btn_replay = ttk.Button(act_frame, text="👁 WATCH REPLAY (LOAD JSON)", command=self.load_replay)
        self.btn_replay.pack(side="bottom", fill='x', pady=(5, 0))

        btn_row = ttk.Frame(act_frame)
        btn_row.pack(side="bottom", fill='x', expand=True)
        
        self.btn_run = ttk.Button(btn_row, text="▶ CALCULATE (RUN)", style="Big.TButton", command=self.start_calc)
        self.btn_run.pack(side='left', fill='x', expand=True, ipady=8, padx=(0, 2))
        
        self.btn_stop = ttk.Button(btn_row, text="⏹ STOP (ESC)", command=self.stop_benchmark, state='disabled')
        self.btn_stop.pack(side='left', fill='x', ipady=8, padx=(2, 0))

        self.root.bind('<Escape>', lambda e: self.stop_benchmark())

    # --- TAB 1: MAIN (Merged) ---
    def _build_main_tab(self):
        # A. Benchmark Section
        bf = ttk.LabelFrame(self.tab_main, text=" 1. Benchmark Instance ", padding=10)
        bf.pack(fill='x', pady=5)
        
        r1 = ttk.Frame(bf); r1.pack(fill='x', pady=2)
        self.var_root = tk.StringVar(value=str(DEFAULT_BENCHMARK_ROOT))
        ttk.Entry(r1, textvariable=self.var_root).pack(side='left', fill='x', expand=True)
        ttk.Button(r1, text="📂", width=3, command=self.browse_root).pack(side='left', padx=(5,0))
        
        r2 = ttk.Frame(bf); r2.pack(fill='x', pady=5)
        ttk.Label(r2, text="Size:").pack(side='left')
        self.var_size = tk.StringVar(); self.var_inst = tk.StringVar()
        self.cb_size = ttk.Combobox(r2, textvariable=self.var_size, state="readonly", width=10)
        self.cb_size.pack(side='left', padx=5)
        self.cb_size.bind("<<ComboboxSelected>>", self.on_size_selected)
        
        ttk.Label(r2, text="File:").pack(side='left', padx=(10,0))
        self.cb_inst = ttk.Combobox(r2, textvariable=self.var_inst, state="readonly", width=25)
        self.cb_inst.pack(side='left', fill='x', expand=True, padx=5)

        # B. Basic Settings
        gf = ttk.LabelFrame(self.tab_main, text=" 2. Basic Parameters ", padding=10)
        gf.pack(fill='x', pady=5)
        
        gr1 = ttk.Frame(gf); gr1.pack(fill='x')
        ttk.Label(gr1, text="Max Cycles:", width=12).pack(side='left')
        self.var_cycles = tk.IntVar(value=100)
        ttk.Spinbox(gr1, textvariable=self.var_cycles, from_=10, to=10000, width=8).pack(side='left')
        
        ttk.Label(gr1, text="Budget/Tick:", width=12).pack(side='left', padx=(20, 0))
        self.var_budget = tk.IntVar(value=500)
        ttk.Spinbox(gr1, textvariable=self.var_budget, from_=50, to=5000, width=8).pack(side='left')

        ttk.Label(gr1, text="Seeding:", width=10).pack(side='left', padx=(20, 0))
        self.var_seed = tk.StringVar(value="NEH")
        ttk.Combobox(gr1, textvariable=self.var_seed, values=["NEH", "RANDOM"], width=8).pack(side='left')

        # C. Hyper-Heuristics (Face Grid)
        ff = ttk.LabelFrame(self.tab_main, text=" 3. Hyper-Heuristic Face Grid ", padding=5)
        ff.pack(fill='both', expand=True, pady=10)
        ff.columnconfigure((0,1,2), weight=1)
        # We allow rows to expand slightly to fill vertical space if resized
        ff.rowconfigure((0,1), weight=1)
        
        faces_layout = [
            ('FRONT', 0, 0, '#ffcccc'), ('BACK', 0, 1, '#ffcc99'), ('UP', 0, 2, '#ffffcc'),
            ('DOWN',  1, 0, '#ccffcc'), ('LEFT', 1, 1, '#ccffff'), ('RIGHT',1, 2, '#e6ccff')
        ]
        
        self.face_widgets = {}
        for name, r, c, color in faces_layout:
            f_cont = tk.Frame(ff, bg="white", bd=1, relief="solid")
            f_cont.grid(row=r, column=c, sticky="nsew", padx=4, pady=4)
            
            tk.Label(f_cont, text=f" {name} ", bg=color, font=("Segoe UI", 9, "bold"), anchor="w").pack(fill='x')
            
            inner = ttk.Frame(f_cont, padding=5); inner.pack(fill='both', expand=True)
            v = tk.StringVar(value="GASolver")
            cb = ttk.Combobox(inner, textvariable=v, values=list(self.heuristic_registry.keys()), state="readonly")
            cb.pack(fill='x', pady=(0, 2))
            
            p = ttk.Frame(inner); p.pack(fill='both', expand=True)
            self.face_widgets[name] = {"algo": v, "p_frame": p, "params": {}}
            
            cb.bind("<<ComboboxSelected>>", lambda e, n=name: self.refresh_params_ui(n))
            self.refresh_params_ui(name)

    # --- TAB 2: DEEP LOGIC ---
    def _build_logic_tab(self):
        adv = ttk.LabelFrame(self.tab_logic, text=" Architecture & Logic Gating ", padding=15)
        adv.pack(fill='both', expand=True)
        
        # 1. Hardware & Pop
        f1 = ttk.LabelFrame(adv, text=" Hardware & Population ", padding=5)
        f1.pack(fill='x', pady=5)
        
        r1 = ttk.Frame(f1); r1.pack(fill='x', pady=2)
        ttk.Label(r1, text="CPU Threads:", width=15).pack(side='left')
        self.var_threads = tk.IntVar(value=8)
        ttk.Spinbox(r1, textvariable=self.var_threads, from_=1, to=64, width=6).pack(side='left')
        
        ttk.Label(r1, text="Active Cap:", width=15).pack(side='left', padx=(20,0))
        self.var_active = tk.IntVar(value=20)
        ttk.Spinbox(r1, textvariable=self.var_active, from_=5, to=100, width=6).pack(side='left')
        
        r2 = ttk.Frame(f1); r2.pack(fill='x', pady=2)
        ttk.Label(r2, text="Shadow Cap:", width=15).pack(side='left')
        self.var_shadow = tk.IntVar(value=200)
        ttk.Spinbox(r2, textvariable=self.var_shadow, from_=50, to=5000, width=6).pack(side='left')

        # 2. Logic Triggers
        f2 = ttk.LabelFrame(adv, text=" Logic Gating (Stagnation Cycles) ", padding=5)
        f2.pack(fill='x', pady=10)
        
        r3 = ttk.Frame(f2); r3.pack(fill='x', pady=2)
        ttk.Label(r3, text="Osmosis (L1):", width=15).pack(side='left')
        self.var_trig_os = tk.IntVar(value=5)
        ttk.Spinbox(r3, textvariable=self.var_trig_os, from_=1, to=50, width=6).pack(side='left')
        
        ttk.Label(r3, text="Shadow (L2):", width=15).pack(side='left', padx=(20,0))
        self.var_trig_sh = tk.IntVar(value=10)
        ttk.Spinbox(r3, textvariable=self.var_trig_sh, from_=1, to=100, width=6).pack(side='left')
        
        r4 = ttk.Frame(f2); r4.pack(fill='x', pady=2)
        ttk.Label(r4, text="Rotation (L3):", width=15).pack(side='left')
        self.var_trig_rot = tk.IntVar(value=20)
        ttk.Spinbox(r4, textvariable=self.var_trig_rot, from_=1, to=100, width=6).pack(side='left')
        
        ttk.Label(r4, text="Doomsday (L4):", width=15).pack(side='left', padx=(20,0))
        self.var_doom = tk.IntVar(value=100)
        ttk.Spinbox(r4, textvariable=self.var_doom, from_=50, to=5000, width=6).pack(side='left')

        # 3. Chaos & Diversity
        f3 = ttk.LabelFrame(adv, text=" Chaos & Evolution ", padding=5)
        f3.pack(fill='x', pady=5)
        
        r5 = ttk.Frame(f3); r5.pack(fill='x', pady=2)
        ttk.Label(r5, text="Diversity Thresh:", width=15).pack(side='left')
        self.var_div = tk.DoubleVar(value=0.4)
        ttk.Spinbox(r5, textvariable=self.var_div, from_=0.1, to=1.0, increment=0.1, format="%.2f", width=6).pack(side='left')
        
        ttk.Label(r5, text="Inbreed Limit:", width=15).pack(side='left', padx=(20,0))
        self.var_inbreed = tk.IntVar(value=5)
        ttk.Spinbox(r5, textvariable=self.var_inbreed, from_=2, to=20, width=6).pack(side='left')

        r6 = ttk.Frame(f3); r6.pack(fill='x', pady=2)
        ttk.Label(r6, text="Entropy Chance:", width=15).pack(side='left')
        self.var_entropy = tk.DoubleVar(value=0.10)
        ttk.Spinbox(r6, textvariable=self.var_entropy, from_=0.0, to=1.0, increment=0.01, format="%.2f", width=6).pack(side='left')

    # --- LOGIC HANDLERS ---
    def start_calc(self):
        size = self.var_size.get(); inst = self.var_inst.get()
        if not size or not inst: return messagebox.showerror("Error", "Select Instance")
        f_path = Path(self.var_root.get()) / size / inst
        if not f_path.exists(): return messagebox.showerror("Error", f"File not found: {f_path}")

        inst_clean = Path(inst).stem
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        default_run_name = f"{inst_clean}_{ts}"

        run_name = simpledialog.askstring("Run ID", "Enter a name for this run:", 
                                          initialvalue=default_run_name, parent=self.root)
        if not run_name: return 

        self.btn_run.config(state='disabled')
        self.btn_stop.config(state='normal')

        self.progress_win = tk.Toplevel(self.root)
        self.progress_win.title("Working...")
        self.progress_win.geometry("300x120")
        ttk.Label(self.progress_win, text=f"Running: {run_name}", font=("Arial", 11)).pack(pady=10)
        ttk.Label(self.progress_win, text="Press ESC or STOP to finish early.", font=("Arial", 9, "italic")).pack()
        self.prog_bar = ttk.Progressbar(self.progress_win, mode='indeterminate'); self.prog_bar.pack(fill='x', padx=20, pady=10)
        self.prog_bar.start(15)
        
        config = self.get_ui_config()
        threading.Thread(target=self._run_thread, args=(str(f_path), config, run_name), daemon=True).start()

    def _run_thread(self, f_path, config, run_name):
        try:
            self.engine.log_callback = print
            self.engine.run_single_instance(f_path, config, custom_run_name=run_name)
            self.queue.put("DONE_CALC")
        except Exception as e:
            self.queue.put(f"ERROR: {str(e)}")
        finally:
            self.root.after(0, self.reset_ui_state)

    def reset_ui_state(self):
        self.btn_run.config(state='normal')
        self.btn_stop.config(text="⏹ STOP (ESC)", state='disabled')
        self.engine.stop_flag = False
        
    def stop_benchmark(self):
        if self.engine:
            print("\n[USER] Stop requested... waiting for cycle to finish.")
            self.engine.stop_flag = True
            self.btn_stop.config(text="Stopping...", state='disabled')

    def load_replay(self):
        f = filedialog.askopenfilename(filetypes=[("JSON Result", "*.json")])
        if not f: return
        try:
            with open(f, 'r') as file: data = json.load(file)
            drc_replay.ReplayWindow(self.root, data)
        except Exception as e:
            messagebox.showerror("Load Error", str(e))

    def poll_queue(self):
        try:
            while True:
                msg = self.queue.get_nowait()
                if msg == "DONE_CALC":
                    if self.progress_win: self.progress_win.destroy()
                    messagebox.showinfo("Success", "Calculation Complete!\n\nCheck terminal for details.")
                elif isinstance(msg, str) and msg.startswith("ERROR:"):
                    if self.progress_win: self.progress_win.destroy()
                    messagebox.showerror("Failed", f"{msg}")
        except queue.Empty: pass
        finally: self.root.after(100, self.poll_queue)

    def get_ui_config(self):
        cfg = {
            "max_cycles": self.var_cycles.get(), 
            "budget": self.var_budget.get(), 
            "seed_method": self.var_seed.get(), 
            "cataclysm_trigger": self.var_doom.get(),
            "diversity_threshold": self.var_div.get(),
            "shadow_cap": self.var_shadow.get(),
            # [NEW PARAMETERS]
            "active_cap": self.var_active.get(),
            "threads": self.var_threads.get(),
            "entropy_chance": self.var_entropy.get(),
            "inbreeding_limit": self.var_inbreed.get(),
            # Triggers
            "trigger_osmosis": self.var_trig_os.get(),
            "trigger_shadow": self.var_trig_sh.get(),
            "trigger_rotation": self.var_trig_rot.get(),
            "faces": {}
        }
        for f, w in self.face_widgets.items():
            cfg["faces"][f] = {"solver": w["algo"].get(), "params": {k: v.get() for k,v in w["params"].items()}}
        return cfg

    def refresh_params_ui(self, face_name):
        w = self.face_widgets[face_name]
        algo = w["algo"].get()
        frame = w["p_frame"]
        for c in frame.winfo_children(): c.destroy()
        w["params"] = {}
        if algo not in self.heuristic_registry: return
        for i, (p, d) in enumerate(self.heuristic_registry[algo]["params"].items()):
            tk.Label(frame, text=f"{p}:", font=("Segoe UI", 9)).grid(row=i, column=0, sticky='e', padx=2, pady=2)
            e = tk.Entry(frame, width=10, font=("Segoe UI", 9))
            e.insert(0, str(d))
            e.grid(row=i, column=1, sticky='w', padx=2, pady=2)
            w["params"][p] = e

    def load_profiles(self):
        factory_default = self.get_ui_config()
        self.profiles = {"Default": factory_default}
        
        if os.path.exists(PRESET_FILE):
            try: 
                with open(PRESET_FILE) as f: 
                    self.profiles.update(json.load(f))
            except Exception as e: 
                print(f"Error loading profiles: {e}")
                
        self.cb_profile['values'] = list(self.profiles.keys())
        self.cb_profile.set("Default")
        self.on_profile_change(None)

    def on_profile_change(self, event):
        name = self.current_profile_name.get()
        if name not in self.profiles: return
        data = self.profiles[name]
        self.var_cycles.set(data.get("max_cycles", 100))
        self.var_budget.set(data.get("budget", 500)) 
        self.var_seed.set(data.get("seed_method", "NEH"))
        self.var_doom.set(data.get("cataclysm_trigger", 100))
        self.var_div.set(data.get("diversity_threshold", 0.4))
        self.var_shadow.set(data.get("shadow_cap", 200))
        
        # Load New Params
        self.var_active.set(data.get("active_cap", 20))
        self.var_threads.set(data.get("threads", 8))
        self.var_entropy.set(data.get("entropy_chance", 0.10))
        self.var_inbreed.set(data.get("inbreeding_limit", 5))
        self.var_trig_os.set(data.get("trigger_osmosis", 5))
        self.var_trig_sh.set(data.get("trigger_shadow", 10))
        self.var_trig_rot.set(data.get("trigger_rotation", 20))

        faces_data = data.get("faces", {})
        for face_name, widgets in self.face_widgets.items():
            if face_name in faces_data:
                settings = faces_data[face_name]
                widgets["algo"].set(settings.get("solver", "GASolver"))
                self.refresh_params_ui(face_name)
                saved_params = settings.get("params", {})
                for p_key, entry in widgets["params"].items():
                    if p_key in saved_params:
                        entry.delete(0, tk.END)
                        entry.insert(0, str(saved_params[p_key]))

    def save_current_profile(self):
        name = self.current_profile_name.get()
        if not name: return
        self.profiles[name] = self.get_ui_config()
        try:
            with open(PRESET_FILE, 'w') as f: json.dump(self.profiles, f, indent=4)
            messagebox.showinfo("Saved", f"Profile '{name}' saved.")
            if name not in self.cb_profile['values']:
                self.cb_profile['values'] = list(self.profiles.keys())
        except Exception as e:
            messagebox.showerror("Error", str(e))
    
    def create_profile(self):
        name = simpledialog.askstring("New Profile", "Profile Name:")
        if name:
            self.current_profile_name.set(name)
            self.save_current_profile()

    def delete_profile(self):
        name = self.current_profile_name.get()
        if not name: return
        if name == "Default": 
            messagebox.showwarning("Error", "Cannot delete 'Default' profile.")
            return
        if messagebox.askyesno("Confirm Delete", f"Delete '{name}'?"):
            if name in self.profiles:
                del self.profiles[name]
                try: 
                    with open(PRESET_FILE, 'w') as f: 
                        json.dump(self.profiles, f, indent=4)
                except Exception as e: print(f"Error saving profiles: {e}")
                self.cb_profile['values'] = list(self.profiles.keys())
                self.cb_profile.set("Default")
                self.on_profile_change(None)

    def browse_root(self):
        d = filedialog.askdirectory()
        if d: 
            self.var_root.set(d)
            self.scan_benchmarks_root()
            
    def scan_benchmarks_root(self):
        root = Path(self.var_root.get())
        if root.exists():
            sizes = sorted([d.name for d in root.iterdir() if d.is_dir()], key=natural_keys)
            self.cb_size['values'] = sizes
            if sizes:
                self.cb_size.current(0)
                self.on_size_selected(None)
            else:
                self.cb_size.set('')
                self.cb_inst.set('')

    def on_size_selected(self, e):
        d = Path(self.var_root.get()) / self.var_size.get()
        if d.exists():
            files = sorted([f.name for f in d.glob("*.txt")], key=natural_keys)
            self.cb_inst['values'] = files
            if files: self.cb_inst.current(0)

if __name__ == "__main__":
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except: pass
    root = tk.Tk()
    app = DRCLauncher(root)
    root.mainloop()