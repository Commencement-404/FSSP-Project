import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog, scrolledtext
import threading
import queue
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import os
import json
import time
import datetime
import re
from pathlib import Path

# Import Architecture
import drc_core as core
import drc_engine as engine

# Go up two levels: DRC_Solver -> FSSP -> Benchmarks
# Adjust this path if your folder structure is different
DEFAULT_BENCHMARK_ROOT = Path(__file__).parent.parent / "Benchmarks" / "Taillard"
PRESET_FILE = "drc_profiles.json"

# ------------------------------------------------------------------
# HELPER: NATURAL SORTING
# ------------------------------------------------------------------
def natural_keys(text):
    return [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', text)]

# ------------------------------------------------------------------
# CLASS: REPLAY / VISUALIZER WINDOW
# ------------------------------------------------------------------
class ReplayWindow(tk.Toplevel):
    def __init__(self, master, json_data):
        super().__init__(master)
        instance_name = json_data.get('metadata', {}).get('instance', 'Unknown')
        run_id = json_data.get('metadata', {}).get('run_id', '')
        title = f"DRC Replay Studio | {instance_name}"
        if run_id: title += f" [{run_id}]"
        self.title(title)
        self.geometry("1400x900")
        
        self.data = json_data
        self.trajectory = json_data.get('trajectory', [])
        self.config = json_data.get('config', {})
        self.max_frame = len(self.trajectory) - 1
        self.current_frame = 0
        self.is_playing = False
        self.target_val = json_data.get('metadata', {}).get('target_ub', 0)
        
        self.logs_map = self.precompute_logs()
        
        if not self.trajectory:
            messagebox.showerror("Error", "No trajectory data found in this result file.")
            self.destroy()
            return

        self.setup_ui()
        self.plot_static_elements()
        self.show_frame(0)

    def precompute_logs(self):
        logs = {} 
        header = []
        header.append("-" * 65)
        inst = self.data.get('metadata', {}).get('instance', 'Unknown')
        header.append(f"DEEP RUBIK SOLVER | Replay: {inst}")
        tgt = self.target_val
        header.append(f"Target (Taillard UB): {tgt}")
        budget = self.config.get('budget', 500)
        cycles = self.config.get('max_cycles', 100)
        header.append(f"Budget: {budget} | Cycles: {cycles}")
        
        # Log Advanced Configs if present
        cataclysm = self.config.get('cataclysm_trigger', 100)
        diversity = self.config.get('diversity_threshold', 0.4)
        header.append(f"Doomsday: {cataclysm} | Diversity: {diversity}")
        
        header.append("")
        header.append("-" * 20 + " FACE CONFIGURATION " + "-" * 25)
        faces = self.config.get('faces', {})
        face_order = ["FRONT", "BACK", "UP", "DOWN", "LEFT", "RIGHT"]
        for i, face in enumerate(face_order):
            cfg = faces.get(face, {})
            algo = cfg.get('solver', 'N/A').replace("Solver", "")
            header.append(f"[{face:<5}] Algo: {algo:<12} | Priority: {i+1}")
        header.append("-" * 65)
        header.append("")
        logs[0] = header

        prev_best = float('inf')
        prev_time = 0.0
        last_cycle = 0
        
        for point in self.trajectory:
            cycle = point['cycle']
            last_cycle = cycle
            mksp = point['makespan']
            avg = point.get('avg', mksp)
            rot = point.get('rotation', False)
            curr_time = point.get('timestamp', 0.0)
            dt = max(0.01, curr_time - prev_time)
            prev_time = curr_time
            
            msgs = []
            gap_str = "N/A"
            if self.target_val > 0:
                gap = ((mksp - self.target_val) / self.target_val) * 100
                gap_str = f"+{gap:.2f}%"

            if mksp < prev_best:
                snapshot = point.get('snapshot', {})
                origin = "Unknown"
                active_solvers = "Unknown"
                for k, v in snapshot.items():
                    if isinstance(v, dict) and v.get('fitness') == mksp:
                        origin = k
                        active_solvers = v.get('solvers', ['Unknown'])
                        break
                msgs.append("")
                msgs.append("★" * 58)
                msgs.append(f" NEW GLOBAL BEST FOUND AT CYCLE {cycle}")
                msgs.append(f" Makespan: {mksp}")
                msgs.append(f" Origin Cubie: {origin}")
                msgs.append(f" Active Solvers: {active_solvers}")
                msgs.append("★" * 58)
                msgs.append("")
                prev_best = mksp
            
            div_score = point.get('global_div', 0.0)
            msgs.append(f"Cycle {cycle:03d} | Best: {int(mksp)} | Avg: {avg:.1f} | Gap: {gap_str} | Div: {div_score:.2f} | Time: {dt:.2f}s")
            
            if rot:
                msgs.append("     >>> [!] Face Rotation / Seismic Event")
            logs[cycle] = msgs

        final = self.data.get('final_result', {})
        best_mksp = final.get('makespan', prev_best)
        best_seq = final.get('sequence', [])
        gap_pct = final.get('gap_pct', 0.0)
        final_msgs = []
        final_msgs.append("")
        final_msgs.append("=" * 30)
        final_msgs.append("FINAL RESULTS")
        final_msgs.append(f"Target: {self.target_val}")
        final_msgs.append(f"Best Result: {best_mksp}")
        final_msgs.append(f"Gap = {gap_pct:.2f}%")
        final_msgs.append("")
        final_msgs.append("Best Sequence Found:")
        final_msgs.append(str(best_seq))
        final_msgs.append("=" * 30)
        
        if last_cycle > 0:
            if last_cycle not in logs: logs[last_cycle] = []
            logs[last_cycle].extend(final_msgs)
        return logs

    def setup_ui(self):
        # --- 1. Control Frame (Bottom) ---
        ctrl_frame = ttk.Frame(self, padding=5)
        ctrl_frame.pack(fill='x', side='bottom')
        self.btn_rewind = ttk.Button(ctrl_frame, text="⏪ Rewind", command=self.rewind)
        self.btn_rewind.pack(side='left', padx=2)
        self.btn_play = ttk.Button(ctrl_frame, text="▶ Play", command=self.toggle_play)
        self.btn_play.pack(side='left', padx=2)
        
        # View Mode Selector
        ttk.Label(ctrl_frame, text="View:").pack(side='left', padx=(15, 2))
        self.var_view_mode = tk.StringVar(value="Fitness (Rel)")
        self.cb_view = ttk.Combobox(ctrl_frame, textvariable=self.var_view_mode, 
                                    values=["Fitness (Rel)", "Stagnation (Age)", "Genetic Tension (Spread)"], 
                                    state="readonly", width=18)
        self.cb_view.pack(side='left', padx=2)
        self.cb_view.bind("<<ComboboxSelected>>", lambda e: self.show_frame(self.current_frame))

        ttk.Label(ctrl_frame, text="Frame:").pack(side='left', padx=(10,0))
        self.var_slider = tk.IntVar(value=0)
        self.slider = ttk.Scale(ctrl_frame, from_=0, to=self.max_frame, orient='horizontal', variable=self.var_slider, command=self.on_slider_drag)
        self.slider.pack(side='left', fill='x', expand=True, padx=5)
        
        ttk.Label(ctrl_frame, text="Speed:").pack(side='left')
        self.var_speed = tk.IntVar(value=100) 
        def update_speed_lbl(val): self.lbl_speed_val.config(text=f"{int(float(val))} ms")
        self.speed_scale = ttk.Scale(ctrl_frame, from_=10, to=1000, variable=self.var_speed, command=update_speed_lbl, length=100)
        self.speed_scale.pack(side='left', padx=2)
        self.lbl_speed_val = ttk.Label(ctrl_frame, text="100 ms", width=6)
        self.lbl_speed_val.pack(side='left')

        # --- 2. Main Split (Top vs Bottom) ---
        main_pane = ttk.PanedWindow(self, orient=tk.VERTICAL)
        main_pane.pack(fill='both', expand=True)
        
        # --- 3. Top Row: Graph (Left) | Terminal (Right) ---
        top_pane = ttk.PanedWindow(main_pane, orient=tk.HORIZONTAL)
        main_pane.add(top_pane, weight=2)
        
        # Graph Area
        self.frame_graph = ttk.Frame(top_pane)
        top_pane.add(self.frame_graph, weight=3) # Graph takes 75%
        self.fig_graph = plt.Figure(figsize=(8, 4), dpi=100)
        self.ax_graph = self.fig_graph.add_subplot(111)
        self.can_graph = FigureCanvasTkAgg(self.fig_graph, master=self.frame_graph)
        self.can_graph.get_tk_widget().pack(fill='both', expand=True)

        # Terminal Area
        self.frame_term = ttk.LabelFrame(top_pane, text=" Replay Log ", padding=5)
        top_pane.add(self.frame_term, weight=1) # Term takes 25%
        self.term = scrolledtext.ScrolledText(self.frame_term, state='disabled', bg="#1e1e1e", fg="#00ff00", font=("Consolas", 9))
        self.term.pack(fill='both', expand=True)
        
        # Copy Context Menu
        self.context_menu = tk.Menu(self.frame_term, tearoff=0)
        self.context_menu.add_command(label="Copy", command=self.copy_selection)
        self.term.bind("<Button-3>", lambda e: self.context_menu.tk_popup(e.x_root, e.y_root))

        # --- 4. Bottom Row: 3 Heatmaps ---
        bot_frame = ttk.Frame(main_pane)
        main_pane.add(bot_frame, weight=1)
        
        self.fig_heat = plt.Figure(figsize=(10, 3), dpi=100)
        gs = self.fig_heat.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.1])
        self.ax_slices = [self.fig_heat.add_subplot(gs[0, i]) for i in range(3)]
        self.ax_cbar = self.fig_heat.add_subplot(gs[0, 3])
        titles = ["Front (Z=0)", "Middle (Z=1)", "Back (Z=2)"]
        self.imgs = []
        for i, ax in enumerate(self.ax_slices):
            ax.set_title(titles[i], fontsize=9)
            ax.axis('off')
            self.imgs.append(ax.imshow(np.zeros((3,3)), cmap='viridis', vmin=0, vmax=1))
        self.cbar = self.fig_heat.colorbar(self.imgs[2], cax=self.ax_cbar)
        self.can_heat = FigureCanvasTkAgg(self.fig_heat, master=bot_frame)
        self.can_heat.get_tk_widget().pack(fill='both', expand=True)

    def copy_selection(self):
        try:
            sel = self.term.get(tk.SEL_FIRST, tk.SEL_LAST)
            self.clipboard_clear()
            self.clipboard_append(sel)
        except: pass

    def plot_static_elements(self):
        cycles = [t['cycle'] for t in self.trajectory]
        bests = [t['makespan'] for t in self.trajectory]
        avgs = [t.get('avg', t['makespan']) for t in self.trajectory]
        
        self.ax_graph.clear()
        self.ax_graph.grid(True, linestyle='--', alpha=0.3)
        self.ax_graph.set_xlabel("Cycle")
        self.ax_graph.set_ylabel("Makespan")
        
        if self.target_val > 0:
            self.ax_graph.axhline(self.target_val, color='green', linestyle='--', linewidth=1, label=f"Target ({self.target_val})")
            hit_idx = next((i for i, x in enumerate(bests) if x <= self.target_val), None)
            if hit_idx is not None:
                self.ax_graph.plot(cycles[hit_idx], bests[hit_idx], 'r*', markersize=15, label="Target Hit", zorder=10)

        rotations = [t['cycle'] for t in self.trajectory if t.get('rotation', False)]
        if rotations:
            self.ax_graph.vlines(x=rotations, ymin=min(bests), ymax=max(avgs), colors='purple', linestyles=':', alpha=0.6, label='Rotation/Seismic')

        self.ax_graph.plot(cycles, avgs, color='orange', alpha=0.2)
        self.ax_graph.plot(cycles, bests, color='blue', alpha=0.2)
        self.line_avg, = self.ax_graph.plot([], [], 'orange', label='Pop Avg', linewidth=1.5)
        self.line_best, = self.ax_graph.plot([], [], 'blue', label='Global Best', linewidth=2)
        self.line_cursor = self.ax_graph.axvline(0, color='gray', linestyle=':')
        self.ax_graph.legend(loc='upper right')

    def toggle_play(self):
        self.is_playing = not self.is_playing
        self.btn_play.config(text="⏸ Pause" if self.is_playing else "▶ Play")
        if self.is_playing: self.play_loop()

    def rewind(self):
        self.is_playing = False
        self.btn_play.config(text="▶ Play")
        self.current_frame = 0
        self.var_slider.set(0)
        self.show_frame(0)

    def play_loop(self):
        if not self.is_playing: return
        if self.current_frame < self.max_frame:
            self.current_frame += 1
            self.var_slider.set(self.current_frame)
            self.show_frame(self.current_frame)
            delay = int(self.speed_scale.get())
            self.after(delay, self.play_loop)
        else:
            self.is_playing = False
            self.btn_play.config(text="▶ Play")

    def on_slider_drag(self, val):
        self.current_frame = int(float(val))
        self.show_frame(self.current_frame)

    def show_frame(self, frame_idx):
        point = self.trajectory[frame_idx]
        current_cycle = point['cycle']
        history = self.trajectory[:frame_idx+1]
        c = [t['cycle'] for t in history]
        b = [t['makespan'] for t in history]
        a = [t.get('avg', t['makespan']) for t in history]
        self.line_best.set_data(c, b)
        self.line_avg.set_data(c, a)
        self.line_cursor.set_xdata([current_cycle])
        self.ax_graph.relim(); self.ax_graph.autoscale_view()
        self.can_graph.draw_idle()
        
        self.term.config(state='normal')
        self.term.delete(1.0, tk.END)
        for cyc in range(0, current_cycle + 1):
            if cyc in self.logs_map:
                for line in self.logs_map[cyc]: self.term.insert(tk.END, line + "\n")
        self.term.see(tk.END); self.term.config(state='disabled')

        snapshot = point.get('snapshot', {})
        if snapshot:
            mode = self.var_view_mode.get()
            
            # 1. EXTRACT DATA BASED ON MODE
            grid_data = {}
            raw_values = []
            
            for pos_str, info in snapshot.items():
                try:
                    if isinstance(pos_str, str):
                        clean = pos_str.replace('(','').replace(')','').replace("'", "")
                        x, y, z = map(int, clean.split(','))
                    else: x, y, z = pos_str
                except: continue
                
                val = 0
                if mode == "Stagnation (Age)":
                    val = info.get('stagnation', 0)
                elif mode == "Genetic Tension (Spread)":
                    best_f = info.get('fitness', 0)
                    avg_f = info.get('avg', best_f)
                    val = avg_f - best_f
                else: 
                    # Default: Fitness
                    val = info.get('fitness', 0)

                grid_data[(x,y,z)] = val
                raw_values.append(val)
            
            # 2. DETERMINE SCALING (VMIN/VMAX)
            if not raw_values: return

            if mode == "Stagnation (Age)":
                vmin, vmax = 0, 20
                cmap_choice = 'magma' 
            
            elif mode == "Genetic Tension (Spread)":
                vmin = 0
                vmax = max(raw_values) if raw_values else 10
                if vmax == 0: vmax = 1
                cmap_choice = 'plasma' 
            
            else: 
                # Fitness (Relative)
                cmap_choice = 'viridis'
                q_min, q_max = np.percentile(raw_values, [2, 98])
                if q_max > q_min:
                    vmin, vmax = q_min, q_max
                else:
                    vmin, vmax = min(raw_values), max(raw_values)
                
                # Center if converged
                if vmax == vmin:
                    vmin -= 0.5
                    vmax += 0.5

            # 3. PAINT THE SLICES
            slices = [np.zeros((3,3)) for _ in range(3)]
            for (x,y,z), val in grid_data.items():
                if 0 <= z < 3:
                    slices[z][2-y, x] = val
            
            for i in range(3):
                self.imgs[i].set_data(slices[i])
                self.imgs[i].set_clim(vmin, vmax)
                self.imgs[i].set_cmap(cmap_choice)
            
            self.can_heat.draw_idle()

# ------------------------------------------------------------------
# CLASS: STUDIO CONTROLLER
# ------------------------------------------------------------------
class DRCStudio:
    def __init__(self, root):
        self.root = root
        self.root.title("Deep Rubik's Studio 4.0 (Advanced Architecture)")
        self.root.geometry("650x950")
        
        self.engine = engine.DRCEngine(log_callback=self.dummy_log)
        self.heuristic_registry = core.get_heuristic_metadata()
        self.profiles = {}
        self.current_profile_name = tk.StringVar()
        
        # [NEW] Setup UI with Tabs
        self.setup_layout()
        
        self.load_profiles()
        self.scan_benchmarks_root()
        
        self.queue = queue.Queue()
        self.progress_win = None
        self.root.after(100, self.poll_queue)

    def dummy_log(self, msg): pass

    def setup_layout(self):
        # 1. Main Tab Control
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Tab 1: Setup
        self.tab_setup = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(self.tab_setup, text="  🛠️ Setup  ")
        
        # Tab 2: Hyper-Heuristics
        self.tab_faces = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(self.tab_faces, text="  🎲 Hyper-Heuristics  ")
        
        # Tab 3: Deep Logic (The requested separate tab)
        self.tab_logic = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(self.tab_logic, text="  🧠 Deep Logic  ")

        # --- FILL TAB 1 (Setup) ---
        self._build_setup_tab()
        
        # --- FILL TAB 2 (Faces) ---
        self._build_faces_tab()
        
        # --- FILL TAB 3 (Deep Logic) ---
        self._build_logic_tab()

        # --- ACTION AREA (Bottom, outside tabs) ---
        act_frame = ttk.Frame(self.root, padding=10)
        act_frame.pack(fill='x', side='bottom')
        
        self.btn_run = ttk.Button(act_frame, text="▶ CALCULATE (RUN)", style="Big.TButton", command=self.start_calc)
        self.btn_run.pack(side='left', fill='x', expand=True, ipady=5, padx=(0, 2))
        
        self.btn_stop = ttk.Button(act_frame, text="⏹ STOP (ESC)", command=self.stop_benchmark, state='disabled')
        self.btn_stop.pack(side='left', fill='x', ipady=5, padx=(2, 0))

        self.btn_replay = ttk.Button(self.root, text="👁 WATCH REPLAY (LOAD)", command=self.load_replay)
        self.btn_replay.pack(fill='x', padx=10, pady=(0, 10), side='bottom')

        # Bind ESC key to stop
        self.root.bind('<Escape>', lambda e: self.stop_benchmark())

    def _build_setup_tab(self):
        # Profiles
        pf = ttk.LabelFrame(self.tab_setup, text=" 0. Profiles ", padding=10)
        pf.pack(fill='x', pady=5)
        r0 = ttk.Frame(pf); r0.pack(fill='x')
        self.cb_profile = ttk.Combobox(r0, textvariable=self.current_profile_name, state="readonly", width=15)
        self.cb_profile.pack(side='left', padx=5)
        self.cb_profile.bind("<<ComboboxSelected>>", self.on_profile_change)
        ttk.Button(r0, text="💾 Save", command=self.save_current_profile).pack(side='left')
        ttk.Button(r0, text="➕ New", command=self.create_profile).pack(side='left', padx=2)
        ttk.Button(r0, text="🗑️ Delete", command=self.delete_profile).pack(side='left', padx=2)

        # Benchmark
        bf = ttk.LabelFrame(self.tab_setup, text=" 1. Benchmark Selection ", padding=10)
        bf.pack(fill='x', pady=5)
        r1 = ttk.Frame(bf); r1.pack(fill='x')
        self.var_root = tk.StringVar(value=str(DEFAULT_BENCHMARK_ROOT))
        ttk.Entry(r1, textvariable=self.var_root).pack(side='left', fill='x', expand=True)
        ttk.Button(r1, text="📂", width=3, command=self.browse_root).pack(side='left')
        r2 = ttk.Frame(bf); r2.pack(fill='x', pady=5)
        self.var_size = tk.StringVar(); self.var_inst = tk.StringVar()
        self.cb_size = ttk.Combobox(r2, textvariable=self.var_size, state="readonly", width=10)
        self.cb_size.pack(side='left', padx=5)
        self.cb_size.bind("<<ComboboxSelected>>", self.on_size_selected)
        self.cb_inst = ttk.Combobox(r2, textvariable=self.var_inst, state="readonly", width=25)
        self.cb_inst.pack(side='left', fill='x', expand=True, padx=5)

        # General Settings
        gf = ttk.LabelFrame(self.tab_setup, text=" 2. Basic Settings ", padding=10)
        gf.pack(fill='x', pady=5)
        
        ttk.Label(gf, text="Cycles:").pack(side='left')
        self.var_cycles = tk.IntVar(value=100)
        ttk.Spinbox(gf, textvariable=self.var_cycles, from_=10, to=10000, width=6).pack(side='left', padx=5)
        
        ttk.Label(gf, text="Budget/Tick:").pack(side='left', padx=(10, 0))
        self.var_budget = tk.IntVar(value=500)
        ttk.Spinbox(gf, textvariable=self.var_budget, from_=50, to=5000, width=6).pack(side='left', padx=5)

        ttk.Label(gf, text="Seed:").pack(side='left', padx=(10, 0))
        self.var_seed = tk.StringVar(value="NEH")
        ttk.Combobox(gf, textvariable=self.var_seed, values=["NEH", "RANDOM"], width=8).pack(side='left', padx=5)

    def _build_faces_tab(self):
        ff = ttk.LabelFrame(self.tab_faces, text=" Face Configuration Grid ", padding=5)
        ff.pack(fill='both', expand=True, pady=5)
        ff.columnconfigure((0,1,2), weight=1); ff.rowconfigure((0,1), weight=1)
        
        faces_layout = [
            ('FRONT', 0, 0, '#ffcccc'), ('BACK', 0, 1, '#ffcc99'), ('UP', 0, 2, '#ffffcc'),
            ('DOWN',  1, 0, '#ccffcc'), ('LEFT', 1, 1, '#ccffff'), ('RIGHT',1, 2, '#e6ccff')
        ]
        self.face_widgets = {}
        for name, r, c, color in faces_layout:
            f_cont = tk.Frame(ff, bg="white", bd=1, relief="solid")
            f_cont.grid(row=r, column=c, sticky="nsew", padx=3, pady=3)
            tk.Label(f_cont, text=f" {name} ", bg=color, font=("Segoe UI", 9, "bold"), anchor="w").pack(fill='x')
            inner = ttk.Frame(f_cont, padding=5); inner.pack(fill='both', expand=True)
            v = tk.StringVar(value="GASolver")
            cb = ttk.Combobox(inner, textvariable=v, values=list(self.heuristic_registry.keys()), state="readonly")
            cb.pack(fill='x', pady=(0, 2))
            p = ttk.Frame(inner); p.pack(fill='both', expand=True)
            self.face_widgets[name] = {"algo": v, "p_frame": p, "params": {}}
            cb.bind("<<ComboboxSelected>>", lambda e, n=name: self.refresh_params_ui(n))
            self.refresh_params_ui(name)

    def _build_logic_tab(self):
        adv = ttk.LabelFrame(self.tab_logic, text=" Advanced Architecture Parameters ", padding=15)
        adv.pack(fill='x', pady=5)
        
        # Doomsday
        r1 = ttk.Frame(adv); r1.pack(fill='x', pady=5)
        ttk.Label(r1, text="Doomsday Trigger (Cycles):", width=25, anchor='e').pack(side='left')
        self.var_doom = tk.IntVar(value=100)
        ttk.Spinbox(r1, textvariable=self.var_doom, from_=50, to=5000, width=8).pack(side='left', padx=10)
        ttk.Label(r1, text="(Seismic Protocol reset threshold)").pack(side='left', padx=5)

        # Shadow Cap
        r2 = ttk.Frame(adv); r2.pack(fill='x', pady=5)
        ttk.Label(r2, text="Shadow Memory Cap:", width=25, anchor='e').pack(side='left')
        self.var_shadow = tk.IntVar(value=200)
        ttk.Spinbox(r2, textvariable=self.var_shadow, from_=50, to=5000, width=8).pack(side='left', padx=10)
        ttk.Label(r2, text="(Max individuals in history)").pack(side='left', padx=5)

        # Diversity
        r3 = ttk.Frame(adv); r3.pack(fill='x', pady=5)
        ttk.Label(r3, text="Diversity Threshold:", width=25, anchor='e').pack(side='left')
        self.var_div = tk.DoubleVar(value=0.4)
        ttk.Spinbox(r3, textvariable=self.var_div, from_=0.1, to=1.0, increment=0.1, format="%.2f", width=8).pack(side='left', padx=10)
        ttk.Label(r3, text="(0.0 - 1.0)").pack(side='left', padx=5)
        
        # Note
        note = ttk.Label(self.tab_logic, text="\nNote: Logic gating parameters (Osmosis=5, Shadow=10, Rotation=20) are currently enforced by the Core Engine.", 
                         font=("Segoe UI", 8, "italic"), foreground="gray")
        note.pack(pady=10)

    def start_calc(self):
        size = self.var_size.get(); inst = self.var_inst.get()
        if not size or not inst: return messagebox.showerror("Error", "Select Instance")
        f_path = Path(self.var_root.get()) / size / inst
        if not f_path.exists(): return messagebox.showerror("Error", f"File not found: {f_path}")

        inst_clean = Path(inst).stem
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        default_run_name = f"{inst_clean}_{ts}"

        run_name = simpledialog.askstring("Run ID", "Enter a name for this run (output filename):", 
                                          initialvalue=default_run_name, parent=self.root)
        if not run_name: return 

        # UI State: Disable Run, Enable Stop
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
        """Called when thread finishes or crashes."""
        self.btn_run.config(state='normal')
        self.btn_stop.config(text="⏹ STOP (ESC)", state='disabled')
        # Reset engine flag in case it's stuck
        self.engine.stop_flag = False
        
    def stop_benchmark(self):
        """Triggers the engine to stop gracefully after the current cycle."""
        if self.engine:
            print("\n[USER] Stop requested... waiting for cycle to finish.")
            self.engine.stop_flag = True
            # Button feedback
            self.btn_stop.config(text="Stopping...", state='disabled')

    def load_replay(self):
        f = filedialog.askopenfilename(filetypes=[("JSON Result", "*.json")])
        if not f: return
        try:
            with open(f, 'r') as file: data = json.load(file)
            ReplayWindow(self.root, data)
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
        
        # Load new fields with defaults if missing in old profiles
        self.var_doom.set(data.get("cataclysm_trigger", 100))
        self.var_div.set(data.get("diversity_threshold", 0.4))
        self.var_shadow.set(data.get("shadow_cap", 200))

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
            
        if messagebox.askyesno("Confirm Delete", f"Are you sure you want to delete profile '{name}'?"):
            if name in self.profiles:
                del self.profiles[name]
                
                try: 
                    with open(PRESET_FILE, 'w') as f: 
                        json.dump(self.profiles, f, indent=4)
                except Exception as e:
                    print(f"Error saving profiles: {e}")
                    
                self.cb_profile['values'] = list(self.profiles.keys())
                self.cb_profile.set("Default")
                self.on_profile_change(None)
                messagebox.showinfo("Deleted", f"Profile '{name}' deleted.")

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
    app = DRCStudio(root)
    root.mainloop()