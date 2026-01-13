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
import signal 
from pathlib import Path

# Import Architecture
import drc_core as core
import drc_engine as engine

# Go up two levels: DRC_Solver -> FSSP -> Benchmarks
DEFAULT_BENCHMARK_ROOT = Path(__file__).parent.parent / "Benchmarks" / "Taillard"
PRESET_FILE = "drc_profiles.json"

def natural_keys(text):
    return [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', text)]

# ------------------------------------------------------------------
# CLASS: REPLAY WINDOW 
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
        
        deep = self.config.get('deep_architecture', {})
        cataclysm = deep.get('level_4_seismic', 100)
        diversity = deep.get('diversity_threshold', 0.4)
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

        prev_time = 0.0
        last_cycle = 0
        
        for point in self.trajectory:
            cycle = point['cycle']
            last_cycle = cycle
            mksp = point['makespan']
            
            # Retrieve new metrics
            avg_div = point.get('avg_diversity', 0.0)
            cubie_events = point.get('cubie_events', [])
            
            rot = point.get('rotation', False)
            rot_reason = point.get('rotation_reason', None) 
            curr_time = point.get('timestamp', 0.0)
            dt = max(0.01, curr_time - prev_time)
            prev_time = curr_time
            
            msgs = []
            gap_str = "N/A"
            if self.target_val > 0:
                gap = ((mksp - self.target_val) / self.target_val) * 100
                gap_str = f"+{gap:.2f}%"

            if point.get('new_best', False):
                origin_info = point.get('origin_info', {})
                pos = origin_info.get('pos', "Unknown")
                algos = origin_info.get('solvers', [])
                
                msgs.append("★" * 60)
                msgs.append(f" NEW GLOBAL BEST FOUND AT CYCLE {cycle}")
                msgs.append(f" Makespan: {mksp}")
                msgs.append(f" Origin Cubie: {pos}")
                msgs.append(f" Active Solvers: {algos}")
                msgs.append("★" * 60)
            
            # Log Line with Div
            msgs.append(f"Cycle {cycle:03d} | Best: {int(mksp)} | Gap: {gap_str} | Div: {avg_div:.2f} | Time: {dt:.2f}s")
            
            # Log Events
            if cubie_events:
                for evt in cubie_events:
                    msgs.append(f"   > {evt}")

            if rot:
                reason_str = rot_reason if rot_reason else "Face Rotation / Seismic Event"
                msgs.append(f"   >>> [!] {reason_str}")
                
            logs[cycle] = msgs

        final = self.data.get('final_result', {})
        best_mksp = final.get('makespan', 0)
        best_seq = final.get('sequence', [])
        gap_pct = final.get('gap_pct', 0.0)
        final_msgs = []
        final_msgs.append("")
        final_msgs.append("=" * 30)
        final_msgs.append("FINAL RESULTS")
        if self.data.get('metadata', {}).get('stopped_early', False):
            final_msgs.append("(Stopped Early by User)")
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
        ctrl_frame = ttk.Frame(self, padding=5)
        ctrl_frame.pack(fill='x', side='bottom')
        self.btn_rewind = ttk.Button(ctrl_frame, text="⏪ Rewind", command=self.rewind)
        self.btn_rewind.pack(side='left', padx=2)
        self.btn_play = ttk.Button(ctrl_frame, text="▶ Play", command=self.toggle_play)
        self.btn_play.pack(side='left', padx=2)
        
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

        main_pane = ttk.PanedWindow(self, orient=tk.VERTICAL)
        main_pane.pack(fill='both', expand=True)
        top_pane = ttk.PanedWindow(main_pane, orient=tk.HORIZONTAL)
        main_pane.add(top_pane, weight=2)
        
        self.frame_graph = ttk.Frame(top_pane)
        top_pane.add(self.frame_graph, weight=3)
        self.fig_graph = plt.Figure(figsize=(8, 4), dpi=100)
        self.ax_graph = self.fig_graph.add_subplot(111)
        self.can_graph = FigureCanvasTkAgg(self.fig_graph, master=self.frame_graph)
        self.can_graph.get_tk_widget().pack(fill='both', expand=True)

        self.frame_term = ttk.LabelFrame(top_pane, text=" Replay Log ", padding=5)
        top_pane.add(self.frame_term, weight=1)
        self.term = scrolledtext.ScrolledText(self.frame_term, state='disabled', bg="#1e1e1e", fg="#00ff00", font=("Consolas", 9))
        self.term.pack(fill='both', expand=True)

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
            fits = []
            for info in snapshot.values():
                val = info.get('fitness') if isinstance(info, dict) else info
                if val: fits.append(val)
            if fits:
                vmin, vmax = min(fits), max(fits)
                if vmin == vmax: vmax += 1
                slices = [np.zeros((3,3)) for _ in range(3)]
                for pos_str, info in snapshot.items():
                    try:
                        if isinstance(pos_str, str):
                            clean = pos_str.replace('(','').replace(')','').replace("'", "")
                            x, y, z = map(int, clean.split(','))
                        else: x, y, z = pos_str
                    except: continue
                    val = info.get('fitness') if isinstance(info, dict) else info
                    if val and 0 <= z < 3: slices[z][2-y, x] = val
                for i in range(3):
                    self.imgs[i].set_data(slices[i])
                    self.imgs[i].set_clim(vmin, vmax)
                self.can_heat.draw_idle()

# ------------------------------------------------------------------
# CLASS: STUDIO CONTROLLER
# ------------------------------------------------------------------
class DRCStudio:
    def __init__(self, root):
        self.root = root
        self.root.title("Deep Rubik's Studio 4.5 (Telemetry Edition)")
        self.root.geometry("700x950")
        
        # KEYBOARD INTERRUPT HANDLER (Signal for Terminal Ctrl+C)
        signal.signal(signal.SIGINT, self.handle_sigint)

        self.engine = engine.DRCEngine(log_callback=self.dummy_log)
        self.heuristic_registry = core.get_heuristic_metadata()
        self.profiles = {}
        self.current_profile_name = tk.StringVar()
        
        self.setup_variables()
        self.setup_layout()
        self.load_profiles()
        self.scan_benchmarks_root()
        
        self.queue = queue.Queue()
        self.progress_win = None
        self.btn_force_stop = None
        self.root.after(100, self.poll_queue)

    def dummy_log(self, msg): pass

    def handle_sigint(self, sig, frame):
        print("\n[Studio] Caught SIGINT (Ctrl+C). Triggering Save & Stop...")
        self.trigger_force_stop()

    def setup_variables(self):
        # Basic
        self.var_root = tk.StringVar(value=str(DEFAULT_BENCHMARK_ROOT))
        self.var_size = tk.StringVar()
        self.var_inst = tk.StringVar()
        self.var_cycles = tk.IntVar(value=100)
        self.var_budget = tk.IntVar(value=500)
        self.var_seed = tk.StringVar(value="NEH")
        
        # Deep Architecture
        self.var_active_cap = tk.IntVar(value=20)
        self.var_shadow_cap = tk.IntVar(value=500)
        self.var_diversity = tk.DoubleVar(value=0.4)
        
        self.var_lvl1_membrane = tk.IntVar(value=5)
        self.var_lvl2_shadow = tk.IntVar(value=10)
        self.var_lvl3_rotation = tk.IntVar(value=20)
        self.var_lvl4_seismic = tk.IntVar(value=100)
        
        self.var_entropy = tk.DoubleVar(value=0.1)
        self.var_mutation_rate = tk.DoubleVar(value=0.15)

    def setup_layout(self):
        main = ttk.Frame(self.root, padding=15)
        main.pack(fill='both', expand=True)

        # 0. Profiles
        pf = ttk.LabelFrame(main, text=" Profiles ", padding=10); pf.pack(fill='x', pady=5)
        r0 = ttk.Frame(pf); r0.pack(fill='x')
        self.cb_profile = ttk.Combobox(r0, textvariable=self.current_profile_name, state="readonly", width=15)
        self.cb_profile.pack(side='left', padx=5)
        self.cb_profile.bind("<<ComboboxSelected>>", self.on_profile_change)
        ttk.Button(r0, text="💾 Save", command=self.save_current_profile).pack(side='left')
        ttk.Button(r0, text="➕ New", command=self.create_profile).pack(side='left', padx=2)
        ttk.Button(r0, text="🗑️ Delete", command=self.delete_profile).pack(side='left', padx=2)

        # NOTEBOOK
        self.nb = ttk.Notebook(main)
        self.nb.pack(fill='both', expand=True, pady=5)
        
        # TAB 1: RUN CONFIGURATION
        tab_run = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab_run, text="Run Configuration")
        
        # 1. Benchmark
        bf = ttk.LabelFrame(tab_run, text=" 1. Benchmark ", padding=10); bf.pack(fill='x', pady=5)
        r1 = ttk.Frame(bf); r1.pack(fill='x')
        ttk.Entry(r1, textvariable=self.var_root).pack(side='left', fill='x', expand=True)
        ttk.Button(r1, text="📂", width=3, command=self.browse_root).pack(side='left')
        r2 = ttk.Frame(bf); r2.pack(fill='x', pady=5)
        self.cb_size = ttk.Combobox(r2, textvariable=self.var_size, state="readonly", width=10)
        self.cb_size.pack(side='left', padx=5)
        self.cb_size.bind("<<ComboboxSelected>>", self.on_size_selected)
        self.cb_inst = ttk.Combobox(r2, textvariable=self.var_inst, state="readonly", width=25)
        self.cb_inst.pack(side='left', fill='x', expand=True, padx=5)

        # 2. General Settings
        gf = ttk.LabelFrame(tab_run, text=" 2. Simulation Settings ", padding=10); gf.pack(fill='x', pady=5)
        ttk.Label(gf, text="Cycles:").pack(side='left')
        ttk.Spinbox(gf, textvariable=self.var_cycles, from_=10, to=10000, width=6).pack(side='left', padx=5)
        ttk.Label(gf, text="Budget/Tick:").pack(side='left', padx=(10, 0))
        ttk.Spinbox(gf, textvariable=self.var_budget, from_=50, to=5000, width=6).pack(side='left', padx=5)
        ttk.Label(gf, text="Seed:").pack(side='left', padx=(10, 0))
        ttk.Combobox(gf, textvariable=self.var_seed, values=["NEH", "RANDOM"], width=8).pack(side='left', padx=5)

        # 3. Faces
        ff = ttk.LabelFrame(tab_run, text=" 3. Face Config ", padding=5); ff.pack(fill='both', expand=True, pady=5)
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

        # TAB 2: DEEP ARCHITECTURE
        tab_deep = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab_deep, text="Deep Architecture")

        # Group 1: Population Genetics
        g1 = ttk.LabelFrame(tab_deep, text=" Population Genetics (Iceberg Model) ", padding=10)
        g1.pack(fill='x', pady=5)
        r_g1 = ttk.Frame(g1); r_g1.pack(fill='x')
        ttk.Label(r_g1, text="Active Layer Cap:").pack(side='left')
        ttk.Spinbox(r_g1, textvariable=self.var_active_cap, from_=5, to=100, width=5).pack(side='left', padx=5)
        ttk.Label(r_g1, text="Shadow Layer Cap:").pack(side='left', padx=(15,0))
        ttk.Spinbox(r_g1, textvariable=self.var_shadow_cap, from_=50, to=5000, width=5).pack(side='left', padx=5)
        r_g1b = ttk.Frame(g1); r_g1b.pack(fill='x', pady=5)
        ttk.Label(r_g1b, text="Diversity Threshold (0.0-1.0):").pack(side='left')
        ttk.Spinbox(r_g1b, textvariable=self.var_diversity, from_=0.0, to=1.0, increment=0.05, format="%.2f", width=5).pack(side='left', padx=5)

        # Group 2: Escalation Ladder
        g2 = ttk.LabelFrame(tab_deep, text=" Escalation Ladder (Stagnation Triggers) ", padding=10)
        g2.pack(fill='x', pady=5)
        def add_ladder_row(parent, label, var):
            f = ttk.Frame(parent); f.pack(fill='x', pady=2)
            ttk.Label(f, text=label, width=35, anchor='e').pack(side='left')
            ttk.Spinbox(f, textvariable=var, from_=1, to=5000, width=6).pack(side='left', padx=10)
        add_ladder_row(g2, "Level 1: Membrane Shatter (Cycles):", self.var_lvl1_membrane)
        add_ladder_row(g2, "Level 2: Shadow Injection (Cycles):", self.var_lvl2_shadow)
        add_ladder_row(g2, "Level 3: Rotation Request (Cycles):", self.var_lvl3_rotation)
        add_ladder_row(g2, "Level 4: SEISMIC PROTOCOL (Cycles):", self.var_lvl4_seismic)

        # Group 3: Kinetic Physics
        g3 = ttk.LabelFrame(tab_deep, text=" Kinetic Physics ", padding=10)
        g3.pack(fill='x', pady=5)
        r_g3 = ttk.Frame(g3); r_g3.pack(fill='x')
        ttk.Label(r_g3, text="Entropy Chance (Random Spin):").pack(side='left')
        ttk.Spinbox(r_g3, textvariable=self.var_entropy, from_=0.0, to=1.0, increment=0.01, format="%.2f", width=5).pack(side='left', padx=5)
        ttk.Label(r_g3, text="Migration Mutation Rate:").pack(side='left', padx=(15,0))
        ttk.Spinbox(r_g3, textvariable=self.var_mutation_rate, from_=0.0, to=1.0, increment=0.01, format="%.2f", width=5).pack(side='left', padx=5)


        # ACTION BUTTONS
        self.btn_run = ttk.Button(main, text="▶ CALCULATE (RUN)", style="Big.TButton", command=self.start_calc)
        self.btn_run.pack(fill='x', ipady=5)
        self.btn_replay = ttk.Button(main, text="👁 WATCH REPLAY (LOAD)", command=self.load_replay)
        self.btn_replay.pack(fill='x', pady=5)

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

        self.progress_win = tk.Toplevel(self.root)
        self.progress_win.title("Running...")
        self.progress_win.geometry("300x150")
        
        ttk.Label(self.progress_win, text=f"Solving: {run_name}", font=("Arial", 11, "bold")).pack(pady=(15, 5))
        self.prog_bar = ttk.Progressbar(self.progress_win, mode='indeterminate'); self.prog_bar.pack(fill='x', padx=20, pady=5)
        self.prog_bar.start(15)
        
        # STOP BUTTON
        self.btn_force_stop = ttk.Button(self.progress_win, text="⏹ FORCE STOP & SAVE", command=self.trigger_force_stop)
        self.btn_force_stop.pack(pady=10)
        
        config = self.get_ui_config()
        threading.Thread(target=self._run_thread, args=(str(f_path), config, run_name), daemon=True).start()

    def trigger_force_stop(self):
        if self.engine:
            self.engine.stop_flag = True
            if self.btn_force_stop:
                try: self.btn_force_stop.config(text="Stopping...", state="disabled")
                except: pass

    def _run_thread(self, f_path, config, run_name):
        try:
            self.engine.log_callback = print
            self.engine.run_single_instance(f_path, config, custom_run_name=run_name)
            self.queue.put("DONE_CALC")
        except Exception as e:
            self.queue.put(f"ERROR: {str(e)}")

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
                    messagebox.showinfo("Success", "Calculation Complete / Stopped!\n\nResults saved to disk.")
                elif isinstance(msg, str) and msg.startswith("ERROR:"):
                    if self.progress_win: self.progress_win.destroy()
                    messagebox.showerror("Failed", f"{msg}")
        except queue.Empty: pass
        finally: self.root.after(100, self.poll_queue)

    def get_ui_config(self):
        # STRUCTURED CONFIG
        cfg = {
            "max_cycles": self.var_cycles.get(), 
            "budget": self.var_budget.get(), 
            "seed_method": self.var_seed.get(), 
            
            # Nested Deep Architecture Config
            "deep_architecture": {
                "active_cap": self.var_active_cap.get(),
                "shadow_cap": self.var_shadow_cap.get(),
                "diversity_threshold": self.var_diversity.get(),
                "level_1_membrane": self.var_lvl1_membrane.get(),
                "level_2_shadow": self.var_lvl2_shadow.get(),
                "level_3_rotation": self.var_lvl3_rotation.get(),
                "level_4_seismic": self.var_lvl4_seismic.get(),
                "entropy_chance": self.var_entropy.get(),
                "mutation_rate": self.var_mutation_rate.get()
            },
            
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
        
        # Load Basic
        self.var_cycles.set(data.get("max_cycles", 100))
        self.var_budget.set(data.get("budget", 500)) 
        self.var_seed.set(data.get("seed_method", "NEH"))
        
        # Load Deep Arch (With fallback defaults if key missing)
        deep = data.get("deep_architecture", {})
        self.var_active_cap.set(deep.get("active_cap", 20))
        self.var_shadow_cap.set(deep.get("shadow_cap", 500))
        self.var_diversity.set(deep.get("diversity_threshold", 0.4))
        
        self.var_lvl1_membrane.set(deep.get("level_1_membrane", 5))
        self.var_lvl2_shadow.set(deep.get("level_2_shadow", 10))
        self.var_lvl3_rotation.set(deep.get("level_3_rotation", 20))
        self.var_lvl4_seismic.set(deep.get("level_4_seismic", 100))
        
        self.var_entropy.set(deep.get("entropy_chance", 0.1))
        self.var_mutation_rate.set(deep.get("mutation_rate", 0.15))

        # Load Faces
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