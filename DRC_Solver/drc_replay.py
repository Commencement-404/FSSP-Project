import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import re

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
        
        # Log Advanced Configs
        cataclysm = self.config.get('cataclysm_trigger', 100)
        diversity = self.config.get('diversity_threshold', 0.4)
        
        # New Triggers
        t_os = self.config.get("trigger_osmosis", 5)
        t_sh = self.config.get("trigger_shadow", 10)
        t_rot = self.config.get("trigger_rotation", 20)
        
        header.append(f"Doomsday: {cataclysm} | Diversity: {diversity}")
        header.append(f"Triggers => Osmosis: {t_os}, Shadow: {t_sh}, Rotation: {t_rot}")
        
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
            
            # [FIX] Reconstruct Deep Logic Line from JSON
            telemetry = point.get('telemetry')
            osmosis_evts = point.get('osmosis_events', 0)
            
            if telemetry:
                mem = telemetry.get('shattered', 0)
                dig = telemetry.get('digesting', 0)
                sha = telemetry.get('shadow_injects', 0)
                msgs.append(f"   > [DEEP LOGIC] Membranes Open: {mem:<2} | Digesting: {dig:<2} | Osmosis Events: {osmosis_evts:<2} | Shadow Injects: {sha}")
            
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