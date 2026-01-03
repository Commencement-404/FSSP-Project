import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import json
import glob
import os
import pandas as pd
import fssp_core as core

class FSSPVisualizerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("FSSP Advanced Visualizer & Comparator")
        self.root.geometry("1400x950")
        
        # Termination Protocol
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # State Variables
        self.results_df = None
        self.root_results_dir = "results"
        self.root_benchmarks_dir = os.path.join("benchmarks", "taillard")
        
        # Dynamic Paths
        self.current_benchmark_path = "" 
        
        self.setup_layout()
        self.populate_size_dropdown()

    def setup_layout(self):
        # =================================================
        # TOP NAVIGATION BAR
        # =================================================
        nav_frame = ttk.LabelFrame(self.root, text=" 📂 Data Source Selection ", padding=10)
        nav_frame.pack(fill='x', padx=10, pady=5)
        
        # 1. Benchmark Size
        ttk.Label(nav_frame, text="1. Benchmark Size:").pack(side='left', padx=(5, 5))
        self.var_size = tk.StringVar()
        self.combo_size = ttk.Combobox(nav_frame, textvariable=self.var_size, state="readonly", width=15)
        self.combo_size.pack(side='left', padx=5)
        self.combo_size.bind("<<ComboboxSelected>>", self.on_size_change)
        
        # 2. Timestamp
        ttk.Label(nav_frame, text="2. Run Timestamp:").pack(side='left', padx=(20, 5))
        self.var_stamp = tk.StringVar()
        self.combo_stamp = ttk.Combobox(nav_frame, textvariable=self.var_stamp, state="readonly", width=25)
        self.combo_stamp.pack(side='left', padx=5)
        self.combo_stamp.bind("<<ComboboxSelected>>", self.on_timestamp_change)
        
        # Refresh Button
        ttk.Button(nav_frame, text="🔄 Reload Data", command=self.reload_current).pack(side='right', padx=10)

        # =================================================
        # MAIN TABS
        # =================================================
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        self.tab_comparison = ttk.Frame(self.notebook)
        self.tab_gantt = ttk.Frame(self.notebook)
        
        self.notebook.add(self.tab_comparison, text=' 📊 Global Statistics & Bounds ')
        self.notebook.add(self.tab_gantt, text=' 📅 Detailed Gantt ')
        
        self.setup_comparison_tab()
        self.setup_gantt_tab()

    # ------------------------------------------------------------------
    # NAVIGATION LOGIC
    # ------------------------------------------------------------------
    def populate_size_dropdown(self):
        if not os.path.exists(self.root_results_dir):
            os.makedirs(self.root_results_dir)
            
        sizes = [d for d in os.listdir(self.root_results_dir) 
                 if os.path.isdir(os.path.join(self.root_results_dir, d))]
        sizes.sort()
        
        self.combo_size['values'] = sizes
        if sizes:
            self.combo_size.current(0)
            self.on_size_change(None)

    def on_size_change(self, event):
        selected_size = self.var_size.get()
        size_path = os.path.join(self.root_results_dir, selected_size)
        self.current_benchmark_path = os.path.join(self.root_benchmarks_dir, selected_size)
        
        timestamps = [d for d in os.listdir(size_path) 
                      if os.path.isdir(os.path.join(size_path, d))]
        timestamps.sort(reverse=True)
        
        self.combo_stamp['values'] = timestamps
        if timestamps:
            self.combo_stamp.current(0)
            self.load_data()
        else:
            self.combo_stamp.set('')
            self.results_df = pd.DataFrame()
            self.update_plots()

    def on_timestamp_change(self, event):
        self.load_data()

    def reload_current(self):
        self.load_data()

    def load_data(self):
        size = self.var_size.get()
        stamp = self.var_stamp.get()
        
        if not size or not stamp: return
        
        full_path = os.path.join(self.root_results_dir, size, stamp)
        print(f"[GUI] Loading dataset: {full_path}")
        
        json_files = glob.glob(os.path.join(full_path, "*.json"))
        data_rows = []
        
        for f in json_files:
            try:
                with open(f, 'r') as file:
                    content = json.load(file)
                    inst = content['metadata']['instance']
                    # EXTRACT BOUNDS HERE
                    best_known = content['metadata'].get('best_known_ub', 0)
                    
                    for solver, res in content['results'].items():
                        # Handle case where solution might be missing if error occurred
                        mksp = res.get('makespan', 0)
                        
                        data_rows.append({
                            "Instance": inst,
                            "Solver": solver,
                            "Found": mksp,
                            "Best Known": best_known,
                            "Gap": res.get('gap_pct', 0.0),
                            "Time": res.get('time', 0.0),
                            "Sequence": res.get('sequence', [])
                        })
            except Exception as e:
                print(f"Error reading {f}: {e}")
        
        self.results_df = pd.DataFrame(data_rows)
        # Ensure numeric types for sorting/plotting
        if not self.results_df.empty:
            self.results_df['Gap'] = pd.to_numeric(self.results_df['Gap'], errors='coerce').fillna(0.0)
            self.results_df['Found'] = pd.to_numeric(self.results_df['Found'], errors='coerce').fillna(0)
            self.results_df['Best Known'] = pd.to_numeric(self.results_df['Best Known'], errors='coerce').fillna(0)
        
        self.update_plots()
        self.update_table() 
        self.update_gantt_selectors()

    # ------------------------------------------------------------------
    # TAB 1: COMPARISONS (Plots + Table)
    # ------------------------------------------------------------------
    def setup_comparison_tab(self):
        # Frame for Plots (Top)
        self.frame_plots = ttk.Frame(self.tab_comparison)
        self.frame_plots.pack(side='top', fill='both', expand=True, padx=5, pady=5)
        
        self.comp_figure, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(12, 4))
        self.comp_canvas = FigureCanvasTkAgg(self.comp_figure, master=self.frame_plots)
        self.comp_canvas.get_tk_widget().pack(fill='both', expand=True)

        # Frame for Data Table (Bottom)
        # FIX: Removed 'height=250' from pack(). The Treeview height dictates size.
        self.frame_table = ttk.LabelFrame(self.tab_comparison, text=" Detailed Comparison (Bound vs Found) ", padding=5)
        self.frame_table.pack(side='bottom', fill='x', expand=False, padx=10, pady=10)

        # Scrollbar
        scroll_y = ttk.Scrollbar(self.frame_table)
        scroll_y.pack(side='right', fill='y')

        # Treeview (height=8 ensures it is visible and not too tall)
        columns = ("Instance", "Solver", "Found", "Best Known", "Gap", "Time")
        self.tree = ttk.Treeview(self.frame_table, columns=columns, show='headings', yscrollcommand=scroll_y.set, height=8)
        self.tree.pack(fill='both', expand=True)
        scroll_y.config(command=self.tree.yview)

        # Define Headings
        self.tree.heading("Instance", text="Instance")
        self.tree.heading("Solver", text="Solver")
        self.tree.heading("Found", text="Found (Makespan)")
        self.tree.heading("Best Known", text="Best Known (UB)")
        self.tree.heading("Gap", text="Gap (%)")
        self.tree.heading("Time", text="Time (s)")
        
        # Define Columns Widths
        self.tree.column("Instance", width=120)
        self.tree.column("Solver", width=80)
        self.tree.column("Found", width=100)
        self.tree.column("Best Known", width=100)
        self.tree.column("Gap", width=80)
        self.tree.column("Time", width=80)

    def update_plots(self):
        self.ax1.clear()
        self.ax2.clear()
        
        if self.results_df is None or self.results_df.empty:
            self.comp_canvas.draw()
            return

        colors = ['#2ecc71', '#3498db', '#9b59b6', '#f1c40f', '#e74c3c', '#34495e']

        # Plot 1: Average Gap
        avg_gap = self.results_df.groupby("Solver")["Gap"].mean().sort_values()
        avg_gap.plot(kind='bar', ax=self.ax1, color=colors, edgecolor='black', alpha=0.8)
        self.ax1.set_title("Average Optimality Gap (%)", fontweight='bold')
        self.ax1.set_ylabel("Gap % (Lower is Better)")
        self.ax1.grid(axis='y', linestyle='--', alpha=0.5)

        # Plot 2: Average Time
        avg_time = self.results_df.groupby("Solver")["Time"].mean().sort_values()
        avg_time.plot(kind='bar', ax=self.ax2, color=colors, edgecolor='black', alpha=0.8)
        self.ax2.set_title("Average Runtime (s)", fontweight='bold')
        self.ax2.grid(axis='y', linestyle='--', alpha=0.5)
        
        self.comp_figure.tight_layout()
        self.comp_canvas.draw()

    def update_table(self):
        # Clear existing
        for i in self.tree.get_children():
            self.tree.delete(i)
            
        if self.results_df is None or self.results_df.empty:
            return

        # Sort by Instance then Solver
        sorted_df = self.results_df.sort_values(by=["Instance", "Gap"])
        
        for _, row in sorted_df.iterrows():
            # Highlight 0% Gap (Optimal)
            tags = ()
            if row["Gap"] <= 0.0:
                tags = ('optimal',)
            elif row["Gap"] > 5.0:
                tags = ('bad',)
                
            self.tree.insert("", "end", values=(
                row["Instance"],
                row["Solver"],
                int(row["Found"]),
                int(row["Best Known"]),
                f"{row['Gap']:.2f}%",
                f"{row['Time']:.4f}"
            ), tags=tags)

        # Tag configurations for colors
        self.tree.tag_configure('optimal', background='#d4edda') # Light Green
        self.tree.tag_configure('bad', background='#f8d7da')     # Light Red

    # ------------------------------------------------------------------
    # TAB 2: GANTT CHART
    # ------------------------------------------------------------------
    def setup_gantt_tab(self):
        controls = ttk.Frame(self.tab_gantt)
        controls.pack(fill='x', padx=10, pady=10)
        
        # Instance Dropdown
        ttk.Label(controls, text="Instance:").pack(side='left')
        self.var_inst = tk.StringVar()
        self.combo_inst = ttk.Combobox(controls, textvariable=self.var_inst, state="readonly", width=25)
        self.combo_inst.pack(side='left', padx=5)
        self.combo_inst.bind("<<ComboboxSelected>>", self.on_inst_select)
        
        # Solver Dropdown
        ttk.Label(controls, text="Solver:").pack(side='left', padx=(15, 0))
        self.var_solv = tk.StringVar()
        self.combo_solv = ttk.Combobox(controls, textvariable=self.var_solv, state="readonly", width=20)
        self.combo_solv.pack(side='left', padx=5)
        self.combo_solv.bind("<<ComboboxSelected>>", self.draw_gantt)

        self.gantt_figure, self.gantt_ax = plt.subplots(figsize=(12, 6))
        self.gantt_canvas = FigureCanvasTkAgg(self.gantt_figure, master=self.tab_gantt)
        self.gantt_canvas.get_tk_widget().pack(fill='both', expand=True, padx=10, pady=10)

    def update_gantt_selectors(self):
        if self.results_df is None or self.results_df.empty: return
        instances = sorted(self.results_df["Instance"].unique())
        self.combo_inst['values'] = instances
        if instances:
            self.combo_inst.current(0)
            self.on_inst_select(None)

    def on_inst_select(self, event):
        inst = self.var_inst.get()
        solvers = sorted(self.results_df[self.results_df["Instance"] == inst]["Solver"].unique())
        self.combo_solv['values'] = solvers
        if solvers:
            self.combo_solv.current(0)
            self.draw_gantt(None)

    def draw_gantt(self, event):
        inst = self.var_inst.get()
        solv = self.var_solv.get()
        
        if not inst or not solv: return
        
        row = self.results_df[(self.results_df["Instance"] == inst) & 
                              (self.results_df["Solver"] == solv)].iloc[0]
        
        file_path = os.path.join(self.current_benchmark_path, f"{inst}.txt")
        
        if not os.path.exists(file_path):
            print(f"[Error] Benchmark file missing: {file_path}")
            return

        instance = core.FSSPInstance.from_file(file_path)
        
        self.gantt_ax.clear()
        seq = row["Sequence"]
        num_m = instance.num_machines
        
        # Comparison Data
        found_val = int(row['Found'])
        best_known = int(row['Best Known'])
        
        # Calc Times
        comp = [[0]*(num_m+1) for _ in range(len(seq)+1)]
        color_cycle = plt.cm.tab20.colors
        
        for i, job in enumerate(seq, 1):
            times = instance.jobs[job]
            c = color_cycle[i % len(color_cycle)]
            for m in range(1, num_m + 1):
                start = max(comp[i-1][m], comp[i][m-1])
                dur = times[m-1]
                end = start + dur
                comp[i][m] = end
                
                self.gantt_ax.barh(m-1, dur, left=start, color=c, edgecolor='black', alpha=0.9)
                
        self.gantt_ax.set_yticks(range(num_m))
        self.gantt_ax.set_yticklabels([f"Machine {i+1}" for i in range(num_m)])
        
        # UPDATED TITLE WITH COMPARISON
        title_text = (f"Instance: {inst} | Solver: {solv}\n"
                      f"Found: {found_val} | Best Known: {best_known} | Gap: {row['Gap']}%")
        
        self.gantt_ax.set_title(title_text, fontsize=11, fontweight='bold')
        self.gantt_ax.set_xlabel("Time Units")
        self.gantt_canvas.draw()

    def on_closing(self):
        plt.close('all')
        self.root.quit()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = FSSPVisualizerGUI(root)
    root.mainloop()