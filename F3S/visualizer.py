import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import json
import glob
import os
import pandas as pd
import fssp_core as core
import csv 

class FSSPVisualizerGUI:
    def __init__(self, parent_container):
        self.root = parent_container
        
        # --- State ---
        self.results_df = None
        self.solver_configs = {}
        self.run_metadata = {}  # Store Date, Time, Reps
        self.root_results_dir = "results"
        self.current_benchmark_path = "" 
        
        # --- ROBUST PATH DETECTION ---
        current_dir = os.path.dirname(os.path.abspath(__file__))
        possible_paths = [
            os.path.join(current_dir, "Benchmarks"),      
            os.path.join(current_dir, "..", "Benchmarks") 
        ]
        
        self.root_benchmarks_dir = ""
        for p in possible_paths:
            if os.path.exists(p):
                self.root_benchmarks_dir = os.path.abspath(p)
                print(f"[Visualizer] Found Benchmarks at: {self.root_benchmarks_dir}")
                break
        
        if not self.root_benchmarks_dir:
            self.root_benchmarks_dir = os.path.join("Benchmarks")

        # --- Build UI ---
        self.setup_layout()
        self.populate_size_dropdown()

    def setup_layout(self):
        # --- Top Nav ---
        nav_frame = ttk.LabelFrame(self.root, text=" 📂 Data Source ", padding=10)
        nav_frame.pack(fill='x', padx=10, pady=5)
        
        # 1. Folder Selection
        btn_browse = ttk.Button(nav_frame, text="📂 Select Root Folder", command=self.browse_results_folder)
        btn_browse.pack(side='left', padx=(5, 15))
        
        # 2. Size Dropdown
        ttk.Label(nav_frame, text="Size:").pack(side='left', padx=5)
        self.var_size = tk.StringVar()
        self.combo_size = ttk.Combobox(nav_frame, textvariable=self.var_size, state="readonly", width=15)
        self.combo_size.pack(side='left', padx=5)
        self.combo_size.bind("<<ComboboxSelected>>", self.on_size_change)
        
        # 3. Timestamp Dropdown
        ttk.Label(nav_frame, text="Timestamp:").pack(side='left', padx=(15, 5))
        self.var_stamp = tk.StringVar()
        self.combo_stamp = ttk.Combobox(nav_frame, textvariable=self.var_stamp, state="readonly", width=25)
        self.combo_stamp.pack(side='left', padx=5)
        self.combo_stamp.bind("<<ComboboxSelected>>", self.on_timestamp_change)
        
        # 4. Reload Button
        ttk.Button(nav_frame, text="🔄 Reload", command=self.reload_current).pack(side='right', padx=10)

        # --- Tabs ---
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        self.tab_overall = ttk.Frame(self.notebook)
        self.tab_comparison = ttk.Frame(self.notebook)
        self.tab_benchmarks = ttk.Frame(self.notebook)
        self.tab_gantt = ttk.Frame(self.notebook)
        self.tab_sequences = ttk.Frame(self.notebook) 
        self.tab_config = ttk.Frame(self.notebook)
        
        self.notebook.add(self.tab_overall, text=' 🌎 Overall Summary ')
        self.notebook.add(self.tab_comparison, text=' 📈 Instance Statistics ')
        self.notebook.add(self.tab_benchmarks, text=' 📊 Benchmark Reports ') 
        self.notebook.add(self.tab_gantt, text=' 📅 Interactive Gantt ')
        self.notebook.add(self.tab_sequences, text=' 🔢 Job Sequences ') 
        self.notebook.add(self.tab_config, text=' 🛠️ Solver Configuration ')
        
        self.setup_overall_tab()
        self.setup_comparison_tab()
        self.setup_benchmarks_tab()
        self.setup_gantt_tab()
        self.setup_sequences_tab() 
        self.setup_config_tab()
        
        self.notebook.bind("<<NotebookTabChanged>>", self.on_tab_change)

    def on_tab_change(self, event):
        if self.notebook.index(self.notebook.select()) == 0:
            self.update_overall_tab()

    # ------------------------------------------------------------------
    # DATA LOADING
    # ------------------------------------------------------------------
    def browse_results_folder(self):
        folder_selected = filedialog.askdirectory(initialdir=os.getcwd(), title="Select Results Root Directory")
        if folder_selected:
            self.root_results_dir = folder_selected
            self.populate_size_dropdown()
            if self.notebook.index(self.notebook.select()) == 0:
                self.update_overall_tab()

    def populate_size_dropdown(self):
        if not os.path.exists(self.root_results_dir): 
            try: os.makedirs(self.root_results_dir)
            except: pass
            
        if os.path.exists(self.root_results_dir):
            sizes = sorted([d for d in os.listdir(self.root_results_dir) if os.path.isdir(os.path.join(self.root_results_dir, d))])
            self.combo_size['values'] = sizes
            if sizes: 
                self.combo_size.current(0)
                self.on_size_change(None)
            else:
                self.combo_size.set('')
                self.combo_stamp.set('')

    def on_size_change(self, event):
        selected_size = self.var_size.get()
        size_path = os.path.join(self.root_results_dir, selected_size)
        self.current_benchmark_path = os.path.join(self.root_benchmarks_dir, "Taillard", selected_size)

        if os.path.exists(size_path):
            timestamps = sorted([d for d in os.listdir(size_path) if os.path.isdir(os.path.join(size_path, d))], reverse=True)
            self.combo_stamp['values'] = timestamps
            if timestamps: 
                self.combo_stamp.current(0)
                self.load_data()
            else: 
                self.combo_stamp.set('')
                self.load_data() 
        else: 
            self.combo_stamp.set('')

    def on_timestamp_change(self, event): self.load_data()
    def reload_current(self): self.load_data()

    def export_treeview(self, tree, default_name="export.csv"):
        if not tree.get_children():
            messagebox.showwarning("Export Failed", "No data to export.")
            return

        file_path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=default_name, filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not file_path: return

        try:
            with open(file_path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f, quoting=csv.QUOTE_ALL)
                cols = tree['columns']
                headers = [tree.heading(c)['text'] for c in cols]
                writer.writerow(headers)
                for item in tree.get_children():
                    row_values = [str(val) for val in tree.item(item)['values']]
                    writer.writerow(row_values)
            messagebox.showinfo("Export Success", f"Data exported to {os.path.basename(file_path)}")
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    def load_data(self):
        size, stamp = self.var_size.get(), self.var_stamp.get()
        cols = ["Instance", "Solver", "Avg Found", "Best Found", "StdDev", "Reps", "Best Known", "Gap", "Time", "Sequence"]

        if not size or not stamp: 
            self.results_df = pd.DataFrame(columns=cols)
            self.run_metadata = {}
            self.refresh_all_tabs()
            return
        
        full_path = os.path.join(self.root_results_dir, size, stamp)
        json_files = glob.glob(os.path.join(full_path, "*.json"))
        data_rows = []
        self.solver_configs = {} 
        self.run_metadata = {}

        for i, f in enumerate(json_files):
            try:
                with open(f, 'r') as file:
                    content = json.load(file)
                    
                    # --- READ GLOBAL METADATA (Once) ---
                    if i == 0:
                        self.run_metadata = {
                            "Date": content['metadata'].get('date', 'N/A'),
                            "Time": content['metadata'].get('time', 'N/A'),
                            "Repetitions": content['metadata'].get('repetitions', 1)
                        }

                    inst = content['metadata']['instance']
                    best_known = content['metadata'].get('best_known_ub', 0)
                    global_reps = int(content['metadata'].get('repetitions', 1))
                    
                    for solver, res in content['results'].items():
                        if "error" in res: continue

                        # Handle Parameters
                        if "parameters" in res:
                            raw_params = res["parameters"]
                            if isinstance(raw_params, str):
                                self.solver_configs[solver] = {"Info": raw_params}
                            elif isinstance(raw_params, dict):
                                self.solver_configs[solver] = raw_params.copy()
                            else:
                                self.solver_configs[solver] = {"Info": str(raw_params)}
                                
                        elif solver not in self.solver_configs:
                            self.solver_configs[solver] = "No params found."

                        # Handle Statistics
                        avg_mksp = res.get('makespan', 0)
                        best_mksp = res.get('best_makespan', avg_mksp) 
                        std_dev = res.get('std_dev', 0.0)
                        reps_val = 1 if solver == "NEH" else global_reps

                        data_rows.append({
                            "Instance": inst, 
                            "Solver": solver,
                            "Avg Found": float(avg_mksp), 
                            "Best Found": float(best_mksp),
                            "StdDev": float(std_dev),
                            "Reps": int(reps_val),
                            "Best Known": best_known,
                            "Gap": float(res.get('gap_pct', 0.0)), 
                            "Time": float(res.get('time', 0.0)),
                            "Sequence": res.get('sequence', [])
                        })
            except Exception as e: 
                print(f"Error loading {f}: {e}")
        
        if data_rows:
            self.results_df = pd.DataFrame(data_rows)
        else:
            self.results_df = pd.DataFrame(columns=cols)
            
        self.refresh_all_tabs()

    def refresh_all_tabs(self):
        self.update_plots()
        self.update_benchmarks_tab()
        self.update_table()
        self.update_gantt_selectors()
        self.update_sequences_selector() 
        self.update_config_tab()

    # ------------------------------------------------------------------
    # TAB 1: OVERALL
    # ------------------------------------------------------------------
    def setup_overall_tab(self):
        pane = ttk.PanedWindow(self.tab_overall, orient=tk.VERTICAL)
        pane.pack(fill='both', expand=True, padx=5, pady=5)

        # Gap Table
        frame_gap = ttk.LabelFrame(pane, text=" 📉 Global Comparison: Average Gap (%) ", padding=5)
        pane.add(frame_gap, weight=1)
        toolbar_gap = ttk.Frame(frame_gap)
        toolbar_gap.pack(side='top', fill='x', pady=2)
        ttk.Button(toolbar_gap, text="💾 Export CSV", command=lambda: self.export_treeview(self.tree_global_gap, "global_gap.csv")).pack(side='right')

        self.tree_global_gap = ttk.Treeview(frame_gap, show='headings', height=8)
        scroll_g = ttk.Scrollbar(frame_gap, orient="vertical", command=self.tree_global_gap.yview)
        self.tree_global_gap.configure(yscrollcommand=scroll_g.set)
        self.tree_global_gap.pack(side='left', fill='both', expand=True)
        scroll_g.pack(side='right', fill='y')

        # Time Table
        frame_time = ttk.LabelFrame(pane, text=" ⏱️ Global Comparison: Average Time (s) ", padding=5)
        pane.add(frame_time, weight=1)
        toolbar_time = ttk.Frame(frame_time)
        toolbar_time.pack(side='top', fill='x', pady=2)
        ttk.Button(toolbar_time, text="💾 Export CSV", command=lambda: self.export_treeview(self.tree_global_time, "global_time.csv")).pack(side='right')
        
        self.tree_global_time = ttk.Treeview(frame_time, show='headings', height=8)
        scroll_t = ttk.Scrollbar(frame_time, orient="vertical", command=self.tree_global_time.yview)
        self.tree_global_time.configure(yscrollcommand=scroll_t.set)
        self.tree_global_time.pack(side='left', fill='both', expand=True)
        scroll_t.pack(side='right', fill='y')

    def update_overall_tab(self):
        for t in [self.tree_global_gap, self.tree_global_time]:
            for item in t.get_children(): t.delete(item)
            
        if not os.path.exists(self.root_results_dir): return
        global_stats = []
        try:
            all_sizes = sorted([d for d in os.listdir(self.root_results_dir) 
                                if os.path.isdir(os.path.join(self.root_results_dir, d))])
        except: return
        
        known_solvers = set()

        for size_folder in all_sizes:
            size_path = os.path.join(self.root_results_dir, size_folder)
            try: stamps = sorted([d for d in os.listdir(size_path) if os.path.isdir(os.path.join(size_path, d))], reverse=True)
            except: continue
            if not stamps: continue
            
            latest_stamp = stamps[0]
            full_path = os.path.join(size_path, latest_stamp)
            json_files = glob.glob(os.path.join(full_path, "*.json"))
            size_data = [] 
            detected_size_label = str(size_folder)

            for f in json_files:
                try:
                    with open(f, 'r') as file:
                        content = json.load(file)
                        if 'metadata' in content:
                            j = content['metadata'].get('jobs')
                            m = content['metadata'].get('machines')
                            if j and m: detected_size_label = f"{j}_{m}"

                        for solver, res in content['results'].items():
                            if "error" in res: continue
                            known_solvers.add(solver)
                            size_data.append({
                                "Solver": solver,
                                "Gap": float(res.get('gap_pct', 0)),
                                "Time": float(res.get('time', 0))
                            })
                except: pass
            
            if size_data:
                df = pd.DataFrame(size_data)
                means = df.groupby("Solver")[["Gap", "Time"]].mean()
                for solver, row in means.iterrows():
                    global_stats.append({"Size": detected_size_label, "Solver": solver, "AvgGap": row["Gap"], "AvgTime": row["Time"]})

        if not global_stats: return
        df_global = pd.DataFrame(global_stats)
        solvers_list = sorted(list(known_solvers))
        cols = ["Problem Size"] + solvers_list
        
        for tree in [self.tree_global_gap, self.tree_global_time]:
            tree["columns"] = cols
            tree.heading("Problem Size", text="Problem Size")
            tree.column("Problem Size", width=120, anchor='w')
            for s in solvers_list:
                tree.heading(s, text=s)
                tree.column(s, width=80, anchor='center')

        if not df_global.empty:
            piv_gap = df_global.pivot_table(index='Size', columns='Solver', values='AvgGap')
            piv_time = df_global.pivot_table(index='Size', columns='Solver', values='AvgTime')
            unique_sizes = df_global['Size'].unique()
            try: sorted_sizes = sorted(unique_sizes, key=lambda x: (int(str(x).split('_')[0]), int(str(x).split('_')[1])))
            except: sorted_sizes = sorted(unique_sizes)

            for sz in sorted_sizes:
                row_gap = [str(sz)]
                for s in solvers_list:
                    val = piv_gap.loc[sz, s] if (sz in piv_gap.index and s in piv_gap.columns) else "-"
                    row_gap.append(f"{val:.2f}%" if val != "-" else "-")
                self.tree_global_gap.insert("", "end", values=row_gap)

                row_time = [str(sz)]
                for s in solvers_list:
                    val = piv_time.loc[sz, s] if (sz in piv_time.index and s in piv_time.columns) else "-"
                    row_time.append(f"{val:.4f}" if val != "-" else "-")
                self.tree_global_time.insert("", "end", values=row_time)

    # ------------------------------------------------------------------
    # TAB 2: INSTANCE STATISTICS
    # ------------------------------------------------------------------
    def setup_comparison_tab(self):
        self.frame_plots = ttk.Frame(self.tab_comparison)
        self.frame_plots.pack(side='top', fill='both', expand=True, padx=5, pady=5)
        self.comp_figure, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(12, 4))
        self.comp_canvas = FigureCanvasTkAgg(self.comp_figure, master=self.frame_plots)
        self.comp_canvas.get_tk_widget().pack(fill='both', expand=True)

        self.frame_table = ttk.LabelFrame(self.tab_comparison, text=" Results (Double-click for Gantt) ", padding=5)
        self.frame_table.pack(side='bottom', fill='x', padx=10, pady=10)
        scroll_y = ttk.Scrollbar(self.frame_table)
        scroll_y.pack(side='right', fill='y')
        
        toolbar = ttk.Frame(self.frame_table)
        toolbar.pack(side='top', fill='x')
        ttk.Button(toolbar, text="💾 Export Table", command=lambda: self.export_treeview(self.tree, "instance_comparison.csv")).pack(side='right')

        cols = ("Instance", "Solver", "Avg Found", "Best Found", "StdDev", "Reps", "Best Known", "Gap", "Time")
        self.tree = ttk.Treeview(self.frame_table, columns=cols, show='headings', yscrollcommand=scroll_y.set, height=10)
        self.tree.pack(fill='both', expand=True)
        scroll_y.config(command=self.tree.yview)
        
        for c in cols: 
            self.tree.heading(c, text=c, command=lambda _c=c: self.sort_treeview(_c, False))
            
        self.tree.column("Instance", width=110)
        self.tree.column("Solver", width=80)
        self.tree.column("Avg Found", width=80)
        self.tree.column("Best Found", width=80)
        self.tree.column("StdDev", width=60)
        self.tree.column("Reps", width=50)
        self.tree.column("Best Known", width=80)
        self.tree.column("Gap", width=70)
        self.tree.column("Time", width=70)
        
        self.tree.bind("<Double-1>", self.on_tree_double_click)
        self.tree.tag_configure('optimal', background='#d4edda')
        self.tree.tag_configure('bad', background='#f8d7da')

    def sort_treeview(self, col, reverse):
        l = [(self.tree.set(k, col), k) for k in self.tree.get_children('')]
        try: l.sort(key=lambda t: float(t[0].replace('%', '')), reverse=reverse)
        except: l.sort(key=lambda t: t[0], reverse=reverse)
        for index, (_, k) in enumerate(l): self.tree.move(k, '', index)
        self.tree.heading(col, command=lambda: self.sort_treeview(col, not reverse))

    def on_tree_double_click(self, event):
        sel = self.tree.selection()
        if not sel: return
        vals = self.tree.item(sel[0], "values")
        self.notebook.select(self.tab_gantt)
        self.combo_inst.set(vals[0]); self.on_inst_select(None)
        self.combo_solv.set(vals[1]); self.draw_gantt()

    def update_plots(self):
        self.ax1.clear(); self.ax2.clear()
        if self.results_df is None or self.results_df.empty: self.comp_canvas.draw(); return
        
        solvers = sorted(self.results_df["Solver"].unique())
        gap_data = [self.results_df[self.results_df["Solver"]==s]["Gap"].values for s in solvers]
        colors = plt.cm.Set3.colors
        
        bplot = self.ax1.boxplot(gap_data, tick_labels=solvers, patch_artist=True, medianprops=dict(color="black", linewidth=1.5))
        for patch, color in zip(bplot['boxes'], colors): patch.set_facecolor(color)
        self.ax1.set_title("Gap Distribution"); self.ax1.set_ylabel("Gap %"); self.ax1.grid(axis='y', linestyle='--')
        
        avg_time = self.results_df.groupby("Solver")["Time"].mean()
        avg_time.plot(kind='bar', ax=self.ax2, color=[colors[i%len(colors)] for i in range(len(avg_time))])
        self.ax2.set_xlabel(""); self.ax2.set_title("Avg Time (s)")
        self.comp_figure.tight_layout(); self.comp_canvas.draw()

    def update_table(self):
        for i in self.tree.get_children(): self.tree.delete(i)
        if self.results_df is None or self.results_df.empty: return
        
        for _, row in self.results_df.sort_values(["Instance", "Gap"]).iterrows():
            gap = row["Gap"]
            tags = ('optimal',) if gap == 0 else ('bad',) if gap > 5 else ()
            
            self.tree.insert("", "end", values=(
                row["Instance"], 
                row["Solver"], 
                f"{row['Avg Found']:.1f}", 
                int(row["Best Found"]),
                f"{row['StdDev']:.2f}",
                int(row["Reps"]),
                int(row["Best Known"]), 
                f"{gap:.2f}%", 
                f"{row['Time']:.4f}"
            ), tags=tags)

    # ------------------------------------------------------------------
    # TAB 3: BENCHMARKS
    # ------------------------------------------------------------------
    def setup_benchmarks_tab(self):
        self.bench_pane = ttk.PanedWindow(self.tab_benchmarks, orient=tk.VERTICAL)
        self.bench_pane.pack(fill='both', expand=True, padx=5, pady=5)
        self.detail_notebook = ttk.Notebook(self.bench_pane)
        self.bench_pane.add(self.detail_notebook, weight=3)

        self.frame_gap_table = ttk.Frame(self.detail_notebook)
        self.detail_notebook.add(self.frame_gap_table, text=" 📉 Detailed Gap % ")
        ttk.Button(self.frame_gap_table, text="💾 Export", command=lambda: self.export_treeview(self.tree_gap, "detailed_gap.csv")).pack(side='top', anchor='e')
        self.tree_gap = ttk.Treeview(self.frame_gap_table, show='headings')
        self.tree_gap.pack(fill='both', expand=True)

        self.frame_time_table = ttk.Frame(self.detail_notebook)
        self.detail_notebook.add(self.frame_time_table, text=" ⏱️ Detailed Time (s) ")
        ttk.Button(self.frame_time_table, text="💾 Export", command=lambda: self.export_treeview(self.tree_time, "detailed_time.csv")).pack(side='top', anchor='e')
        self.tree_time = ttk.Treeview(self.frame_time_table, show='headings')
        self.tree_time.pack(fill='both', expand=True)

        frame_summary = ttk.LabelFrame(self.bench_pane, text=" Aggregate Performance ", padding=5)
        self.bench_pane.add(frame_summary, weight=1)
        cols = ("Solver", "Avg Gap (%)", "Avg Time (s)", "Best Found (Count)")
        self.bench_tree = ttk.Treeview(frame_summary, columns=cols, show='headings', height=4)
        self.bench_tree.pack(fill='both', expand=True)
        for c in cols: self.bench_tree.heading(c, text=c)

    def update_benchmarks_tab(self):
        for t in [self.tree_gap, self.tree_time, self.bench_tree]:
            for item in t.get_children(): t.delete(item)
        if self.results_df is None or self.results_df.empty: return

        solvers = sorted(self.results_df["Solver"].unique())
        instances = sorted(self.results_df["Instance"].unique())
        cols = ["Instance"] + solvers
        
        for tree in [self.tree_gap, self.tree_time]:
            tree["columns"] = cols
            tree.heading("Instance", text="Instance")
            tree.column("Instance", width=120, anchor="w")
            for s in solvers: tree.heading(s, text=s); tree.column(s, width=80, anchor="center")

        pivot_gap = self.results_df.pivot_table(index='Instance', columns='Solver', values='Gap', aggfunc='first')
        pivot_time = self.results_df.pivot_table(index='Instance', columns='Solver', values='Time', aggfunc='first')

        for inst in instances:
            row_gap = [inst]
            row_time = [inst]
            for s in solvers:
                vg = pivot_gap.loc[inst, s] if s in pivot_gap.columns else 0
                vt = pivot_time.loc[inst, s] if s in pivot_time.columns else 0
                row_gap.append(f"{vg:.2f}%")
                row_time.append(f"{vt:.4f}")
            self.tree_gap.insert("", "end", values=row_gap)
            self.tree_time.insert("", "end", values=row_time)

        summary = self.results_df.groupby("Solver")[["Gap", "Time"]].mean().reset_index()
        best_counts = {}
        for inst in instances:
            subset = self.results_df[self.results_df["Instance"] == inst]
            if subset.empty: continue
            min_val = subset["Avg Found"].min()
            winners = subset[subset["Avg Found"] == min_val]["Solver"].tolist()
            for w in winners:
                best_counts[w] = best_counts.get(w, 0) + 1

        for _, row in summary.iterrows():
            self.bench_tree.insert("", "end", values=(row["Solver"], f"{row['Gap']:.2f}%", f"{row['Time']:.4f}", best_counts.get(row["Solver"], 0)))

    # ------------------------------------------------------------------
    # TAB 4: GANTT CHART
    # ------------------------------------------------------------------
    def setup_gantt_tab(self):
        ctrl = ttk.LabelFrame(self.tab_gantt, text=" Chart Controls ", padding=10)
        ctrl.pack(fill='x', padx=10, pady=5)
        
        ttk.Label(ctrl, text="Instance:").pack(side='left', padx=(0, 5))
        self.var_inst = tk.StringVar()
        self.combo_inst = ttk.Combobox(ctrl, textvariable=self.var_inst, width=20, state="readonly")
        self.combo_inst.pack(side='left', padx=5)
        self.combo_inst.bind("<<ComboboxSelected>>", self.on_inst_select)
        
        ttk.Label(ctrl, text="Solver:").pack(side='left', padx=(15, 5))
        self.var_solv = tk.StringVar()
        self.combo_solv = ttk.Combobox(ctrl, textvariable=self.var_solv, width=15, state="readonly")
        self.combo_solv.pack(side='left', padx=5)
        
        ttk.Button(ctrl, text="📊 Generate Gantt", command=self.draw_gantt).pack(side='left', padx=20)

        self.gantt_frame = ttk.Frame(self.tab_gantt)
        self.gantt_frame.pack(fill='both', expand=True, padx=10, pady=5)
        self.gantt_fig, self.gantt_ax = plt.subplots(figsize=(12, 6))
        self.gantt_fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.1)
        self.gantt_can = FigureCanvasTkAgg(self.gantt_fig, master=self.gantt_frame)
        NavigationToolbar2Tk(self.gantt_can, self.gantt_frame).update()
        self.gantt_can.get_tk_widget().pack(fill='both', expand=True)

    def update_gantt_selectors(self):
        if self.results_df is None or self.results_df.empty: return
        self.combo_inst['values'] = sorted(self.results_df["Instance"].unique())
        if self.combo_inst['values']: self.combo_inst.current(0); self.on_inst_select(None)

    def on_inst_select(self, event):
        inst = self.var_inst.get()
        if not inst or self.results_df.empty: return
        solvers = sorted(self.results_df[self.results_df["Instance"]==inst]["Solver"].unique())
        self.combo_solv['values'] = solvers
        if solvers: self.combo_solv.current(0)
        else: self.combo_solv.set('')

    def find_benchmark_file(self, instance_name):
        if self.root_benchmarks_dir:
            for root, dirs, files in os.walk(self.root_benchmarks_dir):
                if f"{instance_name}.txt" in files:
                    return os.path.join(root, f"{instance_name}.txt")
        return None

    def draw_gantt(self):
        inst = self.var_inst.get()
        solv = self.var_solv.get()
        
        self.gantt_ax.clear()
        if not inst or not solv:
            self.gantt_ax.text(0.5, 0.5, "Select Instance & Solver", ha='center'); self.gantt_can.draw(); return

        try:
            row = self.results_df[(self.results_df["Instance"]==inst) & (self.results_df["Solver"]==solv)].iloc[0]
            inst_path = self.find_benchmark_file(inst)
            
            if not inst_path:
                self.gantt_ax.text(0.5, 0.5, f"Benchmark file not found: {inst}", ha='center'); self.gantt_can.draw(); return
                
            instance = core.FSSPInstance.from_file(inst_path)
            
            comp = [[0]*(instance.num_machines+1) for _ in range(len(row["Sequence"])+1)]
            colors = plt.cm.tab20.colors
            
            for i, job in enumerate(row["Sequence"], 1):
                times = instance.jobs[job]
                c = colors[(i-1) % 20]
                for m in range(1, instance.num_machines + 1):
                    start = max(comp[i-1][m], comp[i][m-1])
                    dur = times[m-1]
                    comp[i][m] = start + dur
                    self.gantt_ax.barh(m-1, dur, left=start, color=c, edgecolor='black', alpha=0.9)
            
            self.gantt_ax.set_yticks(range(instance.num_machines))
            self.gantt_ax.set_yticklabels([f"M{i+1}" for i in range(instance.num_machines)])
            
            if row["Reps"] > 1:
                title = f"{inst} | {solv} | Avg: {row['Avg Found']:.1f} | Best: {int(row['Best Found'])} | SD: {row['StdDev']:.2f} | Gap: {row['Gap']}%"
            else:
                title = f"{inst} | {solv} | Found: {int(row['Avg Found'])} | Gap: {row['Gap']}%"

            self.gantt_ax.set_title(title)
            self.gantt_can.draw()
        except Exception as e:
            self.gantt_ax.text(0.5, 0.5, f"Error: {str(e)}", ha='center'); self.gantt_can.draw()

    # ------------------------------------------------------------------
    # TAB 5: SEQUENCES
    # ------------------------------------------------------------------
    def setup_sequences_tab(self):
        ctrl = ttk.Frame(self.tab_sequences)
        ctrl.pack(fill='x', padx=10, pady=10)
        
        ttk.Label(ctrl, text="Select Instance:").pack(side='left')
        self.var_seq_inst = tk.StringVar()
        self.combo_seq_inst = ttk.Combobox(ctrl, textvariable=self.var_seq_inst, state="readonly", width=30)
        self.combo_seq_inst.pack(side='left', padx=10)
        self.combo_seq_inst.bind("<<ComboboxSelected>>", self.display_sequences)
        
        ttk.Button(ctrl, text="📋 Copy", command=self.copy_sequences).pack(side='right')

        frame_text = ttk.Frame(self.tab_sequences)
        frame_text.pack(fill='both', expand=True, padx=10, pady=5)
        
        self.seq_text = tk.Text(frame_text, wrap='word', font=("Consolas", 10))
        self.seq_text.pack(side='left', fill='both', expand=True)
        
        scroll = ttk.Scrollbar(frame_text, command=self.seq_text.yview)
        scroll.pack(side='right', fill='y')
        self.seq_text['yscrollcommand'] = scroll.set
        self.seq_text.tag_configure("header", font=("Consolas", 11, "bold"), foreground="#2980b9")

    def update_sequences_selector(self):
        if self.results_df is None or self.results_df.empty: return
        self.combo_seq_inst['values'] = sorted(self.results_df["Instance"].unique())
        if self.combo_seq_inst['values']: self.combo_seq_inst.current(0); self.display_sequences(None)

    def display_sequences(self, event):
        inst = self.var_seq_inst.get()
        if not inst or self.results_df.empty: return
        self.seq_text.delete(1.0, tk.END)
        subset = self.results_df[self.results_df["Instance"] == inst].sort_values("Avg Found")
        self.seq_text.insert(tk.END, f"=== Job Sequences: {inst} ===\n\n", "header")
        for _, row in subset.iterrows():
            if row["Reps"] > 1:
                header = f"🔹 {row['Solver']} (Avg: {row['Avg Found']:.1f} | Best: {int(row['Best Found'])} | Gap: {row['Gap']}%)\n"
            else:
                header = f"🔹 {row['Solver']} (MKSP: {int(row['Avg Found'])} | Gap: {row['Gap']}%)\n"
            self.seq_text.insert(tk.END, header, "header")
            self.seq_text.insert(tk.END, f"Order: {' -> '.join(row['Sequence'])}\n\n")

    def copy_sequences(self):
        self.root.clipboard_clear(); self.root.clipboard_append(self.seq_text.get(1.0, tk.END))
        messagebox.showinfo("Copied", "Text copied to clipboard!")

    # ------------------------------------------------------------------
    # TAB 6: CONFIG (UPDATED)
    # ------------------------------------------------------------------
    def setup_config_tab(self):
        self.config_tree = ttk.Treeview(self.tab_config, columns=("Value"), show="tree headings")
        self.config_tree.heading("#0", text="Solver / Parameter"); self.config_tree.heading("Value", text="Value")
        self.config_tree.column("#0", width=300); self.config_tree.column("Value", width=200)
        scroll = ttk.Scrollbar(self.tab_config, orient="vertical", command=self.config_tree.yview)
        self.config_tree.configure(yscrollcommand=scroll.set)
        self.config_tree.pack(side='left', fill='both', expand=True, padx=10, pady=10)
        scroll.pack(side='right', fill='y', pady=10)

    def update_config_tab(self):
        for item in self.config_tree.get_children(): self.config_tree.delete(item)
        
        # 1. Top Section: Run Metadata
        if self.run_metadata:
            meta_id = self.config_tree.insert("", "end", text="Run Metadata", open=True)
            self.config_tree.insert(meta_id, "end", text="Date", values=(self.run_metadata.get("Date", "N/A"),))
            self.config_tree.insert(meta_id, "end", text="Time", values=(self.run_metadata.get("Time", "N/A"),))
            self.config_tree.insert(meta_id, "end", text="Repetitions", values=(self.run_metadata.get("Repetitions", "1"),))

        # 2. Solvers
        if not self.solver_configs: return
        for solver, params in self.solver_configs.items():
            parent_id = self.config_tree.insert("", "end", text=solver, open=True)
            if isinstance(params, dict):
                for key, val in params.items(): self.config_tree.insert(parent_id, "end", text=key, values=(str(val),))
            else: self.config_tree.insert(parent_id, "end", text="Info", values=(str(params),))

if __name__ == "__main__":
    root = tk.Tk()
    app = FSSPVisualizerGUI(root)
    root.mainloop()