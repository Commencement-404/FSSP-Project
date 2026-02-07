import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import json
import os
import csv  # Required for CSV export
import pandas as pd
from pathlib import Path

# Try to import fssp_core
try:
    import fssp_core as core
except ImportError:
    core = None

# --- ROBUST PATH CONFIGURATION ---
CURRENT_SCRIPT_DIR = Path(__file__).parent.resolve()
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

DEFAULT_RESULTS_ROOT = CURRENT_SCRIPT_DIR / "results"


class FSSPVisualizerGUI:
    def __init__(self, parent_container):
        self.root = parent_container
        
        # State
        self.results_df = None
        self.solver_configs = {}
        self.run_metadata = {} 
        self.root_results_dir = DEFAULT_RESULTS_ROOT
        
        # Build UI
        self.setup_layout()
        if self.root_results_dir.exists():
            self.populate_size_dropdown()

    # --- HELPER: CSV EXPORT ---
    def export_tree_to_csv(self, tree, default_name="export.csv"):
        """Exports the current content of a Treeview to a CSV file."""
        if not tree.get_children():
            messagebox.showwarning("Export", "No data to export.")
            return

        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
            initialfile=default_name
        )
        if not filename: return

        try:
            with open(filename, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                # Write Headers (Display text, not internal column ID)
                headers = [tree.heading(col)['text'] for col in tree['columns']]
                writer.writerow(headers)
                
                # Write Rows
                for item in tree.get_children():
                    row = tree.item(item)['values']
                    writer.writerow(row)
            
            messagebox.showinfo("Success", f"Data exported to {os.path.basename(filename)}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to export: {e}")

    # --- SORTING LOGIC ---
    def enable_sorting(self, tree):
        for col in tree['columns']:
            tree.heading(col, command=lambda c=col: self._sort_tree(tree, c, False))

    def _sort_tree(self, tree, col, descending):
        data = [(tree.set(child, col), child) for child in tree.get_children('')]
        def convert(val):
            if val == "-" or val == "": return float('inf')
            try: return float(val.replace('%', '').strip())
            except ValueError: return val.lower()

        data.sort(key=lambda t: convert(t[0]), reverse=descending)

        for index, (val, item) in enumerate(data):
            tree.move(item, '', index)
        tree.heading(col, command=lambda: self._sort_tree(tree, col, not descending))

    def setup_layout(self):
        # --- Top Nav ---
        nav_frame = ttk.LabelFrame(self.root, text=" 📂 Data Source ", padding=10)
        nav_frame.pack(fill='x', padx=10, pady=5)
        
        ttk.Button(nav_frame, text="📂 Select Root", command=self.browse_results_folder).pack(side='left', padx=(5, 15))
        
        ttk.Label(nav_frame, text="Size:").pack(side='left', padx=5)
        self.var_size = tk.StringVar()
        self.combo_size = ttk.Combobox(nav_frame, textvariable=self.var_size, state="readonly", width=15)
        self.combo_size.pack(side='left', padx=5)
        self.combo_size.bind("<<ComboboxSelected>>", self.on_size_change)
        
        ttk.Label(nav_frame, text="Timestamp:").pack(side='left', padx=(15, 5))
        self.var_stamp = tk.StringVar()
        self.combo_stamp = ttk.Combobox(nav_frame, textvariable=self.var_stamp, state="readonly", width=25)
        self.combo_stamp.pack(side='left', padx=5)
        self.combo_stamp.bind("<<ComboboxSelected>>", self.on_timestamp_change)
        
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

    # --- DATA LOADING ---
    def browse_results_folder(self):
        folder_selected = filedialog.askdirectory(initialdir=os.getcwd(), title="Select Results Root Directory")
        if folder_selected:
            self.root_results_dir = Path(folder_selected)
            self.populate_size_dropdown()
            if self.notebook.index(self.notebook.select()) == 0:
                self.update_overall_tab()

    def populate_size_dropdown(self):
        path = Path(self.root_results_dir)
        if not path.exists(): return
        sizes = sorted([d.name for d in path.iterdir() if d.is_dir()])
        self.combo_size['values'] = sizes
        if sizes: 
            self.combo_size.current(0)
            self.on_size_change(None)
        else:
            self.combo_size.set('')
            self.combo_stamp.set('')

    def on_size_change(self, event):
        selected_size = self.var_size.get()
        if not selected_size: return
        size_path = self.root_results_dir / selected_size
        if size_path.exists():
            timestamps = sorted([d.name for d in size_path.iterdir() if d.is_dir()], reverse=True)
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

    def load_data(self):
        size, stamp = self.var_size.get(), self.var_stamp.get()
        cols = ["Instance", "Solver", "Avg Found", "Best Found", "StdDev", "Reps", "Best Known", "Gap", "Time", "Sequence"]

        if not size or not stamp: 
            self.results_df = pd.DataFrame(columns=cols)
            self.refresh_all_tabs()
            return
        
        full_path = self.root_results_dir / size / stamp
        json_files = list(full_path.glob("*.json"))
        
        data_rows = []
        self.solver_configs = {} 
        self.run_metadata = {}

        for i, f in enumerate(json_files):
            try:
                with open(f, 'r') as file:
                    content = json.load(file)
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
                        if "parameters" in res:
                            self.solver_configs[solver] = res["parameters"]
                                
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
            except Exception as e: print(f"Error loading {f}: {e}")
        
        if data_rows: self.results_df = pd.DataFrame(data_rows)
        else: self.results_df = pd.DataFrame(columns=cols)
        self.refresh_all_tabs()

    def refresh_all_tabs(self):
        self.update_plots()
        self.update_benchmarks_tab()
        self.update_table()
        self.update_gantt_selectors()
        self.update_sequences_selector() 
        self.update_config_tab()

    # --- TAB 1: OVERALL ---
    def setup_overall_tab(self):
        pane = ttk.PanedWindow(self.tab_overall, orient=tk.VERTICAL)
        pane.pack(fill='both', expand=True, padx=5, pady=5)
        self.tree_global_gap = self.create_summary_tree(pane, " 📉 Average Gap (%) ")
        self.tree_global_time = self.create_summary_tree(pane, " ⏱️ Average Time (s) ")

    def create_summary_tree(self, parent, title):
        # Create Frame
        frame = ttk.LabelFrame(parent, text=title, padding=5)
        
        # Add to Notebook or PanedWindow
        if isinstance(parent, ttk.Notebook):
            parent.add(frame, text=title.strip())
        else:
            parent.add(frame, weight=1)

        # Toolbar for export
        btn_frame = ttk.Frame(frame)
        btn_frame.pack(side='top', fill='x')
        
        tree = ttk.Treeview(frame, show='headings', height=8)
        
        # Export Button
        ttk.Button(btn_frame, text="💾 Export CSV", 
                   command=lambda: self.export_tree_to_csv(tree, "summary_export.csv")
                   ).pack(side='right')

        sc = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sc.set)
        tree.pack(side='left', fill='both', expand=True)
        sc.pack(side='right', fill='y')
        return tree

    def update_overall_tab(self):
        for t in [self.tree_global_gap, self.tree_global_time]:
            for item in t.get_children(): t.delete(item)
            
        if not self.root_results_dir.exists(): return
        
        global_stats = []
        known_solvers = set()

        for size_path in sorted(self.root_results_dir.iterdir()):
            if not size_path.is_dir(): continue
            stamps = sorted([d for d in size_path.iterdir() if d.is_dir()], reverse=True)
            if not stamps: continue
            latest_path = stamps[0]
            json_files = list(latest_path.glob("*.json"))
            size_data = [] 
            for f in json_files:
                try:
                    with open(f, 'r') as file:
                        content = json.load(file)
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
                    global_stats.append({
                        "Size": size_path.name, 
                        "Solver": solver, 
                        "AvgGap": row["Gap"], 
                        "AvgTime": row["Time"]
                    })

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
            self.enable_sorting(tree) 

        piv_gap = df_global.pivot_table(index='Size', columns='Solver', values='AvgGap')
        piv_time = df_global.pivot_table(index='Size', columns='Solver', values='AvgTime')
        
        def size_key(s):
            try: return tuple(map(int, s.split('_')))
            except: return (0,0)
        sorted_sizes = sorted(df_global['Size'].unique(), key=size_key)

        for sz in sorted_sizes:
            row_gap = [sz]
            row_time = [sz]
            for s in solvers_list:
                vg = piv_gap.loc[sz, s] if (sz in piv_gap.index and s in piv_gap.columns) else "-"
                vt = piv_time.loc[sz, s] if (sz in piv_time.index and s in piv_time.columns) else "-"
                row_gap.append(f"{vg:.2f}%" if vg != "-" else "-")
                row_time.append(f"{vt:.4f}" if vt != "-" else "-")
            self.tree_global_gap.insert("", "end", values=row_gap)
            self.tree_global_time.insert("", "end", values=row_time)

    # --- TAB 2: INSTANCE STATS ---
    def setup_comparison_tab(self):
        self.frame_plots = ttk.Frame(self.tab_comparison)
        self.frame_plots.pack(side='top', fill='both', expand=True, padx=5, pady=5)
        
        self.comp_figure, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(12, 4))
        self.comp_canvas = FigureCanvasTkAgg(self.comp_figure, master=self.frame_plots)
        self.comp_canvas.get_tk_widget().pack(fill='both', expand=True)

        self.frame_table = ttk.LabelFrame(self.tab_comparison, text=" Results Table ", padding=5)
        self.frame_table.pack(side='bottom', fill='x', padx=10, pady=10)
        
        # Control Bar for Table
        ctrl_bar = ttk.Frame(self.frame_table)
        ctrl_bar.pack(side='top', fill='x', pady=2)
        
        # CSV Export Button
        ttk.Button(ctrl_bar, text="💾 Export CSV", 
                   command=lambda: self.export_tree_to_csv(self.tree, "instance_stats.csv")
                   ).pack(side='right', padx=5)

        # Gantt Button
        ttk.Button(ctrl_bar, text="📊 View Gantt for Selection", 
                   command=self.view_selected_gantt
                   ).pack(side='right', padx=5)

        scroll_y = ttk.Scrollbar(self.frame_table)
        scroll_y.pack(side='right', fill='y')
        
        cols = ("Instance", "Solver", "Avg Found", "Best Found", "StdDev", "Reps", "Best Known", "Gap", "Time")
        self.tree = ttk.Treeview(self.frame_table, columns=cols, show='headings', yscrollcommand=scroll_y.set, height=10)
        self.tree.pack(fill='both', expand=True)
        scroll_y.config(command=self.tree.yview)
        
        for c in cols: self.tree.heading(c, text=c)
        self.tree.column("Instance", width=110)
        
        # REMOVED DOUBLE CLICK BINDING as per request
        # self.tree.bind("<Double-1>", self.on_tree_double_click)
        
        self.tree.tag_configure('optimal', background='#d4edda')
        self.tree.tag_configure('bad', background='#f8d7da')
        
        self.enable_sorting(self.tree)

    def update_plots(self):
        self.ax1.clear(); self.ax2.clear()
        if self.results_df is None or self.results_df.empty: self.comp_canvas.draw(); return
        
        solvers = sorted(self.results_df["Solver"].unique())
        gap_data = [self.results_df[self.results_df["Solver"]==s]["Gap"].values for s in solvers]
        
        self.ax1.boxplot(gap_data, tick_labels=solvers, patch_artist=True)
        self.ax1.set_title("Gap Distribution"); self.ax1.set_ylabel("Gap %"); self.ax1.grid(axis='y', linestyle='--')
        
        avg_time = self.results_df.groupby("Solver")["Time"].mean()
        avg_time.plot(kind='bar', ax=self.ax2, rot=45)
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

    def view_selected_gantt(self):
        """Called by the new button to view Gantt chart."""
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("Select Row", "Please select a row in the table first.")
            return
        
        vals = self.tree.item(sel[0], "values")
        self.notebook.select(self.tab_gantt)
        self.combo_inst.set(vals[0])
        self.on_inst_select(None)
        self.combo_solv.set(vals[1])
        self.draw_gantt()

    # --- TAB 3: BENCHMARKS ---
    def setup_benchmarks_tab(self):
        self.bench_pane = ttk.PanedWindow(self.tab_benchmarks, orient=tk.VERTICAL)
        self.bench_pane.pack(fill='both', expand=True, padx=5, pady=5)
        self.detail_notebook = ttk.Notebook(self.bench_pane)
        self.bench_pane.add(self.detail_notebook, weight=3)

        self.tree_gap = self.create_summary_tree(self.detail_notebook, "Gap Details")
        self.tree_time = self.create_summary_tree(self.detail_notebook, "Time Details")

        frame_summary = ttk.LabelFrame(self.bench_pane, text=" Aggregate Performance ", padding=5)
        self.bench_pane.add(frame_summary, weight=1)
        
        # Export Button for Aggregate
        btn_fr = ttk.Frame(frame_summary)
        btn_fr.pack(side='top', fill='x')
        ttk.Button(btn_fr, text="💾 Export CSV", 
                   command=lambda: self.export_tree_to_csv(self.bench_tree, "aggregate_stats.csv")
                   ).pack(side='right')

        cols = ("Solver", "Avg Gap (%)", "Avg Time (s)", "Best Found (Count)")
        self.bench_tree = ttk.Treeview(frame_summary, columns=cols, show='headings', height=4)
        self.bench_tree.pack(fill='both', expand=True)
        for c in cols: self.bench_tree.heading(c, text=c)
        
        self.enable_sorting(self.bench_tree) 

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
            self.enable_sorting(tree)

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

        # Aggregate Summary
        summary = self.results_df.groupby("Solver")[["Gap", "Time"]].mean().reset_index()
        best_counts = {}
        for inst in instances:
            subset = self.results_df[self.results_df["Instance"] == inst]
            if subset.empty: continue
            min_val = subset["Avg Found"].min()
            winners = subset[subset["Avg Found"] == min_val]["Solver"].tolist()
            for w in winners: best_counts[w] = best_counts.get(w, 0) + 1

        for _, row in summary.iterrows():
            self.bench_tree.insert("", "end", values=(
                row["Solver"], f"{row['Gap']:.2f}%", f"{row['Time']:.4f}", best_counts.get(row["Solver"], 0)
            ))

    # --- TAB 4: GANTT ---
    def setup_gantt_tab(self):
        ctrl = ttk.LabelFrame(self.tab_gantt, text=" Chart Controls ", padding=10)
        ctrl.pack(fill='x', padx=10, pady=5)
        
        ttk.Label(ctrl, text="Instance:").pack(side='left')
        self.var_inst = tk.StringVar()
        self.combo_inst = ttk.Combobox(ctrl, textvariable=self.var_inst, width=20, state="readonly")
        self.combo_inst.pack(side='left', padx=5)
        self.combo_inst.bind("<<ComboboxSelected>>", self.on_inst_select)
        
        ttk.Label(ctrl, text="Solver:").pack(side='left', padx=10)
        self.var_solv = tk.StringVar()
        self.combo_solv = ttk.Combobox(ctrl, textvariable=self.var_solv, width=15, state="readonly")
        self.combo_solv.pack(side='left', padx=5)
        
        ttk.Button(ctrl, text="📊 Generate Gantt", command=self.draw_gantt).pack(side='left', padx=20)

        self.gantt_frame = ttk.Frame(self.tab_gantt)
        self.gantt_frame.pack(fill='both', expand=True, padx=10, pady=5)
        self.gantt_fig, self.gantt_ax = plt.subplots(figsize=(12, 6))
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

    def draw_gantt(self):
        inst = self.var_inst.get()
        solv = self.var_solv.get()
        self.gantt_ax.clear()
        if not inst or not solv: return
        if not core:
            self.gantt_ax.text(0.5, 0.5, "Error: fssp_core not loaded.", ha='center')
            self.gantt_can.draw(); return
        try:
            row = self.results_df[(self.results_df["Instance"]==inst) & (self.results_df["Solver"]==solv)].iloc[0]
            inst_path = None
            if BENCHMARK_BASE:
                for f in BENCHMARK_BASE.rglob(f"{inst}.txt"): inst_path = f; break
            if not inst_path:
                self.gantt_ax.text(0.5, 0.5, f"Benchmark file not found: {inst}", ha='center'); self.gantt_can.draw(); return
                
            instance = core.FSSPInstance.from_file(str(inst_path))
            seq = row["Sequence"]
            
            job_indices = [instance.name_to_idx[j] for j in seq]
            matrix = instance.matrix
            machines = instance.num_machines
            m_finish = [0] * machines
            colors = plt.cm.tab20.colors
            
            for j_idx_in_seq, job_idx in enumerate(job_indices):
                job_times = matrix[job_idx]
                color = colors[j_idx_in_seq % 20]
                start_0 = m_finish[0]
                dur_0 = job_times[0]
                m_finish[0] = start_0 + dur_0
                self.gantt_ax.barh(0, dur_0, left=start_0, color=color, edgecolor='black', alpha=0.9)
                for m in range(1, machines):
                    start = max(m_finish[m], m_finish[m-1])
                    dur = job_times[m]
                    m_finish[m] = start + dur
                    self.gantt_ax.barh(m, dur, left=start, color=color, edgecolor='black', alpha=0.9)

            self.gantt_ax.set_yticks(range(machines))
            self.gantt_ax.set_yticklabels([f"M{i+1}" for i in range(machines)])
            self.gantt_ax.invert_yaxis()
            self.gantt_ax.set_title(f"{inst} | {solv} | Makespan: {int(row['Avg Found'])} | Gap: {row['Gap']}%")
            self.gantt_can.draw()
        except Exception as e:
            self.gantt_ax.text(0.5, 0.5, f"Plot Error: {e}", ha='center'); self.gantt_can.draw()

    # --- TAB 5: SEQUENCES ---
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
            header = f"🔹 {row['Solver']} (Avg: {row['Avg Found']:.1f} | Best: {int(row['Best Found'])})\n"
            self.seq_text.insert(tk.END, header, "header")
            self.seq_text.insert(tk.END, f"Order: {' -> '.join(row['Sequence'])}\n\n")

    def copy_sequences(self):
        self.root.clipboard_clear(); self.root.clipboard_append(self.seq_text.get(1.0, tk.END))
        messagebox.showinfo("Copied", "Text copied to clipboard!")

    # --- TAB 6: CONFIG ---
    def setup_config_tab(self):
        self.config_tree = ttk.Treeview(self.tab_config, columns=("Value"), show="tree headings")
        self.config_tree.heading("#0", text="Parameter"); self.config_tree.heading("Value", text="Value")
        self.config_tree.pack(side='left', fill='both', expand=True, padx=10, pady=10)

    def update_config_tab(self):
        for item in self.config_tree.get_children(): self.config_tree.delete(item)
        if self.run_metadata:
            meta_id = self.config_tree.insert("", "end", text="Run Metadata", open=True)
            for k, v in self.run_metadata.items():
                self.config_tree.insert(meta_id, "end", text=k, values=(v,))
        if not self.solver_configs: return
        for solver, params in self.solver_configs.items():
            parent_id = self.config_tree.insert("", "end", text=solver, open=True)
            if isinstance(params, dict):
                for key, val in params.items(): self.config_tree.insert(parent_id, "end", text=key, values=(str(val),))
            else:
                self.config_tree.insert(parent_id, "end", text="Info", values=(str(params),))


if __name__ == "__main__":
    root = tk.Tk()
    app = FSSPVisualizerGUI(root)
    root.mainloop()