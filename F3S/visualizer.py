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
    def __init__(self, root):
        self.root = root
        self.root.title("FSSP Advanced Visualizer & Comparator (Pro)")
        self.root.geometry("1400x950")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # State
        self.results_df = None
        self.solver_configs = {} 
        self.root_results_dir = "results"
        self.root_benchmarks_dir = os.path.join("benchmarks", "taillard")
        self.current_benchmark_path = "" 
        
        self.setup_layout()
        self.populate_size_dropdown()

    def setup_layout(self):
        # --- Top Nav ---
        nav_frame = ttk.LabelFrame(self.root, text=" 📂 Data Source ", padding=10)
        nav_frame.pack(fill='x', padx=10, pady=5)
        
        # 1. Folder Selection Button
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
        
        # Define Tabs
        self.tab_overall = ttk.Frame(self.notebook)
        self.tab_comparison = ttk.Frame(self.notebook)
        self.tab_benchmarks = ttk.Frame(self.notebook)
        self.tab_gantt = ttk.Frame(self.notebook)
        self.tab_sequences = ttk.Frame(self.notebook) 
        self.tab_config = ttk.Frame(self.notebook)
        
        # Add Tabs (Order Matters)
        self.notebook.add(self.tab_overall, text=' 🌎 Overall Summary ')
        self.notebook.add(self.tab_comparison, text=' 📈 Instance Statistics ')
        self.notebook.add(self.tab_benchmarks, text=' 📊 Benchmark Reports ') 
        self.notebook.add(self.tab_gantt, text=' 📅 Interactive Gantt ')
        self.notebook.add(self.tab_sequences, text=' 🔢 Job Sequences ') 
        self.notebook.add(self.tab_config, text=' 🛠️ Solver Configuration ')
        
        # Setup Content
        self.setup_overall_tab()
        self.setup_comparison_tab()
        self.setup_benchmarks_tab()
        self.setup_gantt_tab()
        self.setup_sequences_tab() 
        self.setup_config_tab()
        
        # Bind tab change
        self.notebook.bind("<<NotebookTabChanged>>", self.on_tab_change)

    def on_tab_change(self, event):
        if self.notebook.index(self.notebook.select()) == 0:
            self.update_overall_tab()

    # ------------------------------------------------------------------
    # DATA LOADING & EXPORT
    # ------------------------------------------------------------------
    def browse_results_folder(self):
        """Allows user to select the root results directory."""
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
        self.current_benchmark_path = os.path.join(self.root_benchmarks_dir, selected_size)
        if os.path.exists(size_path):
            timestamps = sorted([d for d in os.listdir(size_path) if os.path.isdir(os.path.join(size_path, d))], reverse=True)
            self.combo_stamp['values'] = timestamps
            if timestamps: self.combo_stamp.current(0); self.load_data()
            else: self.combo_stamp.set('')
        else: self.combo_stamp.set('')

    def on_timestamp_change(self, event): self.load_data()
    def reload_current(self): self.load_data()

    def export_treeview(self, tree, default_name="export.csv"):
        """Exports data from a Treeview to a CSV file with Excel-safe formatting."""
        if not tree.get_children():
            messagebox.showwarning("Export Failed", "No data to export.")
            return

        file_path = filedialog.asksaveasfilename(defaultextension=".csv",
                                                 initialfile=default_name,
                                                 filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not file_path: return

        try:
            # 'utf-8-sig' adds a BOM, which helps Excel recognize the file as UTF-8 immediately
            with open(file_path, 'w', newline='', encoding='utf-8-sig') as f:
                
                # csv.QUOTE_ALL puts quotes around every single field ("20_5", "1.32%", etc.)
                # This prevents Excel from treating "20_5" as a number/date and stripping the underscore.
                writer = csv.writer(f, quoting=csv.QUOTE_ALL)
                
                # Write Headers
                cols = tree['columns']
                headers = [tree.heading(c)['text'] for c in cols]
                writer.writerow(headers)
                
                # Write Rows
                for item in tree.get_children():
                    # We convert to str() to ensure Tcl objects are strictly treated as strings
                    row_values = [str(val) for val in tree.item(item)['values']]
                    writer.writerow(row_values)
            
            messagebox.showinfo("Export Success", f"Data exported to {os.path.basename(file_path)}")
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    def load_data(self):
        size, stamp = self.var_size.get(), self.var_stamp.get()
        if not size or not stamp: return
        
        full_path = os.path.join(self.root_results_dir, size, stamp)
        json_files = glob.glob(os.path.join(full_path, "*.json"))
        data_rows = []
        self.solver_configs = {} 

        for f in json_files:
            try:
                with open(f, 'r') as file:
                    content = json.load(file)
                    inst = content['metadata']['instance']
                    best_known = content['metadata'].get('best_known_ub', 0)
                    
                    for solver, res in content['results'].items():
                        if "error" in res: continue

                        if "parameters" in res:
                            self.solver_configs[solver] = res["parameters"]
                        elif solver not in self.solver_configs:
                            self.solver_configs[solver] = "No params found."

                        data_rows.append({
                            "Instance": inst, "Solver": solver,
                            "Found": res.get('makespan', 0), "Best Known": best_known,
                            "Gap": res.get('gap_pct', 0.0), "Time": res.get('time', 0.0),
                            "Sequence": res.get('sequence', [])
                        })
            except Exception: pass
        
        self.results_df = pd.DataFrame(data_rows)
        if not self.results_df.empty:
            self.results_df['Gap'] = pd.to_numeric(self.results_df['Gap'], errors='coerce').fillna(0.0)
            self.results_df['Found'] = pd.to_numeric(self.results_df['Found'], errors='coerce').fillna(0)
            self.results_df['Time'] = pd.to_numeric(self.results_df['Time'], errors='coerce').fillna(0)
            
        self.update_plots()
        self.update_benchmarks_tab()
        self.update_table()
        self.update_gantt_selectors()
        self.update_sequences_selector() 
        self.update_config_tab()

    # ------------------------------------------------------------------
    # TAB 1: OVERALL SUMMARY (GLOBAL)
    # ------------------------------------------------------------------
    def setup_overall_tab(self):
        pane = ttk.PanedWindow(self.tab_overall, orient=tk.VERTICAL)
        pane.pack(fill='both', expand=True, padx=5, pady=5)

        # --- Table 1: Average Gap ---
        frame_gap = ttk.LabelFrame(pane, text=" 📉 Global Comparison: Average Gap (%) ", padding=5)
        pane.add(frame_gap, weight=1)
        
        toolbar_gap = ttk.Frame(frame_gap)
        toolbar_gap.pack(side='top', fill='x', pady=2)
        ttk.Button(toolbar_gap, text="💾 Export Gap Table to CSV", 
                   command=lambda: self.export_treeview(self.tree_global_gap, "global_gap_summary.csv")).pack(side='right')

        self.tree_global_gap = ttk.Treeview(frame_gap, show='headings', height=8)
        scroll_g = ttk.Scrollbar(frame_gap, orient="vertical", command=self.tree_global_gap.yview)
        self.tree_global_gap.configure(yscrollcommand=scroll_g.set)
        self.tree_global_gap.pack(side='left', fill='both', expand=True)
        scroll_g.pack(side='right', fill='y')

        # --- Table 2: Average Time ---
        frame_time = ttk.LabelFrame(pane, text=" ⏱️ Global Comparison: Average Time (s) ", padding=5)
        pane.add(frame_time, weight=1)

        toolbar_time = ttk.Frame(frame_time)
        toolbar_time.pack(side='top', fill='x', pady=2)
        ttk.Button(toolbar_time, text="💾 Export Time Table to CSV", 
                   command=lambda: self.export_treeview(self.tree_global_time, "global_time_summary.csv")).pack(side='right')
        
        self.tree_global_time = ttk.Treeview(frame_time, show='headings', height=8)
        scroll_t = ttk.Scrollbar(frame_time, orient="vertical", command=self.tree_global_time.yview)
        self.tree_global_time.configure(yscrollcommand=scroll_t.set)
        self.tree_global_time.pack(side='left', fill='both', expand=True)
        scroll_t.pack(side='right', fill='y')

    def update_overall_tab(self):
        # 1. Clear Tables
        for t in [self.tree_global_gap, self.tree_global_time]:
            for item in t.get_children(): t.delete(item)
            
        if not os.path.exists(self.root_results_dir): return

        # 2. Collect Data
        global_stats = []
        try:
            all_sizes = sorted([d for d in os.listdir(self.root_results_dir) 
                                if os.path.isdir(os.path.join(self.root_results_dir, d))])
        except:
            return
        
        known_solvers = set()

        for size_folder in all_sizes:
            size_path = os.path.join(self.root_results_dir, size_folder)
            try:
                stamps = sorted([d for d in os.listdir(size_path) if os.path.isdir(os.path.join(size_path, d))], reverse=True)
            except: continue
            
            if not stamps: continue
            
            latest_stamp = stamps[0]
            full_path = os.path.join(size_path, latest_stamp)
            json_files = glob.glob(os.path.join(full_path, "*.json"))
            
            size_data = [] 
            
            # Use explicit strings for labels
            detected_size_label = str(size_folder)

            for f in json_files:
                try:
                    with open(f, 'r') as file:
                        content = json.load(file)
                        
                        # --- FIX: Read explicit Jobs/Machines from metadata ---
                        if 'metadata' in content:
                            j = content['metadata'].get('jobs')
                            m = content['metadata'].get('machines')
                            if j and m:
                                detected_size_label = f"{j}_{m}"
                        # ------------------------------------------------------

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
                        "Size": detected_size_label, # Stored as string "20_5"
                        "Solver": solver,
                        "AvgGap": row["Gap"],
                        "AvgTime": row["Time"]
                    })

        if not global_stats: return
        
        df_global = pd.DataFrame(global_stats)
        solvers_list = sorted(list(known_solvers))
        
        # 3. Configure Columns
        cols = ["Problem Size"] + solvers_list
        
        for tree in [self.tree_global_gap, self.tree_global_time]:
            tree["columns"] = cols
            tree.heading("Problem Size", text="Problem Size")
            tree.column("Problem Size", width=120, anchor='w')
            for s in solvers_list:
                tree.heading(s, text=s)
                tree.column(s, width=80, anchor='center')

        # 4. Pivot and Fill Data
        if not df_global.empty:
            piv_gap = df_global.pivot_table(index='Size', columns='Solver', values='AvgGap')
            piv_time = df_global.pivot_table(index='Size', columns='Solver', values='AvgTime')
            
            # Custom sorting
            unique_sizes = df_global['Size'].unique()
            try:
                sorted_sizes = sorted(unique_sizes, key=lambda x: (int(str(x).split('_')[0]), int(str(x).split('_')[1])))
            except:
                sorted_sizes = sorted(unique_sizes)

            for sz in sorted_sizes:
                # Fill Gap Table
                row_gap = [str(sz)] # Force string
                for s in solvers_list:
                    val = piv_gap.loc[sz, s] if (sz in piv_gap.index and s in piv_gap.columns) else "-"
                    row_gap.append(f"{val:.2f}%" if val != "-" else "-")
                self.tree_global_gap.insert("", "end", values=row_gap)

                # Fill Time Table
                row_time = [str(sz)]
                for s in solvers_list:
                    val = piv_time.loc[sz, s] if (sz in piv_time.index and s in piv_time.columns) else "-"
                    row_time.append(f"{val:.4f}" if val != "-" else "-")
                self.tree_global_time.insert("", "end", values=row_time)

    # ------------------------------------------------------------------
    # TAB 2: INSTANCE STATISTICS (COMPARISON)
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
        
        # Add Toolbar
        toolbar = ttk.Frame(self.frame_table)
        toolbar.pack(side='top', fill='x')
        ttk.Button(toolbar, text="💾 Export Table", 
                   command=lambda: self.export_treeview(self.tree, "instance_comparison.csv")).pack(side='right')

        cols = ("Instance", "Solver", "Found", "Best Known", "Gap", "Time")
        self.tree = ttk.Treeview(self.frame_table, columns=cols, show='headings', yscrollcommand=scroll_y.set, height=10)
        self.tree.pack(fill='both', expand=True)
        scroll_y.config(command=self.tree.yview)
        
        for c in cols: self.tree.heading(c, text=c, command=lambda _c=c: self.sort_treeview(_c, False))
        self.tree.bind("<Double-1>", self.on_tree_double_click)
        
        self.tree.tag_configure('optimal', background='#d4edda')
        self.tree.tag_configure('bad', background='#f8d7da')
        self.tree.tag_configure('better', background='#cce5ff')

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
        self.combo_solv.set(vals[1]); self.draw_gantt(None)

    def update_plots(self):
        self.ax1.clear(); self.ax2.clear()
        if self.results_df is None or self.results_df.empty: self.comp_canvas.draw(); return
        
        solvers = sorted(self.results_df["Solver"].unique())
        gap_data = [self.results_df[self.results_df["Solver"]==s]["Gap"].values for s in solvers]
        colors = plt.cm.Set3.colors
        
        bplot = self.ax1.boxplot(gap_data, tick_labels=solvers, patch_artist=True,
                                 medianprops=dict(color="black", linewidth=1.5))
        for patch, color in zip(bplot['boxes'], colors): patch.set_facecolor(color)
        self.ax1.set_title("Gap Distribution"); self.ax1.set_ylabel("Gap %"); self.ax1.grid(axis='y', linestyle='--')
        
        avg_time = self.results_df.groupby("Solver")["Time"].mean()
        avg_time.plot(kind='bar', ax=self.ax2, color=[colors[i%len(colors)] for i in range(len(avg_time))])
        self.ax2.set_xlabel("")
        self.ax2.set_title("Avg Time (s)"); self.comp_figure.tight_layout(); self.comp_canvas.draw()

    def update_table(self):
        for i in self.tree.get_children(): self.tree.delete(i)
        if self.results_df is None or self.results_df.empty: return
        for _, row in self.results_df.sort_values(["Instance", "Gap"]).iterrows():
            gap = row["Gap"]
            tags = ('better',) if gap < 0 else ('optimal',) if gap == 0 else ('bad',) if gap > 5 else ()
            self.tree.insert("", "end", values=(row["Instance"], row["Solver"], int(row["Found"]), 
                             int(row["Best Known"]), f"{gap:.2f}%", f"{row['Time']:.4f}"), tags=tags)

    # ------------------------------------------------------------------
    # TAB 3: BENCHMARK REPORTS (DETAILED TABLES)
    # ------------------------------------------------------------------
    def setup_benchmarks_tab(self):
        self.bench_pane = ttk.PanedWindow(self.tab_benchmarks, orient=tk.VERTICAL)
        self.bench_pane.pack(fill='both', expand=True, padx=5, pady=5)
        
        # --- Top Half: Detailed Data Tables (Tabbed) ---
        self.detail_notebook = ttk.Notebook(self.bench_pane)
        self.bench_pane.add(self.detail_notebook, weight=3)

        # 1. Gap Table Frame
        self.frame_gap_table = ttk.Frame(self.detail_notebook)
        self.detail_notebook.add(self.frame_gap_table, text=" 📉 Detailed Gap % ")
        
        btn_exp_gap = ttk.Button(self.frame_gap_table, text="💾 Export to CSV", 
                                 command=lambda: self.export_treeview(self.tree_gap, "detailed_gap.csv"))
        btn_exp_gap.pack(side='top', anchor='e', padx=5, pady=2)

        self.scroll_gap_y = ttk.Scrollbar(self.frame_gap_table, orient="vertical")
        self.scroll_gap_x = ttk.Scrollbar(self.frame_gap_table, orient="horizontal")
        self.tree_gap = ttk.Treeview(self.frame_gap_table, show='headings', 
                                     yscrollcommand=self.scroll_gap_y.set, 
                                     xscrollcommand=self.scroll_gap_x.set)
        self.scroll_gap_y.config(command=self.tree_gap.yview)
        self.scroll_gap_x.config(command=self.tree_gap.xview)
        
        self.scroll_gap_y.pack(side='right', fill='y')
        self.scroll_gap_x.pack(side='bottom', fill='x')
        self.tree_gap.pack(fill='both', expand=True)

        # 2. Time Table Frame
        self.frame_time_table = ttk.Frame(self.detail_notebook)
        self.detail_notebook.add(self.frame_time_table, text=" ⏱️ Detailed Time (s) ")

        btn_exp_time = ttk.Button(self.frame_time_table, text="💾 Export to CSV", 
                                  command=lambda: self.export_treeview(self.tree_time, "detailed_time.csv"))
        btn_exp_time.pack(side='top', anchor='e', padx=5, pady=2)
        
        self.scroll_time_y = ttk.Scrollbar(self.frame_time_table, orient="vertical")
        self.scroll_time_x = ttk.Scrollbar(self.frame_time_table, orient="horizontal")
        self.tree_time = ttk.Treeview(self.frame_time_table, show='headings', 
                                      yscrollcommand=self.scroll_time_y.set, 
                                      xscrollcommand=self.scroll_time_x.set)
        self.scroll_time_y.config(command=self.tree_time.yview)
        self.scroll_time_x.config(command=self.tree_time.xview)
        
        self.scroll_time_y.pack(side='right', fill='y')
        self.scroll_time_x.pack(side='bottom', fill='x')
        self.tree_time.pack(fill='both', expand=True)

        # --- Bottom Half: Aggregate Summary ---
        frame_summary = ttk.LabelFrame(self.bench_pane, text=" Aggregate Performance (Averages) ", padding=5)
        self.bench_pane.add(frame_summary, weight=1)
        
        ttk.Button(frame_summary, text="💾 Export Summary", 
                   command=lambda: self.export_treeview(self.bench_tree, "aggregate_summary.csv")).pack(side='top', anchor='e', padx=5)

        cols = ("Solver", "Avg Gap (%)", "Avg Time (s)", "Best Found (Count)")
        self.bench_tree = ttk.Treeview(frame_summary, columns=cols, show='headings', height=4)
        self.bench_tree.pack(fill='both', expand=True)
        
        for c in cols:
            self.bench_tree.heading(c, text=c)
            self.bench_tree.column(c, anchor="center")

    def update_benchmarks_tab(self):
        for item in self.tree_gap.get_children(): self.tree_gap.delete(item)
        for item in self.tree_time.get_children(): self.tree_time.delete(item)
        for item in self.bench_tree.get_children(): self.bench_tree.delete(item)
            
        if self.results_df is None or self.results_df.empty: return

        try:
            solvers = sorted(self.results_df["Solver"].unique())
            instances = sorted(self.results_df["Instance"].unique())
            cols = ["Instance"] + solvers
            
            # Update Columns
            for tree in [self.tree_gap, self.tree_time]:
                tree["columns"] = cols
                tree.heading("Instance", text="Instance")
                tree.column("Instance", width=120, anchor="w")
                for s in solvers:
                    tree.heading(s, text=s)
                    tree.column(s, width=80, anchor="center")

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
            best_counts = self.results_df.loc[self.results_df.groupby("Instance")["Found"].idxmin()]["Solver"].value_counts()
            
            for _, row in summary.iterrows():
                solver_name = row["Solver"]
                avg_gap = f"{row['Gap']:.2f}%"
                avg_time = f"{row['Time']:.4f}"
                best_cnt = best_counts.get(solver_name, 0)
                self.bench_tree.insert("", "end", values=(solver_name, avg_gap, avg_time, best_cnt))
                
        except Exception as e:
            print(f"Error updating benchmarks: {e}")

    # ------------------------------------------------------------------
    # TAB 4: GANTT CHART
    # ------------------------------------------------------------------
    def setup_gantt_tab(self):
        ctrl = ttk.Frame(self.tab_gantt); ctrl.pack(fill='x', padx=10, pady=10)
        ttk.Label(ctrl, text="Instance:").pack(side='left')
        self.var_inst = tk.StringVar(); self.combo_inst = ttk.Combobox(ctrl, textvariable=self.var_inst, width=20); self.combo_inst.pack(side='left', padx=5)
        self.combo_inst.bind("<<ComboboxSelected>>", self.on_inst_select)
        ttk.Label(ctrl, text="Solver:").pack(side='left', padx=15)
        self.var_solv = tk.StringVar(); self.combo_solv = ttk.Combobox(ctrl, textvariable=self.var_solv, width=15); self.combo_solv.pack(side='left', padx=5)
        self.combo_solv.bind("<<ComboboxSelected>>", self.draw_gantt)
        
        self.gantt_frame = ttk.Frame(self.tab_gantt); self.gantt_frame.pack(fill='both', expand=True, padx=10, pady=10)
        self.gantt_fig, self.gantt_ax = plt.subplots(figsize=(12, 6))
        self.gantt_can = FigureCanvasTkAgg(self.gantt_fig, master=self.gantt_frame)
        NavigationToolbar2Tk(self.gantt_can, self.gantt_frame).update()
        self.gantt_can.get_tk_widget().pack(fill='both', expand=True)

    def update_gantt_selectors(self):
        if self.results_df is None: return
        self.combo_inst['values'] = sorted(self.results_df["Instance"].unique())
        if self.combo_inst['values']: self.combo_inst.current(0); self.on_inst_select(None)

    def on_inst_select(self, event):
        inst = self.var_inst.get()
        if not inst: return
        solvers = sorted(self.results_df[self.results_df["Instance"]==inst]["Solver"].unique())
        self.combo_solv['values'] = solvers
        if solvers: self.combo_solv.current(0); self.draw_gantt(None)

    def draw_gantt(self, event):
        inst, solv = self.var_inst.get(), self.var_solv.get()
        if not inst or not solv: return
        row = self.results_df[(self.results_df["Instance"]==inst) & (self.results_df["Solver"]==solv)].iloc[0]
        
        try: instance = core.FSSPInstance.from_file(os.path.join(self.current_benchmark_path, f"{inst}.txt"))
        except: return
        
        self.gantt_ax.clear()
        comp = [[0]*(instance.num_machines+1) for _ in range(len(row["Sequence"])+1)]
        colors = plt.cm.tab20.colors
        
        for i, job in enumerate(row["Sequence"], 1):
            times = instance.jobs[job]
            c = colors[i % 20]
            for m in range(1, instance.num_machines + 1):
                start = max(comp[i-1][m], comp[i][m-1])
                dur = times[m-1]
                comp[i][m] = start + dur
                self.gantt_ax.barh(m-1, dur, left=start, color=c, edgecolor='black', alpha=0.9)
                
        self.gantt_ax.set_yticks(range(instance.num_machines))
        self.gantt_ax.set_yticklabels([f"M{i+1}" for i in range(instance.num_machines)])
        self.gantt_ax.set_title(f"{inst} | {solv} | Found: {int(row['Found'])} | Best: {int(row['Best Known'])} | Gap: {row['Gap']}%")
        self.gantt_can.draw()

    # ------------------------------------------------------------------
    # TAB 5: SEQUENCES
    # ------------------------------------------------------------------
    def setup_sequences_tab(self):
        ctrl = ttk.Frame(self.tab_sequences)
        ctrl.pack(fill='x', padx=10, pady=10)
        
        ttk.Label(ctrl, text="Select Instance to Compare Sequences:").pack(side='left')
        self.var_seq_inst = tk.StringVar()
        self.combo_seq_inst = ttk.Combobox(ctrl, textvariable=self.var_seq_inst, state="readonly", width=30)
        self.combo_seq_inst.pack(side='left', padx=10)
        self.combo_seq_inst.bind("<<ComboboxSelected>>", self.display_sequences)
        
        ttk.Button(ctrl, text="📋 Copy Text", command=self.copy_sequences).pack(side='right')

        frame_text = ttk.Frame(self.tab_sequences)
        frame_text.pack(fill='both', expand=True, padx=10, pady=5)
        
        self.seq_text = tk.Text(frame_text, wrap='word', font=("Consolas", 10))
        self.seq_text.pack(side='left', fill='both', expand=True)
        
        scroll = ttk.Scrollbar(frame_text, command=self.seq_text.yview)
        scroll.pack(side='right', fill='y')
        self.seq_text['yscrollcommand'] = scroll.set
        
        self.seq_text.tag_configure("header", font=("Consolas", 11, "bold"), foreground="#2980b9")
        self.seq_text.tag_configure("meta", font=("Consolas", 10, "italic"), foreground="#7f8c8d")

    def update_sequences_selector(self):
        if self.results_df is None: return
        self.combo_seq_inst['values'] = sorted(self.results_df["Instance"].unique())
        if self.combo_seq_inst['values']: self.combo_seq_inst.current(0); self.display_sequences(None)

    def display_sequences(self, event):
        inst = self.var_seq_inst.get()
        if not inst or self.results_df is None: return
        
        self.seq_text.delete(1.0, tk.END)
        subset = self.results_df[self.results_df["Instance"] == inst].sort_values("Found")
        
        self.seq_text.insert(tk.END, f"=== Job Sequences for Instance: {inst} ===\n\n", "header")
        
        for _, row in subset.iterrows():
            solver = row["Solver"]
            mksp = int(row["Found"])
            gap = row["Gap"]
            seq = row["Sequence"]
            
            header = f"🔹 {solver} (Makespan: {mksp} | Gap: {gap}%)\n"
            self.seq_text.insert(tk.END, header, "header")
            self.seq_text.insert(tk.END, f"Order: {' -> '.join(seq)}\n\n")

    def copy_sequences(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.seq_text.get(1.0, tk.END))
        messagebox.showinfo("Copied", "Sequence text copied to clipboard!")

    # ------------------------------------------------------------------
    # TAB 6: CONFIGURATION
    # ------------------------------------------------------------------
    def setup_config_tab(self):
        self.config_tree = ttk.Treeview(self.tab_config, columns=("Value"), show="tree headings")
        self.config_tree.heading("#0", text="Solver / Parameter"); self.config_tree.heading("Value", text="Setting Value")
        self.config_tree.column("#0", width=300); self.config_tree.column("Value", width=200)
        scroll = ttk.Scrollbar(self.tab_config, orient="vertical", command=self.config_tree.yview)
        self.config_tree.configure(yscrollcommand=scroll.set)
        self.config_tree.pack(side='left', fill='both', expand=True, padx=10, pady=10)
        scroll.pack(side='right', fill='y', pady=10)

    def update_config_tab(self):
        for item in self.config_tree.get_children(): self.config_tree.delete(item)
        if not self.solver_configs: return
        for solver, params in self.solver_configs.items():
            parent_id = self.config_tree.insert("", "end", text=solver, open=True)
            if isinstance(params, dict):
                for key, val in params.items(): self.config_tree.insert(parent_id, "end", text=key, values=(str(val),))
            else: self.config_tree.insert(parent_id, "end", text="Info", values=(str(params),))

    def on_closing(self): plt.close('all'); self.root.quit(); self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = FSSPVisualizerGUI(root)
    root.mainloop()