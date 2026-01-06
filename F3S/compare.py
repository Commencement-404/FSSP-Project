import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import json
import glob
import os
import pandas as pd
import numpy as np
import fssp_core as core
import csv 

class FSSPComparatorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("FSSP Multi-Run Comparator (Data Science Mode)")
        self.root.geometry("1500x950")
        
        # --- Data State ---
        # List of dicts: [{"label": "Tuned", "path": "results/20_5/run1"}, ...]
        self.datasets = [] 
        self.results_df = pd.DataFrame()
        self.root_benchmarks_dir = os.path.join("benchmarks", "taillard")
        
        # --- Layout ---
        self.setup_layout()

    def setup_layout(self):
        # 1. TOP MANAGER: Dataset Loader
        frame_top = ttk.LabelFrame(self.root, text=" 📂 Dataset Manager (Compare N Runs) ", padding=10)
        frame_top.pack(fill='x', padx=10, pady=5)
        
        # Listbox for loaded sets
        self.lb_datasets = tk.Listbox(frame_top, height=4, selectmode=tk.SINGLE, font=("Consolas", 9))
        self.lb_datasets.pack(side='left', fill='x', expand=True, padx=5)
        
        # Buttons
        frame_btns = ttk.Frame(frame_top)
        frame_btns.pack(side='left', fill='y', padx=5)
        
        ttk.Button(frame_btns, text="➕ Add Result Folder...", command=self.add_dataset).pack(fill='x', pady=2)
        ttk.Button(frame_btns, text="➖ Remove Selected", command=self.remove_dataset).pack(fill='x', pady=2)
        ttk.Button(frame_btns, text="🧹 Clear All", command=self.clear_all_datasets).pack(fill='x', pady=2)
        ttk.Button(frame_btns, text="🔄 Reload Analysis", command=self.load_all_data).pack(fill='x', pady=10)

        # 2. TABS
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=5)
        
        self.tab_summary = ttk.Frame(self.notebook)
        self.tab_details = ttk.Frame(self.notebook)
        self.tab_gantt = ttk.Frame(self.notebook)
        self.tab_convergence = ttk.Frame(self.notebook) # New idea for future
        
        self.notebook.add(self.tab_summary, text=' 📊 Comparative Summary ')
        self.notebook.add(self.tab_details, text=' 📉 Instance Details ')
        self.notebook.add(self.tab_gantt, text=' 📅 Comparative Gantt ')
        
        self.setup_summary_tab()
        self.setup_details_tab()
        self.setup_gantt_tab()

    # ------------------------------------------------------------------
    # DATA MANAGEMENT
    # ------------------------------------------------------------------
    def add_dataset(self):
        folder_selected = filedialog.askdirectory(title="Select a Result Folder (e.g. timestamp folder)")
        if not folder_selected: return
        
        # Ask for a label
        default_label = os.path.basename(folder_selected)
        label = simpledialog.askstring("Label Dataset", "Enter a name for this run (e.g., 'Tuned', 'No-NEH'):", initialvalue=default_label)
        if not label: return
        
        # Check duplicates
        for d in self.datasets:
            if d['label'] == label:
                messagebox.showwarning("Duplicate", f"Label '{label}' already exists.")
                return

        self.datasets.append({"label": label, "path": folder_selected})
        self.refresh_dataset_list()
        self.load_all_data()

    def remove_dataset(self):
        sel = self.lb_datasets.curselection()
        if not sel: return
        idx = sel[0]
        del self.datasets[idx]
        self.refresh_dataset_list()
        self.load_all_data()

    def clear_all_datasets(self):
        self.datasets = []
        self.refresh_dataset_list()
        self.load_all_data()

    def refresh_dataset_list(self):
        self.lb_datasets.delete(0, tk.END)
        for d in self.datasets:
            self.lb_datasets.insert(tk.END, f"[{d['label']}] ➡ {d['path']}")

    def load_all_data(self):
        all_rows = []
        
        for ds in self.datasets:
            label = ds['label']
            path = ds['path']
            
            json_files = glob.glob(os.path.join(path, "*.json"))
            if not json_files:
                print(f"No JSONs found in {path}")
                continue
                
            for f in json_files:
                try:
                    with open(f, 'r') as file:
                        content = json.load(file)
                        inst = content['metadata']['instance']
                        bk = content['metadata'].get('best_known_ub', 0)
                        
                        # Fallback for size detection
                        jobs = content['metadata'].get('jobs', 0)
                        machines = content['metadata'].get('machines', 0)
                        
                        for solver, res in content['results'].items():
                            if "error" in res: continue
                            
                            all_rows.append({
                                "Dataset": label,
                                "Instance": inst,
                                "Size": f"{jobs}x{machines}",
                                "Solver": solver,
                                "Makespan": float(res.get('makespan', 0)),
                                "Gap": float(res.get('gap_pct', 0)),
                                "Time": float(res.get('time', 0)),
                                "Sequence": res.get('sequence', []),
                                "BestKnown": bk
                            })
                except Exception as e:
                    print(f"Error reading {f}: {e}")

        self.results_df = pd.DataFrame(all_rows)
        
        # Refresh UI
        self.update_summary_tab()
        self.update_details_tab()
        self.update_gantt_selectors()

    # ------------------------------------------------------------------
    # TAB 1: COMPARATIVE SUMMARY (Grouped Bar Charts)
    # ------------------------------------------------------------------
    def setup_summary_tab(self):
        pane = ttk.PanedWindow(self.tab_summary, orient=tk.VERTICAL)
        pane.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Plot Area
        self.summ_fig, self.summ_ax = plt.subplots(figsize=(10, 4))
        self.summ_canvas = FigureCanvasTkAgg(self.summ_fig, master=pane)
        pane.add(self.summ_canvas.get_tk_widget(), weight=2)
        
        # Pivot Table Area
        frame_table = ttk.Frame(pane)
        pane.add(frame_table, weight=1)
        
        self.tree_summ = ttk.Treeview(frame_table, show='headings')
        self.tree_summ.pack(side='left', fill='both', expand=True)
        
        sc = ttk.Scrollbar(frame_table, command=self.tree_summ.yview)
        sc.pack(side='right', fill='y')
        self.tree_summ.configure(yscrollcommand=sc.set)

    def update_summary_tab(self):
        self.summ_ax.clear()
        for i in self.tree_summ.get_children(): self.tree_summ.delete(i)
        
        if self.results_df.empty:
            self.summ_canvas.draw()
            return

        # 1. Visualization: Grouped Bar Chart (Avg Gap by Solver & Dataset)
        # Pivot: Index=Solver, Columns=Dataset, Values=Gap
        df_avg = self.results_df.groupby(["Solver", "Dataset"])["Gap"].mean().unstack()
        
        if not df_avg.empty:
            df_avg.plot(kind='bar', ax=self.summ_ax, width=0.8)
            self.summ_ax.set_title("Average Gap % Comparison (Lower is Better)")
            self.summ_ax.set_ylabel("Gap %")
            self.summ_ax.grid(axis='y', linestyle='--', alpha=0.7)
            self.summ_ax.legend(title="Configuration")
            self.summ_fig.tight_layout()
            self.summ_canvas.draw()

        # 2. Table Data
        # We want cols: Solver | Dataset A (Gap) | Dataset B (Gap) | ...
        cols = ["Solver"] + list(df_avg.columns)
        self.tree_summ["columns"] = cols
        
        for c in cols:
            self.tree_summ.heading(c, text=c)
            self.tree_summ.column(c, width=100, anchor='center')
            
        for solver in df_avg.index:
            row = [solver]
            for ds in df_avg.columns:
                val = df_avg.loc[solver, ds]
                if pd.isna(val):
                    row.append("-")
                else:
                    row.append(f"{val:.2f}%")
            self.tree_summ.insert("", "end", values=row)

    # ------------------------------------------------------------------
    # TAB 2: INSTANCE DETAILS (Side-by-Side Table)
    # ------------------------------------------------------------------
    def setup_details_tab(self):
        self.frame_details = ttk.Frame(self.tab_details)
        self.frame_details.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Controls
        ctrl = ttk.Frame(self.frame_details)
        ctrl.pack(fill='x', pady=5)
        ttk.Label(ctrl, text="Filter by Solver:").pack(side='left')
        self.var_det_solver = tk.StringVar()
        self.combo_det_solver = ttk.Combobox(ctrl, textvariable=self.var_det_solver, state="readonly")
        self.combo_det_solver.pack(side='left', padx=5)
        self.combo_det_solver.bind("<<ComboboxSelected>>", self.filter_details_table)
        
        # Table
        self.tree_det = ttk.Treeview(self.frame_details, show='headings')
        self.tree_det.pack(fill='both', expand=True)
        
        sc_y = ttk.Scrollbar(self.frame_details, command=self.tree_det.yview)
        sc_y.pack(side='right', fill='y')
        self.tree_det.configure(yscrollcommand=sc_y.set)

    def update_details_tab(self):
        if self.results_df.empty: return
        solvers = sorted(self.results_df["Solver"].unique())
        self.combo_det_solver['values'] = ["All"] + solvers
        self.combo_det_solver.current(0)
        self.filter_details_table(None)

    def filter_details_table(self, event):
        for i in self.tree_det.get_children(): self.tree_det.delete(i)
        if self.results_df.empty: return
        
        sel_solver = self.var_det_solver.get()
        if not sel_solver: sel_solver = "All"
        
        # Filter Data
        df = self.results_df
        if sel_solver != "All":
            df = df[df["Solver"] == sel_solver]
            
        # Pivot to compare Datasets side-by-side for each Instance
        # Index: Instance. Columns: Dataset (Gap).
        pivot = df.pivot_table(index="Instance", columns="Dataset", values="Gap", aggfunc="first")
        
        # Create Columns
        datasets = list(pivot.columns)
        cols = ["Instance"] + datasets
        self.tree_det["columns"] = cols
        
        self.tree_det.heading("Instance", text="Instance")
        self.tree_det.column("Instance", width=150, anchor='w')
        
        for ds in datasets:
            self.tree_det.heading(ds, text=f"{ds} Gap%")
            self.tree_det.column(ds, width=100, anchor='center')
            
        # Fill Rows
        for inst in pivot.index:
            row = [inst]
            vals = []
            for ds in datasets:
                val = pivot.loc[inst, ds]
                if pd.isna(val):
                    row.append("-")
                    vals.append(999) # For coloring logic
                else:
                    row.append(f"{val:.2f}%")
                    vals.append(val)
            
            # Highlight best logic (green if lowest)
            # This is complex in treeview, let's just insert for now
            self.tree_det.insert("", "end", values=row)

    # ------------------------------------------------------------------
    # TAB 3: COMPARATIVE GANTT
    # ------------------------------------------------------------------
    def setup_gantt_tab(self):
        ctrl = ttk.Frame(self.tab_gantt)
        ctrl.pack(fill='x', padx=10, pady=10)
        
        # Selectors
        ttk.Label(ctrl, text="Instance:").pack(side='left')
        self.var_gantt_inst = tk.StringVar()
        self.cb_g_inst = ttk.Combobox(ctrl, textvariable=self.var_gantt_inst, width=15)
        self.cb_g_inst.pack(side='left', padx=5)
        
        ttk.Label(ctrl, text="Solver:").pack(side='left', padx=10)
        self.var_gantt_solv = tk.StringVar()
        self.cb_g_solv = ttk.Combobox(ctrl, textvariable=self.var_gantt_solv, width=10)
        self.cb_g_solv.pack(side='left', padx=5)
        
        ttk.Button(ctrl, text="Draw Comparison", command=self.draw_gantt).pack(side='left', padx=15)
        
        # Plot
        self.gantt_fig, self.gantt_ax = plt.subplots(figsize=(10, 6))
        self.gantt_can = FigureCanvasTkAgg(self.gantt_fig, master=self.tab_gantt)
        self.gantt_can.get_tk_widget().pack(fill='both', expand=True)

    def update_gantt_selectors(self):
        if self.results_df.empty: return
        self.cb_g_inst['values'] = sorted(self.results_df["Instance"].unique())
        self.cb_g_solv['values'] = sorted(self.results_df["Solver"].unique())
        if self.cb_g_inst['values']: self.cb_g_inst.current(0)
        if self.cb_g_solv['values']: self.cb_g_solv.current(0)

    def draw_gantt(self):
        self.gantt_ax.clear()
        inst_name = self.var_gantt_inst.get()
        solver = self.var_gantt_solv.get()
        
        if not inst_name or not solver: return
        
        # Get data for all datasets
        subset = self.results_df[
            (self.results_df["Instance"] == inst_name) & 
            (self.results_df["Solver"] == solver)
        ]
        
        if subset.empty: return
        
        # We need to load the actual Instance object to get processing times
        # We assume the file exists in the standard path or we search for it
        # Just grabbing the first dataset path to find the instance file... crude but works
        first_path = self.datasets[0]['path']
        # Try to deduce where the .txt file is. 
        # Vis logic: usually "benchmarks/taillard/SIZE/INST.txt"
        # We'll try to reconstruct from "Size" col
        size_str = subset.iloc[0]["Size"] # "20x5" or "20_5"
        # If stored as 20x5, convert to 20_5
        size_dir = size_str.replace("x", "_")
        
        inst_path = os.path.join(self.root_benchmarks_dir, size_dir, f"{inst_name}.txt")
        if not os.path.exists(inst_path):
             # Try flat search
             inst_path = None
             for root, _, files in os.walk("benchmarks"):
                 if f"{inst_name}.txt" in files:
                     inst_path = os.path.join(root, f"{inst_name}.txt")
                     break
        
        if not inst_path: 
            self.gantt_ax.text(0.5, 0.5, "Benchmark File Not Found", ha='center')
            self.gantt_can.draw()
            return
            
        instance = core.FSSPInstance.from_file(inst_path)
        
        # Draw subplots: One for each Dataset
        datasets = subset["Dataset"].unique()
        n_ds = len(datasets)
        
        self.gantt_fig.clf()
        axes = self.gantt_fig.subplots(n_ds, 1, sharex=True)
        if n_ds == 1: axes = [axes]
        
        colors = plt.cm.tab20.colors
        
        for i, ds_label in enumerate(datasets):
            ax = axes[i]
            row = subset[subset["Dataset"] == ds_label].iloc[0]
            seq = row["Sequence"]
            makespan = row["Makespan"]
            gap = row["Gap"]
            
            # Gantt Logic
            comp = [[0]*(instance.num_machines+1) for _ in range(len(seq)+1)]
            
            for j, job in enumerate(seq, 1):
                times = instance.jobs[job]
                c = colors[j % 20]
                for m in range(1, instance.num_machines + 1):
                    start = max(comp[j-1][m], comp[j][m-1])
                    dur = times[m-1]
                    comp[j][m] = start + dur
                    ax.barh(m-1, dur, left=start, color=c, edgecolor='black', alpha=0.9)
            
            ax.set_yticks(range(instance.num_machines))
            ax.set_yticklabels([f"M{k+1}" for k in range(instance.num_machines)])
            ax.set_title(f"[{ds_label}] MKSP: {int(makespan)} (Gap {gap:.2f}%)")
            ax.grid(axis='x', linestyle=':')

        self.gantt_fig.tight_layout()
        self.gantt_can.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = FSSPComparatorGUI(root)
    root.mainloop()