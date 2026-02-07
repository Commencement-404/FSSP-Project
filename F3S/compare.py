import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import json
import glob
import os
import pandas as pd
import csv # Required for Export
from pathlib import Path

try:
    import fssp_core as core
except ImportError:
    core = None

# --- PATHS ---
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


class FSSPComparatorGUI:
    def __init__(self, parent_container):
        self.root = parent_container
        self.datasets = [] 
        self.results_df = pd.DataFrame()
        self.setup_layout()

    # --- CSV EXPORT HELPER ---
    def export_tree_to_csv(self, tree, default_name="compare_export.csv"):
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
                headers = [tree.heading(col)['text'] for col in tree['columns']]
                writer.writerow(headers)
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
            try:
                return float(val.replace('%', '').strip())
            except ValueError:
                return val.lower()
        data.sort(key=lambda t: convert(t[0]), reverse=descending)
        for index, (val, item) in enumerate(data):
            tree.move(item, '', index)
        tree.heading(col, command=lambda: self._sort_tree(tree, col, not descending))

    def setup_layout(self):
        frame_top = ttk.LabelFrame(self.root, text=" 📂 Compare Multiple Runs ", padding=10)
        frame_top.pack(fill='x', padx=10, pady=5)
        
        self.lb_datasets = tk.Listbox(frame_top, height=4, selectmode=tk.SINGLE, font=("Consolas", 9))
        self.lb_datasets.pack(side='left', fill='x', expand=True, padx=5)
        
        frame_btns = ttk.Frame(frame_top)
        frame_btns.pack(side='left', fill='y', padx=5)
        
        ttk.Button(frame_btns, text="➕ Add Run Folder...", command=self.add_dataset).pack(fill='x', pady=2)
        ttk.Button(frame_btns, text="➖ Remove", command=self.remove_dataset).pack(fill='x', pady=2)
        ttk.Button(frame_btns, text="🧹 Clear", command=self.clear_all_datasets).pack(fill='x', pady=2)
        ttk.Button(frame_btns, text="🔄 Reload", command=self.load_all_data).pack(fill='x', pady=10)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=5)
        
        self.tab_summary = ttk.Frame(self.notebook)
        self.tab_details = ttk.Frame(self.notebook)
        self.tab_gantt = ttk.Frame(self.notebook)
        
        self.notebook.add(self.tab_summary, text=' 📊 Comparative Summary ')
        self.notebook.add(self.tab_details, text=' 📉 Instance Details ')
        self.notebook.add(self.tab_gantt, text=' 📅 Comparative Gantt ')
        
        self.setup_summary_tab()
        self.setup_details_tab()
        self.setup_gantt_tab()

    def add_dataset(self):
        folder_selected = filedialog.askdirectory(title="Select a Timestamp Folder")
        if not folder_selected: return
        default_label = os.path.basename(folder_selected)
        label = simpledialog.askstring("Label", "Name for this run:", initialvalue=default_label)
        if not label: return
        self.datasets.append({"label": label, "path": folder_selected})
        self.refresh_dataset_list()
        self.load_all_data()

    def remove_dataset(self):
        sel = self.lb_datasets.curselection()
        if not sel: return
        del self.datasets[sel[0]]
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
            path = Path(ds['path'])
            json_files = list(path.glob("*.json"))
            for f in json_files:
                try:
                    with open(f, 'r') as file:
                        content = json.load(file)
                        inst = content['metadata']['instance']
                        for solver, res in content['results'].items():
                            if "error" in res: continue
                            all_rows.append({
                                "Dataset": label,
                                "Instance": inst,
                                "Solver": solver,
                                "Makespan": float(res.get('makespan', 0)),
                                "Gap": float(res.get('gap_pct', 0)),
                                "Time": float(res.get('time', 0)),
                                "Sequence": res.get('sequence', [])
                            })
                except: pass
        self.results_df = pd.DataFrame(all_rows)
        self.update_summary_tab()
        self.update_details_tab()
        self.update_gantt_selectors()

    def setup_summary_tab(self):
        pane = ttk.PanedWindow(self.tab_summary, orient=tk.VERTICAL)
        pane.pack(fill='both', expand=True, padx=5, pady=5)
        self.summ_fig, self.summ_ax = plt.subplots(figsize=(10, 4))
        self.summ_canvas = FigureCanvasTkAgg(self.summ_fig, master=pane)
        pane.add(self.summ_canvas.get_tk_widget(), weight=2)
        
        frame_table = ttk.Frame(pane)
        pane.add(frame_table, weight=1)
        
        # Export Button
        btn_fr = ttk.Frame(frame_table)
        btn_fr.pack(side='top', fill='x')
        ttk.Button(btn_fr, text="💾 Export CSV", 
                   command=lambda: self.export_tree_to_csv(self.tree_summ, "summary_compare.csv")
                   ).pack(side='right')

        self.tree_summ = ttk.Treeview(frame_table, show='headings')
        self.tree_summ.pack(side='left', fill='both', expand=True)

    def update_summary_tab(self):
        self.summ_ax.clear()
        for i in self.tree_summ.get_children(): self.tree_summ.delete(i)
        if self.results_df.empty: self.summ_canvas.draw(); return
        df_avg = self.results_df.groupby(["Solver", "Dataset"])["Gap"].mean().unstack()
        if not df_avg.empty:
            df_avg.plot(kind='bar', ax=self.summ_ax, width=0.8, rot=0)
            self.summ_ax.set_title("Average Gap % Comparison (Lower is Better)")
            self.summ_ax.set_ylabel("Gap %")
            self.summ_ax.grid(axis='y', linestyle='--', alpha=0.5)
            self.summ_fig.tight_layout()
            self.summ_canvas.draw()

        cols = ["Solver"] + list(df_avg.columns)
        self.tree_summ["columns"] = cols
        for c in cols: self.tree_summ.heading(c, text=c)
        self.enable_sorting(self.tree_summ) 
            
        for solver in df_avg.index:
            row = [solver]
            for ds in df_avg.columns:
                val = df_avg.loc[solver, ds]
                row.append(f"{val:.2f}%" if not pd.isna(val) else "-")
            self.tree_summ.insert("", "end", values=row)

    def setup_details_tab(self):
        self.frame_details = ttk.Frame(self.tab_details)
        self.frame_details.pack(fill='both', expand=True, padx=5, pady=5)
        ctrl = ttk.Frame(self.frame_details)
        ctrl.pack(fill='x', pady=5)
        ttk.Label(ctrl, text="Filter by Solver:").pack(side='left')
        self.var_det_solver = tk.StringVar()
        self.combo_det_solver = ttk.Combobox(ctrl, textvariable=self.var_det_solver, state="readonly")
        self.combo_det_solver.pack(side='left', padx=5)
        self.combo_det_solver.bind("<<ComboboxSelected>>", self.filter_details_table)
        
        # Export Button
        ttk.Button(ctrl, text="💾 Export CSV", 
                   command=lambda: self.export_tree_to_csv(self.tree_det, "details_compare.csv")
                   ).pack(side='right')
        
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
        sel_solver = self.var_det_solver.get() or "All"
        df = self.results_df if sel_solver == "All" else self.results_df[self.results_df["Solver"] == sel_solver]
        pivot = df.pivot_table(index="Instance", columns="Dataset", values="Gap", aggfunc="first")
        cols = ["Instance"] + list(pivot.columns)
        self.tree_det["columns"] = cols
        for c in cols: self.tree_det.heading(c, text=c)
        self.enable_sorting(self.tree_det) 
            
        for inst in pivot.index:
            row = [inst]
            for ds in pivot.columns:
                val = pivot.loc[inst, ds]
                row.append(f"{val:.2f}%" if not pd.isna(val) else "-")
            self.tree_det.insert("", "end", values=row)

    def setup_gantt_tab(self):
        ctrl = ttk.Frame(self.tab_gantt)
        ctrl.pack(fill='x', padx=10, pady=10)
        ttk.Label(ctrl, text="Instance:").pack(side='left')
        self.var_gantt_inst = tk.StringVar()
        self.cb_g_inst = ttk.Combobox(ctrl, textvariable=self.var_gantt_inst, width=15)
        self.cb_g_inst.pack(side='left', padx=5)
        ttk.Label(ctrl, text="Solver:").pack(side='left', padx=10)
        self.var_gantt_solv = tk.StringVar()
        self.cb_g_solv = ttk.Combobox(ctrl, textvariable=self.var_gantt_solv, width=10)
        self.cb_g_solv.pack(side='left', padx=5)
        ttk.Button(ctrl, text="Draw Comparison", command=self.draw_gantt).pack(side='left', padx=15)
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
        self.gantt_fig.clf()
        inst_name = self.var_gantt_inst.get()
        solver = self.var_gantt_solv.get()
        if not inst_name or not solver: return
        subset = self.results_df[(self.results_df["Instance"] == inst_name) & (self.results_df["Solver"] == solver)]
        if subset.empty: return
        
        inst_path = None
        if BENCHMARK_BASE:
            for f in BENCHMARK_BASE.rglob(f"{inst_name}.txt"): inst_path = f; break

        if not inst_path or not core:
            ax = self.gantt_fig.add_subplot(111)
            ax.text(0.5, 0.5, "Missing Core or Benchmark File", ha='center')
            self.gantt_can.draw(); return

        instance = core.FSSPInstance.from_file(str(inst_path))
        datasets = subset["Dataset"].unique()
        n_ds = len(datasets)
        axes = self.gantt_fig.subplots(n_ds, 1, sharex=True)
        if n_ds == 1: axes = [axes]
        colors = plt.cm.tab20.colors
        
        for i, ds_label in enumerate(datasets):
            ax = axes[i]
            row = subset[subset["Dataset"] == ds_label].iloc[0]
            seq = row["Sequence"]
            job_indices = [instance.name_to_idx[j] for j in seq]
            matrix = instance.matrix
            m_finish = [0] * instance.num_machines
            
            for j_idx_in_seq, job_idx in enumerate(job_indices):
                job_times = matrix[job_idx]
                c = colors[j_idx_in_seq % 20]
                start_0 = m_finish[0]
                m_finish[0] += job_times[0]
                ax.barh(0, job_times[0], left=start_0, color=c, edgecolor='black', alpha=0.9)
                for m in range(1, instance.num_machines):
                    start = max(m_finish[m], m_finish[m-1])
                    m_finish[m] = start + job_times[m]
                    ax.barh(m, job_times[m], left=start, color=c, edgecolor='black', alpha=0.9)

            ax.set_yticks(range(instance.num_machines))
            ax.set_yticklabels([f"M{k+1}" for k in range(instance.num_machines)])
            ax.invert_yaxis()
            ax.set_title(f"Run: {ds_label} | Gap: {row['Gap']}%", fontsize=9, fontweight='bold')
            ax.grid(axis='x', linestyle=':')
        self.gantt_fig.tight_layout()
        self.gantt_can.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = FSSPComparatorGUI(root)
    root.mainloop()