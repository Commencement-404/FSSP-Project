import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

class LiveVisualizer:
    def __init__(self, title="Deep Rubik Search Monitor", target_value=None):
        plt.ion()
        self.fig = plt.figure(figsize=(14, 9))
        self.fig.canvas.manager.set_window_title(title)
        
        gs = gridspec.GridSpec(2, 4, height_ratios=[1, 1.5])
        
        # --- TOP GRAPH ---
        self.ax_graph = self.fig.add_subplot(gs[0, :])
        self.ax_graph.set_title("Search Trajectory (Purple=Rotation | Green=Target)")
        self.ax_graph.set_xlabel("Cycle")
        self.ax_graph.set_ylabel("Makespan")
        self.ax_graph.grid(True, linestyle='--', alpha=0.5)
        
        self.x_data, self.global_y, self.avg_y = [], [], []
        self.line_global, = self.ax_graph.plot([], [], 'r-', label='Global Best', linewidth=2)
        self.line_avg, = self.ax_graph.plot([], [], 'b--', label='Pop Average', alpha=0.5)
        
        # NEW: Draw the Target Line (Finish Line)
        self.target_val = target_value
        self.target_hit_flag = False  # To ensure we only stamp the text once
        if self.target_val:
            self.ax_graph.axhline(y=self.target_val, color='green', linestyle='-.', linewidth=1.5, label=f'Target ({self.target_val})')
        
        self.ax_graph.legend(loc='upper right')

        # --- BOTTOM HEATMAPS ---
        self.heatmap_axes = []
        self.images = []
        titles = ["Front Slice (Z=0)", "Middle Slice (Z=1)", "Back Slice (Z=2)"]
        
        for i in range(3):
            ax = self.fig.add_subplot(gs[1, i])
            ax.set_title(titles[i])
            ax.set_xticks([])
            ax.set_yticks([])
            img = ax.imshow(np.zeros((3, 3)), cmap='coolwarm_r', vmin=0, vmax=1)
            self.heatmap_axes.append(ax)
            self.images.append(img)

        cbar_ax = self.fig.add_subplot(gs[1, 3])
        self.colorbar = plt.colorbar(self.images[2], cax=cbar_ax)
        self.colorbar.set_label('Makespan Fitness')

    def update(self, cycle, global_best, pop_average, grid_data, rotation_event=False, target_reached=False):
        """
        target_reached: bool - If True, triggers the victory marker.
        """
        # 1. Update Graph Data
        self.x_data.append(cycle)
        self.global_y.append(global_best)
        self.avg_y.append(pop_average)
        
        self.line_global.set_data(self.x_data, self.global_y)
        self.line_avg.set_data(self.x_data, self.avg_y)
        
        # 2. Markers
        if rotation_event:
            self.ax_graph.axvline(x=cycle, color='purple', linestyle=':', alpha=0.6)

        # NEW: Victory Marker
        if target_reached and not self.target_hit_flag:
            self.ax_graph.axvline(x=cycle, color='green', linewidth=2)
            self.ax_graph.text(cycle, global_best, " ★ TARGET HIT!", color='green', fontweight='bold', ha='left', va='bottom')
            self.target_hit_flag = True

        self.ax_graph.relim()
        self.ax_graph.autoscale_view()
        
        # 3. Update Heatmaps
        all_vals = [v for v in grid_data.values() if v < float('inf')]
        if not all_vals: return

        vmin, vmax = min(all_vals), max(all_vals)
        if vmin == vmax: vmax += 1
        
        slices = [np.full((3, 3), np.nan) for _ in range(3)]
        for (x, y, z), fitness in grid_data.items():
            row, col = 2 - y, x
            slices[z][row, col] = fitness

        for i in range(3):
            self.images[i].set_data(slices[i])
            self.images[i].set_clim(vmin, vmax)

        plt.draw()
        plt.pause(0.001)

    def keep_open(self):
        plt.ioff()
        plt.show()