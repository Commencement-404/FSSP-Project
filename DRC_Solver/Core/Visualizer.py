import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

class LiveVisualizer:
    def __init__(self, title="Deep Rubik Search Monitor"):
        plt.ion()
        self.fig = plt.figure(figsize=(14, 9))
        self.fig.canvas.manager.set_window_title(title)
        
        # Use GridSpec to organize the layout
        # Row 0: Timeline Graph (Spans all columns)
        # Row 1: Three Heatmaps (Front, Middle, Back)
        gs = gridspec.GridSpec(2, 4, height_ratios=[1, 1.5])
        
        # --- TOP GRAPH: Convergence ---
        self.ax_graph = self.fig.add_subplot(gs[0, :])
        self.ax_graph.set_title("Search Trajectory: Global Best vs Population Avg")
        self.ax_graph.set_xlabel("Cycle")
        self.ax_graph.set_ylabel("Makespan")
        self.ax_graph.grid(True, linestyle='--', alpha=0.5)
        
        self.x_data, self.global_y, self.avg_y = [], [], []
        self.line_global, = self.ax_graph.plot([], [], 'r-', label='Global Best (Elite)', linewidth=2)
        self.line_avg, = self.ax_graph.plot([], [], 'b--', label='Pop Average', alpha=0.5)
        self.ax_graph.legend(loc='upper right')

        # --- BOTTOM HEATMAPS: The Cube Slices ---
        self.heatmap_axes = []
        self.images = []
        titles = ["Front Slice (Z=0)", "Middle Slice (Z=1)", "Back Slice (Z=2)"]
        
        for i in range(3):
            ax = self.fig.add_subplot(gs[1, i])
            ax.set_title(titles[i])
            ax.set_xticks([])
            ax.set_yticks([])
            
            # Initialize empty 3x3 grid (using NaN for empty spots)
            # We use 'coolwarm_r' colormap so Blue=High(Bad) and Red=Low(Good)
            img = ax.imshow(np.zeros((3, 3)), cmap='coolwarm_r', vmin=0, vmax=1)
            self.heatmap_axes.append(ax)
            self.images.append(img)

        # Colorbar reference (attached to the last plot)
        cbar_ax = self.fig.add_subplot(gs[1, 3])
        self.colorbar = plt.colorbar(self.images[2], cax=cbar_ax)
        self.colorbar.set_label('Makespan Fitness (Red=Best, Blue=Worst)')

    def update(self, cycle, global_best, pop_average, grid_data):
        """
        grid_data: dict {(x,y,z): fitness_value}
        """
        # 1. Update Graph
        self.x_data.append(cycle)
        self.global_y.append(global_best)
        self.avg_y.append(pop_average)
        
        self.line_global.set_data(self.x_data, self.global_y)
        self.line_avg.set_data(self.x_data, self.avg_y)
        self.ax_graph.relim()
        self.ax_graph.autoscale_view()
        
        # 2. Update Heatmaps
        # We need to normalize colors dynamically based on current min/max
        all_vals = [v for v in grid_data.values() if v < float('inf')]
        if not all_vals: return

        vmin, vmax = min(all_vals), max(all_vals)
        # Add a tiny buffer to avoid div by zero if all are equal
        if vmin == vmax: vmax += 1
        
        # Create 3 slices (Z=0, Z=1, Z=2)
        slices = [np.full((3, 3), np.nan) for _ in range(3)]
        
        for (x, y, z), fitness in grid_data.items():
            # Coordinate mapping: 
            # In matrices, row is usually Y (inverted) and col is X
            # Let's map x -> col, y -> row (inverted 2-y to match standard cartesian)
            row = 2 - y 
            col = x
            slices[z][row, col] = fitness

        for i in range(3):
            self.images[i].set_data(slices[i])
            self.images[i].set_clim(vmin, vmax)

        plt.draw()
        plt.pause(0.001)

    def keep_open(self):
        plt.ioff()
        plt.show()