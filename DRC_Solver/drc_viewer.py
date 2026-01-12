import json
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
import sys

def plot_trajectory(json_path):
    # 1. Load Data
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    traj = data.get("trajectory", [])
    if not traj:
        print("No trajectory data found in JSON.")
        return

    # 2. Extract Metrics
    cycles = [t['cycle'] for t in traj]
    makespans = [t['makespan'] for t in traj]
    
    # Identify Rotations
    # Some versions of engine save 'rotation' as boolean, check both keys just in case
    rot_cycles = [t['cycle'] for t in traj if t.get('rotation') or t.get('rotation_triggered')]
    rot_makespans = [t['makespan'] for t in traj if t.get('rotation') or t.get('rotation_triggered')]

    # Metadata
    meta = data.get("metadata", {})
    final = data.get("final_result", {})
    instance_name = meta.get("instance", "Unknown")
    gap = final.get("gap_pct", 0.0)
    best_mksp = final.get("makespan", min(makespans))

    # 3. Plotting
    plt.figure(figsize=(10, 6))
    
    # Main Line
    plt.plot(cycles, makespans, label='Global Best Makespan', color='#2c3e50', linewidth=2)
    
    # Rotation Markers
    if rot_cycles:
        plt.scatter(rot_cycles, rot_makespans, color='#e74c3c', s=50, zorder=5, label='Face Rotation')
        for rc in rot_cycles:
            plt.axvline(x=rc, color='#e74c3c', linestyle=':', alpha=0.3)

    # Styling
    plt.title(f"Optimization Trajectory: {instance_name}\nBest: {best_mksp} (Gap: {gap}%)", fontsize=14)
    plt.xlabel("Cycle")
    plt.ylabel("Makespan (Lower is Better)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    # Show
    print(f"Displaying results for {json_path}...")
    plt.show()

if __name__ == "__main__":
    # Setup simple file picker
    root = tk.Tk()
    root.withdraw() # Hide main window

    print("Please select a JSON result file...")
    file_path = filedialog.askopenfilename(
        title="Select DRC Result JSON",
        filetypes=[("JSON Files", "*.json")]
    )

    if file_path:
        plot_trajectory(file_path)
    else:
        print("No file selected.")