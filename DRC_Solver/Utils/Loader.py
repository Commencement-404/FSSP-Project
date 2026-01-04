import os

def load_taillard_file(file_path):
    """
    Parses Taillard PFSSP instance files.
    Extracts n, m, and the Upper Bound (Target) from the header.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Benchmark file not found: {file_path}")

    with open(file_path, 'r') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    if not lines:
        raise ValueError("The selected file is empty.")

    # Header: [n_jobs, m_machines, seed, upper_bound, lower_bound]
    header = lines[0].split()
    n_jobs = int(header[0])
    m_machines = int(header[1])
    target_bks = int(header[3])  # The 4th number is the original Taillard Upper Bound

    # Initialize dictionary for jobs
    jobs_dict = {f"J{i+1}": [] for i in range(n_jobs)}
    
    # Taillard format: m_machines rows, each containing n_jobs values
    for m_idx in range(m_machines):
        # Data starts from index 1 (after header)
        machine_times = [int(x) for x in lines[m_idx + 1].split()]
        for j_idx, time_val in enumerate(machine_times):
            jobs_dict[f"J{j_idx+1}"].append(time_val)
            
    return jobs_dict, n_jobs, m_machines, target_bks