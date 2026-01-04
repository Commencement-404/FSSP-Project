def calculate_makespan(sequence, instance):
    """
    Calculates the completion time for a Permutation Flow Shop.
    
    :param sequence: List of job IDs (e.g., ['J3', 'J1', 'J2'])
    :param instance: JSSPInstance object containing self.jobs {ID: [m1, m2, m3...]}
    :return: Integer makespan
    """
    num_machines = instance.num_machines
    num_jobs = len(sequence)
    
    # times[i][j] stores the completion time of job i on machine j
    # We use a 2D array (or list of lists) to track the schedule
    times = [[0] * num_machines for _ in range(num_jobs)]
    
    # Initial Case: First Job, First Machine
    first_job_id = sequence[0]
    times[0][0] = instance.jobs[first_job_id][0]
    
    # Fill the first row (First Job across all machines)
    for j in range(1, num_machines):
        times[0][j] = times[0][j-1] + instance.jobs[first_job_id][j]
        
    # Fill the first column (All Jobs on the First Machine)
    for i in range(1, num_jobs):
        job_id = sequence[i]
        times[i][0] = times[i-1][0] + instance.jobs[job_id][0]
        
    # Fill the rest of the matrix (The "Inner Grid")
    for i in range(1, num_jobs):
        job_id = sequence[i]
        for j in range(1, num_machines):
            # Job i starts on machine j after:
            # 1. It finishes on machine j-1 (times[i][j-1])
            # 2. Machine j finishes job i-1 (times[i-1][j])
            times[i][j] = max(times[i][j-1], times[i-1][j]) + instance.jobs[job_id][j]
            
    # The makespan is the completion time of the last job on the last machine
    return times[num_jobs-1][num_machines-1]