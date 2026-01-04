from Core.Population import Individual

def generate_initial_neh_seed(instance):
    """Standard NEH logic using job ID strings."""
    job_ids = list(instance.jobs.keys())
    # Sort by total processing time
    job_ids.sort(key=lambda j: sum(instance.jobs[j]), reverse=True)

    sequence = [job_ids[0]]
    for i in range(1, len(job_ids)):
        best_mksp = float('inf')
        best_pos = 0
        job = job_ids[i]
        for pos in range(len(sequence) + 1):
            candidate = sequence[:pos] + [job] + sequence[pos:]
            mksp = instance.calculate_makespan(candidate)
            if mksp < best_mksp:
                best_mksp, best_pos = mksp, pos
        sequence.insert(best_pos, job)
        
    return Individual(sequence, instance.calculate_makespan(sequence))