import fssp_core as core
import time

def main():
    # 1. Initialize the Problem Instance
    instance = core.FSSPInstance.from_file("taillard_benchmarks/ins_20_5_00.txt") # change this to your input
    instance.display_table()

    # START TIMING THE ENTIRE HYBRID PROCESS
    overall_start = time.perf_counter()

    # 2. Step 1: NEH (The "Fast" Foundation)
    neh_solver = core.NEHSolver(instance)
    neh_sequence, neh_makespan = neh_solver.solve()
    print(f"[STAGE 1] NEH Initial Makespan: {neh_makespan}")

    # 3. Step 3: Genetic Algorithm (The "Global" Searcher)
    # SEEDING: We pass the SA result (the best so far) into GA
    print("\n--- Starting Genetic Algorithm ---")
    ga_solver = core.GASolver(
        instance, 
        pop_size=200,       
        mutation_rate=0.2, 
        crossover_rate=0.9
    )
    
    # Passing sa_sequence here instead of neh_sequence
    neh_sequence, neh_makespan = ga_solver.solve(generations=200, seed=neh_sequence)
    final_sequence, final_makespan = neh_sequence, neh_makespan

    overall_end = time.perf_counter()

    # 4. Final Results and Comparison
    print("\n--- Final Results ---")
    print(f"Final Sequence Found: {final_sequence}")
    print(f"Final Makespan: {final_makespan}")
    
    if instance.upper_bound:
        # Comparing against Best Known Cmax from Taillard
        improvement = instance.upper_bound - final_makespan
        status = "better than" if improvement > 0 else "worse than/equal to"
        print(f"Solution is {status} Upper Bound by {improvement}")

    print(f"Total Hybrid Runtime: {overall_end - overall_start:.4f} seconds")

if __name__ == "__main__":
    main()