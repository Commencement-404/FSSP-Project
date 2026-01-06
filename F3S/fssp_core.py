import random
import csv
import math
from typing import Dict, List, Optional, Tuple

class FSSPInstance:
    def __init__(self, jobs: Optional[Dict[str, List[int]]] = None):
        """
        Initializes the FSSP instance with a dictionary of jobs.
        Format: { "J1": [p1, p2, ..., pm], ... }
        """
        self.jobs = jobs if jobs else {}
        self.num_jobs = len(self.jobs)
        self.num_machines = len(next(iter(self.jobs.values()))) if self.jobs else 0
        self.lower_bound: Optional[int] = None
        self.upper_bound: Optional[int] = None

    @classmethod
    def from_random(cls, num_jobs: int, num_machines: int, min_time: int = 1, max_time: int = 10, seed: Optional[int] = None):
        """Factory method: Generates a random FSSP instance."""
        if seed is not None:
            random.seed(seed)
        
        jobs = {}
        for j in range(1, num_jobs + 1):
            jobs[f"J{j}"] = [random.randint(min_time, max_time) for _ in range(num_machines)]
        
        print(f"[INFO] Generated {num_jobs} jobs and {num_machines} machines randomly.")
        return cls(jobs)

    @classmethod
    def from_file(cls, file_path: str):
        """Factory method: Dispatches to correct reader based on file extension."""
        ext = file_path.lower()
        if ext.endswith('.txt'):
            return cls._read_taillard_txt(file_path)
        elif ext.endswith('.csv'):
            return cls._read_standard_csv(file_path)
        else:
            raise ValueError(f"Unsupported format: {file_path}. Must be .csv or .txt.")

    @classmethod
    def _read_taillard_txt(cls, file_path: str):
        """Parses Taillard-formatted TXT files."""
        print(f"[INFO] Reading Taillard format: {file_path}")
        with open(file_path, 'r') as f:
            lines = f.readlines()

        header = [int(val) for val in lines[0].split() if val.isdigit()]
        if len(header) < 5:
            raise ValueError("Taillard header must contain n, m, seed, UB, and LB.")

        n, m = header[0], header[1]
        machine_data = []
        for line in lines[1:]:
            row = [int(val) for val in line.split() if val.isdigit()]
            if row:
                machine_data.append(row)

        # Transpose Machine-major to Job-major
        jobs = {f"J{j+1}": [machine_data[mi][j] for mi in range(m)] for j in range(n)}
        
        instance = cls(jobs)
        instance.upper_bound = header[3] # Best Known Cmax
        instance.lower_bound = header[4] # Theoretical Minimum
        return instance

    @classmethod
    def _read_standard_csv(cls, file_path: str):
        """Parses standard Job-major CSV files."""
        jobs = {}
        with open(file_path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            m = len(header) - 1
            for row in reader:
                jobs[row[0]] = list(map(int, row[1:1+m]))
        return cls(jobs)

    def display_table(self):
        """Displays the processing times in a clean table format."""
        if not self.jobs:
            print("No data.")
            return

        header = f"{'Job':<8}" + "".join([f"M{i+1:<5}" for i in range(self.num_machines)])
        print("\n--- FSSP Problem Table ---")
        print(header)
        print("-" * len(header))
        for job_id, times in self.jobs.items():
            print(f"{job_id:<8}" + "".join([f"{t:<6}" for t in times]))
        
        if self.upper_bound:
            print(f"Bounds: LB={self.lower_bound}, UB={self.upper_bound}")
        print("-" * len(header) + "\n")

    def calculate_makespan(self, sequence: List[str]) -> int:
        """Optimized 1D array simulation engine."""
        m_times = [0] * self.num_machines
        for job_id in sequence:
            p_times = self.jobs[job_id]
            m_times[0] += p_times[0]
            for k in range(1, self.num_machines):
                m_times[k] = max(m_times[k], m_times[k-1]) + p_times[k]
        return m_times[-1]

class NEHSolver:
    def __init__(self, instance: FSSPInstance):
        self.instance = instance

    def solve(self) -> Tuple[List[str], int]:
        """Executes the Nawaz-Enscore-Ham algorithm."""
        # 1. Sort jobs by total processing time descending
        totals = {j: sum(t) for j, t in self.instance.jobs.items()}
        sorted_jobs = sorted(totals.keys(), key=lambda j: (-totals[j], j))

        sequence = []
        for job in sorted_jobs:
            best_mksp = float('inf')
            best_pos = 0
            # 2. Iteratively test all insertion points
            for pos in range(len(sequence) + 1):
                candidate = sequence[:pos] + [job] + sequence[pos:]
                mksp = self.instance.calculate_makespan(candidate)
                if mksp < best_mksp:
                    best_mksp = mksp
                    best_pos = pos
            sequence.insert(best_pos, job)
        
        return sequence, best_mksp

class SASolver:
    def __init__(self, instance: FSSPInstance, initial_temp=1000.0, cooling_rate=0.97):
        self.instance = instance
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate

    def _get_neighbor(self, sequence: List[str]) -> List[str]:
        """Insertion operator: moves a job to a new position."""
        new_seq = list(sequence)
        # Ensure we have at least 2 items to swap/move
        if len(new_seq) < 2:
            return new_seq
            
        idx_f, idx_t = random.sample(range(len(new_seq)), 2)
        new_seq.insert(idx_t, new_seq.pop(idx_f))
        return new_seq

    def solve(self, initial_seq: Optional[List[str]] = None, max_outer=150, max_inner=5000) -> Tuple[List[str], int]:
        """
        Runs the Iterated Simulated Annealing process.
        If initial_seq is None, starts from a random sequence.
        """
        # 1. Handle missing seed (Random Initialization)
        if initial_seq is None:
            current_seq = list(self.instance.jobs.keys())
            random.shuffle(current_seq)
        else:
            current_seq = list(initial_seq)

        # 2. Initialization
        best_seq = list(current_seq)
        best_mksp = self.instance.calculate_makespan(best_seq)
        current_mksp = best_mksp

        print(f"[SA] Starting. Initial Makespan: {current_mksp}")

        # 3. Annealing Loop
        for outer in range(max_outer):
            temp = self.initial_temp
            
            for _ in range(max_inner):
                neighbor = self._get_neighbor(current_seq)
                neighbor_mksp = self.instance.calculate_makespan(neighbor)

                # Metropolis Criterion
                delta = neighbor_mksp - current_mksp
                
                # Accept if better OR with probability exp(-delta/T)
                if delta <= 0 or (temp > 1e-9 and random.random() < math.exp(-delta / temp)):
                    current_seq, current_mksp = neighbor, neighbor_mksp
                    
                    if current_mksp < best_mksp:
                        best_mksp, best_seq = current_mksp, list(current_seq)
                        # Optional: Print progress for long runs
                        # print(f"[SA] New Best: {best_mksp}")
                
                temp *= self.cooling_rate # Geometric cooling
            
            # Diagnostic for stagnation could be added here if needed
                
        return best_seq, best_mksp

class GASolver:
    def __init__(self, instance: 'FSSPInstance', pop_size=100, mutation_rate=0.2, crossover_rate=0.9):
        self.instance = instance
        self.pop_size = pop_size
        self.base_mutation_rate = mutation_rate # Store base rate
        self.crossover_rate = crossover_rate

    def _initial_population(self, seed: Optional[List[str]] = None) -> List[List[str]]:
        """
        Generates population. If seed is provided, we don't just add one copy.
        We add the seed AND several mutated 'cousins' to create a healthy gene pool around it.
        """
        jobs = list(self.instance.jobs.keys())
        population = []
        
        # 1. Smart Seeding
        if seed:
            # Add the exact seed
            population.append(list(seed))
            
            # Add 10 mutated versions of the seed (Introducting immediate diversity around the peak)
            for _ in range(10):
                mutant = self._mutate(list(seed), force_mutate=True)
                population.append(mutant)
        
        # 2. Fill remaining with random
        while len(population) < self.pop_size:
            shuffled = list(jobs)
            random.shuffle(shuffled)
            population.append(shuffled)
            
        return population

    def _tournament_selection(self, population: List[List[str]], k=3) -> List[str]:
        """Standard tournament selection."""
        candidates = random.sample(population, k)
        best = candidates[0]
        best_mksp = self.instance.calculate_makespan(best)
        
        for cand in candidates[1:]:
            mksp = self.instance.calculate_makespan(cand)
            if mksp < best_mksp:
                best = cand
                best_mksp = mksp
        return best

    def _order_crossover(self, parent1: List[str], parent2: List[str]) -> List[str]:
        """Order Crossover (OX1). Preserves relative order of subsequence."""
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))
        
        child = [None] * size
        child[start:end] = parent1[start:end]
        
        current_p2_idx = 0
        for i in range(size):
            if child[i] is None:
                while parent2[current_p2_idx] in child[start:end]:
                    current_p2_idx += 1
                child[i] = parent2[current_p2_idx]
                current_p2_idx += 1
        return child

    def _mutate(self, sequence: List[str], current_rate: float = None, force_mutate: bool = False) -> List[str]:
        """
        Insertion Mutation. 
        Uses dynamic rate if provided. 'force_mutate' guarantees a change (used in initialization).
        """
        rate = current_rate if current_rate is not None else self.base_mutation_rate
        
        if force_mutate or random.random() < rate:
            seq = list(sequence)
            idx_from = random.randrange(len(seq))
            job = seq.pop(idx_from)
            idx_to = random.randrange(len(seq))
            seq.insert(idx_to, job)
            return seq
        return sequence

    def solve(self, generations: int = 100, seed: Optional[List[str]] = None) -> Tuple[List[str], int]:
        """
        Runs GA with Stagnation Detection and Cataclysmic Restarts.
        """
        population = self._initial_population(seed=seed)
        
        # Track global best
        best_sol = min(population, key=self.instance.calculate_makespan)
        best_mksp = self.instance.calculate_makespan(best_sol)
        
        stagnation_counter = 0
        current_mutation_rate = self.base_mutation_rate

        print(f"[GA] Start. Seed makespan: {best_mksp}")

        for gen in range(generations):
            new_population = []
            
            # Elitism: Always keep the absolute best found so far
            new_population.append(list(best_sol))
            
            # Dynamic Strategy:
            # If we are stagnant, increase mutation rate to force exploration
            if stagnation_counter > 15:
                current_mutation_rate = min(0.8, self.base_mutation_rate * 2.5) # Boost mutation
            else:
                current_mutation_rate = self.base_mutation_rate

            # CATACLYSM: If stuck for too long, wipe out the population (except elite)
            if stagnation_counter > 40:
                print(f"[GA] Cataclysm triggered at Gen {gen}! Reseeding population.")
                # Keep best, fill rest with new randoms to break the "clone army"
                while len(new_population) < self.pop_size:
                    new_job_list = list(self.instance.jobs.keys())
                    random.shuffle(new_job_list)
                    new_population.append(new_job_list)
                stagnation_counter = 0 # Reset counter
            
            # Normal Evolution Step (if no cataclysm)
            else:
                while len(new_population) < self.pop_size:
                    # 1. Selection
                    p1 = self._tournament_selection(population)
                    p2 = self._tournament_selection(population)
                    
                    # 2. Crossover
                    if random.random() < self.crossover_rate:
                        child = self._order_crossover(p1, p2)
                    else:
                        child = list(p1)
                    
                    # 3. Mutation (using dynamic rate)
                    child = self._mutate(child, current_rate=current_mutation_rate)
                    new_population.append(child)

            population = new_population

            # Check for Global Improvement
            gen_best_sol = min(population, key=self.instance.calculate_makespan)
            gen_best_mksp = self.instance.calculate_makespan(gen_best_sol)

            if gen_best_mksp < best_mksp:
                best_mksp = gen_best_mksp
                best_sol = list(gen_best_sol)
                stagnation_counter = 0 # Reset because we improved
                if gen % 10 == 0:
                    print(f"Gen {gen}: New Best = {best_mksp}")
            else:
                stagnation_counter += 1

            if gen % 50 == 0:
                 print(f"Gen {gen}: Best = {best_mksp} (Stagnation: {stagnation_counter})")

        return best_sol, best_mksp

class GRASPSolver:
    def __init__(self, instance: 'FSSPInstance', alpha: float = 0.2):
        """
        :param alpha: Greediness parameter (0.0 = Greedy, 1.0 = Random).
        """
        self.instance = instance
        self.alpha = alpha

    def _randomized_construction(self) -> List[str]:
        """
        Constructs a solution using Randomized NEH logic.
        """
        # 1. Sort jobs by total processing time with noise
        totals = {j: sum(t) for j, t in self.instance.jobs.items()}
        sorted_jobs = sorted(totals.keys(), key=lambda j: (-totals[j] + random.uniform(-0.1, 0.1), j))

        current_seq = [sorted_jobs[0]]

        # 2. Insert remaining jobs one by one
        for job in sorted_jobs[1:]:
            candidates = []
            
            # Optimization: For very large instances (>100 jobs), checking ALL positions is slow.
            # We check all positions here, but in production, you might limit this.
            possible_positions = range(len(current_seq) + 1)
            
            for pos in possible_positions:
                # Optimized list slicing usually faster than inserting/popping repeatedly here
                temp_seq = current_seq[:pos] + [job] + current_seq[pos:]
                mksp = self.instance.calculate_makespan(temp_seq)
                candidates.append((mksp, pos))
            
            # 3. Build Restricted Candidate List (RCL)
            candidates.sort(key=lambda x: x[0])
            min_cost = candidates[0][0]
            max_cost = candidates[-1][0]
            
            threshold = min_cost + self.alpha * (max_cost - min_cost)
            rcl = [c for c in candidates if c[0] <= threshold]
            
            # 4. Pick from RCL
            chosen_mksp, chosen_pos = random.choice(rcl)
            current_seq.insert(chosen_pos, job)
            
        return current_seq

    def _local_search(self, sequence: List[str]) -> Tuple[List[str], int]:
        """
        UPGRADE 1: Systematic First-Improvement Local Search.
        Instead of random sampling, we scan the neighborhood systematically.
        """
        best_seq = list(sequence)
        best_mksp = self.instance.calculate_makespan(best_seq)
        improved = True
        
        while improved:
            improved = False
            # Randomize the order of jobs we try to move to avoid bias
            job_indices = list(range(len(best_seq)))
            random.shuffle(job_indices)
            
            for idx_from in job_indices:
                job = best_seq.pop(idx_from)
                
                # Try inserting this job at every other position
                # We shuffle positions too to find 'any' improvement fast
                all_positions = list(range(len(best_seq) + 1))
                target_positions = random.sample(all_positions, min(len(all_positions), 50))
                
                for idx_to in target_positions:
                    if idx_to == idx_from: continue # Skip original spot
                    
                    best_seq.insert(idx_to, job)
                    mksp = self.instance.calculate_makespan(best_seq)
                    
                    if mksp < best_mksp:
                        best_mksp = mksp
                        improved = True
                        break # First Improvement found! Restart loop.
                    
                    # Backtrack (Undo move)
                    best_seq.pop(idx_to)
                
                if improved:
                    break
                
                # Put job back if no improvement found
                best_seq.insert(idx_from, job)
                
        return best_seq, best_mksp

    def _path_relinking(self, start_seq: List[str], target_seq: List[str]) -> Tuple[List[str], int]:
        """
        UPGRADE 2: Path Relinking.
        Generates intermediate solutions between 'start' and 'target'.
        """
        current_seq = list(start_seq)
        best_path_seq = list(start_seq)
        best_path_mksp = self.instance.calculate_makespan(start_seq)
        
        # We limit the steps to avoid excessive computation
        # Target: Make 'current_seq' look like 'target_seq'
        for i in range(len(target_seq) - 1):
            target_job = target_seq[i]
            
            # If the job at pos 'i' is already correct, skip
            if current_seq[i] == target_job:
                continue
                
            # Find where target_job is currently located
            current_pos = current_seq.index(target_job)
            
            # Move it to position 'i' (Swap or Insert)
            # Insert logic preserves other relative orders better
            job = current_seq.pop(current_pos)
            current_seq.insert(i, job)
            
            # Check if this intermediate step is a new record
            mksp = self.instance.calculate_makespan(current_seq)
            if mksp < best_path_mksp:
                best_path_mksp = mksp
                best_path_seq = list(current_seq)
                
        return best_path_seq, best_path_mksp

    def solve(self, iterations: int = 50, seed: Optional[List[str]] = None) -> Tuple[List[str], int]:
        """
        Runs GRASP with Path Relinking.
        """
        # 1. Initialization
        if seed:
            global_best_seq = list(seed)
            global_best_mksp = self.instance.calculate_makespan(seed)
        else:
            global_best_seq = self._randomized_construction()
            global_best_mksp = self.instance.calculate_makespan(global_best_seq)
            
        print(f"[GRASP] Start Best: {global_best_mksp}")

        for i in range(iterations):
            # Phase 1: Construction
            candidate_seq = self._randomized_construction()
            
            # Phase 2: Local Search
            candidate_seq, candidate_mksp = self._local_search(candidate_seq)

            # Phase 3: Path Relinking (The Bridge)
            # Try to connect the new local optimum to the global best
            relinked_seq, relinked_mksp = self._path_relinking(candidate_seq, global_best_seq)
            
            # Update if the path found something better
            if relinked_mksp < global_best_mksp:
                global_best_mksp = relinked_mksp
                global_best_seq = relinked_seq
                print(f"GRASP Iter {i} (Relinking): New Best = {global_best_mksp}")
            
            # Also check if the raw candidate was better (rare but possible)
            elif candidate_mksp < global_best_mksp:
                global_best_mksp = candidate_mksp
                global_best_seq = candidate_seq
                print(f"GRASP Iter {i} (Local): New Best = {global_best_mksp}")
        
        return global_best_seq, global_best_mksp
    


        return best_seq, best_mksp

class TabuSolver:
    def __init__(self, instance: 'FSSPInstance', max_iter: int = 500, tabu_range: Tuple[int, int] = (10, 25)):
        """
        :param tabu_range: (min_tenure, max_tenure). Dynamic tenure prevents cycling.
        """
        self.instance = instance
        self.max_iter = max_iter
        self.min_tabu, self.max_tabu = tabu_range

    def _get_dynamic_tenure(self) -> int:
        """Returns a random tenure duration to prevent synchronization cycles."""
        return random.randint(self.min_tabu, self.max_tabu)

    def _generate_neighborhood(self, current_seq: List[str]) -> List[Tuple[List[str], Tuple[str, int], int]]:
        """
        Systematic Neighborhood: 
        Instead of fully random, we select a subset of jobs and try ALL positions for them.
        Returns list of (neighbor_seq, move_signature, makespan).
        """
        neighbors = []
        num_jobs = len(current_seq)
        
        # Optimization: For large N, full N^2 scan is slow. 
        # We scan ~20% of jobs systematically per iteration, rotating through them would be ideal,
        # but random selection of 20% is a good stochastic approximation.
        # For N=20, 20% is 4 jobs * 20 pos = 80 evals (very fast).
        # Let's boost it: Check at least 15 jobs or 50% of population.
        # sample_size = max(5, int(num_jobs * 0.5)) 
        sample_size = max(5, min(30, int(num_jobs * 0.5)))
        target_jobs_indices = random.sample(range(num_jobs), sample_size)

        for job_idx in target_jobs_indices:
            job = current_seq[job_idx]
            
            # Create a base sequence with the job removed
            base_seq = current_seq[:job_idx] + current_seq[job_idx+1:]
            
            # Try inserting 'job' into every possible position
            for new_pos in range(len(base_seq) + 1):
                # Skip the position it just came from (no-op)
                if new_pos == job_idx:
                    continue
                
                # Construct Neighbor
                # Optimization: List slicing is faster than repeatedly popping/inserting on the main list
                neighbor = base_seq[:new_pos] + [job] + base_seq[new_pos:]
                
                mksp = self.instance.calculate_makespan(neighbor)
                
                # Signature: (Job Name, New Position)
                move_signature = (job, new_pos)
                neighbors.append((neighbor, move_signature, mksp))
        
        return neighbors

    def solve(self, seed: Optional[List[str]] = None) -> Tuple[List[str], int]:
        # 1. Initialization
        if seed:
            current_seq = list(seed)
        else:
            current_seq = list(self.instance.jobs.keys())
            random.shuffle(current_seq)

        current_mksp = self.instance.calculate_makespan(current_seq)
        
        best_seq = list(current_seq)
        best_mksp = current_mksp

        # Tabu List: Stores expiry iteration for (Job, Forbidden_Index)
        tabu_list: Dict[Tuple[str, int], int] = {}
        
        stagnation_counter = 0

        print(f"[Tabu] Starting: Init Makespan = {current_mksp}")

        for iter_num in range(self.max_iter):
            
            # 2. Get Candidates (Systematic scan)
            candidates = self._generate_neighborhood(current_seq)
            
            best_neighbor = None
            best_neighbor_mksp = float('inf')
            best_move_signature = None
            best_reverse_move = None

            # 3. Evaluate Candidates
            for neighbor, move_signature, mksp in candidates:
                job_name, new_pos = move_signature
                
                # Calculate the reverse move (Job, Old_Pos)
                # We need to know where the job came from. 
                # Since we don't store Old_Pos in candidates, we derive it:
                # In 'neighbor', job is at new_pos. In 'current', it was at...
                # Actually, simpler: define Forbidden as (Job, New_Pos). 
                # Meaning "Don't put Job X at Position Y".
                
                is_tabu = False
                if move_signature in tabu_list:
                    if tabu_list[move_signature] > iter_num:
                        is_tabu = True
                
                # Aspiration Criteria: Best Global overrides Tabu
                if is_tabu and mksp < best_mksp:
                    is_tabu = False
                
                # Select best admissible neighbor
                if not is_tabu:
                    if mksp < best_neighbor_mksp:
                        best_neighbor_mksp = mksp
                        best_neighbor = neighbor
                        best_move_signature = move_signature
                        
                        # Calculate reverse move to forbid
                        # We need the index of 'job_name' in current_seq
                        old_pos = current_seq.index(job_name)
                        best_reverse_move = (job_name, old_pos)

            # 4. Move
            if best_neighbor is not None:
                current_seq = best_neighbor
                current_mksp = best_neighbor_mksp
                
                # Register Tabu: Forbid moving this job back to its old position
                # Dynamic Tenure
                expiry = iter_num + self._get_dynamic_tenure()
                tabu_list[best_reverse_move] = expiry

                # Update Global Best
                if current_mksp < best_mksp:
                    best_mksp = current_mksp
                    best_seq = list(current_seq)
                    stagnation_counter = 0
                    print(f"Tabu Iter {iter_num}: New Best = {best_mksp}")
                else:
                    stagnation_counter += 1
            else:
                # All moves Tabu and no aspiration? Rare with systematic scan.
                stagnation_counter += 1

            # 5. Diversification (Kick)
            # If we are stuck for 15% of total iterations, shake things up
            if stagnation_counter > (self.max_iter * 0.15):
                print(f"[Tabu] Stagnated for {stagnation_counter} iters. KICKING!")
                # Perform 5 random swaps to jump out of the valley
                for _ in range(5):
                    i, j = random.sample(range(len(current_seq)), 2)
                    current_seq[i], current_seq[j] = current_seq[j], current_seq[i]
                
                # Update current makespan to match the kicked sequence
                current_mksp = self.instance.calculate_makespan(current_seq)
                
                # Clear Tabu list to allow exploring this new area freely
                tabu_list.clear()
                stagnation_counter = 0

        return best_seq, best_mksp

class ScatterSearchSolver:
    def __init__(self, instance: 'FSSPInstance', ref_set_size: int = 20, max_iter: int = 100):
        """
        :param ref_set_size: Total size of the Reference Set.
        :param max_iter: Max iterations to run.
        """
        self.instance = instance
        self.ref_set_size = ref_set_size
        self.max_iter = max_iter
        
        # Split: 50% High Quality (b1), 50% High Diversity (b2)
        self.b1_size = ref_set_size // 2
        self.b2_size = ref_set_size - self.b1_size

    def _get_distance(self, seq1: List[str], seq2: List[str]) -> int:
        """Calculates distance based on absolute position differences."""
        dist = 0
        for i, job in enumerate(seq1):
            # Find where this job is in seq2
            pos2 = seq2.index(job)
            dist += abs(i - pos2)
        return dist

    def _local_search(self, sequence: List[str]) -> Tuple[List[str], int]:
        """
        Systematic Insertion Search (First Improvement).
        Much stronger than random probing.
        """
        best_seq = list(sequence)
        best_mksp = self.instance.calculate_makespan(best_seq)
        improved = True
        
        # Limit passes to prevent excessive runtime
        passes = 0
        while improved and passes < 2:
            improved = False
            passes += 1
            
            # Try moving random jobs to optimal positions
            # Sampling 10 jobs is usually enough to find an improvement if one exists nearby
            target_jobs = random.sample(range(len(best_seq)), min(10, len(best_seq)))
            
            for idx_from in target_jobs:
                job = best_seq.pop(idx_from)
                
                # Scan a subset of positions to insert
                candidates = []
                # Check 15 random positions + current best position
                search_indices = random.sample(range(len(best_seq)+1), min(15, len(best_seq)))
                
                for idx_to in search_indices:
                    best_seq.insert(idx_to, job)
                    mksp = self.instance.calculate_makespan(best_seq)
                    candidates.append((mksp, idx_to))
                    best_seq.pop(idx_to) # Backtrack
                
                # Find best spot
                candidates.sort(key=lambda x: x[0])
                best_cand_mksp, best_cand_pos = candidates[0]
                
                # Commit move
                best_seq.insert(best_cand_pos, job)
                
                if best_cand_mksp < best_mksp:
                    best_mksp = best_cand_mksp
                    improved = True
                
        return best_seq, best_mksp

    def _combine(self, parent1: List[str], parent2: List[str]) -> List[str]:
        """
        Consensus Crossover: 
        If job J is at position X in P1 and position Y in P2, 
        we try to place it roughly at (X+Y)/2 in the child.
        """
        n = len(parent1)
        # Calculate "average position" for every job
        pos_scores = {}
        for i, job in enumerate(parent1):
            pos_scores[job] = i
        for i, job in enumerate(parent2):
            pos_scores[job] += i
        
        # Sort jobs by their combined position score (ascending)
        # This effectively averages the relative order of both parents
        child = sorted(parent1, key=lambda j: pos_scores[j])
        return child

    def solve(self, seed: Optional[List[str]] = None) -> Tuple[List[str], int]:
        # 1. Diversification Generation
        # Generate a large pool to select the initial Reference Set
        pool_size = self.ref_set_size * 5
        population = []
        
        # Add Seed and Mutants
        if seed:
            population.append((seed, self.instance.calculate_makespan(seed)))
            # Add some "cousins" of the seed
            for _ in range(5):
                mutant, m_mksp = self._local_search(list(seed))
                population.append((mutant, m_mksp))

        # Fill rest with random + local search
        while len(population) < pool_size:
            seq = list(self.instance.jobs.keys())
            random.shuffle(seq)
            # Apply light improvement to make them decent
            seq, mksp = self._local_search(seq)
            population.append((seq, mksp))

        # 2. Build Initial Reference Set
        # Sort by quality
        population.sort(key=lambda x: x[1])
        
        # b1: The best solutions
        ref_set = population[:self.b1_size] 
        
        # b2: The most diverse solutions
        # Select remaining based on distance to the current ref_set
        remaining = population[self.b1_size:]
        while len(ref_set) < self.ref_set_size:
            # Find candidate in remaining that maximizes the MINIMUM distance to anyone in ref_set
            best_cand = None
            max_min_dist = -1
            
            # Sampling for speed (don't check everyone against everyone)
            sample_candidates = random.sample(remaining, min(50, len(remaining)))
            
            for cand in sample_candidates:
                min_dist = min(self._get_distance(cand[0], r[0]) for r in ref_set)
                if min_dist > max_min_dist:
                    max_min_dist = min_dist
                    best_cand = cand
            
            if best_cand:
                ref_set.append(best_cand)
                remaining.remove(best_cand)
            else:
                break

        best_global_seq, best_global_mksp = min(ref_set, key=lambda x: x[1])
        print(f"[Scatter] Initial Best: {best_global_mksp}")

        stagnation_counter = 0

        # 3. Main Scatter Search Loop
        for it in range(self.max_iter):
            new_solutions = []
            
            # --- Combination Method ---
            # Combine every solution in b1 (Elite) with every solution in b2 (Diverse)
            # This balances Exploration and Exploitation
            elites = ref_set[:self.b1_size]
            diverse = ref_set[self.b1_size:]
            
            pairs = []
            # Elite x Elite (Intensification)
            pairs.extend([(e, e2) for i, e in enumerate(elites) for e2 in elites[i+1:]])
            # Elite x Diverse (Strategic Oscillation)
            pairs.extend([(e, d) for e in elites for d in diverse])

            # Limit number of combinations per iteration to save time
            if len(pairs) > 30:
                pairs = random.sample(pairs, 30)

            for p1, p2 in pairs:
                child_seq = self._combine(p1[0], p2[0])
                # Improvement Method
                child_seq, child_mksp = self._local_search(child_seq)
                new_solutions.append((child_seq, child_mksp))

            # --- Reference Set Update ---
            new_solutions.sort(key=lambda x: x[1])
            changed = False
            
            # Try to upgrade the Elite Set (b1)
            # Check if best new solution is better than worst elite
            worst_elite_idx = self.b1_size - 1
            best_new_sol = new_solutions[0]
            
            if best_new_sol[1] < ref_set[worst_elite_idx][1]:
                # Ensure uniqueness
                if best_new_sol[0] not in [r[0] for r in ref_set]:
                    ref_set[worst_elite_idx] = best_new_sol
                    # Re-sort ref_set to keep elites at top
                    ref_set.sort(key=lambda x: x[1])
                    changed = True
                    stagnation_counter = 0

            # Check Global Best
            current_best_mksp = ref_set[0][1]
            if current_best_mksp < best_global_mksp:
                best_global_mksp = current_best_mksp
                best_global_seq = list(ref_set[0][0])
                print(f"Scatter Iter {it}: New Global Best = {best_global_mksp}")
                changed = True

            if not changed:
                stagnation_counter += 1

            # --- DIVERSITY RESTART (Fix for Stagnation) ---
            # If RefSet hasn't changed for 5 iterations, nuke the Diverse Set (b2)
            if stagnation_counter >= 5:
                # print(f"[Scatter] Stagnation detected. Rebuilding Diverse Set (b2)...")
                
                # Keep b1 (Elites), discard b2
                ref_set = ref_set[:self.b1_size]
                
                # Generate fresh random solutions
                while len(ref_set) < self.ref_set_size:
                    seq = list(self.instance.jobs.keys())
                    random.shuffle(seq)
                    # Apply light improvement
                    seq, mksp = self._local_search(seq)
                    ref_set.append((seq, mksp))
                
                stagnation_counter = 0

        return best_global_seq, best_global_mksp

class PSOSolver:
    def __init__(self, instance: 'FSSPInstance', num_particles: int = 30, w: float = 0.5, c1: float = 2.0, c2: float = 2.0):
        """
        Particle Swarm Optimization for FSSP using SPV (Smallest Position Value) rule.
        
        :param num_particles: Number of particles in the swarm.
        :param w: Inertia weight (how much previous velocity is kept).
        :param c1: Cognitive coefficient (pull towards personal best).
        :param c2: Social coefficient (pull towards global best).
        """
        self.instance = instance
        self.num_particles = num_particles
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.num_jobs = instance.num_jobs
        self.jobs_list = list(instance.jobs.keys())

    def _convert_position_to_sequence(self, position: List[float]) -> List[str]:
        """
        SPV Rule: Sorts job indices based on the continuous position values.
        Returns the corresponding job sequence.
        """
        # Pair (position_value, job_index) and sort by value
        indexed_pos = sorted(enumerate(position), key=lambda x: x[1])
        # Extract job names based on sorted indices
        sequence = [self.jobs_list[idx] for idx, _ in indexed_pos]
        return sequence

    def _generate_position_from_sequence(self, sequence: List[str]) -> List[float]:
        """
        Reverse mapping: Generates a continuous position vector that results in the given sequence.
        Used to seed the PSO with a known good solution (like NEH).
        """
        # We assign increasing values to the jobs in the order they appear in the sequence.
        # If sequence is [J2, J0, J1], we want pos[2] < pos[0] < pos[1].
        # We can just assign ranks: pos[J2_idx] = 0.0, pos[J0_idx] = 1.0, etc.
        position = [0.0] * self.num_jobs
        for rank, job in enumerate(sequence):
            original_idx = self.jobs_list.index(job)
            # Add small jitter to avoid exact integers, though not strictly necessary
            position[original_idx] = float(rank) + random.uniform(0.01, 0.09)
        return position

    def solve(self, iterations: int = 100, seed: Optional[List[str]] = None) -> Tuple[List[str], int]:
        """
        Executes the PSO algorithm.
        """
        # --- Initialization ---
        particles_x = [] # Positions
        particles_v = [] # Velocities
        pbest_x = []     # Personal Best Positions
        pbest_scores = [] # Personal Best Makespans

        # Global Best
        gbest_x = None
        gbest_seq = None
        gbest_score = float('inf')

        # 1. Initialize Swarm
        for i in range(self.num_particles):
            # Velocity: Random small values
            v = [random.uniform(-1.0, 1.0) for _ in range(self.num_jobs)]
            particles_v.append(v)

            # Position:
            if i == 0 and seed:
                # Seed the first particle with the NEH/Heuristic solution
                x = self._generate_position_from_sequence(seed)
            else:
                # Random position vector [0, num_jobs]
                x = [random.uniform(0, self.num_jobs) for _ in range(self.num_jobs)]
            
            particles_x.append(x)
            pbest_x.append(list(x))
            
            # Evaluate Initial
            seq = self._convert_position_to_sequence(x)
            mksp = self.instance.calculate_makespan(seq)
            pbest_scores.append(mksp)

            # Update Global Best
            if mksp < gbest_score:
                gbest_score = mksp
                gbest_x = list(x)
                gbest_seq = seq

        print(f"[PSO] Starting: Init Best Makespan = {gbest_score}")

        # --- Main Loop ---
        for it in range(iterations):
            for i in range(self.num_particles):
                # 2. Update Velocity
                # v(t+1) = w*v(t) + c1*rand*(pbest - x) + c2*rand*(gbest - x)
                new_v = []
                for d in range(self.num_jobs):
                    r1 = random.random()
                    r2 = random.random()
                    
                    vel = (self.w * particles_v[i][d]) + \
                          (self.c1 * r1 * (pbest_x[i][d] - particles_x[i][d])) + \
                          (self.c2 * r2 * (gbest_x[d] - particles_x[i][d]))
                    
                    # Optional: Velocity Clamping to prevent explosion
                    # (Keeping values somewhat related to the job count range)
                    limit = self.num_jobs * 0.5
                    vel = max(-limit, min(limit, vel))
                    new_v.append(vel)
                
                particles_v[i] = new_v

                # 3. Update Position
                # x(t+1) = x(t) + v(t+1)
                new_x = []
                for d in range(self.num_jobs):
                    pos = particles_x[i][d] + new_v[d]
                    new_x.append(pos)
                
                particles_x[i] = new_x

                # 4. Evaluation
                current_seq = self._convert_position_to_sequence(new_x)
                current_mksp = self.instance.calculate_makespan(current_seq)

                # 5. Update Personal Best
                if current_mksp < pbest_scores[i]:
                    pbest_scores[i] = current_mksp
                    pbest_x[i] = list(new_x)

                    # 6. Update Global Best
                    if current_mksp < gbest_score:
                        gbest_score = current_mksp
                        gbest_x = list(new_x)
                        gbest_seq = current_seq
            
            if it % 10 == 0:
                print(f"PSO Iter {it}: Best Makespan = {gbest_score}")

        return gbest_seq, gbest_score

class HybridPSOSolver(PSOSolver):
    """
    Extends the standard PSOSolver with a Local Search mechanism (Memetic Algorithm).
    This prevents the swarm from getting stuck in the NEH seed.
    """
    def _local_search(self, sequence: List[str]) -> Tuple[List[str], int]:
        """
        Applies a stochastic 'Insertion' local search to refine a solution.
        """
        best_seq = list(sequence)
        best_mksp = self.instance.calculate_makespan(best_seq)
        
        # Try a fixed number of random insertions to escape local optima
        # Increase attempts if the gap to target is still large
        attempts = 30 
        
        for _ in range(attempts):
            candidate = list(best_seq)
            # Pick a random job and move it to a random new position
            idx_from = random.randrange(len(candidate))
            job = candidate.pop(idx_from)
            idx_to = random.randrange(len(candidate) + 1)
            candidate.insert(idx_to, job)
            
            mksp = self.instance.calculate_makespan(candidate)
            
            # First-improvement strategy
            if mksp < best_mksp:
                return candidate, mksp
                
        return best_seq, best_mksp

    def solve(self, iterations: int = 50, seed: Optional[List[str]] = None) -> Tuple[List[str], int]:
        # --- Initialization (Same as Standard PSO) ---
        particles_x = []
        particles_v = []
        pbest_x = []
        pbest_scores = []
        
        gbest_x = None
        gbest_seq = None if seed is None else list(seed)
        gbest_score = float('inf')

        # 1. Initialize Swarm
        for i in range(self.num_particles):
            v = [random.uniform(-1.0, 1.0) for _ in range(self.num_jobs)]
            particles_v.append(v)
            if i == 0 and seed:
                x = self._generate_position_from_sequence(seed)
            else:
                x = [random.uniform(0, self.num_jobs) for _ in range(self.num_jobs)]
            particles_x.append(x)
            pbest_x.append(list(x))
            
            seq = self._convert_position_to_sequence(x)
            mksp = self.instance.calculate_makespan(seq)
            pbest_scores.append(mksp)

            if mksp < gbest_score:
                gbest_score = mksp
                gbest_x = list(x)
                gbest_seq = seq

        print(f"[HPSO] Starting: Init Best = {gbest_score}")

        # --- Main Loop with Local Search ---
        for it in range(iterations):
            for i in range(self.num_particles):
                # Standard Velocity/Position Update
                new_v = []
                for d in range(self.num_jobs):
                    r1 = random.random()
                    r2 = random.random()
                    vel = (self.w * particles_v[i][d]) + \
                          (self.c1 * r1 * (pbest_x[i][d] - particles_x[i][d])) + \
                          (self.c2 * r2 * (gbest_x[d] - particles_x[i][d]))
                    new_v.append(vel)
                particles_v[i] = new_v
                new_x = [particles_x[i][d] + new_v[d] for d in range(self.num_jobs)]
                particles_x[i] = new_x
                
                # Evaluation
                current_seq = self._convert_position_to_sequence(new_x)
                current_mksp = self.instance.calculate_makespan(current_seq)
                
                # Update Personal Best
                if current_mksp < pbest_scores[i]:
                    pbest_scores[i] = current_mksp
                    pbest_x[i] = list(new_x)
                    
                    # Update Global Best
                    if current_mksp < gbest_score:
                        gbest_score = current_mksp
                        gbest_x = list(new_x)
                        gbest_seq = current_seq

            # --- HYBRID EXTENSION: Apply Local Search to Global Best ---
            # We try to improve the best found solution every few iterations
            if it % 2 == 0: # Frequency: Every 2 iterations
                refined_seq, refined_mksp = self._local_search(gbest_seq)
                if refined_mksp < gbest_score:
                    print(f"  >> Local Search Improvement: {gbest_score} -> {refined_mksp}")
                    gbest_score = refined_mksp
                    gbest_seq = refined_seq
                    # Vital: Reflect improvement back into the continuous particle position
                    gbest_x = self._generate_position_from_sequence(refined_seq)

            if it % 10 == 0:
                print(f"HPSO Iter {it}: Best = {gbest_score}")

        return gbest_seq, gbest_score
