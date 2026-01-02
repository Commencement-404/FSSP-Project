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
        idx_f, idx_t = random.sample(range(len(new_seq)), 2)
        new_seq.insert(idx_t, new_seq.pop(idx_f))
        return new_seq

    def solve(self, initial_seq: List[str], max_outer=150, max_inner=5000) -> Tuple[List[str], int]:
        """Runs the Iterated Simulated Annealing process."""
        best_seq = list(initial_seq)
        best_mksp = self.instance.calculate_makespan(best_seq)
        
        current_seq, current_mksp = list(best_seq), best_mksp

        for _ in range(max_outer):
            temp = self.initial_temp
            for _ in range(max_inner):
                neighbor = self._get_neighbor(current_seq)
                neighbor_mksp = self.instance.calculate_makespan(neighbor)

                # Metropolis Criterion
                delta = neighbor_mksp - current_mksp
                if delta <= 0 or (temp > 1e-9 and random.random() < math.exp(-delta / temp)):
                    current_seq, current_mksp = neighbor, neighbor_mksp
                    
                    if current_mksp < best_mksp:
                        best_mksp, best_seq = current_mksp, list(current_seq)
                
                temp *= self.cooling_rate # Geometric cooling
                
        return best_seq, best_mksp

class GASolver:
    def __init__(self, instance: 'FSSPInstance', pop_size=100, mutation_rate=0.1, crossover_rate=0.8):
        self.instance = instance
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate

    def _initial_population(self, seed: Optional[List[str]] = None) -> List[List[str]]:
        """Generates the starting population, optionally including a seed solution."""
        jobs = list(self.instance.jobs.keys())
        population = []
        
        # 1. Add the seed if provided
        if seed:
            population.append(list(seed))
        
        # 2. Fill the remaining spots with random shuffles
        while len(population) < self.pop_size:
            shuffled = list(jobs)
            random.shuffle(shuffled)
            population.append(shuffled)
            
        return population

    def _tournament_selection(self, population: List[List[str]], k=3) -> List[str]:
        """Selects the best individual from k random choices."""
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
        """Order Crossover (OX1) for permutations."""
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))
        
        child = [None] * size
        child[start:end] = parent1[start:end]
        
        current_p2_idx = 0
        for i in range(size):
            if child[i] is None:
                # Find next job in P2 not already in child slice
                while parent2[current_p2_idx] in child[start:end]:
                    current_p2_idx += 1
                child[i] = parent2[current_p2_idx]
                current_p2_idx += 1
                
        return child

    def _mutate(self, sequence: List[str]) -> List[str]:
        """Swap Mutation: Swaps two random positions."""
        if random.random() < self.mutation_rate:
            idx1, idx2 = random.sample(range(len(sequence)), 2)
            sequence[idx1], sequence[idx2] = sequence[idx2], sequence[idx1]
        return sequence

    def solve(self, generations: int = 100, seed: Optional[List[str]] = None) -> Tuple[List[str], int]:
        """
        Runs the Genetic Algorithm with an optional seed solution.
        FIXED: Added 'seed' parameter to match the function call.
        """
        # Pass the seed to the population generator
        population = self._initial_population(seed=seed)
        
        # Track global best
        best_sol = population[0]
        best_mksp = self.instance.calculate_makespan(best_sol)

        for gen in range(generations):
            new_population = []
            
            # Elitism: Keep the best found so far
            new_population.append(list(best_sol))
            
            while len(new_population) < self.pop_size:
                # 1. Selection
                p1 = self._tournament_selection(population)
                p2 = self._tournament_selection(population)
                
                # 2. Crossover
                child = self._order_crossover(p1, p2) if random.random() < self.crossover_rate else list(p1)
                
                # 3. Mutation
                child = self._mutate(child)
                new_population.append(child)
                
                # Check for improvements
                mksp = self.instance.calculate_makespan(child)
                if mksp < best_mksp:
                    best_mksp = mksp
                    best_sol = list(child)
            
            population = new_population
            
            if gen % 10 == 0:
                print(f"Gen {gen}: Best Makespan = {best_mksp}")

        return best_sol, best_mksp

class ACOSolver:
    def __init__(self, instance: 'FSSPInstance', num_ants=10, alpha=1.0, beta=4.0, evaporation=0.1, Q=100.0):
        self.instance = instance
        self.num_ants = num_ants
        self.alpha = alpha       
        self.beta = beta         
        self.evaporation = evaporation 
        self.Q = Q               
        self.num_jobs = instance.num_jobs
        self.jobs_list = list(instance.jobs.keys())
        
        # Min-Max Limits to prevent stagnation
        self.min_tau = 0.01
        self.max_tau = 10.0

    def _initialize_pheromones(self) -> List[List[float]]:
        # Initialize at the maximum value to encourage early exploration
        return [[self.max_tau for _ in range(self.num_jobs)] for _ in range(self.num_jobs)]

    def _calculate_heuristics(self) -> Dict[str, float]:
        # Heuristic: 1 / Total Processing Time (Greedy preference for short jobs)
        return {j: 1.0 / sum(times) for j, times in self.instance.jobs.items()}

    def _select_next_job(self, position_idx: int, unvisited: List[str], pheromones: List[List[float]], heuristic_map: Dict[str, float]) -> str:
        # Standard Roulette Wheel Selection
        probabilities = []
        denom = 0.0
        
        # Optimization: Only calculate for unvisited jobs
        for job in unvisited:
            job_idx = self.jobs_list.index(job)
            tau = pheromones[position_idx][job_idx]
            eta = heuristic_map[job]
            
            prob = (tau ** self.alpha) * (eta ** self.beta)
            probabilities.append(prob)
            denom += prob

        if denom == 0:
            return random.choice(unvisited)
            
        r = random.uniform(0, denom)
        current = 0
        for i, job in enumerate(unvisited):
            current += probabilities[i]
            if r <= current:
                return unvisited[i]
        
        return unvisited[-1]

    def _local_search(self, sequence: List[str]) -> Tuple[List[str], int]:
        """
        Intensive Local Search: Takes a random job and tries ALL positions.
        If it finds an improvement, it keeps it.
        """
        best_seq = list(sequence)
        best_mksp = self.instance.calculate_makespan(best_seq)
        
        # Perform several 'intensive' passes
        for _ in range(3): 
            candidate = list(best_seq)
            # Pick a random job
            idx_from = random.randrange(self.num_jobs)
            job = candidate.pop(idx_from)
            
            # Test 10-20 random positions (full 200 would be too slow)
            sample_positions = random.sample(range(self.num_jobs), 20)
            
            for pos in sample_positions:
                candidate.insert(pos, job)
                mksp = self.instance.calculate_makespan(candidate)
                
                if mksp < best_mksp:
                    best_mksp = mksp
                    best_seq = list(candidate)
                    break # First improvement found
                else:
                    candidate.pop(pos) # Revert
                    
        return best_seq, best_mksp

    def solve(self, generations=50, seed: Optional[List[str]] = None) -> Tuple[List[str], int]:
        pheromones = self._initialize_pheromones()
        heuristics = self._calculate_heuristics()
        
        # Initialize best with seed
        best_seq = seed if seed else list(self.instance.jobs.keys())
        best_mksp = self.instance.calculate_makespan(best_seq)
        
        # Initial Pheromone Boost for Seed
        if seed:
            self._deposit(pheromones, seed, best_mksp)

        stagnation_counter = 0

        for gen in range(generations):
            colony_solutions = []
            improved = False

            for _ in range(self.num_ants):
                # 1. Build Solution
                current_seq = []
                unvisited = set(self.jobs_list) # Set is faster for lookups
                
                # Converting set back to list for indexing is slow, 
                # but necessary for maintaining order in selection.
                # Optimization: Maintain a list and swap-remove.
                available = list(self.jobs_list)
                
                for pos in range(self.num_jobs):
                    selected = self._select_next_job(pos, available, pheromones, heuristics)
                    current_seq.append(selected)
                    available.remove(selected)

                # 2. Local Search (The Fix!)
                # Ant improves its own solution before reporting back
                refined_seq, refined_mksp = self._local_search(current_seq)
                colony_solutions.append((refined_seq, refined_mksp))

                # 3. Global Update
                if refined_mksp < best_mksp:
                    best_mksp = refined_mksp
                    best_seq = list(refined_seq)
                    improved = True
                    stagnation_counter = 0

            # Dynamic Evaporation: Increase if stagnant
            if not improved:
                stagnation_counter += 1
                current_evap = min(0.5, self.evaporation + (0.05 * stagnation_counter))
            else:
                current_evap = self.evaporation

            # 4. Pheromone Evaporation
            for r in range(self.num_jobs):
                for c in range(self.num_jobs):
                    pheromones[r][c] *= (1.0 - current_evap)
                    # Min Clamp
                    if pheromones[r][c] < self.min_tau:
                        pheromones[r][c] = self.min_tau

            # 5. Pheromone Deposit (Only Best Ant + Global Best)
            iteration_best = min(colony_solutions, key=lambda x: x[1])
            
            # Deposit logic with Max Clamp
            self._deposit(pheromones, iteration_best[0], iteration_best[1])
            self._deposit(pheromones, best_seq, best_mksp) # Elitism

            if gen % 10 == 0:
                print(f"ACO Gen {gen}: Best = {best_mksp} (Evap: {current_evap:.2f})")

        return best_seq, best_mksp

    def _deposit(self, pheromones, seq, mksp):
        deposit = self.Q / mksp
        for pos, job in enumerate(seq):
            job_idx = self.jobs_list.index(job)
            pheromones[pos][job_idx] += deposit
            if pheromones[pos][job_idx] > self.max_tau:
                pheromones[pos][job_idx] = self.max_tau

class GRASPSolver:
    def __init__(self, instance: 'FSSPInstance', alpha: float = 0.2):
        """
        :param alpha: The greediness parameter (0.0 = Pure Greedy, 1.0 = Pure Random).
                      Determines the size of the Restricted Candidate List (RCL).
        """
        self.instance = instance
        self.alpha = alpha

    def _randomized_construction(self) -> List[str]:
        """
        Constructs a solution using Randomized NEH logic.
        """
        # 1. Sort jobs by total processing time (descending) - Standard NEH start
        totals = {j: sum(t) for j, t in self.instance.jobs.items()}
        # Add slight randomness to the sorting to increase diversity
        sorted_jobs = sorted(totals.keys(), key=lambda j: (-totals[j] + random.uniform(-0.1, 0.1), j))

        # Start with the first job
        current_seq = [sorted_jobs[0]]

        # 2. Insert remaining jobs one by one
        for job in sorted_jobs[1:]:
            # Evaluate all possible insertion positions
            candidates = []
            for pos in range(len(current_seq) + 1):
                temp_seq = current_seq[:pos] + [job] + current_seq[pos:]
                mksp = self.instance.calculate_makespan(temp_seq)
                candidates.append((mksp, pos))
            
            # 3. Build Restricted Candidate List (RCL)
            candidates.sort(key=lambda x: x[0]) # Sort by makespan (best first)
            min_cost = candidates[0][0]
            max_cost = candidates[-1][0]
            
            # Threshold formula: min + alpha * (max - min)
            threshold = min_cost + self.alpha * (max_cost - min_cost)
            
            # RCL = All positions with cost <= threshold
            rcl = [c for c in candidates if c[0] <= threshold]
            
            # 4. Pick random position from RCL and insert
            chosen_mksp, chosen_pos = random.choice(rcl)
            current_seq.insert(chosen_pos, job)
            
        return current_seq

    def _local_search(self, sequence: List[str]) -> Tuple[List[str], int]:
        """
        First-Improvement Local Search using Insertion Neighborhood.
        """
        best_seq = list(sequence)
        best_mksp = self.instance.calculate_makespan(best_seq)
        num_jobs = len(best_seq)
        improved = True

        # Keep searching as long as we find improvements
        while improved:
            improved = False
            # Try moving random jobs to random positions
            # (Limiting iterations to prevent infinite loops in large instances)
            for _ in range(num_jobs * 2): 
                candidate = list(best_seq)
                idx_from = random.randrange(num_jobs)
                job = candidate.pop(idx_from)
                idx_to = random.randrange(num_jobs)
                candidate.insert(idx_to, job)

                mksp = self.instance.calculate_makespan(candidate)
                if mksp < best_mksp:
                    best_mksp = mksp
                    best_seq = candidate
                    improved = True
                    break # Restart loop on first improvement (First-Improvement Hill Climbing)
        
        return best_seq, best_mksp

    def solve(self, iterations: int = 50, seed: Optional[List[str]] = None) -> Tuple[List[str], int]:
        """
        Runs the GRASP metaheuristic.
        """
        # Initialize global best
        if seed:
            global_best_seq = list(seed)
            global_best_mksp = self.instance.calculate_makespan(seed)
        else:
            # Generate one greedy solution to start
            global_best_seq = self._randomized_construction()
            global_best_mksp = self.instance.calculate_makespan(global_best_seq)

        for i in range(iterations):
            # Phase 1: Construct a Randomized Greedy Solution
            candidate_seq = self._randomized_construction()
            
            # Phase 2: Apply Local Search
            candidate_seq, candidate_mksp = self._local_search(candidate_seq)

            # Update Global Best
            if candidate_mksp < global_best_mksp:
                global_best_mksp = candidate_mksp
                global_best_seq = list(candidate_seq)
                print(f"GRASP Iter {i}: New Best Makespan = {global_best_mksp}")
        
        return global_best_seq, global_best_mksp
    
    
class TabuSolver:
    def __init__(self, instance: 'FSSPInstance', tabu_tenure: int = 10, max_iter: int = 200, neighbor_sample_size: int = 50):
        """
        :param tabu_tenure: Number of iterations a move remains forbidden.
        :param max_iter: Total iterations to run.
        :param neighbor_sample_size: Number of neighbors to evaluate per iteration (to save time).
        """
        self.instance = instance
        self.tabu_tenure = tabu_tenure
        self.max_iter = max_iter
        self.neighbor_sample_size = neighbor_sample_size

    def solve(self, seed: Optional[List[str]] = None) -> Tuple[List[str], int]:
        """
        Executes the Tabu Search algorithm.
        """
        # 1. Initialization
        if seed:
            current_seq = list(seed)
        else:
            # Random initialization if no seed provided
            current_seq = list(self.instance.jobs.keys())
            random.shuffle(current_seq)

        current_mksp = self.instance.calculate_makespan(current_seq)
        
        # Track Global Best
        best_seq = list(current_seq)
        best_mksp = current_mksp

        # Tabu List: Stores { (job_a, job_b): expiry_iteration }
        # We store the pair of jobs swapped to prevent swapping them back immediately.
        tabu_list: Dict[Tuple[str, str], int] = {}

        num_jobs = len(current_seq)

        print(f"[Tabu] Starting: Init Makespan = {current_mksp}")

        for iter_num in range(self.max_iter):
            # 2. Generate Neighborhood (Swap Move)
            # We look for the best admissible neighbor in a random sample of moves.
            
            candidates = []
            
            # Generate random distinct pairs of indices to swap
            # Using a set to ensure unique pairs
            swap_pairs = set()
            while len(swap_pairs) < self.neighbor_sample_size:
                i, j = random.sample(range(num_jobs), 2)
                # Sort indices to handle pairs consistently
                if i > j: i, j = j, i
                swap_pairs.add((i, j))
            
            best_neighbor_seq = None
            best_neighbor_mksp = float('inf')
            best_move_pair = None # (job_a, job_b)

            # Evaluate candidates
            for i, j in swap_pairs:
                # Create neighbor
                neighbor = list(current_seq)
                neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
                
                # Identify the move by the jobs involved (sorted for consistency)
                job_a, job_b = sorted((neighbor[i], neighbor[j]))
                move_pair = (job_a, job_b)
                
                mksp = self.instance.calculate_makespan(neighbor)
                
                # 3. Tabu & Aspiration Check
                is_tabu = False
                if move_pair in tabu_list:
                    if tabu_list[move_pair] > iter_num:
                        is_tabu = True
                
                # Aspiration Criteria: Allow tabu move if it improves global best
                if is_tabu and mksp < best_mksp:
                    is_tabu = False
                
                # Store if it's the best admissible move found so far in this iteration
                if not is_tabu:
                    if mksp < best_neighbor_mksp:
                        best_neighbor_mksp = mksp
                        best_neighbor_seq = neighbor
                        best_move_pair = move_pair

            # 4. Update Current Solution
            # If we found a valid neighbor (we almost always will, unless all sampled are tabu and worse)
            if best_neighbor_seq is not None:
                current_seq = best_neighbor_seq
                current_mksp = best_neighbor_mksp
                
                # Update Tabu List
                # Record the move with expiry time
                tabu_list[best_move_pair] = iter_num + self.tabu_tenure
                
                # Update Global Best
                if current_mksp < best_mksp:
                    best_mksp = current_mksp
                    best_seq = list(current_seq)
                    print(f"Tabu Iter {iter_num}: New Best = {best_mksp}")
            
            # (Optional) Clean up expired tabu entries to save memory (rarely needed for small instances)
            # if iter_num % 100 == 0:
            #     tabu_list = {k: v for k, v in tabu_list.items() if v > iter_num}

        return best_seq, best_mksp