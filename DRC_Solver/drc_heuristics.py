import random
import math
import inspect
import copy
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Any

from drc_shared import Individual, JSSPInstance

# Check for Numba availability from shared
try:
    from drc_shared import _numba_local_search, _numba_insert_scan, NUMBA_AVAILABLE
except ImportError:
    NUMBA_AVAILABLE = False

# --- DEBUG TOGGLE ---
# Set this to False to silence the detailed algorithmic logs
DEBUG_MODE = False 

def dprint(msg):
    if DEBUG_MODE:
        print(f"[ALGO-DEBUG] {msg}")

# ---------------------------------------------------------
# BASE HEURISTIC (SHARED ENGINES)
# ---------------------------------------------------------

class BaseHeuristic(ABC):
    def __init__(self, **kwargs):
        self.params = kwargs

    def _scan_best_insertion(self, sequence: List[str], job: str, instance: JSSPInstance) -> Tuple[List[str], int]:
        """
        THE GOLDEN SCAN: Tries inserting 'job' into every possible position.
        Optimized to use Numba if available.
        """
        if NUMBA_AVAILABLE:
            seq_ints = instance.to_ints(sequence)
            job_int = instance.name_to_idx[job]
            
            best_pos, best_mksp = _numba_insert_scan(
                seq_ints, job_int, instance.matrix, instance.num_machines
            )
            
            new_seq = sequence[:best_pos] + [job] + sequence[best_pos:]
            return new_seq, best_mksp
        else:
            best_seq = None
            best_mksp = float('inf')
            for i in range(len(sequence) + 1):
                candidate = sequence[:i] + [job] + sequence[i:]
                mksp = instance.calculate_makespan(candidate)
                if mksp < best_mksp:
                    best_mksp = mksp
                    best_seq = candidate
            return best_seq, best_mksp

    def _systematic_local_search(self, sequence: List[str], current_mksp: int, instance: JSSPInstance, intensity: int = 20) -> Tuple[List[str], int]:
        """
        Polishes a solution using 'pluck and re-insert'. 
        """
        intensity = max(1, min(intensity, 100)) 

        if NUMBA_AVAILABLE:
            seq_ints = instance.to_ints(sequence)
            best_seq_ints, best_mksp = _numba_local_search(
                seq_ints, current_mksp, instance.matrix, instance.num_machines, intensity
            )
            if best_mksp < current_mksp:
                # dprint(f"Numba LS Improved: {current_mksp} -> {best_mksp}")
                return instance.from_ints(best_seq_ints), best_mksp
            else:
                return sequence, current_mksp
        else:
            best_s = list(sequence)
            best_m = current_mksp
            for i in range(intensity):
                temp_s = list(best_s)
                victim_idx = random.randint(0, len(temp_s)-1)
                job = temp_s.pop(victim_idx)
                new_s, new_m = self._scan_best_insertion(temp_s, job, instance)
                if new_m < best_m:
                    # dprint(f"Python LS Improved step {i}: {best_m} -> {new_m}")
                    best_s = new_s
                    best_m = new_m
            return best_s, best_m

# ---------------------------------------------------------
# GROUP 1: POPULATION SOLVERS
# ---------------------------------------------------------

class NEHSolver(BaseHeuristic):
    solver_type = "population"
    
    def evolve(self, population: List[Individual], instance: JSSPInstance, budget: int) -> List[Individual]:
        if population: return population 
        
        dprint("NEH: Starting construction...")
        sums = []
        for jid, times in instance.jobs.items():
            sums.append((jid, sum(times)))
        
        sums.sort(key=lambda x: x[1], reverse=True)
        sorted_jobs = [x[0] for x in sums]
        
        current_seq = [sorted_jobs[0]]
        for i in range(1, len(sorted_jobs)):
            job = sorted_jobs[i]
            current_seq, _ = self._scan_best_insertion(current_seq, job, instance)
            
        mksp = instance.calculate_makespan(current_seq)
        dprint(f"NEH: Finished. Seed Makespan: {mksp}")
        return [Individual(current_seq, mksp)]

class GASolver(BaseHeuristic):
    solver_type = "population"
    
    def __init__(self, mutation_rate=0.2, crossover_rate=0.9, pop_size=50):
        self.mut_rate = float(mutation_rate)
        self.cx_rate = float(crossover_rate)

    def evolve(self, population: List[Individual], instance: JSSPInstance, budget: int) -> List[Individual]:
        if not population: return []
        
        # Sort current population
        pop_scored = [(ind.sequence, ind.fitness) for ind in population]
        pop_scored.sort(key=lambda x: x[1])
        best_parent_fit = pop_scored[0][1]
        
        new_pop_seqs = [p[0] for p in pop_scored]
        max_children = max(2, budget) 
        
        improved_children = 0
        
        for _ in range(max_children):
            # Tournament
            parents = random.sample(pop_scored, min(len(pop_scored), 6))
            p1 = min(parents[:3], key=lambda x: x[1])[0]
            p2 = min(parents[3:], key=lambda x: x[1])[0]

            # Crossover
            if random.random() < self.cx_rate:
                child = self._ox1_crossover(p1, p2)
            else:
                child = list(p1)

            # Mutation
            if random.random() < self.mut_rate:
                self._mutate(child)

            # Memetic Step
            if random.random() < 0.1:
                child_fit = instance.calculate_makespan(child)
                child, _ = self._systematic_local_search(child, child_fit, instance, intensity=5)

            # Check if this child is a prodigy
            final_fit = instance.calculate_makespan(child)
            if final_fit < best_parent_fit:
                improved_children += 1
                
            new_pop_seqs.append(child)
        
        if improved_children > 0:
            dprint(f"GA: Evolution produced {improved_children} children better than parent ({best_parent_fit})")
        
        current_best = min(instance.calculate_makespan(s) for s in new_pop_seqs)
        dprint(f"GA: Generation Complete. Best Fitness: {current_best}")
        
        return [Individual(s, instance.calculate_makespan(s)) for s in new_pop_seqs]

    def _mutate(self, seq):
        if len(seq) < 2: return
        i, j = random.sample(range(len(seq)), 2)
        seq.insert(j, seq.pop(i))

    def _ox1_crossover(self, p1, p2):
        size = len(p1)
        start, end = sorted(random.sample(range(size), 2))
        child = [None] * size
        child[start:end] = p1[start:end]
        ptr = 0
        for i in range(size):
            if child[i] is None:
                while p2[ptr] in child[start:end]: ptr += 1
                child[i] = p2[ptr]
                ptr += 1
        return child

class PSOSolver(BaseHeuristic):
    """
    Continuous Space PSO with Random Keys.
    Now optimized to run multiple epochs per cycle based on budget.
    """
    solver_type = "population"
    def __init__(self, pop_size=30, w=0.5, c1=2.0, c2=2.0):
        self.swarm_size = int(pop_size)
        self.w = float(w)
        self.c1 = float(c1)
        self.c2 = float(c2)
        # Initialize as empty arrays
        self.swarm_pos = np.empty((0, 0))
        self.swarm_vel = np.empty((0, 0))
        self.pbest_pos = np.empty((0, 0))
        self.pbest_val = np.array([])
        self.gbest_pos = None
        self.gbest_val = float('inf')

    def _seq_to_pos(self, seq, instance):
        n = len(seq)
        p = np.zeros(n)
        for rank, job in enumerate(seq):
            idx = instance.name_to_idx[job]
            p[idx] = (rank / n) + random.uniform(0, 0.0001)
        return p

    def _pos_to_seq(self, pos, instance):
        sorted_indices = np.argsort(pos)
        return [instance.idx_to_name[i] for i in sorted_indices]

    def evolve(self, population: List[Individual], instance: JSSPInstance, budget: int) -> List[Individual]:
        if not population: return []
        
        n_jobs = instance.num_jobs
        current_pop_size = len(population)
        stored_size = self.swarm_pos.shape[0]

        # --- 1. DYNAMIC RESIZING / INITIALIZATION ---
        if current_pop_size != stored_size:
            if stored_size == 0:
                # dprint(f"PSO: Cold Start ({current_pop_size} particles)")
                self.swarm_pos = np.zeros((current_pop_size, n_jobs))
                self.swarm_vel = np.random.uniform(-0.1, 0.1, (current_pop_size, n_jobs))
                self.pbest_pos = np.zeros((current_pop_size, n_jobs))
                self.pbest_val = np.full(current_pop_size, float('inf'))
                
                # Bootstrap
                for i, ind in enumerate(population):
                    self.swarm_pos[i] = self._seq_to_pos(ind.sequence, instance)
                    self.pbest_pos[i] = self.swarm_pos[i].copy()
                    self.pbest_val[i] = ind.fitness
                    if ind.fitness < self.gbest_val:
                        self.gbest_val = ind.fitness
                        self.gbest_pos = self.swarm_pos[i].copy()
            
            elif current_pop_size > stored_size:
                diff = current_pop_size - stored_size
                new_pos = np.zeros((diff, n_jobs))
                new_vel = np.random.uniform(-0.1, 0.1, (diff, n_jobs))
                new_pbest = np.zeros((diff, n_jobs))
                new_pval = np.full(diff, float('inf'))
                
                # Try to fill new slots with new individuals data
                for i in range(diff):
                    ind_idx = stored_size + i
                    if ind_idx < len(population):
                         new_pos[i] = self._seq_to_pos(population[ind_idx].sequence, instance)
                         new_pbest[i] = new_pos[i].copy()
                         new_pval[i] = population[ind_idx].fitness

                self.swarm_pos = np.vstack([self.swarm_pos, new_pos])
                self.swarm_vel = np.vstack([self.swarm_vel, new_vel])
                self.pbest_pos = np.vstack([self.pbest_pos, new_pbest])
                self.pbest_val = np.concatenate([self.pbest_val, new_pval])
                
            elif current_pop_size < stored_size:
                self.swarm_pos = self.swarm_pos[:current_pop_size]
                self.swarm_vel = self.swarm_vel[:current_pop_size]
                self.pbest_pos = self.pbest_pos[:current_pop_size]
                self.pbest_val = self.pbest_val[:current_pop_size]

        # Safety check for gbest
        if self.gbest_pos is None:
             self.gbest_pos = self.swarm_pos[0].copy()

        # --- 2. MULTI-EPOCH EVOLUTION LOOP ---
        # Calculate how many generations we can afford
        # e.g. Budget 2000 / 50 particles = 40 generations
        epochs = max(1, budget // current_pop_size)
        
        # dprint(f"PSO: Running {epochs} epochs...")

        for _ in range(epochs):
            r1 = np.random.rand(current_pop_size, n_jobs)
            r2 = np.random.rand(current_pop_size, n_jobs)
            
            # Velocity Update
            self.swarm_vel = (self.w * self.swarm_vel) + \
                             (self.c1 * r1 * (self.pbest_pos - self.swarm_pos)) + \
                             (self.c2 * r2 * (self.gbest_pos - self.swarm_pos))
                             
            np.clip(self.swarm_vel, -0.5, 0.5, out=self.swarm_vel)
            self.swarm_pos += self.swarm_vel
            
            # Mutation (Diversity)
            mask = np.random.rand(current_pop_size, n_jobs) < 0.05
            self.swarm_pos[mask] = np.random.rand(np.sum(mask))

            # Evaluation Loop
            for i in range(current_pop_size):
                # Convert back to sequence for evaluation
                seq = self._pos_to_seq(self.swarm_pos[i], instance)
                mksp = instance.calculate_makespan(seq)
                
                # Update PBest
                if mksp < self.pbest_val[i]:
                    self.pbest_val[i] = mksp
                    self.pbest_pos[i] = self.swarm_pos[i].copy()
                    
                    # Update GBest
                    if mksp < self.gbest_val:
                        # dprint(f"PSO: New Global Best: {mksp}")
                        self.gbest_val = mksp
                        self.gbest_pos = self.swarm_pos[i].copy()

        # --- 3. RECONSTRUCT POPULATION ---
        # Convert final positions back to Individuals to return to the Cubie
        new_population = []
        for i in range(current_pop_size):
            seq = self._pos_to_seq(self.swarm_pos[i], instance)
            # We already calculated mksp effectively, but clean recalc is cheap for Numba
            mksp = instance.calculate_makespan(seq)
            new_population.append(Individual(seq, mksp))
            
        dprint(f"PSO: Finished {epochs} epochs. Swarm Best: {int(self.gbest_val)}")
            
        return new_population
        
# ---------------------------------------------------------
# GROUP 2: TRAJECTORY SOLVERS
# ---------------------------------------------------------

class TabuSolver(BaseHeuristic):
    solver_type = "trajectory"
    def __init__(self, tabu_tenure=10, neighbors=6):
        self.tabu_tenure = int(tabu_tenure)
        self.sample_size = int(neighbors)
        self.tabu_list = {} 
        self.iter = 0

    def optimize(self, sequence: List[str], instance: JSSPInstance, budget: int) -> Tuple[List[str], int]:
        current_seq = list(sequence)
        current_fit = instance.calculate_makespan(current_seq)
        
        best_seq = list(current_seq)
        best_fit = current_fit
        
        steps = max(20, budget // 4) 
        
        for _ in range(steps):
            self.iter += 1
            candidates = random.sample(range(len(current_seq)), min(self.sample_size, len(current_seq)))
            
            best_neighbor = None
            best_n_fit = float('inf')
            move_signature = None
            
            for idx in candidates:
                job = current_seq[idx]
                temp_seq = list(current_seq)
                temp_seq.pop(idx)
                
                inserted_seq, inserted_fit = self._scan_best_insertion(temp_seq, job, instance)
                
                new_pos = inserted_seq.index(job)
                is_tabu = False
                if (job, new_pos) in self.tabu_list:
                    if self.tabu_list[(job, new_pos)] > self.iter:
                        is_tabu = True
                
                if is_tabu and inserted_fit < best_fit:
                    dprint(f"Tabu: Aspiration triggered! {inserted_fit} < {best_fit}")
                    is_tabu = False
                
                if not is_tabu and inserted_fit < best_n_fit:
                    best_n_fit = inserted_fit
                    best_neighbor = inserted_seq
                    move_signature = (job, idx)

            if best_neighbor:
                current_seq = best_neighbor
                current_fit = best_n_fit
                
                if current_fit < best_fit:
                    dprint(f"Tabu: Improved Global {best_fit} -> {current_fit}")
                    best_fit = current_fit
                    best_seq = list(current_seq)
                
                job, old_pos = move_signature
                self.tabu_list[(job, old_pos)] = self.iter + self.tabu_tenure
                
        return best_seq, best_fit

class SASolver(BaseHeuristic):
    solver_type = "trajectory"
    def __init__(self, start_temp=-1.0, cooling_rate=0.95):
        self.initial_temp_param = float(start_temp)
        self.alpha = float(cooling_rate)
        self.current_temp = None
        self.iter_since_improvement = 0

    def optimize(self, sequence: List[str], instance: JSSPInstance, budget: int) -> Tuple[List[str], int]:
        curr_s = list(sequence)
        curr_f = instance.calculate_makespan(curr_s)
        best_s, best_f = list(curr_s), curr_f
        
        if self.current_temp is None:
            if self.initial_temp_param > 0:
                self.current_temp = self.initial_temp_param
            else:
                dprint("SA: Auto-Calculating Temperature...")
                deltas = []
                for _ in range(20):
                    s = list(curr_s)
                    job = s.pop(random.randint(0, len(s)-1))
                    s.insert(random.randint(0, len(s)), job)
                    m = instance.calculate_makespan(s)
                    if m > curr_f: deltas.append(m - curr_f)
                
                avg_delta = sum(deltas)/len(deltas) if deltas else 10.0
                self.current_temp = max(10.0, avg_delta * 1.5)
                dprint(f"SA: Init Temp set to {self.current_temp:.2f}")

        steps = max(10, budget)
        
        for _ in range(steps):
            cand_s = list(curr_s)
            idx = random.randint(0, len(cand_s)-1)
            job = cand_s.pop(idx)
            cand_s.insert(random.randint(0, len(cand_s)), job)
            cand_f = instance.calculate_makespan(cand_s)
            
            delta = cand_f - curr_f
            
            if delta < 0 or random.random() < math.exp(-delta / max(1e-5, self.current_temp)):
                if delta > 0:
                     pass # dprint(f"SA: Metropolis Accept (Delta {delta}, T {self.current_temp:.1f})")
                curr_s = cand_s
                curr_f = cand_f
                
                if curr_f < best_f:
                    dprint(f"SA: New Best Found {curr_f}")
                    best_s = list(curr_s)
                    best_f = curr_f
                    self.iter_since_improvement = 0
            
            self.iter_since_improvement += 1
            self.current_temp *= self.alpha
            
            if self.iter_since_improvement > 2000:
                dprint("SA: TETHERED! Snapping back to best known.")
                curr_s = list(best_s)
                curr_f = best_f
                self.iter_since_improvement = 0
                self.current_temp *= 1.5 
                
        return best_s, best_f

class IGSolver(BaseHeuristic):
    solver_type = "trajectory"
    def __init__(self, destruction_size=4, temperature=0.5):
        self.d_size = int(destruction_size)
        self.T = float(temperature) # Temperature for Metropolis acceptance

    def optimize(self, sequence: List[str], instance: JSSPInstance, budget: int) -> Tuple[List[str], int]:
        current_seq = list(sequence)
        current_fit = instance.calculate_makespan(current_seq)
        
        best_seq = list(current_seq)
        best_fit = current_fit
        
        # 1. Estimate Temperature if not set (Auto-calibration similar to SA)
        # Standard IG formula: T = (Sum of processing times / (n*m)) * parameter
        if self.T <= 0:
             # Quick approximation of instance scale
             self.T = (current_fit / instance.num_jobs) * 0.2

        # 2. RUN THE LOOP (The fix!)
        # We use the budget as the number of IG iterations
        iterations = max(10, budget) 

        for i in range(iterations):
            # --- Destruction ---
            temp_seq = list(current_seq)
            removed = []
            
            # Dynamic destruction size: occasionally destroy more to escape deep ruts
            d_count = self.d_size if i % 10 != 0 else self.d_size + 2
            d_count = min(len(temp_seq)-1, d_count)
            
            for _ in range(d_count):
                idx = random.randint(0, len(temp_seq)-1)
                removed.append(temp_seq.pop(idx))
            
            # --- Reconstruction (Numba Scan) ---
            for job in removed:
                temp_seq, _ = self._scan_best_insertion(temp_seq, job, instance)
            
            new_fit = instance.calculate_makespan(temp_seq)
            
            # --- Acceptance Criteria (Metropolis) ---
            delta = new_fit - current_fit
            
            # Accept if better OR probabilistic acceptance for worse solutions
            # This allows it to climb out of local optima
            if delta < 0 or random.random() < math.exp(-delta / self.T):
                current_seq = temp_seq
                current_fit = new_fit
                
                # Update Global Best found in this run
                if current_fit < best_fit:
                    best_fit = current_fit
                    best_seq = list(current_seq)
                    dprint(f"IG: New Best {best_fit} (Iter {i}/{iterations})")

        return best_seq, best_fit

class ILSSolver(BaseHeuristic):
    solver_type = "trajectory"
    def __init__(self, perturbation_strength=3):
        self.p_strength = int(perturbation_strength) 

    def optimize(self, sequence: List[str], instance: JSSPInstance, budget: int) -> Tuple[List[str], int]:
        current_seq = list(sequence)
        current_fit = instance.calculate_makespan(current_seq)
        
        current_seq, current_fit = self._systematic_local_search(current_seq, current_fit, instance, intensity=10)
        best_seq, best_fit = list(current_seq), current_fit
        
        steps = max(10, budget // 5)
        
        for _ in range(steps):
            candidate = list(current_seq)
            
            # --- BLOCK SHIFT PERTURBATION ---
            block_size = random.randint(2, max(2, self.p_strength + 1))
            if len(candidate) > block_size:
                start_idx = random.randint(0, len(candidate) - block_size)
                block = candidate[start_idx : start_idx + block_size]
                del candidate[start_idx : start_idx + block_size]
                insert_idx = random.randint(0, len(candidate))
                candidate[insert_idx:insert_idx] = block
            
            cand_fit = instance.calculate_makespan(candidate)
            candidate, cand_fit = self._systematic_local_search(candidate, cand_fit, instance, intensity=10)
            
            if cand_fit < current_fit:
                dprint(f"ILS: Block Shift (Size {block_size}) Success: {current_fit} -> {cand_fit}")
                current_seq = candidate
                current_fit = cand_fit
                if current_fit < best_fit:
                    best_seq = list(current_seq)
                    best_fit = current_fit
                    
        return best_seq, best_fit

def get_heuristic_metadata():
    registry = {}
    solvers = [GASolver, TabuSolver, SASolver, IGSolver, ILSSolver, NEHSolver, PSOSolver]
    for cls in solvers:
        name = cls.__name__
        params = {}
        for pname, param in inspect.signature(cls.__init__).parameters.items():
            if pname != 'self': 
                params[pname] = param.default if param.default is not inspect.Parameter.empty else ""
        registry[name] = {"class": cls, "params": params}
    return registry