import random
import csv
import math
import time
import inspect
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any

# --- PERFORMANCE CONFIGURATION ---
try:
    from numba import jit
    import numpy as np
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

# ---------------------------------------------------------
# CORE DATA STRUCTURE
# ---------------------------------------------------------

class FSSPInstance:
    def __init__(self, jobs: Optional[Dict[str, List[int]]] = None):
        self.jobs = jobs if jobs else {}
        self.num_jobs = len(self.jobs)
        self.job_names = list(self.jobs.keys())
        self.name_to_idx = {name: i for i, name in enumerate(self.job_names)}
        
        # Prepare the Processing Time Matrix
        if self.num_jobs > 0:
            raw_matrix = [self.jobs[name] for name in self.job_names]
            self.num_machines = len(raw_matrix[0])
            
            if NUMBA_AVAILABLE:
                self.matrix = np.array(raw_matrix, dtype=np.int32)
            else:
                self.matrix = raw_matrix
        else:
            self.matrix = [] if not NUMBA_AVAILABLE else np.empty((0,0), dtype=np.int32)
            self.num_machines = 0
        
        self.lower_bound: Optional[int] = None
        self.upper_bound: Optional[int] = None

    @classmethod
    def from_file(cls, file_path: str):
        ext = file_path.lower()
        if ext.endswith('.txt'): return cls._read_taillard_txt(file_path)
        elif ext.endswith('.csv'): return cls._read_standard_csv(file_path)
        else: raise ValueError(f"Unsupported format: {file_path}")

    @classmethod
    def _read_taillard_txt(cls, file_path: str):
        with open(file_path, 'r') as f: lines = f.readlines()
        header = [int(val) for val in lines[0].split() if val.isdigit()]
        n, m = header[0], header[1]
        machine_data = []
        for line in lines[1:]:
            row = [int(val) for val in line.split() if val.isdigit()]
            if row: machine_data.append(row)
        jobs = {f"J{j+1}": [machine_data[mi][j] for mi in range(m)] for j in range(n)}
        instance = cls(jobs)
        if len(header) > 3: instance.upper_bound = header[3]
        if len(header) > 4: instance.lower_bound = header[4]
        return instance

    @classmethod
    def _read_standard_csv(cls, file_path: str):
        jobs = {}
        with open(file_path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            m = len(header) - 1
            for row in reader:
                jobs[row[0]] = list(map(int, row[1:1+m]))
        return cls(jobs)

    def calculate_makespan(self, sequence: List[str]) -> int:
        indices = [self.name_to_idx[j] for j in sequence]
        if NUMBA_AVAILABLE:
            indices_arr = np.array(indices, dtype=np.int32)
            return self._fast_makespan_engine(indices_arr, self.matrix, self.num_machines)
        else:
            return self._fast_makespan_engine(indices, self.matrix, self.num_machines)

    # --- ENGINES ---
    @staticmethod
    def _python_makespan(job_indices, matrix, num_machines):
        m_times = [0] * num_machines
        for job_idx in job_indices:
            job_times = matrix[job_idx]
            m_times[0] += job_times[0]
            for k in range(1, num_machines):
                if m_times[k] < m_times[k-1]:
                    m_times[k] = m_times[k-1] + job_times[k]
                else:
                    m_times[k] += job_times[k]
        return m_times[-1]

    if NUMBA_AVAILABLE:
        @staticmethod
        @jit(nopython=True)
        def _numba_makespan(job_indices, matrix, num_machines):
            m_times = np.zeros(num_machines, dtype=np.int32)
            for i in range(len(job_indices)):
                job_idx = job_indices[i]
                job_times = matrix[job_idx]
                m_times[0] += job_times[0]
                for k in range(1, num_machines):
                    if m_times[k] < m_times[k-1]:
                        m_times[k] = m_times[k-1] + job_times[k]
                    else:
                        m_times[k] += job_times[k]
            return m_times[-1]
        _fast_makespan_engine = _numba_makespan
    else:
        _fast_makespan_engine = _python_makespan

# ---------------------------------------------------------
# SOLVER BASE CLASS
# ---------------------------------------------------------

class BaseSolver(ABC):
    def __init__(self, instance: FSSPInstance, **kwargs):
        self.instance = instance
        self.params = kwargs

    @abstractmethod
    def solve(self, seed: Optional[List[str]] = None, **kwargs) -> Tuple[List[str], int]:
        pass

    def _get_initial_sequence(self, seed: Optional[List[str]]) -> List[str]:
        if seed: return list(seed)
        seq = list(self.instance.jobs.keys())
        random.shuffle(seq)
        return seq

# ---------------------------------------------------------
# ALGORITHMS
# ---------------------------------------------------------

class NEHSolver(BaseSolver):
    def solve(self, seed=None, **kwargs) -> Tuple[List[str], int]:
        totals = {j: sum(t) for j, t in self.instance.jobs.items()}
        sorted_jobs = sorted(totals.keys(), key=lambda j: (-totals[j], j))

        sequence = []
        calc = self.instance.calculate_makespan

        for job in sorted_jobs:
            best_mksp = float('inf')
            best_pos = 0
            for pos in range(len(sequence) + 1):
                candidate = sequence[:pos] + [job] + sequence[pos:]
                mksp = calc(candidate)
                if mksp < best_mksp:
                    best_mksp = mksp
                    best_pos = pos
            sequence.insert(best_pos, job)
        return sequence, best_mksp


class PSOSolver(BaseSolver):
    """
    Hybrid Particle Swarm Optimization (HPSO).
    Fixed to correctly use seed injection and includes Local Search
    to refine results, drastically reducing the Gap %.
    """
    def solve(self, seed=None, swarm_size=30, epochs=100, w=0.5, c1=2.0, c2=2.0, **kwargs) -> Tuple[List[str], int]:
        
        base_jobs = list(self.instance.jobs.keys())
        n = len(base_jobs)
        calc = self.instance.calculate_makespan

        # --- Helper: Map Continuous Vector <-> Job Sequence ---
        def position_to_seq(pos_vector):
            # SPV Rule: Sort indices by position value
            indexed = sorted(enumerate(pos_vector), key=lambda x: x[1])
            return [base_jobs[idx] for idx, val in indexed]

        def seq_to_position(sequence):
            # Create a vector P such that sorting P returns 'sequence'
            # Logic: If job J is at rank k in sequence, P[J_idx] = k/n
            p = [0.0] * n
            for rank, job_name in enumerate(sequence):
                idx = self.instance.name_to_idx[job_name]
                # Add tiny noise to avoid exact float equality issues
                p[idx] = (rank / n) + random.uniform(0, 0.0001)
            return p

        # --- Initialization ---
        swarm_pos = []
        swarm_vel = []
        pbest_pos = []
        pbest_val = []
        
        # Initialize Global Best
        gbest_val = float('inf')
        gbest_pos = None
        gbest_seq = []

        # 1. Inject Seed (if available) as Particle 0
        if seed:
            seed_pos = seq_to_position(seed)
            seed_mksp = calc(seed)
            
            swarm_pos.append(list(seed_pos))
            swarm_vel.append([random.uniform(-0.05, 0.05) for _ in range(n)])
            pbest_pos.append(list(seed_pos))
            pbest_val.append(seed_mksp)
            
            if seed_mksp < gbest_val:
                gbest_val = seed_mksp
                gbest_pos = list(seed_pos)
                gbest_seq = list(seed)

        # 2. Fill rest of swarm randomly
        start_idx = 1 if seed else 0
        for _ in range(start_idx, int(swarm_size)):
            p = [random.random() for _ in range(n)]
            v = [random.uniform(-0.1, 0.1) for _ in range(n)]
            
            swarm_pos.append(p)
            swarm_vel.append(v)
            pbest_pos.append(list(p))
            
            seq = position_to_seq(p)
            mksp = calc(seq)
            pbest_val.append(mksp)

            if mksp < gbest_val:
                gbest_val = mksp
                gbest_pos = list(p)
                gbest_seq = seq

        # --- Main PSO Loop ---
        w, c1, c2 = float(w), float(c1), float(c2)
        
        for epoch in range(int(epochs)):
            for i in range(len(swarm_pos)):
                for d in range(n):
                    r1, r2 = random.random(), random.random()
                    
                    # Velocity Update (Inertia + Cognitive + Social)
                    # Clamped to avoid explosion
                    new_v = (w * swarm_vel[i][d]) + \
                            (c1 * r1 * (pbest_pos[i][d] - swarm_pos[i][d])) + \
                            (c2 * r2 * (gbest_pos[d] - swarm_pos[i][d]))
                    
                    # Clamp Velocity
                    new_v = max(min(new_v, 0.5), -0.5)
                    swarm_vel[i][d] = new_v
                    
                    # Position Update
                    swarm_pos[i][d] += new_v
                
                # Evaluate
                seq = position_to_seq(swarm_pos[i])
                mksp = calc(seq)
                
                # Update Personal Best
                if mksp < pbest_val[i]:
                    pbest_val[i] = mksp
                    pbest_pos[i] = list(swarm_pos[i])
                    
                    # Update Global Best
                    if mksp < gbest_val:
                        gbest_val = mksp
                        gbest_pos = list(swarm_pos[i])
                        gbest_seq = seq

            # --- HYBRIDIZATION: Local Search on Global Best ---
            # Every few epochs, refine the best found solution locally
            # This is critical for FSSP to drop below 5% Gap
            if epoch % 5 == 0:
                refined_seq, refined_mksp = self._local_search(gbest_seq, gbest_val)
                if refined_mksp < gbest_val:
                    gbest_val = refined_mksp
                    gbest_seq = refined_seq
                    # Back-propagate improvement to particle position (crucial!)
                    gbest_pos = seq_to_position(refined_seq)

        return gbest_seq, gbest_val

    def _local_search(self, seq, current_mksp):
        """Simple Insertion Local Search to refine PSO results."""
        best_s = list(seq)
        best_m = current_mksp
        
        # Try a few random insertions to see if we can improve
        # Increasing this range improves quality but slows down execution
        attempts = 20 
        for _ in range(attempts):
            cand = list(best_s)
            i = random.randint(0, len(cand)-1)
            job = cand.pop(i)
            j = random.randint(0, len(cand)) # Insert anywhere
            cand.insert(j, job)
            
            m = self.instance.calculate_makespan(cand)
            if m < best_m:
                best_m = m
                best_s = cand
        return best_s, best_m


class IteratedGreedySolver(BaseSolver):
    def solve(self, seed=None, temperature=0.5, destruction_size=4, iterations=200, **kwargs) -> Tuple[List[str], int]:
        current_seq = self._get_initial_sequence(seed)
        current_mksp = self.instance.calculate_makespan(current_seq)
        best_seq, best_mksp = list(current_seq), current_mksp
        
        calc = self.instance.calculate_makespan
        d = int(destruction_size)
        temp = float(temperature)

        for _ in range(int(iterations)):
            candidate = list(current_seq)
            removed_jobs = []
            for _ in range(d):
                if not candidate: break
                idx = random.randint(0, len(candidate)-1)
                removed_jobs.append(candidate.pop(idx))
            
            for job in removed_jobs:
                best_sub_mksp = float('inf')
                best_pos = 0
                for pos in range(len(candidate) + 1):
                    temp_seq = candidate[:pos] + [job] + candidate[pos:]
                    m = calc(temp_seq)
                    if m < best_sub_mksp:
                        best_sub_mksp = m
                        best_pos = pos
                candidate.insert(best_pos, job)
            
            new_mksp = best_sub_mksp
            
            delta = new_mksp - current_mksp
            if delta <= 0 or (temp > 0 and random.random() < math.exp(-delta / (temp * 10))):
                current_seq = candidate
                current_mksp = new_mksp
                if current_mksp < best_mksp:
                    best_seq, best_mksp = list(current_seq), current_mksp

        return best_seq, best_mksp


class ILSSolver(BaseSolver):
    def solve(self, seed=None, iterations=100, perturbation_strength=3, **kwargs) -> Tuple[List[str], int]:
        current_seq = self._get_initial_sequence(seed)
        current_mksp = self.instance.calculate_makespan(current_seq)
        
        current_seq, current_mksp = self._local_search(current_seq, current_mksp)
        best_seq, best_mksp = list(current_seq), current_mksp
        
        k = int(perturbation_strength)
        
        for _ in range(int(iterations)):
            candidate = list(current_seq)
            for _ in range(k):
                i, j = random.sample(range(len(candidate)), 2)
                candidate[i], candidate[j] = candidate[j], candidate[i]
            
            cand_mksp = self.instance.calculate_makespan(candidate)
            candidate, cand_mksp = self._local_search(candidate, cand_mksp)
            
            if cand_mksp < current_mksp:
                current_seq = candidate
                current_mksp = cand_mksp
                if current_mksp < best_mksp:
                    best_seq, best_mksp = list(current_seq), current_mksp
        
        return best_seq, best_mksp

    def _local_search(self, seq, current_mksp):
        best_s = list(seq)
        best_m = current_mksp
        improved = True
        max_steps = 50 
        steps = 0
        
        while improved and steps < max_steps:
            improved = False
            idx = random.randint(0, len(best_s)-1)
            job = best_s.pop(idx)
            
            targets = random.sample(range(len(best_s)+1), min(5, len(best_s)+1))
            local_best_pos = -1
            local_best_val = float('inf')
            
            for pos in targets:
                temp = best_s[:pos] + [job] + best_s[pos:]
                m = self.instance.calculate_makespan(temp)
                if m < local_best_val:
                    local_best_val = m
                    local_best_pos = pos
            
            if local_best_val < best_m:
                best_s.insert(local_best_pos, job)
                best_m = local_best_val
                improved = True
            else:
                best_s.insert(idx, job)
            
            steps += 1
        return best_s, best_m

class SASolver(BaseSolver):
    def solve(self, seed=None, 
              initial_temp=1000.0, 
              cooling_rate=0.95, 
              max_outer=100, 
              max_inner=100, 
              **kwargs) -> Tuple[List[str], int]:
        
        current_seq = self._get_initial_sequence(seed)
        current_mksp = self.instance.calculate_makespan(current_seq)
        best_seq, best_mksp = list(current_seq), current_mksp

        temp = float(initial_temp)
        calc = self.instance.calculate_makespan
        
        for _ in range(int(max_outer)):
            for _ in range(int(max_inner)):
                idx1, idx2 = random.sample(range(len(current_seq)), 2)
                
                neighbor = list(current_seq)
                neighbor[idx1], neighbor[idx2] = neighbor[idx2], neighbor[idx1]
                
                n_mksp = calc(neighbor)
                delta = n_mksp - current_mksp

                if delta <= 0 or (temp > 1e-5 and random.random() < math.exp(-delta / temp)):
                    current_seq, current_mksp = neighbor, n_mksp
                    if current_mksp < best_mksp:
                        best_seq, best_mksp = list(current_seq), current_mksp
            
            temp *= float(cooling_rate)
            if temp < 0.1: break
            
        return best_seq, best_mksp


class GASolver(BaseSolver):
    def solve(self, seed=None, 
              generations=100, 
              pop_size=50, 
              mutation_rate=0.2, 
              crossover_rate=0.9, 
              **kwargs) -> Tuple[List[str], int]:

        population = [self._get_initial_sequence(seed)]
        base_keys = list(self.instance.jobs.keys())
        
        while len(population) < int(pop_size):
            s = list(base_keys)
            random.shuffle(s)
            population.append(s)

        calc = self.instance.calculate_makespan
        
        pop_scored = [(ind, calc(ind)) for ind in population]
        pop_scored.sort(key=lambda x: x[1])
        best_seq, best_mksp = pop_scored[0]

        for _ in range(int(generations)):
            new_pop = [p[0] for p in pop_scored[:2]] # Elitism
            
            while len(new_pop) < int(pop_size):
                parent1 = min(random.sample(pop_scored, 3), key=lambda x: x[1])[0]
                parent2 = min(random.sample(pop_scored, 3), key=lambda x: x[1])[0]

                if random.random() < float(crossover_rate):
                    child = self._ox1_crossover(parent1, parent2)
                else:
                    child = list(parent1)

                if random.random() < float(mutation_rate):
                    self._mutate(child)
                
                new_pop.append(child)
            
            population = new_pop
            pop_scored = [(ind, calc(ind)) for ind in population]
            pop_scored.sort(key=lambda x: x[1])
            
            if pop_scored[0][1] < best_mksp:
                best_seq, best_mksp = pop_scored[0]

        return best_seq, best_mksp

    def _mutate(self, seq):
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


class TabuSolver(BaseSolver):
    def solve(self, seed=None, 
              max_iter=200, 
              tabu_tenure=10, 
              **kwargs) -> Tuple[List[str], int]:
        
        current_seq = self._get_initial_sequence(seed)
        best_seq = list(current_seq)
        best_mksp = self.instance.calculate_makespan(best_seq)
        current_mksp = best_mksp

        tabu_list = {}
        num_jobs = len(current_seq)
        calc = self.instance.calculate_makespan
        sample_size = min(20, num_jobs) 

        for it in range(int(max_iter)):
            best_neighbor = None
            best_n_mksp = float('inf')
            move_signature = None
            
            indices = random.sample(range(num_jobs), sample_size)
            
            for i in indices:
                job = current_seq[i]
                target_j = random.randint(0, num_jobs-1)
                if i == target_j: continue
                    
                neighbor = list(current_seq)
                neighbor.insert(target_j, neighbor.pop(i))
                
                mksp = calc(neighbor)
                
                is_tabu = (tabu_list.get((job, target_j), -1) > it)
                if is_tabu and mksp < best_mksp: is_tabu = False
                
                if not is_tabu and mksp < best_n_mksp:
                    best_n_mksp = mksp
                    best_neighbor = neighbor
                    move_signature = (job, i)

            if best_neighbor:
                current_seq = best_neighbor
                current_mksp = best_n_mksp
                if current_mksp < best_mksp:
                    best_seq, best_mksp = list(current_seq), current_mksp
                
                job, old_pos = move_signature
                tabu_list[(job, old_pos)] = it + int(tabu_tenure)

        return best_seq, best_mksp


class RandomSearchSolver(BaseSolver):
    def solve(self, seed=None, iterations=1000, **kwargs) -> Tuple[List[str], int]:
        best_seq = self._get_initial_sequence(seed)
        best_mksp = self.instance.calculate_makespan(best_seq)
        
        for _ in range(int(iterations)):
            cand = list(best_seq)
            random.shuffle(cand)
            m = self.instance.calculate_makespan(cand)
            if m < best_mksp:
                best_mksp = m
                best_seq = cand
        return best_seq, best_mksp

# ---------------------------------------------------------
# DYNAMIC METADATA EXTRACTOR
# ---------------------------------------------------------

def get_solver_metadata():
    registry = {}
    solvers = [cls for cls in BaseSolver.__subclasses__()]
    
    for cls in solvers:
        name = cls.__name__
        
        init_sig = inspect.signature(cls.__init__)
        init_params = {}
        for pname, param in init_sig.parameters.items():
            if pname in ['self', 'instance', 'kwargs', 'args']: continue
            default = param.default
            if default is inspect.Parameter.empty: default = "" 
            init_params[pname] = default

        solve_sig = inspect.signature(cls.solve)
        solve_params = {}
        for pname, param in solve_sig.parameters.items():
            if pname in ['self', 'seed', 'kwargs', 'args']: continue
            default = param.default
            if default is inspect.Parameter.empty: default = ""
            solve_params[pname] = default

        registry[name] = {
            "class": cls,
            "active": False,
            "use_neh_seed": True,
            "init": init_params,
            "solve": solve_params
        }
    return registry