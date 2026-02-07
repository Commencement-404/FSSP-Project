import random
import csv
import math
import time
import inspect
import copy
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

    def _scan_best_insertion(self, sequence: List[str], job: str) -> Tuple[List[str], int]:
        """THE GOLDEN SCAN: Tries inserting 'job' into every possible position."""
        best_seq = None
        best_mksp = float('inf')
        calc = self.instance.calculate_makespan

        for i in range(len(sequence) + 1):
            candidate = sequence[:i] + [job] + sequence[i:]
            mksp = calc(candidate)
            if mksp < best_mksp:
                best_mksp = mksp
                best_seq = candidate

        return best_seq, best_mksp

    def _systematic_local_search(self, sequence: List[str], current_mksp: int, intensity: int = 20) -> Tuple[List[str], int]:
        """Moves random jobs to their optimal positions (IG-style LS)."""
        best_s = list(sequence)
        best_m = current_mksp

        for _ in range(intensity):
            temp_s = list(best_s)
            victim_idx = random.randint(0, len(temp_s)-1)
            job = temp_s.pop(victim_idx)
            new_s, new_m = self._scan_best_insertion(temp_s, job)

            if new_m < best_m:
                best_s = new_s
                best_m = new_m

        return best_s, best_m

# ---------------------------------------------------------
# ALGORITHMS
# ---------------------------------------------------------

class NEHSolver(BaseSolver):
    def solve(self, seed=None, **kwargs) -> Tuple[List[str], int]:
        totals = {j: sum(t) for j, t in self.instance.jobs.items()}
        sorted_jobs = sorted(totals.keys(), key=lambda j: (-totals[j], j))
        sequence = []
        best_mksp = float('inf')
        for job in sorted_jobs:
            if not sequence:
                sequence = [job]
                best_mksp = self.instance.calculate_makespan(sequence)
            else:
                sequence, best_mksp = self._scan_best_insertion(sequence, job)
        return sequence, best_mksp


class PSOSolver(BaseSolver):
    """
    Hybrid PSO with Mutation.
    """
    def solve(self, seed=None, swarm_size=30, epochs=100, w=0.5, c1=2.0, c2=2.0, **kwargs) -> Tuple[List[str], int]:
        base_jobs = list(self.instance.jobs.keys())
        n = len(base_jobs)
        calc = self.instance.calculate_makespan

        def position_to_seq(pos_vector):
            indexed = sorted(enumerate(pos_vector), key=lambda x: x[1])
            return [base_jobs[idx] for idx, val in indexed]

        def seq_to_position(sequence):
            p = [0.0] * n
            for rank, job_name in enumerate(sequence):
                idx = self.instance.name_to_idx[job_name]
                p[idx] = (rank / n) + random.uniform(0, 0.0001)
            return p

        swarm_pos, swarm_vel, pbest_pos, pbest_val = [], [], [], []
        gbest_val = float('inf')
        gbest_pos, gbest_seq = None, []

        if seed:
            seed_pos = seq_to_position(seed)
            mksp = calc(seed)
            swarm_pos.append(list(seed_pos))
            swarm_vel.append([random.uniform(-0.05, 0.05) for _ in range(n)])
            pbest_pos.append(list(seed_pos))
            pbest_val.append(mksp)
            gbest_val, gbest_pos, gbest_seq = mksp, list(seed_pos), list(seed)

        start = 1 if seed else 0
        for _ in range(start, int(swarm_size)):
            p = [random.random() for _ in range(n)]
            v = [random.uniform(-0.1, 0.1) for _ in range(n)]
            swarm_pos.append(p)
            swarm_vel.append(v)
            pbest_pos.append(list(p))
            seq = position_to_seq(p)
            mksp = calc(seq)
            pbest_val.append(mksp)
            if mksp < gbest_val:
                gbest_val, gbest_pos, gbest_seq = mksp, list(p), seq

        w, c1, c2 = float(w), float(c1), float(c2)

        for epoch in range(int(epochs)):
            for i in range(len(swarm_pos)):
                for d in range(n):
                    r1, r2 = random.random(), random.random()
                    new_v = (w * swarm_vel[i][d]) + \
                            (c1 * r1 * (pbest_pos[i][d] - swarm_pos[i][d])) + \
                            (c2 * r2 * (gbest_pos[d] - swarm_pos[i][d]))
                    new_v = max(min(new_v, 0.5), -0.5)
                    swarm_vel[i][d] = new_v
                    swarm_pos[i][d] += new_v

                # Mutation: Randomly swap dimensions to maintain diversity
                if random.random() < 0.05:
                     idx_mut = random.randint(0, n-1)
                     swarm_pos[i][idx_mut] = random.random()

                seq = position_to_seq(swarm_pos[i])
                mksp = calc(seq)

                if mksp < pbest_val[i]:
                    pbest_val[i] = mksp
                    pbest_pos[i] = list(swarm_pos[i])
                    if mksp < gbest_val:
                        gbest_val, gbest_pos, gbest_seq = mksp, list(swarm_pos[i]), seq

            if epoch % 5 == 0:
                refined_seq, refined_mksp = self._systematic_local_search(gbest_seq, gbest_val, intensity=5)
                if refined_mksp < gbest_val:
                    gbest_val = refined_mksp
                    gbest_seq = refined_seq
                    gbest_pos = seq_to_position(refined_seq)

        return gbest_seq, gbest_val


class IteratedGreedySolver(BaseSolver):
    def solve(self, seed=None, temperature=0.5, destruction_size=4, iterations=200, **kwargs) -> Tuple[List[str], int]:
        current_seq = self._get_initial_sequence(seed)
        current_mksp = self.instance.calculate_makespan(current_seq)
        best_seq, best_mksp = list(current_seq), current_mksp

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
                candidate, new_mksp = self._scan_best_insertion(candidate, job)

            delta = new_mksp - current_mksp
            if delta <= 0 or (temp > 0 and random.random() < math.exp(-delta / (temp * 10))):
                current_seq = candidate
                current_mksp = new_mksp
                if current_mksp < best_mksp:
                    best_seq, best_mksp = list(current_seq), current_mksp

        return best_seq, best_mksp


class ILSSolver(BaseSolver):
    """
    Fixed ILS: Uses 'Block Shift' perturbation instead of swaps.
    This preserves sub-sequences, making it much more effective.
    """
    def solve(self, seed=None, iterations=100, perturbation_strength=3, **kwargs) -> Tuple[List[str], int]:
        current_seq = self._get_initial_sequence(seed)
        current_mksp = self.instance.calculate_makespan(current_seq)

        current_seq, current_mksp = self._systematic_local_search(current_seq, current_mksp, intensity=20)
        best_seq, best_mksp = list(current_seq), current_mksp

        for _ in range(int(iterations)):
            candidate = list(current_seq)

            # --- IMPROVED PERTURBATION: BLOCK SHIFT ---
            # Instead of swapping pairs, move a chunk of jobs.
            # This allows escaping basins without destroying structure.
            block_size = random.randint(2, max(2, int(perturbation_strength) + 1))
            if len(candidate) > block_size:
                start_idx = random.randint(0, len(candidate) - block_size)
                # Extract block
                block = candidate[start_idx : start_idx + block_size]
                del candidate[start_idx : start_idx + block_size]
                # Insert elsewhere
                insert_idx = random.randint(0, len(candidate))
                candidate[insert_idx:insert_idx] = block

            cand_mksp = self.instance.calculate_makespan(candidate)

            # Local Search
            candidate, cand_mksp = self._systematic_local_search(candidate, cand_mksp, intensity=10)

            if cand_mksp < current_mksp:
                current_seq = candidate
                current_mksp = cand_mksp
                if current_mksp < best_mksp:
                    best_seq, best_mksp = list(current_seq), current_mksp

        return best_seq, best_mksp


class SASolver(BaseSolver):
    """
    Fixed SA with Auto-Temperature & Tethering.
    - If initial_temp is -1 (default in GUI), it calculates a smart starting temp.
    - If the solver gets lost (random walk), it 'tethers' back to the best found solution.
    """
    def solve(self, seed=None,
              initial_temp=-1,  # Set this to -1 in GUI for Auto-Calc
              cooling_rate=0.95,
              max_outer=100,
              max_inner=100,
              **kwargs) -> Tuple[List[str], int]:

        current_seq = self._get_initial_sequence(seed)
        current_mksp = self.instance.calculate_makespan(current_seq)
        best_seq, best_mksp = list(current_seq), current_mksp
        calc = self.instance.calculate_makespan

        # --- 1. Auto-Temperature Logic ---
        # Handle string input from GUI
        try:
            temp = float(initial_temp)
        except:
            temp = -1.0

        # If user passed -1 (or 0), calculate ideal temp based on instance
        if temp <= 0:
            avg_delta = self._estimate_avg_delta(current_seq)
            # Target ~80% acceptance initially to allow climbing
            temp = avg_delta * 1.5
            # Safety floor for very small instances
            if temp < 10: temp = 100.0

        c_rate = float(cooling_rate)
        outer_loops = int(max_outer)
        inner_loops = int(max_inner)

        # Track when we last saw an improvement to detect "getting lost"
        iter_since_improvement = 0

        # --- 2. Main Loops ---
        for _ in range(outer_loops):
            for _ in range(inner_loops):

                # Perturbation: Shift (Insert)
                neighbor = list(current_seq)
                i = random.randint(0, len(neighbor)-1)
                job = neighbor.pop(i)
                j = random.randint(0, len(neighbor))
                neighbor.insert(j, job)

                n_mksp = calc(neighbor)
                delta = n_mksp - current_mksp

                # Metropolis Acceptance Criteria
                # Accept if better OR with probability e^(-delta/T)
                if delta < 0 or random.random() < math.exp(-delta / temp):
                    current_seq = neighbor
                    current_mksp = n_mksp
                    if current_mksp < best_mksp:
                        best_seq = list(current_seq)
                        best_mksp = current_mksp
                        iter_since_improvement = 0

            # Cool down
            temp *= c_rate
            iter_since_improvement += inner_loops

            # --- 3. Tethering (Anchor) Logic ---
            # If we haven't improved in 2000 iterations, we are likely wandering randomly.
            # Snap back to the best known solution to restart searching near the peak.
            if iter_since_improvement > 2000:
                current_seq = list(best_seq)
                current_mksp = best_mksp
                iter_since_improvement = 0

        return best_seq, best_mksp

    def _estimate_avg_delta(self, seq, samples=20):
        """Helper to estimate how much a random move typically hurts the score."""
        calc = self.instance.calculate_makespan
        base_m = calc(seq)
        deltas = []
        for _ in range(samples):
            s = list(seq)
            # Perform random insertion
            s.insert(random.randint(0, len(s)), s.pop(random.randint(0, len(s)-1)))
            m = calc(s)
            if m > base_m: deltas.append(m - base_m)

        # Return average delta, or default to 10.0 if no worse moves found
        return sum(deltas)/len(deltas) if deltas else 10.0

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
                parents = random.sample(pop_scored, min(len(pop_scored), 6))
                p1 = min(parents[:3], key=lambda x: x[1])[0]
                p2 = min(parents[3:], key=lambda x: x[1])[0]

                if random.random() < float(crossover_rate):
                    child = self._ox1_crossover(p1, p2)
                else:
                    child = list(p1)

                if random.random() < float(mutation_rate):
                    self._mutate(child)

                # Memetic: Local Search on best children
                if random.random() < 0.1:
                    child, _ = self._systematic_local_search(child, calc(child), intensity=5)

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
    def solve(self, seed=None, max_iter=200, tabu_tenure=10, **kwargs) -> Tuple[List[str], int]:
        current_seq = self._get_initial_sequence(seed)
        best_seq = list(current_seq)
        best_mksp = self.instance.calculate_makespan(best_seq)

        tabu_list = {}
        calc = self.instance.calculate_makespan
        sample_size = min(6, len(current_seq))

        for it in range(int(max_iter)):
            best_neighbor = None
            best_n_mksp = float('inf')
            move_signature = None

            candidates = random.sample(range(len(current_seq)), sample_size)

            for i in candidates:
                job = current_seq[i]
                temp_seq = list(current_seq)
                temp_seq.pop(i)

                for target_j in range(len(temp_seq) + 1):
                    if target_j == i: continue

                    neighbor = list(temp_seq)
                    neighbor.insert(target_j, job)
                    mksp = calc(neighbor)

                    is_tabu = (tabu_list.get((job, target_j), -1) > it)
                    if is_tabu and mksp < best_mksp: is_tabu = False

                    if not is_tabu and mksp < best_n_mksp:
                        best_n_mksp = mksp
                        best_neighbor = neighbor
                        move_signature = (job, i)

            if best_neighbor:
                current_seq = best_neighbor
                if best_n_mksp < best_mksp:
                    best_seq, best_mksp = list(current_seq), best_n_mksp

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
        registry[name] = {"class": cls, "active": False, "use_neh_seed": True, "init": init_params, "solve": solve_params}
    return registry
