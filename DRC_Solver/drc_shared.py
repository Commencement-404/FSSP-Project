import numpy as np
import random
import copy
from typing import List, Dict, Optional

# --- PERFORMANCE MODULES ---
try:
    from numba import jit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

# ---------------------------------------------------------
# 1. SHARED DATA STRUCTURES
# ---------------------------------------------------------

class JSSPInstance:
    def __init__(self, jobs: Dict[str, List[int]], n_jobs: int, m_machines: int, target: int = 0):
        self.jobs = jobs
        self.num_jobs = n_jobs
        self.num_machines = m_machines
        self.target_makespan = target
        self.job_ids = list(self.jobs.keys())
        self.name_to_idx = {name: i for i, name in enumerate(self.job_ids)}

        raw_matrix = [self.jobs[name] for name in self.job_ids]
        if NUMBA_AVAILABLE:
            self.matrix = np.array(raw_matrix, dtype=np.int32)
        else:
            self.matrix = raw_matrix

    def calculate_makespan(self, sequence: List[str]) -> int:
        indices = [self.name_to_idx[jid] for jid in sequence]
        if NUMBA_AVAILABLE:
            indices_arr = np.array(indices, dtype=np.int32)
            return self._numba_makespan(indices_arr, self.matrix, self.num_machines)
        else:
            return self._python_makespan(indices, self.matrix, self.num_machines)

    @staticmethod
    def _python_makespan(job_indices, matrix, num_machines):
        m_times = [0] * num_machines
        for job_idx in job_indices:
            job_times = matrix[job_idx]
            m_times[0] += job_times[0]
            for k in range(1, num_machines):
                # Standard Python comparison for fall-back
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

    @classmethod
    def from_taillard_file(cls, file_path: str):
        with open(file_path, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        if not lines: raise ValueError("File is empty.")

        header = lines[0].split()
        n, m = int(header[0]), int(header[1])
        target = int(header[3]) if len(header) > 3 else 0

        jobs_dict = {f"J{i+1}": [] for i in range(n)}
        for m_idx in range(m):
            times = [int(x) for x in lines[m_idx + 1].split()]
            for j_idx, time_val in enumerate(times):
                jobs_dict[f"J{j_idx+1}"].append(time_val)
        return cls(jobs_dict, n, m, target)


class Individual:
    def __init__(self, sequence: List[str], fitness: int):
        self.sequence = list(sequence)
        self.fitness = fitness

    def __lt__(self, other):
        return self.fitness < other.fitness

    def __repr__(self):
        return f"Ind(Fit={self.fitness})"


class PopulationStack:
    """
    Manages the active and archive (shadow) populations.
    Implements 'Adaptive Bucket Uniqueness' to prevent clonal collapse.
    """
    def __init__(self, active_cap=20, shadow_cap=200):
        self.active_layer: List[Individual] = []
        self.shadow_layer: List[Individual] = []
        self.active_cap = active_cap
        self.shadow_cap = shadow_cap
        
        # Hash set still useful for exact duplicate detection in Shadow
        self.shadow_hashes = set()

    def get_diversity_score(self):
        """Returns the ratio of unique fitness values (phenotypes) in Active Layer."""
        if not self.active_layer: return 0.0
        unique_fits = set(ind.fitness for ind in self.active_layer)
        return len(unique_fits) / len(self.active_layer)

    def add(self, individual: Individual) -> bool:
        """
        Smart Add: Tries Active Layer first, spills to Shadow if full.
        [UPGRADE] Implements 'Adaptive Bucket Uniqueness' (25% of capacity).
        Returns TRUE if added to ACTIVE layer (triggering digestion timer).
        """
        # 1. Adaptive Bucket Uniqueness Check
        # Allows enough 'Genetic Cousins' for exploitation without allowing saturation.
        twins = sum(1 for ind in self.active_layer if ind.fitness == individual.fitness)
        bucket_limit = max(3, self.active_cap // 4)
        
        if twins >= bucket_limit:
            # Too many clones. Reject active entry and move to Archive.
            self._add_to_shadow(individual)
            return False

        # 2. Try Active Layer
        if len(self.active_layer) < self.active_cap:
            self.active_layer.append(individual)
            return True
        else:
            # Active is full. Compare with the worst current member.
            self.active_layer.sort(key=lambda x: x.fitness)
            worst_active = self.active_layer[-1]
            
            if individual.fitness < worst_active.fitness:
                # New guy is superior. Evict worst and swap him in.
                evicted = self.active_layer.pop()
                self.active_layer.append(individual)
                self._add_to_shadow(evicted) # Demote old guy to Shadow archive
                return True
            else:
                # New guy is weak. Archive directly.
                self._add_to_shadow(individual)
                return False

    def merge(self, incoming: List[Individual]):
        """Bulk merge."""
        for ind in incoming:
            self.add(ind)

    def _add_to_shadow(self, ind: Individual):
        """
        Only add to shadow if not an exact genetic clone (hash uniqueness).
        """
        seq_hash = tuple(ind.sequence)
        
        if seq_hash in self.shadow_hashes:
            return 

        self.shadow_layer.append(ind)
        self.shadow_hashes.add(seq_hash)
        
        # FIFO Cap Management
        if len(self.shadow_layer) > self.shadow_cap:
            removed = self.shadow_layer.pop(0)
            self.shadow_hashes.discard(tuple(removed.sequence))

    def get_best(self) -> Optional[Individual]:
        if not self.active_layer: return None
        return min(self.active_layer, key=lambda x: x.fitness)

    def get_diverse_sample(self, size=3) -> List[Individual]:
        """Retrieves 'Veterans' for Shadow Injection recall pulses."""
        if not self.shadow_layer: return []
        k = min(len(self.shadow_layer), size)
        return [copy.deepcopy(ind) for ind in random.sample(self.shadow_layer, k)]
    
    def clear_active(self):
        self.active_layer = []

    def clear_all(self):
        self.active_layer = []
        self.shadow_layer = []
        self.shadow_hashes = set()