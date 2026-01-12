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
    Moved to Shared to prevent circular imports.
    """
    def __init__(self, active_cap=20, shadow_cap=200):
        self.active_layer: List[Individual] = []
        self.shadow_layer: List[Individual] = []
        self.active_cap = active_cap
        self.shadow_cap = shadow_cap

    def add(self, individual: Individual):
        self.merge([individual])

    def merge(self, incoming: List[Individual]):
        combined = self.active_layer + incoming
        combined.sort()

        new_active = []
        seen_seqs = set()

        for ind in combined:
            seq_tuple = tuple(ind.sequence)
            if seq_tuple not in seen_seqs:
                if len(new_active) < self.active_cap:
                    new_active.append(ind)
                    seen_seqs.add(seq_tuple)
                else:
                    self._add_to_shadow(ind)
            else:
                self._add_to_shadow(ind)

        self.active_layer = new_active

    def _add_to_shadow(self, ind: Individual):
        self.shadow_layer.append(ind)
        if len(self.shadow_layer) > self.shadow_cap:
            self.shadow_layer.pop(random.randint(0, len(self.shadow_layer)-1))

    def get_best(self) -> Optional[Individual]:
        return self.active_layer[0] if self.active_layer else None

    def get_diverse_sample(self, size=3) -> List[Individual]:
        if not self.shadow_layer: return []
        k = min(len(self.shadow_layer), size)
        return [copy.deepcopy(ind) for ind in random.sample(self.shadow_layer, k)]
