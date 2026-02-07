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
    print("Warning: Numba not found. Running in slow mode.")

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
        self.idx_to_name = {i: name for name, i in self.name_to_idx.items()}

        raw_matrix = [self.jobs[name] for name in self.job_ids]
        if NUMBA_AVAILABLE:
            self.matrix = np.array(raw_matrix, dtype=np.int32)
        else:
            self.matrix = raw_matrix

    def calculate_makespan(self, sequence: List[str]) -> int:
        # Optimizing the conversion step
        if NUMBA_AVAILABLE:
            indices = np.empty(len(sequence), dtype=np.int32)
            for i, jid in enumerate(sequence):
                indices[i] = self.name_to_idx[jid]
            return _numba_makespan(indices, self.matrix, self.num_machines)
        else:
            indices = [self.name_to_idx[jid] for jid in sequence]
            return _python_makespan(indices, self.matrix, self.num_machines)

    def to_ints(self, sequence: List[str]) -> np.ndarray:
        """Helper to convert string seq to int array efficiently."""
        arr = np.empty(len(sequence), dtype=np.int32)
        for i, item in enumerate(sequence):
            arr[i] = self.name_to_idx[item]
        return arr

    def from_ints(self, arr: np.ndarray) -> List[str]:
        """Helper to convert int array back to string seq."""
        return [self.idx_to_name[idx] for idx in arr]

    @classmethod
    def from_taillard_file(cls, file_path: str):
        """ Parses standard Taillard benchmark format """
        with open(file_path, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        if not lines: raise ValueError("File is empty.")

        header = lines[0].split()
        n, m = int(header[0]), int(header[1])
        # Try to parse target (Best Known Upper Bound) if available in header
        target = int(header[3]) if len(header) > 3 else 0

        jobs_dict = {f"J{i+1}": [] for i in range(n)}
        
        # Taillard format: rows are machines, cols are jobs
        # We need to transpose this to get Job -> [M1_time, M2_time...]
        
        temp_matrix = []
        # Usually lines 1 to M are the times
        for m_idx in range(m):
            row_data = []
            current_line_idx = 1 + m_idx
            if current_line_idx < len(lines):
                row_data = [int(x) for x in lines[current_line_idx].split()]
                temp_matrix.append(row_data)
        
        # Transpose
        for j_idx in range(n):
            job_times = []
            for m_idx in range(m):
                if j_idx < len(temp_matrix[m_idx]):
                    job_times.append(temp_matrix[m_idx][j_idx])
                else:
                    job_times.append(0) 
            jobs_dict[f"J{j_idx+1}"] = job_times
            
        return cls(jobs_dict, n, m, target)


# ---------------------------------------------------------
# 2. NUMBA KERNELS (THE SPEED ENGINE)
# ---------------------------------------------------------

def _python_makespan(job_indices, matrix, num_machines):
    """ Fallback pure Python implementation """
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
    @jit(nopython=True, fastmath=True, cache=True, nogil=True)
    def _numba_makespan(job_indices, matrix, num_machines):
        """ 
        High-Performance JIT compiled makespan calculator.
        """
        m_times = np.zeros(num_machines, dtype=np.int32)
        
        for i in range(len(job_indices)):
            job_idx = job_indices[i]
            
            # Machine 0
            m_times[0] += matrix[job_idx, 0]
            
            # Subsequent machines
            for k in range(1, num_machines):
                t_job = matrix[job_idx, k]
                if m_times[k] < m_times[k-1]:
                    m_times[k] = m_times[k-1] + t_job
                else:
                    m_times[k] += t_job
        return m_times[-1]

    @jit(nopython=True, fastmath=True, cache=True, nogil=True)
    def _numba_insert_scan(current_seq, job_to_insert, matrix, num_machines):
        """
        Scans ALL insertion positions for 'job_to_insert' into 'current_seq'.
        Returns (best_pos, best_makespan).
        """
        n = len(current_seq)
        best_mksp = 2147483647 # Max int32
        best_pos = 0
        
        candidate = np.empty(n + 1, dtype=np.int32)
        
        # Initial State: Insert at 0
        candidate[0] = job_to_insert
        candidate[1:] = current_seq[:]
        
        mksp = _numba_makespan(candidate, matrix, num_machines)
        if mksp < best_mksp:
            best_mksp = mksp
            best_pos = 0
            
        # Shift loop: Move job_to_insert one step right
        for i in range(n):
            # Swap candidate[i] and candidate[i+1]
            temp = candidate[i+1]
            candidate[i+1] = candidate[i]
            candidate[i] = temp
            
            mksp = _numba_makespan(candidate, matrix, num_machines)
            if mksp < best_mksp:
                best_mksp = mksp
                best_pos = i + 1
                
        return best_pos, best_mksp

    @jit(nopython=True, fastmath=True, cache=True, nogil=True)
    def _numba_local_search(sequence, current_mksp, matrix, num_machines, intensity):
        """
        Performs the 'Pluck and Re-insert' local search entirely in C-speed.
        """
        best_seq = sequence.copy()
        best_mksp = current_mksp
        n = len(sequence)
        
        # Buffer for the sequence minus one element
        temp_seq = np.empty(n - 1, dtype=np.int32)
        
        for _ in range(intensity):
            victim_idx = np.random.randint(0, n)
            victim_job = best_seq[victim_idx]
            
            # Construct temp_seq (best_seq without victim)
            k = 0
            for i in range(n):
                if i != victim_idx:
                    temp_seq[k] = best_seq[i]
                    k += 1
            
            best_pos, new_mksp = _numba_insert_scan(temp_seq, victim_job, matrix, num_machines)
            
            if new_mksp < best_mksp:
                best_mksp = new_mksp
                
                # Reconstruct best_seq
                for i in range(best_pos):
                    best_seq[i] = temp_seq[i]
                best_seq[best_pos] = victim_job
                for i in range(best_pos, n - 1):
                    best_seq[i+1] = temp_seq[i]
                    
        return best_seq, best_mksp

class Individual:
    """ Lightweight wrapper for a sequence and its fitness """
    __slots__ = ['sequence', 'fitness']
    
    def __init__(self, sequence: List[str], fitness: int):
        self.sequence = list(sequence)
        self.fitness = fitness

    def __lt__(self, other):
        return self.fitness < other.fitness

    def __repr__(self):
        return f"Ind({self.fitness})"