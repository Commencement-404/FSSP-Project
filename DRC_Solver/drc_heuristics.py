import random
import math
import inspect
import copy
from abc import ABC, abstractmethod
from typing import List, Tuple, Dict

# Import Data Structures
from drc_shared import Individual, JSSPInstance

class BaseHeuristic(ABC):
    def __init__(self, **kwargs):
        self.params = kwargs

    @abstractmethod
    def evolve(self, population: List[Individual], instance: JSSPInstance, budget: int) -> List[Individual]:
        pass

    def _fast_local_search(self, sequence: List[str], instance: JSSPInstance) -> Tuple[List[str], int]:
        best_seq = list(sequence)
        best_fit = instance.calculate_makespan(best_seq)

        indices = list(range(len(sequence)))
        random.shuffle(indices)

        for idx_from in indices:
            job = best_seq[idx_from]
            temp_base = best_seq[:idx_from] + best_seq[idx_from+1:]

            for idx_to in range(len(temp_base) + 1):
                if idx_to == idx_from: continue
                cand = temp_base[:idx_to] + [job] + temp_base[idx_to:]
                fit = instance.calculate_makespan(cand)
                if fit < best_fit:
                    return cand, fit
        return best_seq, best_fit

# --- SOLVER IMPLEMENTATIONS ---

class GASolver(BaseHeuristic):
    """Genetic Algorithm with Local Search."""
    def __init__(self, mutation_rate=0.1, crossover_rate=0.8, elitism=2):
        self.mut_rate = float(mutation_rate)
        self.cx_rate = float(crossover_rate)
        self.elitism = int(elitism)

    def evolve(self, population, instance, budget):
        if not population: return []
        pop = [list(ind.sequence) for ind in population]
        gens = max(1, budget // (len(pop) * 2))

        for _ in range(gens):
            # 1. Evaluate & Sort
            pop_inds = [(s, instance.calculate_makespan(s)) for s in pop]
            pop_inds.sort(key=lambda x: x[1])
            pop = [x[0] for x in pop_inds]
            fits = [x[1] for x in pop_inds]

            # [FIX] Internal Variance Detection / Dictator Killer
            # Since 'Binning' in drc_shared limits clones to 3, we check the top 2.
            # If the top 2 elites are identical (Twin Peaks), we disable elitism.
            is_stagnant = False
            if len(fits) >= 2:
                if fits[0] == fits[1]:
                    is_stagnant = True
            
            # If stagnant, double the mutation rate for this generation to break the crystal
            current_mut_rate = self.mut_rate * 3 if is_stagnant else self.mut_rate
            current_elitism = 0 if is_stagnant else self.elitism
            
            # 2. Elitism Preservation
            new_pop = pop[:current_elitism]

            # 3. Breeding Loop
            while len(new_pop) < len(pop):
                # Tournament Selection (Size 3)
                p1_data = min(random.sample(pop_inds, 3), key=lambda x: x[1])
                p2_data = min(random.sample(pop_inds, 3), key=lambda x: x[1])
                p1, p2 = p1_data[0], p2_data[0]

                if random.random() < self.cx_rate:
                    # OX Crossover
                    size = len(p1)
                    s, e = sorted(random.sample(range(size), 2))
                    child = [None]*size
                    child[s:e] = p1[s:e]
                    p2_f = [j for j in p2 if j not in child[s:e]]
                    ptr = 0
                    for i in range(size):
                        if child[i] is None:
                            child[i] = p2_f[ptr]
                            ptr += 1
                else:
                    child = list(p1)

                if random.random() < self.mut_rate:
                    i1, i2 = random.sample(range(len(child)), 2)
                    child[i1], child[i2] = child[i2], child[i1]

                new_pop.append(child)

            # 4. Local Search
            # Avoid overwriting elites if they exist
            idx = random.randint(0, len(new_pop)-1)
            if len(new_pop) > current_elitism:
                idx = random.randint(current_elitism, len(new_pop) - 1)
                new_pop[idx], _ = self._fast_local_search(new_pop[idx], instance)
            
            pop = new_pop

        return [Individual(s, instance.calculate_makespan(s)) for s in pop]

class SASolver(BaseHeuristic):
    """Simulated Annealing."""
    def __init__(self, start_temp=100.0, cooling_rate=0.95):
        self.t_start = float(start_temp)
        self.cool = float(cooling_rate)

    def evolve(self, population, instance, budget):
        if not population: return []
        alpha = min(population, key=lambda x: x.fitness)
        curr = list(alpha.sequence)
        curr_fit = alpha.fitness
        best_s, best_f = list(curr), curr_fit

        t = self.t_start
        for _ in range(budget):
            next_s = list(curr)
            i1, i2 = random.sample(range(len(next_s)), 2)
            next_s.insert(i2, next_s.pop(i1))
            n_fit = instance.calculate_makespan(next_s)

            delta = n_fit - curr_fit
            if delta < 0 or random.random() < math.exp(-delta / t):
                curr, curr_fit = next_s, n_fit
                if curr_fit < best_f:
                    best_s, best_f = list(curr), curr_fit
            t = max(0.01, t * self.cool)
        return [Individual(best_s, best_f)]

class TabuSolver(BaseHeuristic):
    """Stochastic Tabu Search."""
    def __init__(self, tenure=6, check_ratio=0.2):
        self.tenure = int(tenure)
        self.ratio = float(check_ratio)

    def evolve(self, population, instance, budget):
        if not population: return []
        alpha = min(population, key=lambda x: x.fitness)
        curr = list(alpha.sequence)
        best_s, best_f = list(curr), alpha.fitness
        tabu_list = {}
        moves = max(2, int(budget / (len(curr) * self.ratio)))

        for it in range(moves):
            job = random.choice(curr)
            idx = curr.index(job)
            temp_base = curr[:idx] + curr[idx+1:]

            best_move_s, best_move_f, best_pos = None, float('inf'), -1

            for pos in range(len(temp_base)+1):
                if pos == idx: continue
                cand = temp_base[:pos] + [job] + temp_base[pos:]
                fit = instance.calculate_makespan(cand)
                is_tabu = (tabu_list.get((job, pos), -1) > it)
                if (not is_tabu) or (fit < best_f):
                    if fit < best_move_f:
                        best_move_f, best_move_s, best_pos = fit, cand, pos

            if best_move_s:
                curr = best_move_s
                tabu_list[(job, best_pos)] = it + self.tenure
                if best_move_f < best_f:
                    best_s, best_f = list(best_move_s), best_move_f

        return [Individual(best_s, best_f)]

class IGSolver(BaseHeuristic):
    """Iterated Greedy."""
    def __init__(self, destruction_size=4, temperature=0.4):
        self.d_size = int(destruction_size)
        self.temp = float(temperature)

    def evolve(self, population, instance, budget):
        if not population: return []
        alpha = min(population, key=lambda x: x.fitness)
        curr_s, curr_f = list(alpha.sequence), alpha.fitness
        best_s, best_f = list(curr_s), curr_f
        loops = max(1, budget // (len(curr_s) * 2))

        for _ in range(loops):
            destructed = list(curr_s)
            removed = []
            for _ in range(self.d_size):
                removed.append(destructed.pop(random.randrange(len(destructed))))

            for job in removed:
                best_ins_f, best_ins_p = float('inf'), 0
                for p in range(len(destructed)+1):
                    cand = destructed[:p] + [job] + destructed[p:]
                    f = instance.calculate_makespan(cand)
                    if f < best_ins_f:
                        best_ins_f, best_ins_p = f, p
                destructed.insert(best_ins_p, job)

            improved, imp_f = self._fast_local_search(destructed, instance)
            delta = imp_f - curr_f
            if delta < 0 or random.random() < math.exp(-delta / self.temp):
                curr_s, curr_f = improved, imp_f
                if curr_f < best_f:
                    best_s, best_f = list(curr_s), curr_f
        return [Individual(best_s, best_f)]

class PSOSolver(BaseHeuristic):
    """Particle Swarm Optimization."""
    def __init__(self, swarm_size=15, w=0.5, c1=2.0, c2=2.0):
        self.swarm_size = int(swarm_size)
        self.w, self.c1, self.c2 = float(w), float(c1), float(c2)

    def evolve(self, population, instance, budget):
        if not population: return []
        seeds = population[:min(len(population), self.swarm_size)]
        g_best = min(seeds, key=lambda x: x.fitness)
        g_pos_vector = [float(g_best.sequence.index(jid)) for jid in instance.job_ids]
        g_fit, g_seq = g_best.fitness, list(g_best.sequence)

        particles = []
        job_count = instance.num_jobs

        for ind in seeds:
            pos_vec = [float(ind.sequence.index(jid)) for jid in instance.job_ids]
            vel_vec = [random.uniform(-1, 1) for _ in range(job_count)]
            particles.append([pos_vec, vel_vec, list(pos_vec), ind.fitness])

        while len(particles) < self.swarm_size:
            pos_vec = [random.uniform(0, job_count) for _ in range(job_count)]
            vel_vec = [random.uniform(-1, 1) for _ in range(job_count)]
            seq = self._vector_to_sequence(pos_vec, instance.job_ids)
            fit = instance.calculate_makespan(seq)
            particles.append([pos_vec, vel_vec, list(pos_vec), fit])

        iterations = max(1, budget // self.swarm_size)
        for _ in range(iterations):
            for i in range(len(particles)):
                pos, vel, pbest_pos, pbest_fit = particles[i]
                for d in range(job_count):
                    r1, r2 = random.random(), random.random()
                    vel[d] = (self.w * vel[d]) + (self.c1 * r1 * (pbest_pos[d] - pos[d])) + (self.c2 * r2 * (g_pos_vector[d] - pos[d]))
                    pos[d] += vel[d]

                seq = self._vector_to_sequence(pos, instance.job_ids)
                fit = instance.calculate_makespan(seq)

                if fit < pbest_fit:
                    particles[i][3] = fit
                    particles[i][2] = list(pos)
                    if fit < g_fit:
                        g_fit, g_seq, g_pos_vector = fit, seq, list(pos)
        return [Individual(g_seq, g_fit)]

    def _vector_to_sequence(self, position_vector, job_ids):
        return [job for _, job in sorted(zip(position_vector, job_ids))]

class GRASPSolver(BaseHeuristic):
    """GRASP."""
    def __init__(self, greediness=0.2):
        self.alpha = float(greediness)

    def evolve(self, population, instance, budget):
        new_pop = []
        loops = max(1, budget // instance.num_jobs)
        job_ids = instance.job_ids
        for _ in range(loops):
            remaining = list(job_ids)
            seq = []
            while remaining:
                candidates = []
                for job in remaining:
                    temp = seq + [job]
                    cost = instance.calculate_makespan(temp)
                    candidates.append((cost, job))
                candidates.sort(key=lambda x: x[0])
                limit = candidates[0][0] + self.alpha * (candidates[-1][0] - candidates[0][0])
                rcl = [c for c in candidates if c[0] <= limit]
                selected = random.choice(rcl)[1]
                seq.append(selected)
                remaining.remove(selected)
            improved_seq, improved_fit = self._fast_local_search(seq, instance)
            new_pop.append(Individual(improved_seq, improved_fit))
        return new_pop

# --- METADATA UTILS ---
def get_heuristic_metadata():
    registry = {}
    solvers = [cls for cls in BaseHeuristic.__subclasses__()]
    for cls in solvers:
        name = cls.__name__
        init_sig = inspect.signature(cls.__init__)
        params = {}
        for pname, param in init_sig.parameters.items():
            if pname == 'self': continue
            default = param.default if param.default is not inspect.Parameter.empty else ""
            params[pname] = default
        doc = cls.__doc__.strip() if cls.__doc__ else "No description."
        registry[name] = {"class": cls, "params": params, "description": doc}
    return registry