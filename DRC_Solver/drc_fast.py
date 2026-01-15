import random
import copy
import time
import inspect
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple, Set

# Shared structures
from drc_shared import JSSPInstance, Individual
# Heuristics
from drc_heuristics import GASolver, TabuSolver, SASolver, IGSolver, ILSSolver, NEHSolver, get_heuristic_metadata

# --- DEBUG & PROFILING ---
# Set to True to see runtime breakdown of every algorithm at the end of a cycle
PROFILE_MODE = False

# ---------------------------------------------------------
# 1. THE OPTIMIZED CUBIE (INTELLIGENT AGENT)
# ---------------------------------------------------------
class Cubie:
    def __init__(self, x, y, z, algo_name, params, global_pop_size=50, allow_duplicates=True):
        self.pos = (x, y, z)
        self.algo_name = algo_name
        self.pop_size = int(global_pop_size)
        self.allow_duplicates = allow_duplicates
        self.population: List[Individual] = []
        
        # Telemetry
        self.best_fitness = float('inf')
        self.stagnation_count = 0
        self.last_runtime = 0.0  # <--- NEW: Track execution time
        
        # Initialize Solver
        registry = get_heuristic_metadata()
        if algo_name in registry:
            cls_ = registry[algo_name]["class"]
            sig = inspect.signature(cls_.__init__)
            valid_params = {}
            for k, v in params.items():
                if k in sig.parameters:
                    try: valid_params[k] = float(v)
                    except: valid_params[k] = v
            if "pop_size" in sig.parameters:
                valid_params["pop_size"] = self.pop_size
            self.solver = cls_(**valid_params)
        else:
            self.solver = GASolver(pop_size=self.pop_size)

    def evolve(self, instance: JSSPInstance, budget: int):
        # <--- START PROFILING TIMER
        t0 = time.perf_counter()

        if not self.population: 
            # If empty (shouldn't happen after init), just return
            self.last_runtime = time.perf_counter() - t0
            return

        # === SOLVER LOGIC SWITCH ===
        solver_type = getattr(self.solver, 'solver_type', 'population')

        if solver_type == 'population':
            self.population = self.solver.evolve(self.population, instance, budget)
        
        elif solver_type == 'trajectory':
            # Single sequence methods use roulette selection
            seed = self._roulette_selection_numpy() 
            if seed:
                seq_in = list(seed.sequence)
                seq_out, fit_out = self.solver.optimize(seq_in, instance, budget)
                self._add_with_replacement(Individual(seq_out, fit_out))

        # === DIVERSITY & CLEANUP ===
        if not self.allow_duplicates:
            self._remove_duplicates(instance)
        
        # Standard Sorting (Best to Worst)
        self.population.sort(key=lambda x: x.fitness)

        # Hard cap on population size (remove worst)
        if len(self.population) > self.pop_size:
            self.population = self.population[:self.pop_size]
        
        # Update Stagnation
        if self.population:
            current_best = self.population[0].fitness
            if current_best < self.best_fitness:
                self.best_fitness = current_best
                self.stagnation_count = 0
            else:
                self.stagnation_count += 1

        # <--- STOP PROFILING TIMER
        self.last_runtime = time.perf_counter() - t0

    def _roulette_selection_numpy(self) -> Individual:
        """ High-performance selection using NumPy capabilities. """
        if not self.population: return None
        fits = np.array([ind.fitness for ind in self.population], dtype=np.float64)
        worst = np.max(fits)
        weights = (worst - fits) + 1.0 
        total = np.sum(weights)
        if total == 0: 
            probs = np.ones(len(fits)) / len(fits)
        else:
            probs = weights / total
        idx = np.random.choice(len(self.population), p=probs)
        return self.population[idx]

    def _add_with_replacement(self, new_ind: Individual):
        self.population.append(new_ind)

    def _remove_duplicates(self, instance: JSSPInstance):
        """ 
        Standard Unique Filter.
        If we lose population due to duplicates, we fill with randoms.
        """
        unique_hashes = set()
        unique_pop = []
        for ind in self.population:
            h = tuple(ind.sequence)
            if h not in unique_hashes:
                unique_hashes.add(h)
                unique_pop.append(ind)
        self.population = unique_pop
        
        # Refill
        while len(self.population) < self.pop_size:
            self.population.append(self.get_random_unique_ind(instance))

    def get_random_unique_ind(self, instance: JSSPInstance) -> Individual:
        s = list(instance.job_ids)
        random.shuffle(s)
        f = instance.calculate_makespan(s)
        return Individual(s, f)

# ---------------------------------------------------------
# 2. THE RUBIK'S CONTROLLER
# ---------------------------------------------------------
class RubiksCubeSolver:
    def __init__(self, instance, face_config, config, seed_method, active_cap, threads, **kwargs):
        self.instance = instance
        self.config = config
        self.threads = threads
        self.pop_size = max(20, int(active_cap))
        self.allow_duplicates = config.get("allow_duplicates", True)
        
        self.rotation_stagnation_threshold = 10 
        self.rotation_cooldown_threshold = 20   
        self.migration_interval = int(config.get("trigger_osmosis", 5))
        
        self.cycles_since_global_improvement = 0
        self.cycles_since_rotation = 0
        
        self.grid: Dict[tuple, Cubie] = {}
        self.executor = ThreadPoolExecutor(max_workers=threads)
        
        self.face_map = {
            (1, 1, 0): 'FRONT', (1, 1, 2): 'BACK',
            (1, 2, 1): 'UP',    (1, 0, 1): 'DOWN',
            (0, 1, 1): 'LEFT',  (2, 1, 1): 'RIGHT'
        }
        self.face_config = face_config
        
        self.global_best = float('inf')
        self.global_seq = []
        self._cycle_cnt = 0
        
        self._init_cubies_weighted()
        self._seed_population(seed_method)

    def _init_cubies_weighted(self):
        expected_algos = set()
        for f in ['FRONT', 'BACK', 'UP', 'DOWN', 'LEFT', 'RIGHT']:
            cfg = self.face_config.get(f, {"solver": "GASolver"})
            expected_algos.add(cfg.get("solver", "GASolver"))

        attempts = 0
        max_attempts = 200
        
        while attempts < max_attempts:
            attempts += 1
            temp_assignment = {}
            counts = {algo: 0 for algo in expected_algos}
            
            for x in range(3):
                for y in range(3):
                    for z in range(3):
                        if x==1 and y==1 and z==1: continue 
                        
                        touching = self._get_touching_faces((x,y,z))
                        chosen_face = random.choice(touching) 
                        
                        cfg = self.face_config.get(chosen_face, {"solver": "GASolver", "params": {}})
                        algo = cfg.get("solver", "GASolver")
                        
                        temp_assignment[(x,y,z)] = (algo, cfg.get("params", {}))
                        counts[algo] = counts.get(algo, 0) + 1
            
            is_fair = True
            for algo in expected_algos:
                if counts.get(algo, 0) < 3:
                    is_fair = False
                    break
            
            if is_fair:
                for pos, (algo, params) in temp_assignment.items():
                    x, y, z = pos
                    self.grid[pos] = Cubie(
                        x, y, z, algo, params, 
                        global_pop_size=self.pop_size,
                        allow_duplicates=self.allow_duplicates
                    )
                return

        for pos, (algo, params) in temp_assignment.items():
            self.grid[pos] = Cubie(
                *pos, algo, params, 
                global_pop_size=self.pop_size,
                allow_duplicates=self.allow_duplicates
            )

    def get_census(self) -> Tuple[Dict[str, str], Dict[str, int]]:
        identity_map = {}
        counts = {}
        for pos, cubie in self.grid.items():
            name = cubie.algo_name
            identity_map[str(pos)] = name
            counts[name] = counts.get(name, 0) + 1
        return identity_map, counts

    def _seed_population(self, method):
        neh_ind = None
        if method == "NEH":
            neh_solver = NEHSolver()
            res = neh_solver.evolve([], self.instance, budget=0)
            if res:
                neh_ind = res[0] 

        for cubie in self.grid.values():
            if neh_ind:
                cubie.population.append(copy.deepcopy(neh_ind))
            
            while len(cubie.population) < self.pop_size:
                s = list(self.instance.job_ids)
                random.shuffle(s)
                f = self.instance.calculate_makespan(s)
                cubie.population.append(Individual(s, f))

    def run_cycle(self, budget_per_cubie: int):
        self._cycle_cnt += 1
        
        futures = []
        for cubie in self.grid.values():
            futures.append(self.executor.submit(cubie.evolve, self.instance, budget_per_cubie))
        [f.result() for f in futures]
        
        # --- NEW: PROFILER AGGREGATION ---
        if PROFILE_MODE:
            perf_stats = {}
            for cubie in self.grid.values():
                nm = cubie.algo_name
                if nm not in perf_stats: perf_stats[nm] = []
                perf_stats[nm].append(cubie.last_runtime)
            
            print(f"\n[PROFILER] Cycle {self._cycle_cnt} Max Runtimes:")
            for nm, times in perf_stats.items():
                # We print the MAX time because the cycle waits for the slowest thread
                print(f"  {nm:<15}: {max(times):.4f}s")
            print("-" * 30)

        cycle_best = float('inf')
        snapshot = {}
        total_fit = 0
        total_count = 0
        
        for pos, cubie in self.grid.items():
            if not cubie.population: continue
            best = cubie.population[0]
            
            if best.fitness < self.global_best:
                self.global_best = best.fitness
                self.global_seq = list(best.sequence)
                self.cycles_since_global_improvement = 0 
            
            if best.fitness < cycle_best:
                cycle_best = best.fitness

            total_fit += sum(i.fitness for i in cubie.population)
            total_count += len(cubie.population)
            
            faces = self._get_touching_faces(pos)
            active_solvers = [self.face_config.get(f, {}).get('solver','?') for f in faces]
            fits = [x.fitness for x in cubie.population]
            
            snapshot[str(pos)] = {
                "fitness": best.fitness,
                "avg": sum(fits)/len(fits) if fits else 0,
                "stagnation": cubie.stagnation_count,
                "solvers": active_solvers,
                "algo": cubie.algo_name 
            }

        if cycle_best >= self.global_best:
            self.cycles_since_global_improvement += 1
        self.cycles_since_rotation += 1

        osmosis_count = 0
        if self._cycle_cnt % self.migration_interval == 0:
            osmosis_count = self._perform_migration_event()

        rotation_info = []
        if (self.cycles_since_global_improvement > self.rotation_stagnation_threshold and 
            self.cycles_since_rotation > self.rotation_cooldown_threshold):
            rotation_info = self._perform_rotation_chain()
            self.cycles_since_rotation = 0 

        return {
            "global_best": self.global_best,
            "global_avg": total_fit / max(1, total_count),
            "global_seq": self.global_seq,
            "rotation": rotation_info,
            "grid_snapshot": snapshot,
            "osmosis_count": osmosis_count
        }

    def _get_physical_neighbors(self, pos):
        x, y, z = pos
        neighbors = []
        for dx, dy, dz in [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]:
            nx, ny, nz = x + dx, y + dy, z + dz
            if (nx, ny, nz) in self.grid:
                neighbors.append((nx, ny, nz))
        return neighbors

    def _perform_migration_event(self) -> int:
        exchanged = 0
        processed_pairs = set()

        for pos, cubie in self.grid.items():
            neighbors = self._get_physical_neighbors(pos)
            for n_pos in neighbors:
                pair_key = tuple(sorted((pos, n_pos)))
                if pair_key in processed_pairs:
                    continue
                processed_pairs.add(pair_key)
                
                neighbor = self.grid[n_pos]
                
                migrant_a = self._get_valid_migrant(cubie, neighbor)
                migrant_b = self._get_valid_migrant(neighbor, cubie)
                
                if migrant_a: 
                    neighbor.population.append(migrant_a)
                    exchanged += 1
                if migrant_b: 
                    cubie.population.append(migrant_b)
                    exchanged += 1
                    
        return exchanged

    def _get_valid_migrant(self, sender: Cubie, receiver: Cubie) -> Individual:
        if self.allow_duplicates:
            return copy.deepcopy(sender._roulette_selection_numpy())
        
        receiver_hashes = {tuple(ind.sequence) for ind in receiver.population}
        
        for _ in range(3):
            cand = sender._roulette_selection_numpy()
            if cand and tuple(cand.sequence) not in receiver_hashes:
                return copy.deepcopy(cand)
        
        return sender.get_random_unique_ind(self.instance)

    def _perform_rotation_chain(self) -> List[str]:
        rotations = []
        possible_slices = [
            ('X', 0), ('X', 1), ('X', 2),
            ('Y', 0), ('Y', 1), ('Y', 2),
            ('Z', 0), ('Z', 1), ('Z', 2)
        ]
        
        rot1 = random.choice(possible_slices)
        self._rotate_slice(rot1[0], rot1[1])
        rotations.append(f"{rot1[0]}{rot1[1]}")
        possible_slices.remove(rot1)
        
        if random.random() < 0.5:
            rot2 = random.choice(possible_slices)
            self._rotate_slice(rot2[0], rot2[1])
            rotations.append(f"{rot2[0]}{rot2[1]}")
            possible_slices.remove(rot2)
            
            if random.random() < 0.25:
                rot3 = random.choice(possible_slices)
                self._rotate_slice(rot3[0], rot3[1])
                rotations.append(f"{rot3[0]}{rot3[1]}")

        return rotations

    def _rotate_slice(self, axis: str, index: int):
        affected_pos = []
        for x in range(3):
            for y in range(3):
                for z in range(3):
                    if (axis == 'X' and x == index) or \
                       (axis == 'Y' and y == index) or \
                       (axis == 'Z' and z == index):
                        if (x, y, z) in self.grid:
                            affected_pos.append((x, y, z))
        
        if not affected_pos: return

        slice_cubies = {pos: self.grid.pop(pos) for pos in affected_pos}
        new_assignments = {}
        
        for pos, cubie in slice_cubies.items():
            x, y, z = pos
            if axis == 'X':
                ry, rz = y - 1, z - 1
                ny, nz = -rz + 1, ry + 1
                new_pos = (x, ny, nz)
            elif axis == 'Y':
                rx, rz = x - 1, z - 1
                nx, nz = rz + 1, -rx + 1
                new_pos = (nx, y, nz)
            elif axis == 'Z':
                rx, ry = x - 1, y - 1
                nx, ny = -ry + 1, rx + 1
                new_pos = (nx, ny, z)
            
            cubie.pos = new_pos
            cubie.stagnation_count = 0 
            new_assignments[new_pos] = cubie
            
        self.grid.update(new_assignments)

    def _get_touching_faces(self, pos) -> List[str]:
        x, y, z = pos
        faces = []
        if z == 0: faces.append('FRONT')
        if z == 2: faces.append('BACK')
        if y == 2: faces.append('UP')
        if y == 0: faces.append('DOWN')
        if x == 0: faces.append('LEFT')
        if x == 2: faces.append('RIGHT')
        return faces