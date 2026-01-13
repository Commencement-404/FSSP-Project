import random
import copy
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor

# --- IMPORTS FROM SHARED & HEURISTICS ---
from drc_shared import JSSPInstance, Individual, PopulationStack
from drc_heuristics import (
    BaseHeuristic, GASolver, SASolver, TabuSolver,
    IGSolver, PSOSolver, GRASPSolver, get_heuristic_metadata
)

# ---------------------------------------------------------
# 1. CUBE LOGIC (The Intelligent Agent)
# ---------------------------------------------------------

class Cubie:
    def __init__(self, x, y, z, active_cap=20, shadow_cap=200, diversity_threshold=0.4):
        self.pos = (x, y, z)
        
        # 1. DETERMINE TYPE (Center/Edge/Corner)
        conn_degree = sum(1 for c in [x, y, z] if c != 1)
        if conn_degree == 1: self.role = "CENTER"
        elif conn_degree == 2: self.role = "EDGE"
        else: self.role = "CORNER"

        self.stack = PopulationStack(active_cap=active_cap, shadow_cap=shadow_cap)
        self.diversity_threshold = diversity_threshold
        self.stagnation_counter = 0
        self.last_best_fitness = float('inf')
        self.membrane_state = "RIGID" 

    def wrap_up_cycle(self) -> str:
        """
        The Escalation Ladder:
        1. Stuck? -> Shatter Membrane (Osmosis)
        2. Still Stuck? -> Shadow Injection (Memory)
        3. Inbred? -> Shadow Injection (Immediate)
        4. Center Stuck? -> Request Rotation
        """
        current_best = self.stack.get_best()
        if not current_best: return "STABLE"
        
        current_fit = current_best.fitness

        # Update Stagnation
        if current_fit < self.last_best_fitness:
            self.last_best_fitness = current_fit
            self.stagnation_counter = 0 
        else:
            self.stagnation_counter += 1

        # Check Health (Inbreeding)
        diversity = self.stack.get_diversity_score()
        is_inbred = diversity < self.diversity_threshold

        # LEVEL 1: MEMBRANE SHATTER
        # Trigger: Stuck for 5+ cycles OR Inbred
        if (self.stagnation_counter >= 5) or is_inbred:
            self.membrane_state = "SHATTERED"
        else:
            self.membrane_state = "RIGID"

        # LEVEL 2: SHADOW INJECTION
        # Trigger: EXACTLY at cycle 10 (Once) OR if Inbred
        if (self.stagnation_counter == 10) or is_inbred:
            veterans = self.stack.get_diverse_sample(size=5)
            if veterans:
                self.stack.merge(veterans)
                # Note: No decrement here. We let it climb to 20.

        # LEVEL 3: ROTATION REQUEST (Centers Only)
        # Trigger: Stuck for 20+ cycles
        if self.role == "CENTER" and self.stagnation_counter >= 20:
            return "REQUEST_ROTATION"
        
        return "STABLE"

    def interact(self, migrant: Individual):
        """
        Membrane Protocol: 
        Accepts foreign solutions only if the membrane is 'SHATTERED'.
        Otherwise, archives them directly to the Shadow Layer.
        """
        if self.membrane_state == "SHATTERED":
            self.stack.add(migrant)
        else:
            self.stack._add_to_shadow(migrant)


# ---------------------------------------------------------
# 2. CONTROLLER / SOLVER (The Physics Engine)
# ---------------------------------------------------------

class RubiksCubeSolver:
    def __init__(self, instance: JSSPInstance, face_config: Dict, config: Dict = None, seed_method="NEH", active_cap=20, threads=8):
        self.instance = instance
        self.face_config = face_config
        self.config = config if config else {}
        self.grid = {}
        self.face_map = {
            (1, 1, 0): 'FRONT', (1, 1, 2): 'BACK',
            (1, 2, 1): 'UP',    (1, 0, 1): 'DOWN',
            (0, 1, 1): 'LEFT',  (2, 1, 1): 'RIGHT'
        }
        
        # Unpack Advanced Configs
        self.cataclysm_trigger = int(self.config.get("cataclysm_trigger", 100))
        self.diversity_threshold = float(self.config.get("diversity_threshold", 0.4))
        self.shadow_cap = int(self.config.get("shadow_cap", 200))
        
        self.global_stagnation = 0
        self.best_observed_global = float('inf')
        
        self.executor = ThreadPoolExecutor(max_workers=threads)
        self.solvers = {}
        registry = get_heuristic_metadata()

        # Init Solvers
        for face, cfg in self.face_config.items():
            s_name = cfg.get("solver", "GASolver")
            s_params = cfg.get("params", {})
            if s_name in registry:
                cls_ = registry[s_name]["class"]
                clean_params = {}
                for k, v in s_params.items():
                    try: clean_params[k] = float(v)
                    except: clean_params[k] = v
                self.solvers[face] = cls_(**clean_params)
            else:
                self.solvers[face] = GASolver()

        self._init_grid(active_cap)
        self._seed_grid(seed_method)

    def _init_grid(self, cap):
        for x in range(3):
            for y in range(3):
                for z in range(3):
                    if x==1 and y==1 and z==1: continue
                    self.grid[(x,y,z)] = Cubie(
                        x, y, z, 
                        active_cap=cap, 
                        shadow_cap=self.shadow_cap,
                        diversity_threshold=self.diversity_threshold
                    )

    def _seed_grid(self, method):
        jobs = self.instance.job_ids
        neh_ind = None
        if method == "NEH":
            sorted_jobs = sorted(jobs, key=lambda j: sum(self.instance.jobs[j]), reverse=True)
            neh_seq = [sorted_jobs[0]]
            for job in sorted_jobs[1:]:
                best_seq, best_fit = None, float('inf')
                for i in range(len(neh_seq)+1):
                    cand = neh_seq[:i] + [job] + neh_seq[i:]
                    fit = self.instance.calculate_makespan(cand)
                    if fit < best_fit: best_fit, best_seq = fit, cand
                neh_seq = best_seq
            neh_ind = Individual(neh_seq, self.instance.calculate_makespan(neh_seq))

        for cubie in self.grid.values():
            if neh_ind: 
                cubie.stack.add(copy.deepcopy(neh_ind))
            while len(cubie.stack.active_layer) < cubie.stack.active_cap:
                s = list(jobs)
                random.shuffle(s)
                cubie.stack.add(Individual(s, self.instance.calculate_makespan(s)))

    def get_touching_faces(self, pos) -> List[str]:
        x, y, z = pos
        faces = []
        if z == 0: faces.append('FRONT')
        if z == 2: faces.append('BACK')
        if y == 2: faces.append('UP')
        if y == 0: faces.append('DOWN')
        if x == 0: faces.append('LEFT')
        if x == 2: faces.append('RIGHT')
        return faces

    def _get_physical_neighbors(self, pos):
        x, y, z = pos
        neighbors = []
        offsets = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
        for dx, dy, dz in offsets:
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx <= 2 and 0 <= ny <= 2 and 0 <= nz <= 2:
                if (nx, ny, nz) in self.grid:
                    neighbors.append((nx, ny, nz))
        return neighbors

    def _perform_osmosis(self):
        """Diffusive Osmosis: High Fitness -> Low Fitness."""
        for pos, cubie in self.grid.items():
            my_elite = cubie.stack.get_best()
            if not my_elite: continue
            
            neighbors = self._get_physical_neighbors(pos)
            for n_pos in neighbors:
                neighbor = self.grid[n_pos]
                n_best = neighbor.stack.get_best()
                n_fitness = n_best.fitness if n_best else float('inf')
                
                # Gradient: I teach you if I am smarter
                if my_elite.fitness < n_fitness:
                    migrant = copy.deepcopy(my_elite)
                    neighbor.interact(migrant)

    def _trigger_cataclysm(self):
        """Seismic Protocol."""
        print(" [!] SEISMIC EVENT: DOOMSDAY CLOCK EXPIRED")
        self.global_stagnation = 0
        job_ids = self.instance.job_ids

        for pos, cubie in self.grid.items():
            if cubie.role == "CENTER":
                # Noah's Ark
                best = cubie.stack.get_best()
                cubie.stack.clear_all()
                if best:
                    cubie.stack.add(best)
                    while len(cubie.stack.active_layer) < cubie.stack.active_cap:
                        mutant_seq = list(best.sequence)
                        i, j = random.sample(range(len(mutant_seq)), 2)
                        mutant_seq[i], mutant_seq[j] = mutant_seq[j], mutant_seq[i]
                        fit = self.instance.calculate_makespan(mutant_seq)
                        cubie.stack.add(Individual(mutant_seq, fit))
            else:
                # Extinction
                cubie.stack.clear_all()
                while len(cubie.stack.active_layer) < cubie.stack.active_cap:
                    s = list(job_ids)
                    random.shuffle(s)
                    cubie.stack.add(Individual(s, self.instance.calculate_makespan(s)))
            cubie.stagnation_counter = 0

    def _evolve_cubie(self, args):
        """
        THE PIPELINE WORKER.
        Executes solvers sequentially based on geometry.
        """
        pos, cubie, budget = args
        faces = self.get_touching_faces(pos)
        if not faces: return []

        tick_budget = max(10, budget // len(faces))
        
        # Start with current population
        current_pipeline_pop = [copy.deepcopy(ind) for ind in cubie.stack.active_layer]
        
        # [PIPELINE EXECUTION]
        for face in faces:
            if face in self.solvers:
                solver = self.solvers[face]
                if len(current_pipeline_pop) < 4:
                    current_pipeline_pop = self._ensure_diversity(current_pipeline_pop, target_size=5)
                
                current_pipeline_pop = solver.evolve(current_pipeline_pop, self.instance, tick_budget)

        return current_pipeline_pop

    def _ensure_diversity(self, population, target_size=5):
        if not population: return []
        while len(population) < target_size:
            parent = population[0] 
            child_seq = list(parent.sequence)
            i1, i2 = random.sample(range(len(child_seq)), 2)
            child_seq[i1], child_seq[i2] = child_seq[i2], child_seq[i1]
            fit = self.instance.calculate_makespan(child_seq)
            population.append(Individual(child_seq, fit))
        return population

    def run_cycle(self, budget_per_cubie: int):
        rotation_triggered = False
        cataclysm_triggered = False

        # 1. PARALLEL EVOLUTION (Run the Pipelines)
        tasks = [(pos, cubie, budget_per_cubie) for pos, cubie in self.grid.items()]
        results = list(self.executor.map(self._evolve_cubie, tasks))
        
        for i, (pos, cubie, _) in enumerate(tasks):
            if results[i]: 
                cubie.stack.merge(results[i])

        # 2. OSMOSIS
        self._perform_osmosis()

        # 3. GLOBAL MONITORING
        global_best_now = float('inf')
        global_seq = []
        
        for cubie in self.grid.values():
            b = cubie.stack.get_best()
            if b: 
                if b.fitness < global_best_now: 
                    global_best_now = b.fitness
                    global_seq = b.sequence

        if global_best_now < self.best_observed_global:
            self.best_observed_global = global_best_now
            self.global_stagnation = 0
        else:
            self.global_stagnation += 1

        if self.global_stagnation >= self.cataclysm_trigger:
            self._trigger_cataclysm()
            cataclysm_triggered = True

        # 4. STATS & REQUESTS
        requests = []
        grid_snapshot = {}
        total_fit = 0
        total_cnt = 0

        for pos, cubie in self.grid.items():
            best = cubie.stack.get_best()
            if cubie.stack.active_layer:
                fits = [i.fitness for i in cubie.stack.active_layer]
                c_avg = sum(fits)/len(fits)
                total_fit += sum(fits)
                total_cnt += len(fits)
            else:
                c_avg = 0

            if best:
                grid_snapshot[str(pos)] = {
                    "fitness": best.fitness,
                    "avg": c_avg,
                    "stagnation": cubie.stagnation_counter
                }

            status = cubie.wrap_up_cycle()
            if status == "REQUEST_ROTATION":
                requests.append(pos)

        global_avg = total_fit / total_cnt if total_cnt > 0 else 0

        # 5. DYNAMIC TOPOLOGY
        if not cataclysm_triggered:
            # Priority A: Random Entropy (10% chance)
            if random.random() < 0.10:
                centers = [p for p, c in self.grid.items() if c.role == "CENTER"]
                target = random.choice(centers)
                print(f" [!] ENTROPY ROTATION TRIGGERED: {self.face_map.get(target)}")
                self._rotate_face(target)
                rotation_triggered = True
            
            # Priority B: Strategic Request
            elif requests:
                center = random.choice(requests)
                print(f" [!] STRATEGIC ROTATION REQUESTED: {self.face_map.get(center)}")
                self._rotate_face(center)
                rotation_triggered = True

        return {
            "global_best": self.best_observed_global,
            "global_avg": global_avg,
            "global_seq": global_seq,
            "rotation": rotation_triggered or cataclysm_triggered,
            "grid_snapshot": grid_snapshot
        }

    def _rotate_face(self, center_pos):
        face_name = self.face_map.get(center_pos)
        if not face_name: return

        on_face_pos = [p for p in self.grid if face_name in self.get_touching_faces(p)]
        center_cubie = self.grid[center_pos]
        center_elite = center_cubie.stack.get_best()
        
        # 1. Harvest (Parts -> Center)
        harvest = []
        for pos in on_face_pos:
            if pos != center_pos:
                le = self.grid[pos].stack.get_best()
                if le: harvest.append(copy.deepcopy(le))
        if harvest: center_cubie.stack.merge(harvest)

        # 2. Viral Infection & Move
        new_grid_map = {}
        cx, cy, cz = center_pos
        direction = 1 if random.random() < 0.5 else -1

        for pos in on_face_pos:
            cubie = self.grid[pos]
            x, y, z = pos
            cubie.stagnation_counter = 0

            if center_elite and pos != center_pos:
                cubie.stack.merge([copy.deepcopy(center_elite)])

            # Rotation Math
            lx, ly, lz = x - cx, y - cy, z - cz
            if face_name in ['FRONT', 'BACK']:
                nx, ny = (-ly * direction, lx * direction)
                new_pos = (nx + cx, ny + cy, z)
            elif face_name in ['UP', 'DOWN']:
                nx, nz = (-lz * direction, lx * direction)
                new_pos = (nx + cx, y, nz + cz)
            elif face_name in ['LEFT', 'RIGHT']:
                ny, nz = (-lz * direction, ly * direction)
                new_pos = (x, ny + cy, nz + cz)
            else:
                new_pos = pos

            cubie.pos = new_pos
            new_grid_map[new_pos] = cubie

        for p in on_face_pos: del self.grid[p]
        self.grid.update(new_grid_map)