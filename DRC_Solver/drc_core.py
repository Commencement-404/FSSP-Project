import random
import copy
from typing import List, Dict, Optional, Tuple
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
    def __init__(self, x, y, z, deep_config):
        self.pos = (x, y, z)
        self.config = deep_config 
        
        # 1. DETERMINE TYPE
        conn_degree = sum(1 for c in [x, y, z] if c != 1)
        if conn_degree == 1: self.role = "CENTER"
        elif conn_degree == 2: self.role = "EDGE"
        else: self.role = "CORNER"

        # Config extraction
        act_cap = self.config.get('active_cap', 20)
        shad_cap = self.config.get('shadow_cap', 500)
        self.div_thresh = self.config.get('diversity_threshold', 0.4)

        self.stack = PopulationStack(active_cap=act_cap, shadow_cap=shad_cap)
        self.stagnation_counter = 0
        self.last_best_fitness = float('inf')
        
        # State Tracking
        self.membrane_state = "RIGID" 
        self.last_membrane_state = "RIGID"
        self.cycle_events = [] # Temporary buffer for events inside the cycle (Osmosis)

    def _mutate_injection(self, individuals: List[Individual], rate=0.3) -> List[Individual]:
        """Applies mutation to veterans to force diversity up."""
        mutants = []
        for ind in individuals:
            seq = list(ind.sequence)
            # Apply swap mutation
            if len(seq) > 2:
                for _ in range(max(1, int(len(seq) * rate))):
                    i, j = random.sample(range(len(seq)), 2)
                    seq[i], seq[j] = seq[j], seq[i]
            # We don't recalculate fitness here immediately; the solver will handle it next cycle
            # or we accept it might be slightly off until evaluated. 
            # Ideally, we should eval, but for speed we construct with old fitness 
            # knowing it will be re-evaluated/improved by the solver.
            mutants.append(Individual(seq, ind.fitness)) 
        return mutants

    def wrap_up_cycle(self) -> Tuple[str, List[str]]:
        """
        Returns: (Status Request, List of Event Strings)
        """
        # Start with events collected during the cycle (Osmosis)
        events = list(self.cycle_events)
        self.cycle_events = [] # Clear buffer

        current_best = self.stack.get_best()
        if not current_best: return "STABLE", events
        
        current_fit = current_best.fitness

        # Update Stagnation
        if current_fit < self.last_best_fitness:
            self.last_best_fitness = current_fit
            self.stagnation_counter = 0 
        else:
            self.stagnation_counter += 1

        # Check Health
        diversity = self.stack.get_diversity_score()
        is_inbred = diversity < self.div_thresh

        # Thresholds
        t_membrane = self.config.get('level_1_membrane', 5)
        t_shadow = self.config.get('level_2_shadow', 10)
        t_rotation = self.config.get('level_3_rotation', 20)

        # --- LEVEL 1: MEMBRANE LOGIC ---
        target_state = "RIGID"
        reason_str = ""
        
        if self.stagnation_counter >= t_membrane:
            target_state = "SHATTERED"
            reason_str = f"Stagnation ({self.stagnation_counter} >= {t_membrane})"
        elif is_inbred:
            target_state = "SHATTERED"
            reason_str = f"Low Diversity ({diversity:.2f} < {self.div_thresh})"
        else:
            # We are healthy (Low Stagnation AND High Diversity)
            target_state = "RIGID"
            reason_str = f"Recovered (Stag: {self.stagnation_counter}, Div: {diversity:.2f})"
        
        # State Change Detection
        if target_state != self.membrane_state:
            arrow = "->" if target_state == "SHATTERED" else "<-" # Visual cue
            events.append(f"[Membrane] {self.membrane_state} {arrow} {target_state} | Reason: {reason_str}")
            self.membrane_state = target_state
            self.last_membrane_state = target_state

        # --- LEVEL 2: SHADOW INJECTION LOGIC ---
        injection_reason = None
        
        if self.stagnation_counter == t_shadow:
            injection_reason = f"Stagnation ({self.stagnation_counter})"
        elif is_inbred:
            # Only inject if we didn't just inject recently? 
            # For now, allow it but rely on mutation to fix the inbreeding
            injection_reason = f"Low Diversity ({diversity:.2f})"

        if injection_reason:
            veterans = self.stack.get_diverse_sample(size=5)
            if veterans:
                # CRITICAL FIX: Mutate them to break the clone loop
                mutated_vets = self._mutate_injection(veterans, rate=0.2)
                self.stack.merge(mutated_vets)
                events.append(f"[Shadow] INJECTION | Reason: {injection_reason} | +{len(veterans)} Mutated Veterans")

        # --- LEVEL 3: ROTATION REQUEST ---
        status = "STABLE"
        if self.role == "CENTER" and self.stagnation_counter >= t_rotation:
            status = "REQUEST_ROTATION"
        
        return status, events

    def interact(self, migrant: Individual) -> bool:
        """
        Attempt to absorb a migrant from a neighbor.
        Returns True if absorbed (Active), False if archived (Shadow).
        """
        if self.membrane_state == "SHATTERED":
            self.stack.add(migrant)
            # Log this specific absorption
            self.cycle_events.append(f"[Osmosis] ABSORPTION << Accepted migrant fitness {int(migrant.fitness)}")
            return True
        else:
            self.stack._add_to_shadow(migrant)
            return False


# ---------------------------------------------------------
# 2. CONTROLLER / SOLVER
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
        
        self.deep_config = self.config.get("deep_architecture", {
            "active_cap": active_cap,
            "shadow_cap": 200,
            "diversity_threshold": 0.4,
            "level_1_membrane": 5,
            "level_2_shadow": 10,
            "level_3_rotation": 20,
            "level_4_seismic": 100,
            "entropy_chance": 0.1,
            "mutation_rate": 0.15
        })
        
        self.global_stagnation = 0
        self.best_observed_global = float('inf')
        
        self.executor = ThreadPoolExecutor(max_workers=threads)
        self.solvers = {}
        registry = get_heuristic_metadata()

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

        self._init_grid()
        self._seed_grid(seed_method)

    def _init_grid(self):
        for x in range(3):
            for y in range(3):
                for z in range(3):
                    if x==1 and y==1 and z==1: continue
                    self.grid[(x,y,z)] = Cubie(x, y, z, self.deep_config)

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

    def get_active_algorithms(self, pos) -> List[str]:
        faces = self.get_touching_faces(pos)
        algos = []
        for f in faces:
            if f in self.solvers:
                algo_name = type(self.solvers[f]).__name__
                algos.append(f"{algo_name} [{f}]")
        return algos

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
                    # Interact returns True if Accepted, False if Archived
                    neighbor.interact(migrant)

    def _trigger_cataclysm(self):
        self.global_stagnation = 0
        job_ids = self.instance.job_ids

        for pos, cubie in self.grid.items():
            # Reset state
            cubie.membrane_state = "RIGID"
            cubie.last_membrane_state = "RIGID"
            cubie.cycle_events = []
            
            if cubie.role == "CENTER":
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
                cubie.stack.clear_all()
                while len(cubie.stack.active_layer) < cubie.stack.active_cap:
                    s = list(job_ids)
                    random.shuffle(s)
                    cubie.stack.add(Individual(s, self.instance.calculate_makespan(s)))
            cubie.stagnation_counter = 0

    def _evolve_cubie(self, args):
        pos, cubie, budget = args
        faces = self.get_touching_faces(pos)
        if not faces: return []

        tick_budget = max(10, budget // len(faces))
        current_pipeline_pop = [copy.deepcopy(ind) for ind in cubie.stack.active_layer]
        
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
        rotation_reason = None
        seismic_thresh = self.deep_config.get('level_4_seismic', 100)
        entropy_chance = self.deep_config.get('entropy_chance', 0.1)

        # 1. EVOLUTION
        tasks = [(pos, cubie, budget_per_cubie) for pos, cubie in self.grid.items()]
        results = list(self.executor.map(self._evolve_cubie, tasks))
        
        for i, (pos, cubie, _) in enumerate(tasks):
            if results[i]: cubie.stack.merge(results[i])

        # 2. OSMOSIS (Inter-cubie exchange)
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

        if self.global_stagnation >= seismic_thresh:
            self._trigger_cataclysm()
            rotation_reason = f"SEISMIC EVENT (Stagnation: {self.global_stagnation})"

        # 4. STATS & EVENTS (Collect logs from Osmosis and Wrap-up)
        requests = []
        grid_snapshot = {}
        cubie_events = [] 
        total_fit = 0
        total_cnt = 0
        total_diversity = 0 

        for pos, cubie in self.grid.items():
            best = cubie.stack.get_best()
            
            # Diversity
            c_div = cubie.stack.get_diversity_score()
            total_diversity += c_div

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
                    "stagnation": cubie.stagnation_counter,
                    "membrane": cubie.membrane_state
                }

            # Gather logs (includes osmosis from step 2 + membrane changes)
            status, c_events = cubie.wrap_up_cycle()
            
            if c_events:
                for evt in c_events:
                    cubie_events.append(f"{pos}: {evt}")
                
            if status == "REQUEST_ROTATION":
                requests.append(pos)

        global_avg = total_fit / total_cnt if total_cnt > 0 else 0
        avg_diversity = total_diversity / len(self.grid) if self.grid else 0.0

        # 5. DYNAMIC TOPOLOGY
        if not rotation_reason:
            if random.random() < entropy_chance:
                centers = [p for p, c in self.grid.items() if c.role == "CENTER"]
                target = random.choice(centers)
                face_name = self.face_map.get(target, "UNKNOWN")
                rotation_reason = f"ENTROPY ROTATION: {face_name} (Random)"
                self._rotate_face(target)
            
            elif requests:
                center = random.choice(requests)
                face_name = self.face_map.get(center, "UNKNOWN")
                stag = self.grid[center].stagnation_counter
                rotation_reason = f"STRATEGIC REQUEST: {face_name} (Stagnation: {stag})"
                self._rotate_face(center)

        return {
            "global_best": self.best_observed_global,
            "global_avg": global_avg,
            "global_seq": global_seq,
            "rotation_reason": rotation_reason, 
            "grid_snapshot": grid_snapshot,
            "avg_diversity": avg_diversity, 
            "cubie_events": cubie_events
        }

    def _rotate_face(self, center_pos):
        face_name = self.face_map.get(center_pos)
        if not face_name: return

        on_face_pos = [p for p in self.grid if face_name in self.get_touching_faces(p)]
        center_cubie = self.grid[center_pos]
        center_elite = center_cubie.stack.get_best()
        
        harvest = []
        for pos in on_face_pos:
            if pos != center_pos:
                le = self.grid[pos].stack.get_best()
                if le: harvest.append(copy.deepcopy(le))
        if harvest: center_cubie.stack.merge(harvest)

        new_grid_map = {}
        cx, cy, cz = center_pos
        direction = 1 if random.random() < 0.5 else -1

        for pos in on_face_pos:
            cubie = self.grid[pos]
            x, y, z = pos
            cubie.stagnation_counter = 0
            cubie.membrane_state = "RIGID"
            cubie.last_membrane_state = "RIGID"
            cubie.cycle_events = [] # Clear any pending

            if center_elite and pos != center_pos:
                cubie.stack.merge([copy.deepcopy(center_elite)])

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