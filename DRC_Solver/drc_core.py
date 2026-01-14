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
    def __init__(self, x, y, z, active_cap=20, shadow_cap=200, diversity_threshold=0.4, 
                 triggers=None, inbreeding_limit=5):
        self.pos = (x, y, z)
        
        # Logic Gating Triggers
        self.triggers = triggers if triggers else {
            "osmosis": 5, "shadow": 10, "rotation": 20
        }
        self.inbreeding_limit = inbreeding_limit

        # 1. DETERMINE TYPE (Center/Edge/Corner)
        conn_degree = sum(1 for c in [x, y, z] if c != 1)
        if conn_degree == 1: self.role = "CENTER"
        elif conn_degree == 2: self.role = "EDGE"
        else: self.role = "CORNER"

        self.stack = PopulationStack(active_cap=active_cap, shadow_cap=shadow_cap)
        self.diversity_threshold = diversity_threshold
        
        # State Tracking
        self.stagnation_counter = 0
        self.last_best_fitness = float('inf')
        self.membrane_state = "RIGID" 
        
        # [!] ASYNCHRONOUS GATING LOGIC
        self.digestion_timer = 0
        
        # Event Telemetry
        self.last_events = []

    def wrap_up_cycle(self) -> str:
        """The Escalation Ladder (Dynamic)"""
        self.last_events = [] 
        
        # 1. Update Internal Clock
        if self.digestion_timer > 0:
            self.digestion_timer -= 1
        
        current_best = self.stack.get_best()
        if not current_best: return "STABLE"
        
        current_fit = current_best.fitness

        if current_fit < self.last_best_fitness:
            self.last_best_fitness = current_fit
            self.stagnation_counter = 0 
        else:
            self.stagnation_counter += 1

        # Check Health (Dynamic Inbreeding Limit)
        is_inbred = len(self.stack.active_layer) < self.inbreeding_limit

        # LEVEL 1: MEMBRANE SHATTER
        if (self.stagnation_counter >= self.triggers['osmosis'] or is_inbred) and self.digestion_timer == 0:
            if self.membrane_state == "RIGID":
                self.last_events.append("MEMBRANE_SHATTER")
            self.membrane_state = "SHATTERED"
        else:
            self.membrane_state = "RIGID"

        # LEVEL 2: SHADOW INJECTION (Pulsing Memory)
        # [FIX] Changed from '==' (One-Shot) to Modulo (Heartbeat) to fix the "Dead Zone"
        is_deep_stagnation = (self.stagnation_counter >= self.triggers['shadow'])
        is_pulse_cycle = False
        
        if is_deep_stagnation:
            # Trigger at threshold, then every 3 cycles (e.g., 10, 13, 16, 19)
            steps_past = self.stagnation_counter - self.triggers['shadow']
            if steps_past % 3 == 0:
                is_pulse_cycle = True

        if is_pulse_cycle or is_inbred:
            # [FIX] Reduced sample size from 5 to 3 to prevent "Museum" effect (over-injection)
            veterans = self.stack.get_diverse_sample(size=3)
            if veterans:
                self.stack.merge(veterans)
                self.last_events.append("SHADOW_INJECT")

        # LEVEL 3: ROTATION REQUEST (Centers Only)
        if self.role == "CENTER" and self.stagnation_counter >= self.triggers['rotation']:
            return "REQUEST_ROTATION"
        
        return "STABLE"

    def interact(self, migrant: Individual):
        """Membrane Protocol with Refractory Period."""
        if self.digestion_timer > 0: return False

        if self.membrane_state == "SHATTERED":
            # [FIX] add() now returns True if actually added (passed bucket check)
            added = self.stack.add(migrant)
            if added:
                self.digestion_timer = self.triggers['osmosis'] + 1
                self.membrane_state = "RIGID"
                return True
        return False


# ---------------------------------------------------------
# 2. CONTROLLER / SOLVER (The Physics Engine)
# ---------------------------------------------------------

class RubiksCubeSolver:
    def __init__(self, instance: JSSPInstance, face_config: Dict, config: Dict = None, seed_method="NEH", 
                 active_cap=20, threads=8, entropy_chance=0.10, inbreeding_limit=5):
        self.instance = instance
        self.face_config = face_config
        self.config = config if config else {}
        self.grid = {}
        self.face_map = {
            (1, 1, 0): 'FRONT', (1, 1, 2): 'BACK',
            (1, 2, 1): 'UP',    (1, 0, 1): 'DOWN',
            (0, 1, 1): 'LEFT',  (2, 1, 1): 'RIGHT'
        }
        
        self.cataclysm_trigger = int(self.config.get("cataclysm_trigger", 100))
        self.diversity_threshold = float(self.config.get("diversity_threshold", 0.4))
        self.shadow_cap = int(self.config.get("shadow_cap", 200))
        
        self.active_cap = active_cap
        self.entropy_chance = entropy_chance
        self.inbreeding_limit = inbreeding_limit
        
        self.logic_triggers = {
            "osmosis": int(self.config.get("trigger_osmosis", 5)),
            "shadow": int(self.config.get("trigger_shadow", 10)),
            "rotation": int(self.config.get("trigger_rotation", 20))
        }
        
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

        self._init_grid(self.active_cap)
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
                        diversity_threshold=self.diversity_threshold,
                        triggers=self.logic_triggers,
                        inbreeding_limit=self.inbreeding_limit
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
        """
        Diffusive Osmosis with Deadlock Breaking.
        [FIX] Lateral Valve tightened to 10% to prevent sync-stagnation.
        """
        success_count = 0
        for pos, cubie in self.grid.items():
            my_elite = cubie.stack.get_best()
            if not my_elite: continue
            
            neighbors = self._get_physical_neighbors(pos)
            for n_pos in neighbors:
                neighbor = self.grid[n_pos]
                n_best = neighbor.stack.get_best()
                n_fitness = n_best.fitness if n_best else float('inf')
                
                # Condition 1: Strict Improvement
                is_better = my_elite.fitness < n_fitness
                
                # Condition 2: Lateral Transfer (Deadlock Breaker)
                # [FIX] Only 10% chance to trade equal solutions.
                is_equal = (my_elite.fitness == n_fitness) and (neighbor.membrane_state == "SHATTERED")
                prob = min(0.40, 0.10 + (neighbor.stagnation_counter / 50))
                do_lateral = is_equal and (random.random() < prob)

                migrant = None
                
                if is_better:
                    migrant = copy.deepcopy(my_elite)
                elif do_lateral:
                    migrant = copy.deepcopy(my_elite)
                    seq = migrant.sequence
                    if len(seq) > 2:
                        idx1, idx2 = random.sample(range(len(seq)), 2)
                        seq[idx1], seq[idx2] = seq[idx2], seq[idx1]
                        migrant.fitness = self.instance.calculate_makespan(seq)

                if migrant:
                    # interact returns True if added (Digestion Timer triggered)
                    if neighbor.interact(migrant):
                        success_count += 1
                        
        return success_count

    def _trigger_cataclysm(self):
        print(" [!] SEISMIC EVENT: DOOMSDAY CLOCK EXPIRED")
        self.global_stagnation = 0
        job_ids = self.instance.job_ids

        for pos, cubie in self.grid.items():
            # [UPGRADE] SHADOW PURGE
            # Clear archives to ensure the 'stagnant ghosts' of the old 
            # population don't re-infect the new search epoch.
            cubie.stack.shadow_layer = []
            cubie.stack.shadow_hashes = set()

            if cubie.role == "CENTER":
                best = cubie.stack.get_best()
                cubie.stack.clear_all() # This clears active_layer
                if best:
                    # Keep the best, but mutate it to push it off the current local peak
                    mutant_seq = list(best.sequence)
                    i, j = random.sample(range(len(mutant_seq)), 2)
                    mutant_seq[i], mutant_seq[j] = mutant_seq[j], mutant_seq[i]
                    fit = self.instance.calculate_makespan(mutant_seq)
                    cubie.stack.add(Individual(mutant_seq, fit))
                    
                    # Fill the rest of the center with fresh random blood
                    while len(cubie.stack.active_layer) < cubie.stack.active_cap:
                        s = list(job_ids)
                        random.shuffle(s)
                        cubie.stack.add(Individual(s, self.instance.calculate_makespan(s)))
            else:
                # Edges and Corners are completely wiped to maximize exploration
                cubie.stack.clear_all()
                while len(cubie.stack.active_layer) < cubie.stack.active_cap:
                    s = list(job_ids)
                    random.shuffle(s)
                    cubie.stack.add(Individual(s, self.instance.calculate_makespan(s)))
            
            # Reset cubie state to factory defaults
            cubie.stagnation_counter = 0
            cubie.digestion_timer = 0
            cubie.membrane_state = "RIGID"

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
        rotation_triggered = False
        cataclysm_triggered = False

        # 1. PARALLEL EVOLUTION
        tasks = [(pos, cubie, budget_per_cubie) for pos, cubie in self.grid.items()]
        results = list(self.executor.map(self._evolve_cubie, tasks))
        
        for i, (pos, cubie, _) in enumerate(tasks):
            if results[i]: 
                cubie.stack.merge(results[i])

        # 2. OSMOSIS
        osmosis_count = self._perform_osmosis()

        # 3. GLOBAL MONITORING & TELEMETRY
        global_best_now = float('inf')
        global_seq = []
        all_hashes = set()
        total_pop_count = 0
        
        telemetry = {
            "shattered": 0,
            "digesting": 0,
            "shadow_injects": 0,
            "requests": 0
        }

        requests = []
        grid_snapshot = {}
        total_fit = 0
        total_cnt = 0

        for pos, cubie in self.grid.items():
            if cubie.membrane_state == "SHATTERED": telemetry["shattered"] += 1
            if cubie.digestion_timer > 0: telemetry["digesting"] += 1
            
            best = cubie.stack.get_best()
            if best: 
                if best.fitness < global_best_now: 
                    global_best_now = best.fitness
                    global_seq = best.sequence
            
            for ind in cubie.stack.active_layer:
                all_hashes.add(tuple(ind.sequence))
                total_pop_count += 1
            
            if cubie.stack.active_layer:
                fits = [i.fitness for i in cubie.stack.active_layer]
                c_avg = sum(fits)/len(fits)
                total_fit += sum(fits)
                total_cnt += len(fits)
            else:
                c_avg = 0

            touching_faces = self.get_touching_faces(pos)
            active_algos = []
            for f in touching_faces:
                if f in self.face_config:
                    active_algos.append(self.face_config[f].get('solver', 'Unknown'))
            
            if best:
                grid_snapshot[str(pos)] = {
                    "fitness": best.fitness,
                    "avg": c_avg,
                    "stagnation": cubie.stagnation_counter,
                    "solvers": active_algos
                }

            status = cubie.wrap_up_cycle()
            if "SHADOW_INJECT" in cubie.last_events: telemetry["shadow_injects"] += 1
            if "MEMBRANE_SHATTER" in cubie.last_events: pass 
            
            if status == "REQUEST_ROTATION":
                requests.append(pos)
                telemetry["requests"] += 1

        global_div_score = (len(all_hashes) / total_pop_count) if total_pop_count > 0 else 0.0
        global_avg = total_fit / total_cnt if total_cnt > 0 else 0

        if global_best_now < self.best_observed_global:
            self.best_observed_global = global_best_now
            self.global_stagnation = 0
        else:
            self.global_stagnation += 1

        is_hard_stagnant = self.global_stagnation >= self.cataclysm_trigger
        # Gridlock check: Div < 15% for at least 20 cycles
        is_gridlocked = (global_div_score < 0.15 and self.global_stagnation > 20)

        if is_hard_stagnant or is_gridlocked:
            reason = "DOOMSDAY CLOCK" if is_hard_stagnant else f"GRIDLOCK (Div: {global_div_score:.2f})"
            print(f" [!] SEISMIC EVENT: {reason}")
            self._trigger_cataclysm()
            cataclysm_triggered = True

        # 5. DYNAMIC TOPOLOGY
        if not cataclysm_triggered:
            if random.random() < self.entropy_chance:
                centers = [p for p, c in self.grid.items() if c.role == "CENTER"]
                target = random.choice(centers)
                print(f" [!] ENTROPY ROTATION TRIGGERED: {self.face_map.get(target)}")
                self._rotate_face(target)
                rotation_triggered = True
            elif requests:
                center = random.choice(requests)
                print(f" [!] STRATEGIC ROTATION REQUESTED: {self.face_map.get(center)}")
                self._rotate_face(center)
                rotation_triggered = True

        return {
            "global_best": self.best_observed_global,
            "global_avg": global_avg,
            "global_seq": global_seq,
            "global_div": global_div_score,
            "rotation": rotation_triggered or cataclysm_triggered,
            "grid_snapshot": grid_snapshot,
            "telemetry": telemetry,
            "osmosis_count": osmosis_count
        }

    def _rotate_face(self, center_pos):
        face_name = self.face_map.get(center_pos)
        if not face_name: return

        on_face_pos = [p for p in self.grid if face_name in self.get_touching_faces(p)]
        center_cubie = self.grid[center_pos]
        
        # [FIX] Harvest allowed, but "Super-Spreader" broadcast loop REMOVED.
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

            # [FIX] DELETED: Injection of center_elite into neighbors.
            # Rotation is now purely topological.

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