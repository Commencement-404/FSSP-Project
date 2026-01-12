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
# 1. CUBE LOGIC
# ---------------------------------------------------------

class Cubie:
    def __init__(self, x, y, z, active_cap=20):
        self.pos = (x, y, z)
        self.stack = PopulationStack(active_cap=active_cap)
        self.stagnation = 0
        self.last_best = float('inf')
        self.connectivity = sum(1 for c in [x, y, z] if c != 1)

    def check_stagnation(self) -> str:
        current_best = self.stack.get_best()
        if not current_best: return "STABLE"

        if current_best.fitness < self.last_best:
            self.last_best = current_best.fitness
            self.stagnation = 0
            return "STABLE"
        else:
            self.stagnation += 1

        # Periodic Shadow Injection to break minor stagnation
        if self.stagnation in [10, 20, 30]:
            veterans = self.stack.get_diverse_sample(size=3)
            self.stack.merge(veterans)

        # Major Stagnation -> Trigger Rotation
        if self.stagnation >= 50:
            return "REQUEST_ROTATION"
        return "STABLE"


# ---------------------------------------------------------
# 2. CONTROLLER / SOLVER
# ---------------------------------------------------------

class RubiksCubeSolver:
    def __init__(self, instance: JSSPInstance, face_config: Dict, seed_method="NEH", active_cap=20, threads=8):
        self.instance = instance
        self.face_config = face_config
        self.grid = {}
        self.face_map = {
            (1, 1, 0): 'FRONT', (1, 1, 2): 'BACK',
            (1, 2, 1): 'UP',    (1, 0, 1): 'DOWN',
            (0, 1, 1): 'LEFT',  (2, 1, 1): 'RIGHT'
        }
        self.executor = ThreadPoolExecutor(max_workers=threads)
        self.solvers = {}
        registry = get_heuristic_metadata()

        # Initialize Solvers for each Face
        for face, cfg in self.face_config.items():
            s_name = cfg.get("solver", "GASolver")
            s_params = cfg.get("params", {})
            if s_name in registry:
                cls_ = registry[s_name]["class"]
                # Type conversion for params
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
                    # Skip the core (1,1,1) - it doesn't touch any face
                    if x==1 and y==1 and z==1: continue
                    self.grid[(x,y,z)] = Cubie(x,y,z, active_cap=cap)

    def _seed_grid(self, method):
        """Initializes the cube with random or NEH-seeded solutions."""
        jobs = self.instance.job_ids
        neh_ind = None
        
        # Pre-compute NEH if requested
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

        # Fill Cubies
        for cubie in self.grid.values():
            if neh_ind: 
                cubie.stack.add(copy.deepcopy(neh_ind))
            
            # Fill remaining spots with random sequences
            while len(cubie.stack.active_layer) < cubie.stack.active_cap:
                s = list(jobs)
                random.shuffle(s)
                cubie.stack.add(Individual(s, self.instance.calculate_makespan(s)))

    def get_touching_faces(self, pos) -> List[str]:
        """Returns the list of faces a specific cubie position touches."""
        x, y, z = pos
        faces = []
        if z == 0: faces.append('FRONT')
        if z == 2: faces.append('BACK')
        if y == 2: faces.append('UP')
        if y == 0: faces.append('DOWN')
        if x == 0: faces.append('LEFT')
        if x == 2: faces.append('RIGHT')
        return faces

    def _ensure_diversity(self, population, target_size=5):
        """
        Re-inflates a population if it shrinks too much (e.g., after an SA step).
        Prevents GA from crashing due to insufficient parents.
        """
        if not population: return []
        while len(population) < target_size:
            # Clone the best, mutate it slightly, and add back
            parent = population[0] # Assumes sorted or at least existent
            child_seq = list(parent.sequence)
            
            # Simple swap mutation
            i1, i2 = random.sample(range(len(child_seq)), 2)
            child_seq[i1], child_seq[i2] = child_seq[i2], child_seq[i1]
            
            # Add to pop
            fit = self.instance.calculate_makespan(child_seq)
            population.append(Individual(child_seq, fit))
        return population

    def _evolve_cubie(self, args):
        """
        Worker function: Runs the Sequential Hybrid Pipeline (The "Line").
        Logic: Input -> Algo A -> Algo B -> Algo C -> Output
        """
        pos, cubie, budget = args
        faces = self.get_touching_faces(pos)
        if not faces: return []

        # Split budget per step to keep total runtime controlled
        tick_budget = max(10, budget // len(faces))
        
        # [SEQUENTIAL LOGIC]
        # We start with a copy of the current population
        current_pipeline_pop = [copy.deepcopy(ind) for ind in cubie.stack.active_layer]
        
        for face in faces:
            if face in self.solvers:
                solver = self.solvers[face]
                
                # Safety Check: If previous step reduced pop size (e.g. SA),
                # re-inflate it so the next step (e.g. GA) has enough parents.
                if len(current_pipeline_pop) < 4:
                    current_pipeline_pop = self._ensure_diversity(current_pipeline_pop, target_size=5)

                # PIPELINE EXECUTION: Output of this solver becomes input for the next
                current_pipeline_pop = solver.evolve(current_pipeline_pop, self.instance, tick_budget)

        return current_pipeline_pop

    def run_cycle(self, budget_per_cubie: int):
        rotation_triggered = False

        # 1. Evolution (Parallel Cubies, Sequential Internals)
        tasks = [(pos, cubie, budget_per_cubie) for pos, cubie in self.grid.items()]
        results = list(self.executor.map(self._evolve_cubie, tasks))
        
        # Merge results back
        for i, (pos, cubie, _) in enumerate(tasks):
            if results[i]: 
                cubie.stack.merge(results[i])

        # 2. Statistics & Snapshotting
        requests = []
        grid_snapshot = {}
        global_best = float('inf')
        global_seq = []
        total_fit = 0
        total_cnt = 0

        for pos, cubie in self.grid.items():
            best = cubie.stack.get_best()
            
            # Avg calc
            if cubie.stack.active_layer:
                fits = [i.fitness for i in cubie.stack.active_layer]
                c_avg = sum(fits)/len(fits)
                total_fit += sum(fits)
                total_cnt += len(fits)
            else:
                c_avg = 0

            if best:
                # Use String keys for JSON compatibility
                grid_snapshot[str(pos)] = {
                    "fitness": best.fitness,
                    "avg": c_avg,
                    "stagnation": cubie.stagnation
                }
                if best.fitness < global_best:
                    global_best = best.fitness
                    global_seq = best.sequence

            if cubie.check_stagnation() == "REQUEST_ROTATION":
                requests.append(pos)

        global_avg = total_fit / total_cnt if total_cnt > 0 else 0

        # 3. Dynamic Topology Operator (Rotation)
        if requests:
            # Pick a random face requesting rotation
            center = random.choice(requests)
            self._rotate_face(center)
            rotation_triggered = True

        return {
            "global_best": global_best,
            "global_avg": global_avg,
            "global_seq": global_seq,
            "rotation": rotation_triggered,
            "grid_snapshot": grid_snapshot
        }

    def _rotate_face(self, center_pos):
        face_name = self.face_map.get(center_pos)
        if not face_name: return

        # Find all cubies currently on this face
        on_face_pos = [p for p in self.grid if face_name in self.get_touching_faces(p)]
        
        new_grid_map = {}
        cx, cy, cz = center_pos
        
        # Viral Migration: Get the Elite from the Center
        center_cubie = self.grid[center_pos]
        elite = center_cubie.stack.get_best()

        for pos in on_face_pos:
            cubie = self.grid[pos]
            x, y, z = pos
            
            # Reset Stagnation on move
            cubie.stagnation = 0

            # Inject the Virus (Center Elite) into everyone moving
            if elite and pos != center_pos:
                cubie.stack.merge([copy.deepcopy(elite)])

            # Calculate Physical Rotation
            lx, ly, lz = x - cx, y - cy, z - cz

            # CLOCKWISE ROTATIONS logic
            if face_name == 'FRONT': # Z=0. Rotate XY
                nx, ny = ly, -lx
                new_pos = (nx + cx, ny + cy, z)
            elif face_name == 'BACK': # Z=2. Rotate XY (CW from back perspective usually means inverted front, but let's stick to simple matrix rot)
                nx, ny = -ly, lx
                new_pos = (nx + cx, ny + cy, z)
            elif face_name == 'UP': # Y=2. Rotate XZ
                nx, nz = lz, -lx
                new_pos = (nx + cx, y, nz + cz)
            elif face_name == 'DOWN': # Y=0. Rotate XZ
                nx, nz = -lz, lx
                new_pos = (nx + cx, y, nz + cz)
            elif face_name == 'RIGHT': # X=2. Rotate YZ
                ny, nz = lz, -ly
                new_pos = (x, ny + cy, nz + cz)
            elif face_name == 'LEFT': # X=0. Rotate YZ
                ny, nz = -lz, ly
                new_pos = (x, ny + cy, nz + cz)
            else:
                new_pos = pos

            cubie.pos = new_pos
            new_grid_map[new_pos] = cubie

        # Commit Rotation
        for p in on_face_pos: del self.grid[p]
        self.grid.update(new_grid_map)