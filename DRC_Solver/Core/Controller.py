import UI_Config as ui_config
from Core.Cubie import Cubie
from Core.Population import Individual
from concurrent.futures import ProcessPoolExecutor
import copy
import random

def atomic_worker(algo_name, active_layer, instance, budget):
    # Add run_ig to imports
    from Heuristics.Stickers import run_ga, run_sa, run_tabu, run_grasp, run_vns, run_aco, run_pso, run_ig
    
    algo_map = {
        "GA": run_ga, "SA": run_sa, "TABU_SEARCH": run_tabu,
        "GRASP": run_grasp, "VNS": run_vns, "ACO": run_aco, 
        "PSO": run_pso, "IG": run_ig  # <--- ADD THIS
    }
    algo_func = algo_map.get(algo_name.upper(), run_ga)
    return algo_func(active_layer, instance, budget)

class CubeController:
    def __init__(self, instance_data):
        self.instance = instance_data
        self.grid = {}
        self.face_map = {
            (1, 1, 0): 'FRONT', (1, 1, 2): 'BACK',
            (1, 2, 1): 'UP',    (1, 0, 1): 'DOWN',
            (0, 1, 1): 'LEFT',  (2, 1, 1): 'RIGHT'
        }
        self.executor = ProcessPoolExecutor(max_workers=8)
        self._initialize_cube()
        self.apply_genesis_protocol(ui_config.SEEDING_STRATEGY)

    def _initialize_cube(self):
        for x in range(3):
            for y in range(3):
                for z in range(3):
                    if x == 1 and y == 1 and z == 1: continue
                    conn = sum(1 for c in [x, y, z] if c != 1)
                    c = Cubie(x, y, z, conn, ui_config.TOTAL_EVAL_BUDGET)
                    c.instance_ref = self.instance
                    self.grid[(x, y, z)] = c

    def apply_genesis_protocol(self, strategy):
        job_ids = list(self.instance.jobs.keys())
        for cubie in self.grid.values():
            while len(cubie.stack.active_layer) < cubie.stack.active_cap:
                seq = list(job_ids); random.shuffle(seq)
                fit = self.instance.calculate_makespan(seq)
                cubie.stack.add(Individual(seq, fit))

    def run_macro_cycle(self):
        for tick in range(3):
            futures = {}
            for pos, cubie in self.grid.items():
                algos = self.get_algorithms_for_pos(pos)
                if tick < len(algos):
                    futures[pos] = self.executor.submit(
                        atomic_worker, algos[tick], cubie.stack.active_layer, 
                        self.instance, cubie.evals_per_tick
                    )
            for pos, f in futures.items():
                self.grid[pos].stack.replace(f.result())

        requests = [p for p, c in self.grid.items() if c.wrap_up_cycle() == "REQUEST_ROTATION"]
        if requests:
            self.rotate_face(random.choice(requests))
            return True
        return False

    def get_algorithms_for_pos(self, pos):
        x, y, z = pos
        touching = []
        if z == 0: touching.append('FRONT')
        if z == 2: touching.append('BACK')
        if y == 2: touching.append('UP')
        if y == 0: touching.append('DOWN')
        if x == 0: touching.append('LEFT')
        if x == 2: touching.append('RIGHT')
        face_configs = [ui_config.FACE_SETTINGS[f] for f in touching if f in ui_config.FACE_SETTINGS]
        sorted_pipeline = sorted(face_configs, key=lambda f: f['priority'])
        return [f['algo'] for f in sorted_pipeline]

    def rotate_face(self, center_pos):
        """Executes Physical Shift, resets stagnation, and forces Mutation Migration."""
        face_name = self.face_map.get(center_pos)
        center_elite = self.grid[center_pos].stack.get_best()
        on_face = [pos for pos in self.grid if self._is_on_face(pos, face_name)]
        new_mappings = {}
        direction = -1 if face_name in ['BACK', 'DOWN', 'LEFT'] else 1

        for pos in on_face:
            cubie = self.grid[pos]
            cubie.stagnation_counter = 0 # RESET COOLDOWN
            
            if center_elite and pos != center_pos:
                # 1. Give pure Elite
                cubie.stack.merge_population([copy.deepcopy(center_elite)])
                # 2. Give SHAKEN Mutant to prevent convergence
                shaken = list(center_elite.sequence)
                for _ in range(3):
                    i, j = random.sample(range(len(shaken)), 2)
                    shaken[i], shaken[j] = shaken[j], shaken[i]
                mutant = Individual(shaken, self.instance.calculate_makespan(shaken))
                cubie.stack.merge_population([mutant])

            # Coordinate logic
            x, y, z = pos
            cx, cy, cz = center_pos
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
            cubie.pos = new_pos
            new_mappings[new_pos] = cubie

        for pos in on_face: del self.grid[pos]
        self.grid.update(new_mappings)

    def _is_on_face(self, p, face):
        checks = {'FRONT': p[2]==0, 'BACK': p[2]==2, 'UP': p[1]==2, 
                  'DOWN': p[1]==0, 'LEFT': p[0]==0, 'RIGHT': p[0]==2}
        return checks.get(face, False)

    def shutdown(self):
        self.executor.shutdown()