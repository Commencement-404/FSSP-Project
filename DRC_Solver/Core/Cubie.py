import copy
import random
from Core.Population import PopulationStack, Individual

class Cubie:
    def __init__(self, x, y, z, connectivity, total_cycle_budget=300):
        self.pos = (x, y, z)
        self.connectivity = connectivity
        self.total_cycle_budget = total_cycle_budget
        # Depth vs Breadth: Higher connectivity means more split budget
        self.evals_per_tick = self.total_cycle_budget // self.connectivity
        
        # Role Assignment based on Rubik's Cube structure
        if self.connectivity == 1:
            self.role, self.tolerance, self.schedule = "CENTER", 0.00, [True, False, False]
        elif self.connectivity == 2:
            self.role, self.tolerance, self.schedule = "EDGE", 0.02, [True, True, False]
        else:
            self.role, self.tolerance, self.schedule = "CORNER", 0.10, [True, True, True]

        self.stack = PopulationStack(active_cap=20)
        self.stagnation_counter = 0
        self.last_best_fitness = float('inf')
        self.instance_ref = None # Set by Controller during init

    def wrap_up_cycle(self):
        """Performs health checks and decides on rotation requests."""
        current_best = self.stack.get_best_fitness()
        
        if current_best < self.last_best_fitness:
            self.last_best_fitness = current_best
            self.stagnation_counter = 0
            return "STABLE"
        
        self.stagnation_counter += 1
            
        # SHOCK: If stuck for 20 cycles, inject 5 random sequences to break the deadlock
        if self.stagnation_counter == 20:
            best_ind = self.stack.get_best()
            if best_ind and self.instance_ref:
                job_ids = list(self.instance_ref.jobs.keys())
                shocks = []
                for _ in range(5):
                    s = list(job_ids)
                    random.shuffle(s)
                    # We use a standalone makespan calculator or the instance method
                    mksp = self.instance_ref.calculate_makespan(s)
                    shocks.append(Individual(s, mksp))
                self.stack.merge_population(shocks)

        # ROTATION: Request only after significant stagnation (35 cycles)
        if self.role == "CENTER" and self.stagnation_counter >= 35:
            # Note: We do NOT reset here; the Controller resets after rotation execution
            return "REQUEST_ROTATION"
        
        return "STABLE"

    def interact(self, hosting_center_individual):
        """Handles DNA migration during cube rotations."""
        # Unconditional acceptance if better, or standard merge
        self.stack.merge_population([hosting_center_individual])