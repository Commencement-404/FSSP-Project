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
        """Performs health checks, manages Shadow Injection, and decides on rotation."""
        current_best = self.stack.get_best_fitness()
        
        # 1. Update Stagnation Counter
        if current_best < self.last_best_fitness:
            self.last_best_fitness = current_best
            self.stagnation_counter = 0
            return "STABLE"
        else:
            self.stagnation_counter += 1
            
        # 2. SHADOW RE-INJECTION (The Fix)
        # Instead of 20 cycles of silence, we inject diversity early to prevent the rotation.
        # Trigger this at stagnation = 5, 10, and 15
        if self.stagnation_counter in [5, 10, 15]:
            # Pull 3 "Forgotten Heroes" from the Shadow Layer
            veterans = self.stack.pull_diverse_sample(size=3)
            if veterans:
                # Merge them back into the active layer to shake things up
                self.stack.merge_population(veterans)
            else:
                # Fallback: If shadow is empty, add 2 random mutants
                if self.instance_ref:
                    best_ind = self.stack.get_best()
                    mutants = []
                    for _ in range(2):
                        s = list(best_ind.sequence)
                        random.shuffle(s) # Total randomize (Panic move)
                        # We calculate fitness lazily or use instance
                        fit = self.instance_ref.calculate_makespan(s)
                        mutants.append(Individual(s, fit))
                    self.stack.merge_population(mutants)

        # 3. ROTATION REQUEST
        # If we are still stuck after 20 cycles (despite Shadow injections), request rotation.
        if self.role == "CENTER" and self.stagnation_counter >= 20:
            return "REQUEST_ROTATION"
        
        return "STABLE"

    def interact(self, hosting_center_individual):
        """Handles DNA migration during cube rotations."""
        # Unconditional acceptance if better, or standard merge
        self.stack.merge_population([hosting_center_individual])
