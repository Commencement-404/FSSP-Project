import copy
from typing import List, Optional
from Core.Population import PopulationStack, Individual
# Assuming heuristics are registered and accessible via a registry
from Heuristics.algorithm_registry import get_algo_func

class Cubie:
    def __init__(self, x: int, y: int, z: int, connectivity: int, total_cycle_budget: int = 300):
        """
        Initializes a Cubie with connectivity-based attributes.
        
        :param connectivity: 1 (Center), 2 (Edge), or 3 (Corner)
        :param total_cycle_budget: Total evaluation credits per 3-tick macro-cycle.
        """
        self.pos = (x, y, z)
        self.connectivity = connectivity
        self.total_cycle_budget = total_cycle_budget
        
        # 1. Depth vs Breadth Logic
        # Center: 300/1 = 300 depth | Edge: 300/2 = 150 | Corner: 300/3 = 100
        self.evals_per_tick = self.total_cycle_budget // self.connectivity
        
        # 2. Role & Tolerance Assignment
        if self.connectivity == 1:
            self.role = "CENTER"
            self.tolerance = 0.00  # Strict Snob
            self.schedule = [True, False, False] # Only works Tick 0
        elif self.connectivity == 2:
            self.role = "EDGE"
            self.tolerance = 0.02  # Pragmatist
            self.schedule = [True, True, False]  # Works Tick 0 & 1
        else:
            self.role = "CORNER"
            self.tolerance = 0.10  # Anarchist/Diverse
            self.schedule = [True, True, True]   # Works Ticks 0, 1, & 2

        # 3. Population Layers
        # active_cap=20 (VIP Room), shadow_cap=500 (The Vault)
        self.stack = PopulationStack(active_cap=20, shadow_cap=500)
        
        # 4. Health Metrics
        self.stagnation_counter = 0
        self.last_best_fitness = float('inf')

    def get_membrane_state(self) -> str:
        """Determines the current biological state of the Cubie."""
        if self.stagnation_counter >= 5:
            return "SHATTERED"
        # If we improved in the last cycle, we are Rigid (protecting the find)
        if self.stagnation_counter == 0 and self.last_best_fitness < float('inf'):
            return "RIGID"
        return "POROUS"

    def execute_tick(self, controller, tick_index: int):
        """
        Runs the heuristic for the specific tick if the schedule allows.
        """
        if not self.schedule[tick_index]:
            return "IDLE"

        # Get algorithm assigned to this position/tick (e.g., Tabu, SA, etc.)
        algos = controller.get_algorithms_for_pos(self.pos)
        algo_name = algos[tick_index]
        algo_func = get_algo_func(algo_name)
        
        # Execute heuristic on Active Layer
        # The algo_func should return a list of new Individual objects
        new_individuals = algo_func(
            self.stack.active_layer, 
            controller.instance, 
            self.evals_per_tick
        )
        
        # Update Active Layer with new results
        self.stack.merge_population(new_individuals)
        return "SUCCESS"

    def interact(self, hosting_center_individual: Individual):
        """
        Surgical Migration: Interaction triggered by the Center of a rotating face.
        Only the moving Center's best individual is considered.
        """
        state = self.get_membrane_state()
        
        if state == "SHATTERED":
            # Acceptance: Take the new DNA unconditionally to break stagnation
            self.stack.merge_population([copy.deepcopy(hosting_center_individual)])
            
        elif state == "POROUS":
            # Gatekeeping: Use connectivity-based tolerance
            my_best = self.stack.get_best_fitness()
            limit = my_best * (1 + self.tolerance)
            
            if hosting_center_individual.fitness <= limit:
                self.stack.merge_population([copy.deepcopy(hosting_center_individual)])
            else:
                # Discard to Shadow for future 'Shattered' floods
                self.stack.force_to_shadow([copy.deepcopy(hosting_center_individual)])
        
        else: # RIGID
            # Total refusal: Protect current trajectory, archive newcomer
            self.stack.force_to_shadow([copy.deepcopy(hosting_center_individual)])

    def wrap_up_cycle(self):
        """
        Performs the health check at the end of Tick 2.
        Updates stagnation and triggers internal self-repair if needed.
        """
        current_best = self.stack.get_best_fitness()
        
        if current_best < self.last_best_fitness:
            self.last_best_fitness = current_best
            self.stagnation_counter = 0
        else:
            self.stagnation_counter += 1
            
        # Trigger Shattered Internal Repair
        if self.stagnation_counter >= 5:
            # Pull 10 random 'surprises' from the Shadow Layer to disrupt Active Layer
            surprises = self.stack.pull_diverse_sample(size=10)
            if surprises:
                self.stack.merge_population(surprises)
                
        # Signal for Rotation (only for Centers)
        if self.role == "CENTER" and self.stagnation_counter >= 8:
            return "REQUEST_ROTATION"
        
        return "STABLE"