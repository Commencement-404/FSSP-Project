import random
import copy

# ==============================================================================
# 1. THE DATA UNIT
# ==============================================================================
class Individual:
    """
    The 'Atom' of the system.
    Wraps a solution sequence with its fitness score.
    """
    def __init__(self, sequence, fitness):
        self.sequence = sequence    # The Job Order (e.g. [2, 0, 5, 1])
        self.fitness = fitness      # The Makespan (Lower is Better)

    def __lt__(self, other):
        """
        Magic Method: Allows sorting by fitness automatically.
        """
        return self.fitness < other.fitness

    def __repr__(self):
        return f"Ind(Fit={self.fitness})"


# ==============================================================================
# 2. THE STORAGE UNIT (The Stack)
# ==============================================================================
class PopulationStack:
    """
    Dumb Storage. It knows how to Add, Sort, Archive, and Measure itself.
    It does NOT make decisions about game rules.
    """
    def __init__(self, active_cap=20, shadow_cap=500):
        self.active_layer = []      # Active Memory (RAM)
        self.shadow_layer = []      # Deep Storage (SSD)
        self.active_cap = active_cap
        self.shadow_cap = shadow_cap

    # --- READ METHODS ---
    def get_best(self):
        if not self.active_layer: return None
        return self.active_layer[0] # List is always sorted

    def get_best_fitness(self):
        best = self.get_best()
        if best: return best.fitness
        return float('inf')

    # --- METRICS (New Additions) ---

    def get_diversity_score(self):
        """
        Calculates how 'different' the population is.
        Used by Corner Cubies to trigger 'The Cataclysm'.
        
        Metric: Ratio of Unique Fitness Values to Total Population.
        Range: 0.0 (Identical Clones) to 1.0 (Complete Diversity).
        """
        if not self.active_layer:
            return 0.0
            
        # 1. Count unique fitness values (Phenotypic Diversity)
        # (This is a fast proxy for genetic diversity O(N))
        unique_fitnesses = set(ind.fitness for ind in self.active_layer)
        
        # 2. Calculate Ratio
        unique_count = len(unique_fitnesses)
        total_count = len(self.active_layer)
        
        return unique_count / total_count

    def get_health_status(self):
        """
        Used by the Membrane Protocol logic in Cubie.
        Returns 'STAGNANT' or 'IMPROVING' based on population spread.
        """
        if not self.active_layer: return "STAGNANT"
        
        best = self.active_layer[0].fitness
        worst = self.active_layer[-1].fitness
        
        spread = worst - best
        
        # If the gap between best and worst is tiny, the population has collapsed.
        if spread < 0.001: 
            return "STAGNANT"
        return "IMPROVING"

    # --- WRITE METHODS (The Tools) ---

    def add(self, individual):
        """Adds a single individual. Sorts and spills over if full."""
        self.active_layer.append(individual)
        self.active_layer.sort() 
        
        if len(self.active_layer) > self.active_cap:
            reject = self.active_layer.pop() 
            self._add_to_shadow(reject)

    def merge_population(self, incoming_population):
        """
        [Tool] Merges new people with old people and keeps the best.
        Used when a Migration is ACCEPTED or after an Algo run.
        """
        combined = self.active_layer + incoming_population
        # Sort so smallest makespan (Best) is first
        combined.sort() 
        
        # Keep only the Capacity limit
        survivors = combined[:self.active_cap]
        rejects = combined[self.active_cap:]
        
        self.active_layer = survivors
        
        # Don't delete rejects, try to save them in Shadow
        for ind in rejects:
            self._add_to_shadow(ind)

    def force_to_shadow(self, incoming_population):
        """
        [Tool] Rejects everyone from Active, sends them straight to Shadow.
        Used when a Migration is REJECTED (Membrane is Rigid).
        """
        for ind in incoming_population:
            self._add_to_shadow(ind)

    def replace(self, new_population):
        """
        [Tool] Blindly replaces active layer (e.g. after a fresh GA run).
        Calls merge_population internally to be safe.
        """
        self.merge_population(new_population)

    def nuke_active_layer(self, survival_rate=0.1):
        """
        [Tool] The Cataclysm.
        Keeps the top X% (Elite), deletes the rest from Active Layer.
        Used by Corner Cubies to reset diversity.
        """
        if not self.active_layer: return

        keep_count = max(1, int(len(self.active_layer) * survival_rate))
        
        # Keep elites
        survivors = self.active_layer[:keep_count]
        
        # The rest are deleted (Forest Fire logic - clear the brush)
        self.active_layer = survivors

    # --- INTERNAL HELPERS ---

    def _add_to_shadow(self, individual):
        """
        Internal helper to safely add to Shadow Layer.
        """
        if self._is_unique(individual, self.shadow_layer):
            self.shadow_layer.append(individual)
            
            # Enforce Shadow Capacity
            if len(self.shadow_layer) > self.shadow_cap:
                self.shadow_layer.sort() # [Best, ..., Worst]
                self.shadow_layer.pop()  # Bye bye, Worst

    def _is_unique(self, individual, layer):
        for stored in layer:
            if stored.fitness == individual.fitness:
                if stored.sequence == individual.sequence:
                    return False
        return True

    def pull_diverse_sample(self, size):
        """
        Extracts a mix of 'Best' and 'Random' from the Shadow Layer.
        Used for Shadow Snatching.
        """
        if not self.shadow_layer: return []
        
        # If we don't have enough, just give what we have
        if len(self.shadow_layer) < size:
            return [copy.deepcopy(ind) for ind in self.shadow_layer]
        
        self.shadow_layer.sort()
        half = size // 2
        
        # Take the best archived solutions
        best_half = self.shadow_layer[:half]
        
        # Take random others (to ensure we don't just get clones of the best)
        random_half = random.sample(self.shadow_layer[half:], size - half)
        
        return [copy.deepcopy(ind) for ind in (best_half + random_half)]