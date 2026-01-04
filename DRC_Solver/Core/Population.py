import random
import copy

class Individual:
    """The basic unit of a solution containing the sequence and its fitness."""
    def __init__(self, sequence, fitness):
        self.sequence = list(sequence)    
        self.fitness = fitness      

    def __lt__(self, other):
        return self.fitness < other.fitness

    def __repr__(self):
        return f"Ind(Fit={self.fitness})"

class PopulationStack:
    """Manages the active and shadow populations with diversity enforcement."""
    def __init__(self, active_cap=20, shadow_cap=500):
        self.active_layer = []
        self.shadow_layer = []
        self.active_cap = active_cap
        self.shadow_cap = shadow_cap

    def add(self, individual):
        """Entry point for a single individual."""
        self.merge_population([individual])

    def replace(self, new_population):
        """Standard update method for heuristics to return results."""
        self.merge_population(new_population)

    def merge_population(self, incoming):
        """Hardened merge: Enforces strict genetic uniqueness via hashing."""
        combined = self.active_layer + incoming
        combined.sort()

        new_active = []
        seen_seqs = set()

        for ind in combined:
            # Convert to tuple for hashing to detect identical sequences
            seq_tuple = tuple(ind.sequence)
            if seq_tuple not in seen_seqs:
                new_active.append(ind)
                seen_seqs.add(seq_tuple)
            else:
                # If it is a clone, store it in shadow for potential later use
                self._add_to_shadow(ind)
            
            if len(new_active) >= self.active_cap:
                break
        
        self.active_layer = new_active

    def replace_worst(self, elite_immigrant):
        """Force-injects high-quality DNA into the population."""
        if not self.active_layer:
            self.add(elite_immigrant)
            return
        # Replace the worst individual (the last one in a sorted list)
        self.active_layer[-1] = elite_immigrant
        self.active_layer.sort()

    def get_best(self):
        return self.active_layer[0] if self.active_layer else None

    def get_best_fitness(self):
        best = self.get_best()
        return best.fitness if best else float('inf')

    def pull_diverse_sample(self, size=10):
        """Used to break stagnation by pulling archived solutions."""
        if not self.shadow_layer: return []
        sample_size = min(len(self.shadow_layer), size)
        return [copy.deepcopy(ind) for ind in random.sample(self.shadow_layer, sample_size)]

    def _add_to_shadow(self, ind):
        """Safely archives an individual in the shadow layer."""
        self.shadow_layer.append(ind)
        if len(self.shadow_layer) > self.shadow_cap:
            self.shadow_layer.sort()
            self.shadow_layer.pop() # Remove the worst performing archive

    def nuke_active_layer(self):
        """Keeps the Alpha, clears the rest to make room for fresh noise."""
        if len(self.active_layer) > 1:
            self.active_layer = [self.active_layer[0]]
            
    def get_diversity_score(self):
        """Returns the ratio of unique sequences to population size."""
        if not self.active_layer: return 0.0
        unique_seqs = set(tuple(ind.sequence) for ind in self.active_layer)
        return len(unique_seqs) / len(self.active_layer)