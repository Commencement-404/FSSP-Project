import random
from Core.Population import Individual

def get_algo_func(algo_name):
    def heuristic_template(active_layer, instance, budget):
        # Generate 5 variations of the best sequence found so far
        results = []
        if not active_layer:
            # Seed initial population if empty
            for _ in range(5):
                seq = list(range(10)) # Assuming 10 jobs
                random.shuffle(seq)
                results.append(Individual(seq, random.uniform(100, 500)))
        else:
            parent = active_layer[0]
            for _ in range(3):
                new_seq = list(parent.sequence)
                i, j = random.sample(range(len(new_seq)), 2)
                new_seq[i], new_seq[j] = new_seq[j], new_seq[i]
                results.append(Individual(new_seq, parent.fitness * random.uniform(0.9, 1.1)))
        return results
    return heuristic_template