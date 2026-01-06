import random
import math
from Core.Population import Individual
from typing import List, Tuple, Optional

def calculate_mksp(sequence, instance):
    """Local helper to avoid object-method overhead in workers."""
    m_times = [0] * instance.num_machines
    for job_id in sequence:
        p_times = instance.jobs[job_id]
        m_times[0] += p_times[0]
        for k in range(1, instance.num_machines):
            m_times[k] = max(m_times[k], m_times[k-1]) + p_times[k]
    return m_times[-1]

def fast_local_search(sequence, instance):
    """
    SHARED HELPER: Scans neighbors and moves jobs to better positions.
    First-Improvement Strategy: Stops immediately when a better neighbor is found.
    """
    best_seq = list(sequence)
    best_fit = calculate_mksp(best_seq, instance)
    
    # Shuffle indices to prevent bias towards moving the first few jobs
    jobs_indices = list(range(len(sequence)))
    random.shuffle(jobs_indices)
    
    for idx_from in jobs_indices:
        job = best_seq[idx_from]
        
        # Remove job
        temp_base = best_seq[:idx_from] + best_seq[idx_from+1:]
        
        # Try inserting everywhere
        for idx_to in range(len(temp_base) + 1):
            if idx_to == idx_from: continue
            
            # Construct candidate
            candidate = temp_base[:idx_to] + [job] + temp_base[idx_to:]
            fit = calculate_mksp(candidate, instance)
            
            # If we find ANY better move, take it and return immediately (Speed!)
            if fit < best_fit:
                return candidate, fit
                
    return best_seq, best_fit

def run_ga(active_layer, instance, budget):
    """WHITE: Memetic GA (Evolution + Local Search)."""
    if not active_layer: return []
    pop = [list(ind.sequence) for ind in active_layer]
    
    # Reduced generations because Local Search consumes budget
    for _ in range(max(1, budget // (len(pop) * 3))):
        pop.sort(key=lambda s: calculate_mksp(s, instance))
        new_pop = pop[:2] # Elitism
        
        while len(new_pop) < len(pop):
            # Selection
            p1, p2 = random.sample(pop[:10], 2)
            
            # OX1 Crossover
            size = len(p1)
            s, e = sorted(random.sample(range(size), 2))
            child = [None]*size
            child[s:e] = p1[s:e]
            p2_f = [j for j in p2 if j not in child[s:e]]
            ptr = 0
            for i in range(size):
                if child[i] is None:
                    child[i] = p2_f[ptr]
                    ptr += 1
            
            # Mutation (Swap)
            if random.random() < 0.1:
                i1, i2 = random.sample(range(size), 2)
                child[i1], child[i2] = child[i2], child[i1]
            
            new_pop.append(child)
        
        # MEMETIC STEP: Apply Local Search to a lucky child
        # This teaches the child "good habits" immediately
        lucky_idx = random.randint(2, len(new_pop)-1)
        improved_child, _ = fast_local_search(new_pop[lucky_idx], instance)
        new_pop[lucky_idx] = improved_child
        
        pop = new_pop
        
    return [Individual(s, calculate_mksp(s, instance)) for s in pop]

def run_sa(active_layer, instance, budget):
    """GREEN: Simulated Annealing."""
    alpha = min(active_layer, key=lambda x: x.fitness)
    curr, best = list(alpha.sequence), list(alpha.sequence)
    c_fit, b_fit = alpha.fitness, alpha.fitness
    t, cooling = 100.0, 0.99
    for _ in range(budget):
        next_s = list(curr)
        i1, i2 = random.sample(range(len(next_s)), 2)
        next_s.insert(i2, next_s.pop(i1))
        n_fit = calculate_mksp(next_s, instance)
        if n_fit < c_fit or random.random() < math.exp(-(n_fit-c_fit)/t):
            curr, c_fit = next_s, n_fit
            if c_fit < b_fit: best, b_fit = list(curr), c_fit
        t *= cooling
    return [Individual(best, b_fit)]

def run_tabu(active_layer, instance, budget):
    """RED: Stochastic Tabu Search (Fast)."""
    if not active_layer: return []
    
    alpha = min(active_layer, key=lambda x: x.fitness)
    curr_seq = list(alpha.sequence)
    best_seq, best_fit = list(alpha.sequence), alpha.fitness
    
    tabu_list = {}
    tabu_tenure = 6
    
    # Cost per step is low (~20 evals)
    moves = max(5, budget // 20)
    
    for it in range(moves):
        # Stochastic: Pick ONE random job and check its best insertion point
        job = random.choice(curr_seq)
        curr_idx = curr_seq.index(job)
        
        # Remove it
        temp_base = curr_seq[:curr_idx] + curr_seq[curr_idx+1:]
        
        best_move_seq = None
        best_move_fit = float('inf')
        best_move_pos = -1
        
        # Check all positions for THIS job only
        for pos in range(len(temp_base) + 1):
            if pos == curr_idx: continue
            
            cand = temp_base[:pos] + [job] + temp_base[pos:]
            fit = calculate_mksp(cand, instance)
            
            # Check Tabu
            is_tabu = ((job, pos) in tabu_list and tabu_list[(job, pos)] > it)
            
            # Aspiration (Override Tabu if it's a global best)
            if (not is_tabu) or (fit < best_fit):
                if fit < best_move_fit:
                    best_move_fit = fit
                    best_move_seq = cand
                    best_move_pos = pos
        
        # Execute move
        if best_move_seq:
            curr_seq = best_move_seq
            tabu_list[(job, best_move_pos)] = it + tabu_tenure
            if best_move_fit < best_fit:
                best_fit = best_move_fit
                best_seq = list(best_move_seq)
                
    return [Individual(best_seq, best_fit)]

def run_grasp(active_layer, instance, budget):
    """BLUE: Randomized NEH + Local Search."""
    job_ids = list(instance.jobs.keys())
    totals = {j: sum(instance.jobs[j]) for j in job_ids}
    sorted_j = sorted(job_ids, key=lambda j: (-totals[j] + random.uniform(-0.1, 0.1)))
    seq = [sorted_j[0]]
    for job in sorted_j[1:]:
        cands = []
        for p in range(len(seq)+1):
            t = seq[:p] + [job] + seq[p:]; cands.append((calculate_mksp(t, instance), p))
        cands.sort()
        limit = cands[0][0] + 0.2 * (cands[-1][0] - cands[0][0])
        seq.insert(random.choice([c for c in cands if c[0] <= limit])[1], job)
        
    # Polishing step with our new helper
    seq, fit = fast_local_search(seq, instance)
    return [Individual(seq, fit)]

def run_vns(active_layer, instance, budget):
    """YELLOW: Position-Based Consensus Combination."""
    if len(active_layer) < 2: return active_layer
    s1, s2 = active_layer[0].sequence, active_layer[1].sequence
    scores = {j: (s1.index(j) + s2.index(j))/2 for j in s1}
    child = sorted(s1, key=lambda j: scores[j])
    for _ in range(budget):
        i1, i2 = random.sample(range(len(child)), 2)
        t = list(child); t[i1], t[i2] = t[i2], t[i1]
        if calculate_mksp(t, instance) < calculate_mksp(child, instance): child = t
    return [Individual(child, calculate_mksp(child, instance))]

def run_aco(active_layer, instance, budget):
    """ORANGE: SPV-Logic Swarm Approximation."""
    job_ids = list(instance.jobs.keys())
    alpha = active_layer[0]
    pos = [float(alpha.sequence.index(j)) + random.uniform(-0.5, 0.5) for j in job_ids]
    for _ in range(max(1, budget // 10)):
        pos = [p + random.uniform(-1, 1) for p in pos]
    new_seq = [j for _, j in sorted(zip(pos, job_ids))]
    return [Individual(new_seq, calculate_mksp(new_seq, instance))]

def run_pso(active_layer, instance, budget):
    """PURPLE: Hybrid PSO with SPV Rule & Local Search."""
    job_ids = list(instance.jobs.keys())
    n_jobs, n_part = len(job_ids), 15
    w, c1, c2 = 0.5, 2.0, 2.0
    
    # 1. Initialize Global Best (Elitism from Active Layer)
    g_seq, g_fit = list(job_ids), float('inf')
    if active_layer:
        elite = min(active_layer, key=lambda x: x.fitness)
        g_seq, g_fit = elite.sequence, elite.fitness

    # 2. Init Swarm (X=Position, V=Velocity)
    X = [[random.uniform(0, n_jobs) for _ in range(n_jobs)] for _ in range(n_part)]
    # Seed Particle 0 with inverse of best sequence (Elitism Seed)
    X[0] = [g_seq.index(j) for j in job_ids] 
    
    V = [[random.uniform(-1, 1) for _ in range(n_jobs)] for _ in range(n_part)]
    P, P_fit = [list(x) for x in X], [float('inf')] * n_part

    # 3. Main Loop
    for _ in range(max(1, budget // n_part)):
        g_x = [g_seq.index(j) for j in job_ids]
        
        for i in range(n_part):
            for d in range(n_jobs):
                r1, r2 = random.random(), random.random()
                V[i][d] = w*V[i][d] + c1*r1*(P[i][d]-X[i][d]) + c2*r2*(g_x[d]-X[i][d])
                X[i][d] += V[i][d]

            seq = [j for _, j in sorted(zip(X[i], job_ids))]
            fit = calculate_mksp(seq, instance)

            if fit < P_fit[i]:
                P_fit[i], P[i] = fit, list(X[i])
                if fit < g_fit:
                    g_fit, g_seq = fit, seq
        
        # Hybrid: Tiny local search on Global Best
        if random.random() < 0.3:
            s = list(g_seq)
            i1, i2 = random.sample(range(n_jobs), 2)
            s.insert(i2, s.pop(i1))
            if calculate_mksp(s, instance) < g_fit:
                g_seq = s

    return [Individual(g_seq, calculate_mksp(g_seq, instance))]

def run_ig(active_layer, instance, budget):
    """
    CYAN: Iterated Greedy (IG) - Enhanced with Local Search.
    Destruction -> Construction -> LOCAL SEARCH -> Acceptance.
    """
    if not active_layer: return []
    
    alpha = min(active_layer, key=lambda x: x.fitness)
    curr_seq, curr_fit = list(alpha.sequence), alpha.fitness
    best_seq, best_fit = list(alpha.sequence), alpha.fitness
    
    d = 4  # Destruction size
    
    # Estimate cost per loop: Destruction/Construction (~40) + Local Search (~20-60)
    # We'll be conservative and assume 100 evals per loop
    iterations = max(1, budget // 100)

    for _ in range(iterations):
        # 1. Destruction
        destructed = list(curr_seq)
        removed_jobs = []
        for _ in range(d):
            removed_jobs.append(destructed.pop(random.randrange(len(destructed))))
            
        # 2. Construction (Greedy Insertion)
        for job in removed_jobs:
            best_pos_fit = float('inf')
            best_pos_idx = -1
            for i in range(len(destructed) + 1):
                temp = destructed[:i] + [job] + destructed[i:]
                fit = calculate_mksp(temp, instance)
                if fit < best_pos_fit:
                    best_pos_fit, best_pos_idx = fit, i
            destructed.insert(best_pos_idx, job)
        
        # 3. MEMETIC STEP: Local Search Phase
        improved_seq, improved_fit = fast_local_search(destructed, instance)
        
        # 4. Acceptance (Metropolis Criterion)
        T = 0.4 
        if improved_fit < curr_fit:
            curr_seq, curr_fit = improved_seq, improved_fit
            if curr_fit < best_fit:
                best_seq, best_fit = improved_seq, improved_fit
        elif random.random() < math.exp(-(improved_fit - curr_fit) / T):
             curr_seq, curr_fit = improved_seq, improved_fit
             
    return [Individual(best_seq, best_fit)]