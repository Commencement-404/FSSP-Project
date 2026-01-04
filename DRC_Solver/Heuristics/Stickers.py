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

def run_ga(active_layer, instance, budget):
    """WHITE: OX1 Crossover GA."""
    if not active_layer: return []
    pop = [list(ind.sequence) for ind in active_layer]
    for _ in range(max(1, budget // len(pop))):
        pop.sort(key=lambda s: calculate_mksp(s, instance))
        new_pop = pop[:2] # Elitism
        while len(new_pop) < len(pop):
            p1, p2 = random.sample(pop[:10], 2)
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
            if random.random() < 0.2:
                i1, i2 = random.sample(range(size), 2)
                child[i1], child[i2] = child[i2], child[i1]
            new_pop.append(child)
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
    """RED: Tabu Search."""
    alpha = min(active_layer, key=lambda x: x.fitness)
    curr, best, b_fit = list(alpha.sequence), list(alpha.sequence), alpha.fitness
    tabu, tenure = {}, 15
    for it in range(budget):
        cands = []
        sample = random.sample(curr, max(1, len(curr)//4))
        for job in sample:
            idx = curr.index(job)
            base = curr[:idx] + curr[idx+1:]
            for p in range(len(base)+1):
                move = (job, p)
                neigh = base[:p] + [job] + base[p:]
                fit = calculate_mksp(neigh, instance)
                if move not in tabu or tabu[move] <= it or fit < b_fit:
                    cands.append((neigh, move, fit))
        if not cands: break
        cands.sort(key=lambda x: x[2])
        curr, move, c_fit = cands[0]
        tabu[move] = it + tenure
        if c_fit < b_fit: best, b_fit = list(curr), c_fit
    return [Individual(best, b_fit)]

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
    for _ in range(budget//2):
        i, j = random.sample(range(len(seq)), 2)
        t = list(seq); t[i], t[j] = t[j], t[i]
        if calculate_mksp(t, instance) < calculate_mksp(seq, instance): seq = t
    return [Individual(seq, calculate_mksp(seq, instance))]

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
        # Pick the best from the cube to start
        elite = min(active_layer, key=lambda x: x.fitness)
        g_seq, g_fit = elite.sequence, elite.fitness

    # 2. Init Swarm: X (Pos), V (Vel), P (Personal Best Pos), P_fit (Personal Best Fit)
    # X stores 'float' ranks. If X[0]=1.5 and X[1]=0.2, job_ids[1] comes before job_ids[0]
    X = [[random.uniform(0, n_jobs) for _ in range(n_jobs)] for _ in range(n_part)]
    # Seed Particle 0 with the current best sequence (Inverse SPV)
    X[0] = [g_seq.index(j) for j in job_ids] 
    
    V = [[random.uniform(-1, 1) for _ in range(n_jobs)] for _ in range(n_part)]
    P, P_fit = [list(x) for x in X], [float('inf')] * n_part

    # 3. Main Loop
    for _ in range(max(1, budget // n_part)):
        # Target vector: Convert Global Best Sequence back to Position vector
        g_x = [g_seq.index(j) for j in job_ids]
        
        for i in range(n_part):
            # Update Physics (Velocity + Position)
            for d in range(n_jobs):
                r1, r2 = random.random(), random.random()
                V[i][d] = w*V[i][d] + c1*r1*(P[i][d]-X[i][d]) + c2*r2*(g_x[d]-X[i][d])
                X[i][d] += V[i][d]

            # SPV Rule: Convert Continuous Position -> Discrete Sequence
            # We zip position values with job_ids, sort by position, and extract jobs
            seq = [j for _, j in sorted(zip(X[i], job_ids))]
            fit = calculate_mksp(seq, instance)

            # Update Personal Best
            if fit < P_fit[i]:
                P_fit[i], P[i] = fit, list(X[i])
                # Update Global Best
                if fit < g_fit:
                    g_fit, g_seq = fit, seq
        
        # Hybrid Step: Tiny stochastic local search on the Global Best
        if random.random() < 0.3:
            s = list(g_seq)
            i1, i2 = random.sample(range(n_jobs), 2)
            s.insert(i2, s.pop(i1))
            if calculate_mksp(s, instance) < g_fit:
                g_seq = s

    return [Individual(g_seq, calculate_mksp(g_seq, instance))]