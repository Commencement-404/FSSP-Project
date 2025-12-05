# heuristic.py
import random
from typing import Dict, List, Tuple, Optional
import csv

import matplotlib
matplotlib.use("TkAgg")   # or "QtAgg" maybe
import matplotlib.pyplot as plt

# ----------------------------
# 1) FSSP creator
# ----------------------------
def generate_fssp(
    num_jobs: Optional[int] = None,
    num_machines: Optional[int] = None,
    min_time: int = 1,
    max_time: int = 10,
    seed: Optional[int] = None,
    csv_path: Optional[str] = None
) -> Dict[str, List[int]]:
    """
    Generate or import a Flow Shop Scheduling Problem instance.

    If csv_path is provided, processing times are loaded from the CSV.
    CSV format:
        job,m1,m2,m3,...
        J1,3,5,2
        J2,4,6,1

    Returns:
        { "J1": [p1, p2, ..., pm], ... }
    """

    # --- CSV mode ---
    if csv_path is not None:
        jobs = {}
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)

            # Infer number of machines
            inferred_num_machines = len(header) - 1

            for row in reader:
                job_name = row[0]
                times = list(map(int, row[1:1 + inferred_num_machines]))
                jobs[job_name] = times

        # Automatically infer num_jobs and num_machines
        inferred_num_jobs = len(jobs)

        print(f"[INFO] Loaded {inferred_num_jobs} jobs and {inferred_num_machines} machines from CSV.")

        return jobs

    # --- Random generation mode ---
    if seed is not None:
        random.seed(seed)

    if num_jobs is None or num_machines is None:
        raise ValueError("num_jobs and num_machines must be provided when csv_path is not used.")

    jobs = {}
    for j in range(1, num_jobs + 1):
        job_name = f"J{j}"
        times = [random.randint(min_time, max_time) for _ in range(num_machines)]
        jobs[job_name] = times

    return jobs


# ----------------------------
# 2) Flow-shop sim
# ----------------------------
def flow_shop_simulate(sequence: List[str], jobs: Dict[str, List[int]]) -> Tuple[int, List[Tuple[str,int,int,int]]]:
    """
    # Verilen sequence (ör: ['J2','J1',...]) ve jobs dict için:
    - makespan calculated
    - Output for Gantt chart (job, machine_index, start, finish)
    """
    if not sequence:
        return 0, []
    m = len(next(iter(jobs.values())))  # makine sayısı
    n = len(sequence)

    # completion matrix C[i][k] : iş i'nin (sequence sırasına göre) makine k'deki bitiş zamanı
    # i indexleme: 1..n, k:1..m, bu yüzden (n+1)x(m+1) kullanacağız ve 0 satır/kol başlangıç 0
    C = [[0] * (m + 1) for _ in range(n + 1)]

    gantt_data = []  # (job, machine, start, finish)
    for i, job in enumerate(sequence, start=1):
        times = jobs[job]
        for k in range(1, m + 1):
            p = times[k - 1]
            # recurrence: C[i,k] = max(C[i-1,k], C[i,k-1]) + p
            start = max(C[i-1][k], C[i][k-1])
            finish = start + p
            C[i][k] = finish
            gantt_data.append((job, k-1, start, finish))  # machine index 0-based for plotting

    makespan = C[n][m]
    return makespan, gantt_data

# ----------------------------
# 3) NEH Heuristic
# ----------------------------
def neh(jobs: Dict[str, List[int]]) -> Tuple[List[str], int, List[Tuple[str,int,int,int]]]:
    """
    NEH algoritması:
    - İşlerin toplam sürelerine göre azalan sırala.
    - İlk iki işi en iyi sırayla yerleştir.
    - Sonra sıradaki her işi mevcut dizinin tüm pozisyonlarına deneyerek en iyi pozisyonu seç.
    Döner: (best_sequence, best_makespan, gantt_data)
    """
    # 1) iş toplam sürelerine göre azalan sıralama
    totals = {j: sum(times) for j, times in jobs.items()}
    sorted_jobs = sorted(totals.keys(), key=lambda j: (-totals[j], j))  # tie-break iş adına göre

    sequence = []
    for job in sorted_jobs:
        # her pozisyona yerleştirip en iyi makespan'ı seç
        best_seq = None
        best_mksp = None
        for pos in range(len(sequence) + 1):
            candidate = sequence[:pos] + [job] + sequence[pos:]
            mksp, _ = flow_shop_simulate(candidate, jobs)
            if best_mksp is None or mksp < best_mksp:
                best_mksp = mksp
                best_seq = candidate
        sequence = best_seq
    # Sonuç için simüle et
    final_makespan, final_gantt = flow_shop_simulate(sequence, jobs)
    return sequence, final_makespan, final_gantt

# ----------------------------
# 4) Gantt chart
# ----------------------------
def plot_gantt(gantt_data: List[Tuple[str,int,int,int]], num_machines: int, title: str = "Gantt Chart"):
    if not gantt_data:
        print("No data given.")
        return

    jobs = sorted({t[0] for t in gantt_data})
    colors = {job: (random.random(), random.random(), random.random()) for job in jobs}

    plt.figure(figsize=(10, 0.7 * num_machines + 2))
    ax = plt.gca()

    for job, machine, start, finish in gantt_data:
        ax.barh(y=machine, width=finish - start, left=start, height=0.6,
                color=colors[job], edgecolor="black")
        ax.text((start + finish) / 2, machine, job, ha='center', va='center',
                color='white', fontsize=8, fontweight='bold')

    ax.set_yticks(list(range(num_machines)))
    ax.set_yticklabels([f"Machine {i}" for i in range(num_machines)])
    ax.set_xlabel("Time")
    ax.set_ylabel("Machines")
    ax.set_title(title)
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()

    plt.show()      # <-- show it
    plt.close()     # <-- close afterwards so the next one is fresh

# ----------------------------
# 5) (Opsiyonel) SPT ve LPT permütasyonları (toplam süre bazlı)
# ----------------------------
def spt_sequence(jobs: Dict[str, List[int]]) -> List[str]:
    return sorted(jobs.keys(), key=lambda j: (sum(jobs[j]), j))

def lpt_sequence(jobs: Dict[str, List[int]]) -> List[str]:
    return sorted(jobs.keys(), key=lambda j: (-sum(jobs[j]), j))

# ----------------------------
# 6) Test in main
# ----------------------------
if __name__ == "__main__":
    # User inputs
    NUM_JOBS = 6
    NUM_MACHINES = 4
    SEED = 42
    MIN_TIME = 1
    MAX_TIME = 10

    # 1) Problem creation
    choice = input("Enter Generate(1) or Import(2): ").strip()

    if choice == "1":
        jobs = generate_fssp(
            num_jobs=NUM_JOBS,
            num_machines=NUM_MACHINES,
            min_time=MIN_TIME,
            max_time=MAX_TIME,
            seed=SEED
        )
        print("\n[INFO] Generated random FSSP instance.")

    elif choice == "2":
        csv_path = input("Enter CSV file path:").strip()
        if csv_path == "":
            csv_path = "pro.csv"

        jobs = generate_fssp(csv_path=csv_path)
        print(f"\n[INFO] Loaded instance from CSV: {csv_path}")


    
    print("Problem Table (Job -> [m1,m2,...]):")
    for j, times in jobs.items():
        print(f"  {j}: {times}")
    print()

    # 2) NEH application
    neh_seq, neh_mksp, neh_gantt = neh(jobs)
    print("NEH result:")
    print("  Sequence:", neh_seq)
    print("  Makespan:", neh_mksp)
    plot_gantt(neh_gantt, NUM_MACHINES, title=f"NEH Gantt (Makespan={neh_mksp})")

    # 3) Comparison: SPT & LPT
    spt_seq = spt_sequence(jobs)
    lpt_seq = lpt_sequence(jobs)

    spt_mksp, spt_gantt = flow_shop_simulate(spt_seq, jobs)
    lpt_mksp, lpt_gantt = flow_shop_simulate(lpt_seq, jobs)

    print("\nSPT result:")
    print("  Sequence:", spt_seq)
    print("  Makespan:", spt_mksp)
    plot_gantt(spt_gantt, NUM_MACHINES, title=f"SPT Gantt (Makespan={spt_mksp})")

    print("\nLPT result:")
    print("  Sequence:", lpt_seq)
    print("  Makespan:", lpt_mksp)
    plot_gantt(lpt_gantt, NUM_MACHINES, title=f"LPT Gantt (Makespan={lpt_mksp})")