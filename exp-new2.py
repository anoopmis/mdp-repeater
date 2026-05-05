import random
import pickle
import csv
import matplotlib.pyplot as plt
import time
import itertools
import argparse

# --- Parse Command-Line Arguments ---
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=2, help="Number of swap units")
parser.add_argument("--m", type=int, default=6, help="Number of memory qubits")
parser.add_argument("--l", type=float, default=0.2, help="Number of memory qubits")
args = parser.parse_args()

# --- Configurable Parameters ---
n = args.n
m = args.m

SIM_STEPS = 5000
REPEATS = 100
F_THRESH = 0.8
ARRIVAL_PROB = args.l
DECAY_MEAN = 0.95
DECAY_VARIATION = 0.02
F_INITIAL = 0.85
fidelity_bins = [0.75, 0.8, 0.85, 0.9, 1.0]

# --- Load policy ---
with open(f"policy_n{n}_m{m}_lambda{ARRIVAL_PROB}.pkl", "rb") as f:
    policy = pickle.load(f)

def bin_fidelity(f):
    return max([b for b in fidelity_bins if b <= f], default=None)

def decay_fidelity(f):
    if f is None:
        return None
    decay_factor = random.uniform(DECAY_MEAN - DECAY_VARIATION, DECAY_MEAN + DECAY_VARIATION)
    return bin_fidelity(f * decay_factor)

def get_valid_swap_pairs(state):
    pairs = []
    for i in range(m // 2):
        for j in range(m // 2, m):
            if state[i] is not None and state[j] is not None and min(state[i], state[j]) >= F_THRESH:
                pairs.append((i, j))
    return pairs

def greedy_policy(state):
    pairs = get_valid_swap_pairs(state)
    if not pairs:
        return state, None
    sorted_pairs = sorted(pairs, key=lambda p: min(state[p[0]], state[p[1]]), reverse=True)
    used = set()
    selected = []
    for i, j in sorted_pairs:
        if i not in used and j not in used:
            selected.append((i, j))
            used.update([i, j])
            if len(selected) >= n:
                break
    return state, selected

def fifo_policy(state):
    pairs = get_valid_swap_pairs(state)
    used = set()
    selected = []
    for i, j in pairs:
        if i not in used and j not in used:
            selected.append((i, j))
            used.update([i, j])
            if len(selected) >= n:
                break
    return state, selected

miss_count = 0
hit_count = 0

def normalize_state(state):
    return tuple(
        None if x is None else bin_fidelity(x)
        for x in state
    )

def parse_action(state):
    #global hit_count, miss_count

    #norm_state = normalize_state(state)
    
    if state in policy:
        #hit_count += 1
        action = policy[state]
    else:
        #miss_count += 1
        action = None

    return state, action


# ------------------------------
# NEW BASELINES
# ------------------------------

def max_min_policy(state):
    pairs = get_valid_swap_pairs(state)
    if not pairs:
        return state, None

    # sort by max-min (same as greedy but explicitly defined)
    sorted_pairs = sorted(pairs, key=lambda p: min(state[p[0]], state[p[1]]), reverse=True)

    used = set()
    selected = []

    for i, j in sorted_pairs:
        if i not in used and j not in used:
            selected.append((i, j))
            used.update([i, j])
            if len(selected) >= n:
                break

    return state, selected


def ofv_policy(state):
    pairs = get_valid_swap_pairs(state)
    if not pairs:
        return state, None

    # Oldest ≈ lowest fidelity (proxy)
    sorted_pairs = sorted(pairs, key=lambda p: min(state[p[0]], state[p[1]]))

    used = set()
    selected = []

    for i, j in sorted_pairs:
        if i not in used and j not in used:
            selected.append((i, j))
            used.update([i, j])
            if len(selected) >= n:
                break

    return state, selected


def simulate_one_step(state, action_pairs):
    """Simulate expected immediate reward (no full rollout)"""
    temp_state = list(state)
    reward = 0

    if action_pairs:
        for i, j in action_pairs:
            if temp_state[i] is not None and temp_state[j] is not None and min(temp_state[i], temp_state[j]) >= F_THRESH:
                temp_state[i], temp_state[j] = None, None
                reward += 1

    # Expected decay (approx: mean)
    for i in range(len(temp_state)):
        if temp_state[i] is not None:
            temp_state[i] = bin_fidelity(temp_state[i] * DECAY_MEAN)

    # Expected arrivals
    for i in range(len(temp_state)):
        if temp_state[i] is None:
            if random.random() < ARRIVAL_PROB:
                raw_fid = random.uniform(F_INITIAL - 0.05, F_INITIAL + 0.05)
                temp_state[i] = bin_fidelity(raw_fid)

    return reward


def myopic_policy(state):
    pairs = get_valid_swap_pairs(state)

    if not pairs:
        return state, None

    # generate candidate disjoint sets (like your val_iter)
    all_candidates = []

    for k in range(1, n + 1):
        for combo in itertools.combinations(pairs, k):
            flat = [x for pair in combo for x in pair]
            if len(set(flat)) == len(flat):
                all_candidates.append(list(combo))

    best_action = None
    best_value = -1

    for candidate in all_candidates:
        val = simulate_one_step(state, candidate)
        if val > best_value:
            best_value = val
            best_action = candidate

    return state, best_action

def run_sim(policy_func):
    state = [None] * m
    reward = 0
    for _ in range(SIM_STEPS):
        s_tuple = tuple(state)
        _, action = policy_func(s_tuple)

        if isinstance(action, list):
            for i, j in action:
                if state[i] is not None and state[j] is not None and min(state[i], state[j]) >= F_THRESH:
                    state[i], state[j] = None, None
                    reward += 1

        # if isinstance(new_state, tuple):
        #     state = list(new_state)

        for i in range(m):
            if state[i] is not None:
                if random.random() < 0.01:
                    state[i] = None
                else:
                    state[i] = decay_fidelity(state[i])

        for i in range(m):
            if state[i] is None and random.random() < ARRIVAL_PROB:
                if random.random() < 0.5:
                    raw_fid = random.uniform(0.75, 0.8)
                else:
                    raw_fid = random.uniform(0.9, 1.0)
                state[i] = bin_fidelity(raw_fid)

    return reward / SIM_STEPS

# Run trials
def evaluate_policy(name, func):
    start = time.time()
    results = [run_sim(func) for _ in range(REPEATS)]
    elapsed = time.time() - start
    return results, sum(results)/len(results), elapsed


dp_results, avg_dp, dp_time = evaluate_policy("MDP", lambda s: parse_action(s))
# print("Policy hits:", hit_count)
# print("Policy misses:", miss_count)
greedy_results, avg_greedy, greedy_time = evaluate_policy("Greedy", greedy_policy)
fifo_results, avg_fifo, fifo_time = evaluate_policy("FIFO", fifo_policy)

maxmin_results, avg_maxmin, maxmin_time = evaluate_policy("MaxMin", max_min_policy)
ofv_results, avg_ofv, ofv_time = evaluate_policy("OFV", ofv_policy)
myopic_results, avg_myopic, myopic_time = evaluate_policy("Myopic", myopic_policy)


# Log summary
print(f"Average Throughput:")
print(f"  DP     = {avg_dp:.2f}")
print(f"  Greedy = {avg_greedy:.2f}")
print(f"  FIFO   = {avg_fifo:.2f}")
print(f"  OFV     = {avg_ofv:.2f}")
print(f"  MinMax = {avg_maxmin:.2f}")
print(f"  Myopic  = {avg_myopic:.2f}")

print(f"Average Time:")
print(f"  DP     = {dp_time:.2f}")
print(f"  Greedy = {greedy_time:.2f}")
print(f"  FIFO   = {fifo_time:.2f}")
print(f"  OFV     = {ofv_time:.2f}")
print(f"  MinMax = {maxmin_time:.2f}")
print(f"  Myopic  = {myopic_time:.2f}")

with open(f"throughput_results_n{n}_m{m}_lambda{ARRIVAL_PROB}.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Trial", "MDP", "Greedy", "FIFO", "MaxMin", "OFV", "Myopic"])

    for i in range(REPEATS):
        writer.writerow([
            i + 1,
            dp_results[i],
            greedy_results[i],
            fifo_results[i],
            maxmin_results[i],
            ofv_results[i],
            myopic_results[i]
        ])

    writer.writerow([])
    writer.writerow(["Average Throughput",
                     avg_dp, avg_greedy, avg_fifo,
                     avg_maxmin, avg_ofv, avg_myopic])

    writer.writerow([])
    writer.writerow(["Execution Time (sec)",
                     dp_time, greedy_time, fifo_time,
                     maxmin_time, ofv_time, myopic_time])

# Plot
plt.figure(figsize=(10, 6))

plt.plot(dp_results, label="MDP")
plt.plot(greedy_results, label="Greedy")
plt.plot(fifo_results, label="FIFO")
plt.plot(maxmin_results, label="Max-Min")
plt.plot(ofv_results, label="OFV")
plt.plot(myopic_results, label="Myopic")

plt.legend()
plt.xlabel("Trial")
plt.ylabel("Throughput")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"throughput_plot_n{n}_m{m}.png", dpi=300)
plt.show()
