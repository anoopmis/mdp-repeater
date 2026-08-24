# VERSION: AGGREGATE_MDP_OFV_TEST_V6
import random
import pickle
import csv
import os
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

# --- Load policies ---
# Original slot-level MDP policy is optional here. The main purpose of this
# version is to test the aggregate MDP against the existing heuristics.
#
# Aggregate policy was generated with:
#   fidelity_bins = [0.75, 0.8, 0.85, 0.9, 1.0]
# and the same n, m and lambda naming convention.
AGG_POLICY_FILE = (
    f"policy_aggregate_exact_n{n}_m{m}_lambda{ARRIVAL_PROB}.pkl"
)

if not os.path.exists(AGG_POLICY_FILE):
    raise FileNotFoundError(
        f"Aggregate policy not found: {AGG_POLICY_FILE}\n"
        f"Generate the aggregate policy first for n={n}, m={m}, "
        f"lambda={ARRIVAL_PROB}."
    )

with open(AGG_POLICY_FILE, "rb") as f:
    aggregate_policy = pickle.load(f)

AGG_FIDELITY_BINS = [0.75, 0.8, 0.85, 0.9, 1.0]
AGG_EMPTY = len(AGG_FIDELITY_BINS)


def agg_bin_fidelity(f):
    if f is None:
        return None

    valid = [
        b for b in AGG_FIDELITY_BINS
        if b <= f
    ]

    return max(valid, default=None)


def state_to_aggregate(state):
    """
    Convert the physical slot state used by this simulator into the
    aggregate state used by the aggregate-MDP policy.

    First m//2 slots belong to side A and the remaining slots to side B.
    """
    hA = [0] * (AGG_EMPTY + 1)
    hB = [0] * (AGG_EMPTY + 1)

    left = m // 2

    for f in state[:left]:
        b = agg_bin_fidelity(f)
        if b is None:
            hA[AGG_EMPTY] += 1
        else:
            hA[AGG_FIDELITY_BINS.index(b)] += 1

    for f in state[left:]:
        b = agg_bin_fidelity(f)
        if b is None:
            hB[AGG_EMPTY] += 1
        else:
            hB[AGG_FIDELITY_BINS.index(b)] += 1

    return tuple(hA), tuple(hB)


def aggregate_action_to_physical(state, action):
    """
    Convert an aggregate-MDP action into the physical slot action expected
    by the existing simulator.

    Returns:
        ("swap", [(i,j), ...])
        ("discard", slot)
        ("wait", None)
    """
    if action == ("wait",):
        return "wait", None

    if (
        isinstance(action, tuple)
        and len(action) == 3
        and action[0] == "discard"
    ):
        _, side, bin_index = action

        start = 0 if side == 0 else m // 2
        end = m // 2 if side == 0 else m

        target_bin = AGG_FIDELITY_BINS[bin_index]

        for i in range(start, end):
            if (
                state[i] is not None
                and agg_bin_fidelity(state[i]) == target_bin
            ):
                return "discard", i

        return "wait", None

    # Aggregate swap action:
    # ((a_bin, b_bin, count), ...)
    if isinstance(action, tuple):
        left = m // 2

        available_A = {}
        available_B = {}

        for i in range(left):
            b = agg_bin_fidelity(state[i])
            if b is not None:
                idx = AGG_FIDELITY_BINS.index(b)
                available_A.setdefault(idx, []).append(i)

        for j in range(left, m):
            b = agg_bin_fidelity(state[j])
            if b is not None:
                idx = AGG_FIDELITY_BINS.index(b)
                available_B.setdefault(idx, []).append(j)

        pairs = []

        for a_bin, b_bin, count in action:
            A = available_A.get(a_bin, [])
            B = available_B.get(b_bin, [])

            if len(A) < count or len(B) < count:
                return "wait", None

            for _ in range(count):
                i = A.pop(0)
                j = B.pop(0)
                pairs.append((i, j))

        return "swap", pairs

    return "wait", None


def aggregate_mdp_policy(state):
    """
    Runtime lookup for the aggregate MDP.
    """
    aggregate_state = state_to_aggregate(state)
    action = aggregate_policy.get(
        aggregate_state,
        ("wait",)
    )

    return state, aggregate_action_to_physical(
        state,
        action
    )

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

# ============================================================
# Aggregate MDP policy
# ============================================================

# The aggregate MDP is now the MDP policy under test.
# No slot-level MDP value iteration is performed here.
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

def sample_initial_fidelity():
    return random.uniform(F_INITIAL - 0.05, F_INITIAL + 0.05)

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
                raw_fid = sample_initial_fidelity()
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
                if (state[i] is not None and state[j] is not None
                        and min(state[i], state[j]) >= F_THRESH):
                    state[i], state[j] = None, None
                    reward += 1

        elif isinstance(action, tuple) and len(action) == 2:
            action_type, payload = action
            if action_type == "swap" and payload:
                for i, j in payload:
                    if (state[i] is not None and state[j] is not None
                            and min(state[i], state[j]) >= F_THRESH):
                        state[i], state[j] = None, None
                        reward += 1
            elif action_type == "discard" and payload is not None:
                state[payload] = None
            elif action_type == "wait":
                pass
        elif action is None:
            # Existing heuristics may return None when no action is available.
            # Treat None as a valid no-op.
            pass

        else:
            raise ValueError(
                f"Unknown policy action format: {action!r}"
            )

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
                raw_fid = sample_initial_fidelity()
                state[i] = bin_fidelity(raw_fid)

    return reward / SIM_STEPS

# Run trials
def evaluate_policy(name, func):
    start = time.time()
    results = [run_sim(func) for _ in range(REPEATS)]
    elapsed = time.time() - start
    return results, sum(results)/len(results), elapsed


agg_results, avg_agg, agg_time = evaluate_policy(
    "Aggregate MDP",
    aggregate_mdp_policy
)

greedy_results, avg_greedy, greedy_time = evaluate_policy(
    "Greedy",
    greedy_policy
)

fifo_results, avg_fifo, fifo_time = evaluate_policy(
    "FIFO",
    fifo_policy
)

maxmin_results, avg_maxmin, maxmin_time = evaluate_policy(
    "Max-Min",
    max_min_policy
)

ofv_results, avg_ofv, ofv_time = evaluate_policy(
    "OFV",
    ofv_policy
)

# myopic_results, avg_myopic, myopic_time = evaluate_policy(
#     "Myopic",
#     myopic_policy
# )


# Log summary
print("=" * 70)
print("Aggregate MDP vs Online Heuristics")
print("=" * 70)
print(f"n = {n}, m = {m}, lambda = {ARRIVAL_PROB}")
print()
print("Average Throughput:")
print(f"  Aggregate MDP = {avg_agg:.6f}")
print(f"  Greedy        = {avg_greedy:.6f}")
print(f"  FIFO          = {avg_fifo:.6f}")
print(f"  Max-Min       = {avg_maxmin:.6f}")
print(f"  OFV           = {avg_ofv:.6f}")
#print(f"  Myopic        = {avg_myopic:.6f}")

print()
print("Average Time:")
print(f"  Aggregate MDP = {agg_time:.2f} s")
print(f"  Greedy        = {greedy_time:.2f} s")
print(f"  FIFO          = {fifo_time:.2f} s")
print(f"  Max-Min       = {maxmin_time:.2f} s")
print(f"  OFV           = {ofv_time:.2f} s")
#print(f"  Myopic        = {myopic_time:.2f} s")

print()
print("Gain/Loss relative to OFV:")
for name, value in [
    ("Aggregate MDP", avg_agg),
    ("Greedy", avg_greedy),
    ("FIFO", avg_fifo),
    ("Max-Min", avg_maxmin),
    #("Myopic", avg_myopic),
]:
    if avg_ofv != 0:
        gain = 100.0 * (value - avg_ofv) / avg_ofv
        print(f"  {name:14s}: {gain:+.4f}%")
    else:
        print(f"  {name:14s}: N/A (OFV throughput is zero)")

with open(f"throughput_results_aggregate_mdp_n{n}_m{m}_lambda{ARRIVAL_PROB}.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Trial", "Aggregate MDP", "Greedy", "FIFO", "Max-Min", "OFV", "Myopic"])

    for i in range(REPEATS):
        writer.writerow([
            i + 1,
            agg_results[i],
            greedy_results[i],
            fifo_results[i],
            maxmin_results[i],
            ofv_results[i],
            #myopic_results[i]
        ])

    writer.writerow([])
    writer.writerow(["Average Throughput",
                     avg_agg, avg_greedy, avg_fifo,
                     avg_maxmin, avg_ofv, #avg_myopic
                     ])

    writer.writerow([])
    writer.writerow(["Execution Time (sec)",
                     agg_time, greedy_time, fifo_time,
                     maxmin_time, ofv_time, #myopic_time
                     ])

# Plot
plt.figure(figsize=(10, 6))

plt.plot(agg_results, label="Aggregate MDP")
plt.plot(greedy_results, label="Greedy")
plt.plot(fifo_results, label="FIFO")
plt.plot(maxmin_results, label="Max-Min")
plt.plot(ofv_results, label="OFV")
#plt.plot(myopic_results, label="Myopic")

plt.legend()
plt.xlabel("Trial")
plt.ylabel("Throughput")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"throughput_plot_aggregate_mdp_n{n}_m{m}.png", dpi=300)
plt.show()
